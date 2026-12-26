"""DFlash 上模拟芯片:Qwen3-8B 目标模型 + z-lab/Qwen3-8B-DFlash-b16 drafter,两者都是 FP8 激活 + int8 逐通道权重。

τ 只取决于数值(参考实现与模拟芯片逐字节一致,tests/test_dflash.py 里在小模型上逐字节对拍、并在模拟芯片上跑通整个循环),
所以这里用参考实现跑解码循环;周期数 = 各段静态程序的周期 × 调用次数(examples/dflash_cycles.py)。
  1. 校准文本:两个与评测无关的 prompt 及 bf16 目标模型的贪心续写(需要 GPU,结果缓存在 --cal)
  2. 目标模型校准:float 前向。首 token 是 attention sink(第 7 层起残差里有 2 万量级的激活,其余 token 最大几百),
     按张量的 FP8 scale 若把它算进去,其余 token 的残差大半落进次正规数甚至变 0 —— 所以首 token 单独一段程序、单独一套 scale,
     其余 token(prefill 的剩余部分、每轮验证)用不含首 token 的校准;两段程序共用一份 KV cache(k、v 的 scale 相同)
  3. drafter 校准:用 float 目标模型的特征,在校准文本的若干位置起草一块
  4. 评测:8 个 prompt 各生成至多 256 个 token(遇 EOS 停),统计 τ 以及与 GPU bf16 贪心的一致程度
用法(5090 服务器):python examples/dflash_chip.py [--resid bf16|act] [--n-new 256] [--cpu]
参考实现的矩阵乘默认放到 GPU 上做(tspc.gpu_ref,int8 张量核,结果与 numpy 逐位相同)。
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tspc.frontend_dflash import ctx_float, draft_float, load_dflash, quantize_dflash  # noqa: E402
from tspc.frontend_hf import float_forward, from_model, quantize, variant  # noqa: E402
from tspc.specrun import LM, DFlashDrafter, spec_dflash  # noqa: E402

PROMPTS = [
    "Write a Python function that checks whether a string is a palindrome, and explain how it works.",
    "Explain why the sky is blue in three short paragraphs.",
    "List five tips for writing clean, maintainable code.",
    "Solve step by step: a train travels 120 km in 1.5 hours. What is its average speed in km/h and in m/s?",
    "Summarize the plot of Romeo and Juliet in about 100 words.",
    "What are the main differences between TCP and UDP?",
    "Write a short email asking a colleague to review a pull request by Friday.",
    "Translate into French: The weather is nice today, so we are going to the park after lunch.",
]
CAL = ["Describe how a refrigerator works, including the role of the compressor and the refrigerant.",
       "Write a short story about a robot who learns to paint. Include some dialogue."]
DRAFTER = "~/.cache/huggingface/hub/models--z-lab--Qwen3-8B-DFlash-b16/snapshots/*"


def chat(tok, p):
    t = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                enable_thinking=False)
    return tok(t).input_ids


def gpu_texts(tok, path):
    """校准文本与评测 prompt 的 bf16 贪心输出(GPU)。"""
    if os.path.exists(path):
        return dict(np.load(path))
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16).to("cuda:0").eval()
    out = {}
    for name, ps, n in (("cal", CAL, 160), ("eval", PROMPTS, 256)):
        for i, p in enumerate(ps):
            ids = chat(tok, p)
            g = m.generate(torch.tensor([ids], device="cuda:0"), max_new_tokens=n, do_sample=False)[0].tolist()
            out[f"{name}{i}_prompt"], out[f"{name}{i}_gen"] = np.array(ids), np.array(g[len(ids):])
    np.savez(path, **out)
    del m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resid", default="bf16", choices=["act", "bf16"], help="残差流格式(目标模型与 drafter)")
    ap.add_argument("--cpu", action="store_true", help="参考实现的矩阵乘不用 GPU(结果逐位相同,只是慢)")
    ap.add_argument("--n-new", type=int, default=256)
    ap.add_argument("--lmax", type=int, default=512)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--cal", default=os.path.expanduser("~/dfl_cal.npz"))
    ap.add_argument("--rec", default=os.path.expanduser("~/dfl_rec.pkl"), help="目标模型校准结果的缓存")
    ap.add_argument("--out", default="dflash_chip.json")
    ap.add_argument("--buckets", default="", help="动态验证分桶(如 4,8,16);留空表示固定验满整块 16")
    ap.add_argument("--costs", default="", help="dflash_cycles.py 生成的周期 JSON,用于 best_bucket 动态选档")
    ap.add_argument("--min-conf", type=float, default=None, help="可选:按置信度阈值截断(不设则用 best_bucket)")
    ap.add_argument("--temp", type=float, default=1.0, help="drafter 置信度 softmax 温度")
    ap.add_argument("--bf16-from", type=int, default=-1, help="选择性 16 位残差:从第 K 层起用 bf16,之前保持 FP8(-1 = 关闭)")
    ap.add_argument("--head-shards", type=int, default=1, help="注意力按 head 切组数")
    ap.add_argument("--o-fmt", default="", help="head_shards>1 时 o_proj 部分和格式")
    a = ap.parse_args()
    buckets = tuple(int(x) for x in a.buckets.split(",") if x.strip()) or None
    bucket_costs = None
    if buckets and a.costs and os.path.exists(a.costs):
        from dflash_cycles import bucket_step_costs
        bucket_costs = bucket_step_costs(json.load(open(a.costs)), buckets)
    import torch
    if not a.cpu:
        from tspc import gpu_ref
        print("参考实现矩阵乘用 GPU:", gpu_ref.enable(), flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    texts = gpu_texts(tok, a.cal)
    cal = [np.concatenate([texts[f"cal{i}_prompt"], texts[f"cal{i}_gen"]]) for i in range(len(CAL))]
    m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.float32)
    St, Wt = from_model(m)
    del m
    Sd, Wd, cfg = load_dflash(glob.glob(os.path.expanduser(DRAFTER))[0], St, Wt)
    t0 = time.time()
    if os.path.exists(a.rec):
        rec_all, rec_dec, feats = pickle.load(open(a.rec, "rb"))
    else:
        rec_all, rec_dec, feats = {}, {}, []
        for ids in cal:
            hid = {}
            float_forward(St, Wt, ids, rec_all, hid=hid, rec_tail=rec_dec)
            feats.append(np.concatenate([hid[l + 1] for l in cfg.layers], -1).astype(np.float32))
        pickle.dump((rec_all, rec_dec, feats), open(a.rec, "wb"))
    for r in (rec_all, rec_dec):
        r["feat"] = max(r[f"h{l + 1}"] for l in cfg.layers)
    print(f"目标模型校准 {time.time() - t0:.0f}s;特征 max:含首 token {rec_all['feat']:.0f},不含 {rec_dec['feat']:.0f}", flush=True)

    base = quantize(St, Wt, None, lmax=a.lmax, out_fmt="bf16", resid_fmt=a.resid, rec=rec_all)
    base.hidden_out = tuple(cfg.layers)
    if a.bf16_from >= 0:
        base.resid_bf16_layers = tuple(range(a.bf16_from, St.n_layers))
    if a.head_shards > 1:
        base.head_shards = a.head_shards
        base.o_fmt = a.o_fmt
    kv = [f"{n}{l}" for l in range(St.n_layers) for n in "kv"]
    sink, main_ = base, variant(base, rec=rec_dec, share=kv)
    main_.resid_bf16_layers = base.resid_bf16_layers
    main_.head_shards, main_.o_fmt = base.head_shards, base.o_fmt

    t0 = time.time()
    rec_b, rec_cm, rec_cs = {}, {}, {}
    for ids, F in zip(cal, feats):
        c0 = ctx_float(Sd, Wd, F[:1], [0], rec_cs)
        c1 = ctx_float(Sd, Wd, F[1:], range(1, len(F)), rec_cm)
        ctx = [(np.concatenate([k0, k1]), np.concatenate([v0, v1])) for (k0, v0), (k1, v1) in zip(c0, c1)]
        for p in range(30, len(ids) - 1, 16):
            draft_float(Sd, Wd, [(k[:p], v[:p]) for k, v in ctx], [int(ids[p])] + [cfg.mask_id] * (cfg.block - 1), p,
                        rec_b)
    qd = quantize_dflash(Sd, Wd, cfg, rec_b, {"": rec_cm, "s": rec_cs}, lmax=a.lmax, resid_fmt=a.resid,
                         feat_scale={"": main_.act["feat"], "s": sink.act["feat"]}, lm_codes=base.weights["wlm"])
    print(f"drafter 校准 + 量化 {time.time() - t0:.0f}s", flush=True)
    del Wt, Wd

    res = []
    for i in range(a.prompts):
        prompt, ref = list(texts[f"eval{i}_prompt"]), list(texts[f"eval{i}_gen"])
        t0 = time.time()
        r = spec_dflash(LM(main_, backend="ref", buckets=buckets), DFlashDrafter(qd), prompt, a.n_new,
                        sink=sink, eos=tok.eos_token_id, bucket_costs=bucket_costs, min_conf=a.min_conf, temp=a.temp)
        n = min(len(r.tokens), len(ref))
        same = next((j for j in range(n) if r.tokens[j] != ref[j]), n)
        res.append({"prompt": i, "tau": r.tau, "accepted": r.accepted, "buckets_used": r.buckets_used,
                    "tokens": [int(x) for x in r.tokens], "same_prefix_as_gpu": same, "gpu_len": len(ref)})
        binfo = ""
        if buckets:
            binfo = "  档位:" + "/".join(f"N{b}={r.buckets_used.count(b)}" for b in buckets)
        print(f"prompt {i}:τ = {r.tau:5.2f}  新 token {len(r.tokens):3d}  轮数 {r.rounds:3d}{binfo}  "
              f"与 GPU bf16 贪心前 {same:3d} 个相同(GPU 共 {len(ref)} 个)  {time.time() - t0:.0f}s", flush=True)
        print("   ", repr(tok.decode(r.tokens[:60])), flush=True)
    taus = [x["tau"] for x in res]
    allacc = [n for x in res for n in x["accepted"]]
    print(f"平均 τ = {np.mean(taus):.2f}(按轮合计 {np.mean(allacc):.2f});每轮接受数分布:"
          f"{np.bincount(allacc, minlength=17)[1:].tolist()}")
    json.dump({"resid": a.resid, "buckets": list(buckets) if buckets else None, "results": res}, open(a.out, "w"))


if __name__ == "__main__":
    main()
