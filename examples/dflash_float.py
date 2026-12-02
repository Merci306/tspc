"""DFlash 浮点基线:Qwen3-8B + z-lab/Qwen3-8B-DFlash-b16(块扩散 drafter,块大小 16)。

drafter 按官方 modeling_dflash.py 的语义自己实现(只读权重文件,不执行下载的代码);目标模型用 transformers 自带的 Qwen3。
  * 上下文特征 = 目标模型第 1/9/17/25/33 层输出拼接 -> fc -> RMSNorm,作为 drafter 每层注意力的额外 K/V(按位置缓存)
  * 一块 = 锚点 + 15 个 mask token,块内双向注意力,一次前向出 15 个草稿,经目标模型的 lm_head
  * 目标模型因果验证整块,按前缀接受
用法(GPU,需要 torch 与 transformers):python examples/dflash_float.py
"""
import glob, os, sys, time
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

dev, dt = "cuda:0", torch.bfloat16
P = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--z-lab--Qwen3-8B-DFlash-b16/snapshots/*/model.safetensors"))[0]
Wd = {k: v.to(dev, dt) for k, v in load_file(P).items()}
NL, H, KVH, HD, EPS, THETA, BS, MASK = 5, 32, 8, 128, 1e-6, 1e6, 16, 151669
LAYERS = [1, 9, 17, 25, 33]


def rms(x, w):
    xf = x.float()
    return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype)


def rope(x, pos):                                     # x: [S, nh, HD],pos: [S]
    inv = 1.0 / THETA ** (torch.arange(0, HD, 2, device=dev).float() / HD)
    ang = pos.float()[:, None] * inv[None, :]
    emb = torch.cat([ang, ang], -1)
    cos, sin = emb.cos().to(x.dtype)[:, None, :], emb.sin().to(x.dtype)[:, None, :]
    half = torch.cat([-x[..., HD // 2:], x[..., :HD // 2]], -1)
    return x * cos + half * sin


class Drafter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.ck = [None] * NL                          # 每层上下文的 K / V 缓存(k_norm、RoPE 之后)
        self.cv = [None] * NL
        self.n = 0                                     # 已缓存的上下文位置数

    @torch.inference_mode()
    def draft(self, emb, ctx_feat, start):
        """emb:[16, 4096] 块的嵌入(锚点 + mask);ctx_feat:[n_new, 5·4096] 新上下文特征;返回 [16, 4096](末层 norm 之后)。"""
        n_new = ctx_feat.shape[0]
        th = rms(ctx_feat @ Wd["fc.weight"].T, Wd["hidden_norm.weight"])
        pctx = torch.arange(self.n, self.n + n_new, device=dev)
        pblk = torch.arange(start, start + BS, device=dev)
        h = emb
        for l in range(NL):
            w = lambda k: Wd[f"layers.{l}.{k}"]          # noqa: E731
            x = rms(h, w("input_layernorm.weight"))
            q = rms((x @ w("self_attn.q_proj.weight").T).view(BS, H, HD), w("self_attn.q_norm.weight"))
            kc = rms((th @ w("self_attn.k_proj.weight").T).view(n_new, KVH, HD), w("self_attn.k_norm.weight"))
            kb = rms((x @ w("self_attn.k_proj.weight").T).view(BS, KVH, HD), w("self_attn.k_norm.weight"))
            vc = (th @ w("self_attn.v_proj.weight").T).view(n_new, KVH, HD)
            vb = (x @ w("self_attn.v_proj.weight").T).view(BS, KVH, HD)
            q, kc, kb = rope(q, pblk), rope(kc, pctx), rope(kb, pblk)
            self.ck[l] = kc if self.ck[l] is None else torch.cat([self.ck[l], kc])
            self.cv[l] = vc if self.cv[l] is None else torch.cat([self.cv[l], vc])
            K = torch.cat([self.ck[l], kb]).repeat_interleave(H // KVH, dim=1)      # [L, H, HD]
            Vv = torch.cat([self.cv[l], vb]).repeat_interleave(H // KVH, dim=1)
            att = torch.softmax((q.transpose(0, 1) @ K.permute(1, 2, 0)).float() * HD ** -0.5, -1).to(dt)
            o = (att @ Vv.transpose(0, 1)).transpose(0, 1).reshape(BS, H * HD)
            h = h + o @ w("self_attn.o_proj.weight").T
            x = rms(h, w("post_attention_layernorm.weight"))
            h = h + (F.silu(x @ w("mlp.gate_proj.weight").T) * (x @ w("mlp.up_proj.weight").T)) @ w("mlp.down_proj.weight").T
        self.n += n_new
        return rms(h, Wd["norm.weight"])


def feats(hs, rows):                                   # hs: 目标模型的 hidden_states 元组
    return torch.cat([hs[i + 1][0, rows] for i in LAYERS], -1)


@torch.inference_mode()
def spec_dflash(target, drafter, ids, max_new, eos):
    drafter.reset()
    cache = DynamicCache()
    out = target(ids, past_key_values=cache, use_cache=True, output_hidden_states=True)
    seq = ids[0].tolist() + [int(out.logits[0, -1].argmax())]
    ctx = feats(out.hidden_states, slice(None))
    start, accs = ids.shape[1], []
    while len(seq) - ids.shape[1] < max_new:
        blk = torch.full((BS,), MASK, device=dev)
        blk[0] = seq[start]
        emb = target.model.embed_tokens(blk)
        hd = drafter.draft(emb, ctx, start)
        blk[1:] = target.lm_head(hd[1:]).argmax(-1)
        o = target(blk[None], position_ids=torch.arange(start, start + BS, device=dev)[None], past_key_values=cache,
                   use_cache=True, output_hidden_states=True)
        post = o.logits[0].argmax(-1)
        acc = int((blk[1:] == post[:-1]).long().cumprod(0).sum())
        seq = seq[:start] + blk[:acc + 1].tolist() + [int(post[acc])]
        start += acc + 1
        cache.crop(start)
        ctx = feats(o.hidden_states, slice(0, acc + 1))
        accs.append(acc + 1)
        if eos in seq[ids.shape[1]:]:
            break
    new = seq[ids.shape[1]:]
    if eos in new:
        new = new[:new.index(eos) + 1]
    return new[:max_new], accs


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


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    target = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=dt).to(dev).eval()
    dr = Drafter()
    taus, same = [], 0
    for p in PROMPTS:
        text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        ids = tok(text, return_tensors="pt").input_ids.to(dev)
        t0 = time.time()
        new, accs = spec_dflash(target, dr, ids, 256, tok.eos_token_id)
        dts = time.time() - t0
        ref = target.generate(ids, max_new_tokens=len(new), do_sample=False)[0, ids.shape[1]:].tolist()
        ok = ref[:len(new)] == new
        same += ok
        tau = sum(accs) / len(accs)
        taus.append(tau)
        print(f"τ = {tau:5.2f}  新 token {len(new):3d}  轮数 {len(accs):3d}  {dts:5.1f}s  与贪心一致: {ok}", flush=True)
    print(f"平均 τ = {sum(taus) / len(taus):.2f}(块 16,上限 16);{same}/{len(PROMPTS)} 与贪心逐 token 一致")
