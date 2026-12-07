#!/usr/bin/env python3
"""在 4x RTX 3090(sm_86, 96GB 显存, 251GB 内存)上能不能跑这批模型 —— 查证式可行性探测。

不做"按参数量估算"。每个候选都去 HF 把**真实文件体积**、**真实架构**、**真实量化配置**
拉下来,再和本机约束对撞。

三个必须查证而不能假设的点:
  1. 名字里的 B 数常常是**激活参数**(MoE),装不装得下取决于**总参**。
     实测:MiMo V2.5 是 310.8B 总参;Kimi K3 是 1588B~2780B。
  2. sm_86 **没有** FP8/FP4 张量核 —— 官方 FP8 版跑不了。但 Ampere **有** INT8
     张量核,W8A8/INT4-Marlin 可用。
  3. hub 上同名仓库里混着大量**非本体**:投机解码草稿模型(drafter/DSpark/EAGLE)、
     分词器、ASR、蒸馏小模型、以及只上传了一半的 GGUF。第一版没过滤,把
     0.8GB 的残缺 Kimi-K3 和 1.4B 的 Qwen3.8-DSpark 选成了"最佳可行方案"。

用法:
  probe_models.py [--json out.json] [--per-query N]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.parse
import urllib.request

GPU_COUNT   = 4
VRAM_PER_GB = 23.6
VRAM_TOTAL  = GPU_COUNT * VRAM_PER_GB
HOST_RAM_GB = 251.0
SM_ARCH     = "sm_86"
WEIGHT_BUDGET = 0.80

PROXY = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")   # 没设就直连

# expect_B: 用户给的数字(通常是激活参数),用来判断某个候选是不是本体
TARGETS = [
    {"label": "DeepSeek V4 Flash 13B", "expect_B": 13,  "queries": ["DeepSeek-V4-Flash", "DeepSeek-V4"]},
    {"label": "DeepSeek V3 37B",       "expect_B": 37,  "queries": ["DeepSeek-V3"]},
    {"label": "MiniMax M3 23B",        "expect_B": 23,  "queries": ["MiniMax-M3"]},
    {"label": "GLM 5.3 40B",           "expect_B": 40,  "queries": ["GLM-5.3", "GLM-5"]},
    {"label": "MiMo v2.5 Pro 42B",     "expect_B": 42,  "queries": ["MiMo-V2.5", "MiMo-V2"]},
    {"label": "Kimi K3 104B",          "expect_B": 104, "queries": ["Kimi-K3"]},
    {"label": "Qwen3.8 27B",           "expect_B": 27,  "queries": ["Qwen3.8-27B"]},
]

# 非本体:投机解码草稿、分词器、语音、蒸馏小模型、随机初始化测试仓
NOT_THE_MODEL = re.compile(
    r"(drafter|dspark|eagle|mtp[-_]?draft|speculat|tokenizer|[-_]asr\b|audio"
    r"|adapter|lora|[-_]random|[-_]test\b|embed|reward|classifier|abliterated|uncensored"
    r"|heretic|cold-fusion)", re.I)

def _opener():
    if PROXY:
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))
    return urllib.request.build_opener()

OP = _opener()

def get_json(url, timeout=40):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with OP.open(req, timeout=timeout) as r:
        return json.load(r)

def get_text(url, timeout=40):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
        with OP.open(req, timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")
    except Exception:
        return None

# ---- 量化分类:显式名字模式优先(比 config 的 quant_method 更可靠) ----
# 第一版把 compressed-tensors 分支放前面,结果 AWQ-INT4 和 NVFP4 都被误标成 INT8?
NAME_RULES = [
    (r"nvfp4|mxfp4|[-_]fp4\b",       "FP4",       False, f"{SM_ARCH} 无 FP4 张量核"),
    (r"[-_]fp8|fp8[-_]|w8a8[-_]fp8", "FP8",       False, f"{SM_ARCH} 无 FP8 张量核"),
    (r"awq",                         "INT4-AWQ",  True,  "Marlin kernel 可用"),
    (r"gptq|w4a16",                  "INT4-GPTQ", True,  "Marlin kernel 可用"),
    (r"int8|w8a8|smoothquant",       "INT8",      True,  "Ampere 有 INT8 张量核"),
    (r"[-_]int4|4bit|[-_]w4\b",      "INT4",      True,  "Marlin kernel 可用"),
    (r"gguf",                        "GGUF",      None,  "需 llama.cpp/ollama,非 vLLM/SGLang"),
    (r"[-_]mlx",                     "MLX",       False, "Apple 专用"),
]

def classify_quant(repo_id, cfg):
    low = repo_id.lower()
    for pat, name, ok, note in NAME_RULES:
        if re.search(pat, low):
            return name, ok, note
    qc = (cfg or {}).get("quantization_config") or {}
    blob = json.dumps(qc).lower()
    if qc:
        if "fp8" in blob:   return "FP8", False, f"{SM_ARCH} 无 FP8(config)"
        if "nvfp4" in blob or "fp4" in blob: return "FP4", False, f"{SM_ARCH} 无 FP4(config)"
        if "awq" in blob:   return "INT4-AWQ", True, "Marlin(config)"
        if "gptq" in blob:  return "INT4-GPTQ", True, "Marlin(config)"
        if "int8" in blob or "w8a8" in blob: return "INT8", True, "Ampere INT8(config)"
        return "量化(未识别)", None, f"quant_method={qc.get('quant_method')}"
    return "BF16/FP16", True, ""

def hf_search(query, limit):
    url = "https://huggingface.co/api/models?" + urllib.parse.urlencode(
        {"search": query, "limit": limit, "sort": "downloads", "direction": "-1"})
    try:
        return get_json(url)
    except Exception as e:
        print(f"    [搜索失败] {query}: {type(e).__name__}", file=sys.stderr)
        return []

def hf_detail(rid):
    try:
        return get_json(f"https://huggingface.co/api/models/{rid}?blobs=true")
    except Exception:
        return None

def hf_config(rid):
    t = get_text(f"https://huggingface.co/{rid}/raw/main/config.json")
    if not t:
        return None
    try:
        return json.loads(t)
    except Exception:
        return None

SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.")

def weight_gb(detail, is_gguf):
    """GGUF 仓库常含多个量化档 —— 全加总会得到 5776GB 这种荒谬值。
    对 GGUF:按 quant tag 分组,取最大的一组(近似一个可用档位)。
    对 safetensors:分片本来就属于同一份权重,直接加总。"""
    sibs = [s for s in (detail.get("siblings") or [])
            if s.get("rfilename", "").endswith((".safetensors", ".bin", ".gguf", ".pt"))]
    if not sibs:
        return 0.0
    if not is_gguf:
        return sum(s.get("size") or 0 for s in sibs) / 2**30
    groups: dict[str, int] = {}
    for s in sibs:
        n = s["rfilename"]
        key = SHARD_RE.sub(".", n)          # 同一档的分片归一
        key = re.sub(r"\.gguf$", "", key)
        groups[key] = groups.get(key, 0) + (s.get("size") or 0)
    return max(groups.values()) / 2**30 if groups else 0.0

def total_params_b(detail, cfg):
    st = detail.get("safetensors") or {}
    t = st.get("total")
    if isinstance(t, (int, float)) and t > 0:
        return t / 1e9
    return None

def verdict(gb, quant_ok):
    if quant_ok is False:
        return "不可行", f"精度在 {SM_ARCH} 上无硬件支持"
    single = VRAM_PER_GB * WEIGHT_BUDGET
    allgpu = VRAM_TOTAL * WEIGHT_BUDGET
    if gb <= single:
        return "可行", f"单卡装得下({gb:.1f} ≤ {single:.1f} GB),无需 TP"
    if gb <= allgpu:
        tp = 2 if gb <= 2 * single else 4
        return "可行", f"需 TP={tp};注意本机 GeForce P2P 被禁,all-reduce 走主机内存"
    if gb <= VRAM_TOTAL + HOST_RAM_GB * 0.7:
        return "勉强", f"{gb:.1f} GB 超显存,需 CPU 卸载(实测这类配置 decode 掉到 ~15 tok/s)"
    return "不可行", f"{gb:.1f} GB 远超显存 {VRAM_TOTAL:.0f} + 可用内存"

def probe(t, per_query):
    label, expect = t["label"], t["expect_B"]
    print(f"\n{'='*100}\n### {label}   (给定 {expect}B —— 若为 MoE 激活参数,总参可能大得多)")
    seen = {}
    for q in t["queries"]:
        for m in hf_search(q, per_query):
            rid = m.get("modelId") or m.get("id")
            if rid and rid not in seen:
                seen[rid] = m
    if not seen:
        print("  hub 上没搜到")
        return {"label": label, "found": False, "variants": [], "excluded": []}

    rows, excluded = [], []
    for rid in sorted(seen)[:20]:
        if NOT_THE_MODEL.search(rid):
            excluded.append({"repo": rid, "reason": "非本体(草稿/分词器/衍生)"})
            continue
        det = hf_detail(rid)
        if not det:
            continue
        is_gguf = "gguf" in rid.lower()
        gb = weight_gb(det, is_gguf)
        if gb < 1.0:
            excluded.append({"repo": rid, "reason": f"权重仅 {gb:.2f}GB,残缺或非权重仓"})
            continue
        cfg = hf_config(rid)
        arch = ((cfg or {}).get("architectures") or ["?"])[0]
        mtype = (cfg or {}).get("model_type", "?")
        qn, qok, qnote = classify_quant(rid, cfg)
        params = total_params_b(det, cfg)

        # 本体判据:总参不该显著小于给定值(小于 60% 基本是蒸馏/草稿)
        if params is not None and params < expect * 0.6:
            excluded.append({"repo": rid,
                             "reason": f"总参仅 {params:.1f}B << {expect}B,非本体"})
            continue

        v, why = verdict(gb, qok)
        rows.append({"repo": rid, "gb": round(gb, 1), "quant": qn, "quant_ok": qok,
                     "arch": arch, "model_type": mtype,
                     "total_params_B": round(params, 1) if params else None,
                     "verdict": v, "why": why, "quant_note": qnote})
        flag = {"可行": "OK", "勉强": "~~", "不可行": "XX"}[v]
        ps = f"{params:7.1f}B" if params else "     ?  "
        print(f"    {flag} {rid:<54} {gb:8.1f} GB  总参{ps}  {qn:<12} {mtype}")

    if excluded:
        print(f"    -- 已排除 {len(excluded)} 个非本体/残缺仓库 --")
        for e in excluded[:5]:
            print(f"       . {e['repo']:<50} {e['reason']}")
        if len(excluded) > 5:
            print(f"       . …另有 {len(excluded)-5} 个")

    rows.sort(key=lambda r: ({"可行": 0, "勉强": 1, "不可行": 2}[r["verdict"]], r["gb"]))
    return {"label": label, "found": True, "variants": rows, "excluded": excluded}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--per-query", type=int, default=30)
    a = ap.parse_args()

    print("=" * 100)
    print(f"目标: {GPU_COUNT}x RTX 3090 ({SM_ARCH})  显存 {VRAM_TOTAL:.1f} GB  内存 {HOST_RAM_GB:.0f} GB")
    print(f"权重预算 {WEIGHT_BUDGET:.0%} 显存  |  INT8/INT4 可用,FP8/FP4 无硬件支持  |  代理 {PROXY or '无'}")
    print("=" * 100)

    res = [probe(t, a.per_query) for t in TARGETS]

    print(f"\n\n{'='*100}\n汇总(只在**本体**里选)\n{'='*100}")
    print(f"{'模型':<24} {'最佳可行方案':<48} {'体积':>9}  判定")
    print("-" * 100)
    for r in res:
        vs = r.get("variants") or []
        if not vs:
            print(f"{r['label']:<24} {'(无可用本体权重)':<48} {'':>9}  --")
            continue
        ok = [v for v in vs if v["verdict"] == "可行"]
        mb = [v for v in vs if v["verdict"] == "勉强"]
        best = (ok or mb or vs)[0]
        print(f"{r['label']:<24} {best['repo'][:46]:<48} {best['gb']:7.1f}GB  "
              f"{best['verdict']} [{best['quant']}]")
    print("-" * 100)

    print("\n8-bit / 4-bit 现成权重(sm_86 唯一可用的加速路线):")
    found = False
    for r in res:
        for v in r.get("variants") or []:
            if v["quant"].startswith(("INT8", "INT4")):
                found = True
                print(f"  {r['label']:<24} {v['repo'][:52]:<54} {v['gb']:8.1f}GB  {v['verdict']}")
    if not found:
        print("  没有现成的 INT8/INT4 本体权重 —— 要用就得自己量化"
              "(llm-compressor / AutoAWQ),不是拉个 repo 就能跑。")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"host": {"gpus": GPU_COUNT, "vram_total_gb": VRAM_TOTAL,
                                "ram_gb": HOST_RAM_GB, "arch": SM_ARCH},
                       "results": res}, f, ensure_ascii=False, indent=2)
        print(f"\n完整结果 -> {a.json}")

if __name__ == "__main__":
    main()
