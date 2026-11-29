"""模型库:DeepSeek V3 ~ V4.1、Qwen3 ~ 3.8 在 TSP 上的估算(读 HuggingFace 的 config.json)。

用法:python examples/model_zoo.py <config 目录> [--ctx 8192]
config 目录里每个文件是一个模型的 config.json(文件名形如 org__name.json)。
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tspc import Target  # noqa: E402
from tspc.zoo import estimate, load  # noqa: E402

PICK = ["deepseek-ai/DeepSeek-V3", "deepseek-ai/DeepSeek-V3.2", "deepseek-ai/DeepSeek-V4-Flash",
        "deepseek-ai/DeepSeek-V4-Pro", "deepseek-ai/DeepSeek-V4.1-Flash", "Qwen/Qwen3-30B-A3B",
        "Qwen/Qwen3-235B-A22B", "Qwen/Qwen3-Next-80B-A3B-Instruct", "Qwen/Qwen3.5-35B-A3B", "Qwen/Qwen3.5-397B-A17B",
        "Qwen/Qwen3.6-27B", "Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-Flash-Next", "Qwen/Qwen3.8-2.4T-A95B"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs")
    ap.add_argument("--ctx", type=int, default=8192)
    a = ap.parse_args()
    t = Target()
    print(f"上下文 {a.ctx};每片 SRAM {t.sram_bytes / 1e6:.0f} MB(可用 90%);dense 权重 FP8,专家按配置格式(FP4 记 0.53 B/参数)")
    print(f"{'模型':<34}{'总参数':>8}{'激活':>7}{'片上权重':>9}{'每序列KV/状态':>13}{'芯片':>7}{'TP宽':>6}{'tok/s':>8}")
    for name in PICK:
        path = os.path.join(a.configs, name.replace("/", "__") + ".json")
        if not os.path.exists(path):
            continue
        r = estimate(load(path, name), t, ctx=a.ctx)
        print(f"{name:<34}{r['total_B']:7.0f}B{r['active_B']:6.1f}B{r['weights_GB']:8.0f}GB{r['seq_MB']:11.0f}MB"
              f"{r['chips']:7d}{r['tp']:6d}{r['tok_s']:8.0f}")
        for n in r["notes"]:
            print(f"{'':<36}· {n}")


if __name__ == "__main__":
    main()
