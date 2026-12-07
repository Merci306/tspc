---
name: qwen36-porting-facts
description: Qwen3.6-35B-A3B 移植到 CuTe-LLM 的实测事实:mRoPE 纯文本是恒等、attn gate 按 head 交错、RMSNorm 是 (1+w)
type: project
---

2026-08-18,为把 Qwen3.6-35B-A3B 接进 CuTe-LLM 做的调研,全部在 5090 上实测
(transformers 5.14.1)。产物脚本在 5090 的 `~/claude_cute_llm/`:`gdn_oracle.py`
`q36_moe_probe2.py` `q36_real_layer.py` 及本机 scratchpad 的 `probe_*.py`。

## 四条会「静默算错」的差异(不修的话形状全对、不报错、只是数值错)

1. **RMSNorm 是 `(1.0 + w)` 不是 `w`**,且全程 fp32 后才 `type_as`。
   这是**全模型级**差异(每个 norm 都受影响),不是只有 attention。
   佐证:checkpoint 里 `input_layernorm.weight` 均值 ≈ 0(Qwen3 的 `w*x` 形态应在 1 附近)。
   ⚠️ **绝不能就地改 `model.py` 的 `rms_norm`** —— 已 20/20 通过的 Qwen3-30B-A3B 会全错且不报错。
   要新增函数或用 config 开关分派。
2. **`attn_output_gate`:q_proj 输出 (8192,2048) = 16 heads × 256 × 2,排布是
   「每 head 内切」** `[h0_q|h0_gate|h1_q|h1_gate|…]`,**不是**前后半 `[all_q|all_gate]`。
   源码先 `view(B,S,16,512)` 再 `chunk(2,-1)`。写成前后半:rel 1.087(彻底错)。
   gate 在 reshape 成 (B,S,4096) 之后、o_proj 之前乘 `sigmoid(gate)`。
   config 里的 `attn_output_gate: True` 是信息性的 —— 源码里**无条件硬编码**,别写 if 分支。
3. **`partial_rotary_factor=0.25`** → RoPE 只作用于 head_dim 256 的**前 64 维**,
   后 192 维原样 concat。`rope_theta = 1e7`(不是 1e6)。
   ⚠️ 这个字段在 config.json 里是 text_config **顶层**,源码却从 `rope_parameters` 取。
4. **权重 key 前缀是 `model.language_model.layers.N.`**,不是 `model.layers.N.`。

## 三条大幅减少工作量的发现

- **mRoPE 在纯文本推理下是 bitwise 恒等变换**(实测 fp32 下 |Δcos|max = 0.000e+00,
  `torch.equal` True)。2D position_ids 会被 expand 成三份相同的,
  `apply_interleaved_mrope` 的源和目标逐元素相等。
  **→ 只需把 rotary_dim 从 256 改成 64,3D 位置编码那一整套全部不用写。**
  ⚠️ 第一次用 bf16 测得到 1.9e-3 的**假差异**(`cos.to(x.dtype)` 截断),
  必须 fp32 复测,否则结论完全相反。
- **experts 在 checkpoint 里已经堆好** `(256,1024,2048)` / `(256,2048,512)`,
  正是 `MoEExpertBank` 的 (E,N,K) 布局 —— 30720 次逐 expert 读可以整段删掉。
  逐 expert 量化与整体 reshape 量化**逐位相同**(per-channel 沿 K,E 维只是行拼接)。
- **shared expert 可折叠成第 256 号 expert**,白赚 **1.40x**(2 个 kernel 而非 4)。
  因为 `shared_expert_intermediate_size == moe_intermediate_size == 512`,形状逐字相同;
  且 256 > 所有 routed id,`idx.sort()` 后天然落在最后 = HF 的「先 routed 后 shared」顺序,
  **实测逐位相同**。⚠️ 要写成断言,两个 size 不等时回落分开算。

## 硬约束

- **int8 装不进 5090**:纯文本 33.72 GiB(我独立复算)vs 可用 31.84 GiB。
  routed experts 一项就 30.00 GiB = 预算 89%,没有腾挪空间。
- **解法:`nvidia/Qwen3.6-35B-A3B-NVFP4`(23.42 GB)** —— modelopt 混合精度:
  group_0 FP8(linear_attn 90 + self_attn 40)、group_1 **NVFP4 group_size=16**
  (experts + shared_expert + lm_head)。**group_size=16 正是项目 C 路线的格式。**
- **FA4 在 5090 上 head_dim=256 会挂**:`flash_attn/cute/interface.py:807` 的
  `arch//10 in [10,11]` 排除了 sm_120(=12),落到通用 path 要 131072 B smem
  而 5090 只有 101376 B。且 `_validate_head_dims` 对 cc==12 无 assert →
  **不是干净的 unsupported,是 launch 时炸 CUDA_ERROR_INVALID_VALUE**。
  D=256 用 `sdpa`/`sdpa_flash`(302 µs,与 fa2_cute 打平)。
  **Thor 是 sm_110 → `arch//10 = 11` 在白名单内,hd256 专用 kernel 反而可用**,值得单独测。
- **prefill 在 E=256 下退化 4.5x**:`_grouped_mm` 成本 ∝ expert 数(~10 µs/expert),
  6043 µs/层 × 40 = 242 ms / 512 token。decode 不受影响(走 indexed GEMV)。
- KV cache **只有 10/40 层需要**(20 KB/token,比 30B 便宜 4.8x);
  `StaticKVCache` 按 40 层分配会浪费 4x。
- GDN 状态与序列长度无关:30 层共 63 MB(recurrent fp32)+ 2 MB(conv)。

## GDN 已经有可用实现

`gdn_oracle.py`(5090)127 行纯 torch,与 HF **state 逐位相同(0.0e+00)**、输出 2.4e-4。
可 CUDA Graph 捕获且位精确,3.4x → 3.98 ms/token(30 层),距 roofline 仍 2.8x。
HF 侧 `fla`/`causal_conv1d` **都没装**,所以 HF 跑的就是纯 torch 参考路径 —— 这正是
oracle 能逐位对齐的原因。

相关:[moe-int8-fails](moe-int8-fails.md)、[moe-suits-thor](moe-suits-thor.md)、[moe-routing-amplifies](moe-routing-amplifies.md)。
