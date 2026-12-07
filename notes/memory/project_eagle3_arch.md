---
name: project-eagle3-arch
description: EAGLE3 architecture details confirmed by source-code analysis and 5090 benchmark
type: project
---

EAGLE3-LLaMA3.1-Instruct-8B architecture (from SafeAILab/EAGLE source analysis + weight inspection):

**Hook layers** (modeling_llama_kv.py L1137):
- Captured at INPUT to base model layers {2, 16, 29} = OUTPUT of layers {1, 15, 28}
- Code: `if idx==len(layers)-3 or idx==len(layers)//2 or idx==2`
- For LLaMA-3.1-8B (32 layers): {2, 16, 29}

**Draft head weights** (pytorch_model.bin, NO 'model.' prefix):
- `fc.weight`: [4096, 12288] = [H, 3H]
- `midlayer.self_attn.q_proj.weight`: [4096, 8192] = [NH*HD, 2H]
- `midlayer.self_attn.k_proj.weight`: [1024, 8192] = [NKV*HD, 2H]
- `midlayer.self_attn.v_proj.weight`: [1024, 8192] = [NKV*HD, 2H]
- `midlayer.post_attention_layernorm.weight`: [4096]
- `norm.weight`: [4096]
- `lm_head.weight`: [32000, 4096]  # draft vocab 32000
- `d2t`: [32000] int64  # draft_id → real_vocab_offset
- `t2d`: [128256] bool  # real_token ∈ draft_vocab
- `embed_tokens.weight`: NOT in checkpoint — copy from base model

**RoPE** (cnets.py): theta=10000 (not 500000!), split-half variant:
- `emb = cat(freqs, freqs)` → cos/sin shape [max_seq, HD] (not HD/2)
- `rotate_half(x)`: x1=x[:HD/2], x2=x[HD/2:] → cat([-x2, x1])
- Apply: `q * cos + rotate_half(q) * sin`

**Speculation cycle** (correct flow):
1. K draft steps: h_proj=fc(cat(hook@last_accepted)), embed(cur_token) → K draft tokens
2. 1 verify pass: base on [cur_token, d1,...,dK] (K+1 tokens)
3. Accept d_i iff verify_logit[i].argmax() == d_i; bonus from logit[K]
- Note: use_cache=False on verify OK (past_kv still used for attention)

**Measured results (5090, LLaMA-3.1-8B, K=8)**:
- Baseline: 73.8 tok/s (13.6 ms/tok)
- EAGLE3: 115.6 tok/s = 1.57× speedup
- α ≈ 0.63 (paper: 0.65 ✅)
- Mean tokens/cycle: 2.65
- Cycle time: 22.9ms (expected 18.3ms; gap = 4ms Python dispatch overhead)

**Path to ≥2.5×**: CUDA Graph the full K-step draft loop → eliminate ~4ms Python overhead → cycle ~18.3ms → E[n]=2.65/18.3ms×1000 = 145 tok/s = 1.97× pure; with better verify efficiency → 2.0–2.5×.

**Why:** draft head embed_tokens must come from base model; RoPE theta mismatch is critical (10000 vs 500000 would break acceptance rate).
