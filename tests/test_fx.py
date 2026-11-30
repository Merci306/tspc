"""HF 模型的 FX 规范化:torch.export 抓 ATen 图,按子图模式认出 RMSNorm / 线性层 / RoPE / 注意力 / SwiGLU。"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tspc import compile_mlir, run  # noqa: E402
from tspc.driver import reference_all  # noqa: E402
from tspc.frontend_fx import FxImportError, import_llama  # noqa: E402
from tspc.frontend_hf import float_forward, quantize  # noqa: E402
from tspc.models import causal_mask  # noqa: E402


def tiny(cls_name="LlamaForCausalLM", cfg_name="LlamaConfig", **kw):
    cfg = getattr(transformers, cfg_name)(hidden_size=320, intermediate_size=640, num_hidden_layers=2,
                                          num_attention_heads=4, num_key_value_heads=2, vocab_size=640,
                                          use_cache=False, **kw)
    torch.manual_seed(0)
    return getattr(transformers, cls_name)(cfg).eval()


def test_fx_import_matches_state_dict_and_runs():
    m = tiny(rope_theta=50000.0)
    S, W = import_llama(m)
    sd = {k: v.detach().numpy() for k, v in m.state_dict().items()}
    assert (S.n_layers, S.d, S.heads, S.kv_heads, S.head_dim, S.ffn, S.vocab, S.theta) == (2, 320, 4, 2, 80, 640, 640, 50000.0)
    assert np.array_equal(W[1]["q"], sd["model.layers.1.self_attn.q_proj.weight"])
    assert np.array_equal(W[0]["g"], sd["model.layers.0.mlp.gate_proj.weight"])
    assert np.array_equal(W["lm"], sd["lm_head.weight"])
    # 与 HF 的 float 前向一致(说明认出来的结构是对的),再走量化 -> 模拟芯片逐字节对拍
    ids = [3, 17, 200, 5, 9]
    ref = m(torch.tensor([ids])).logits[0].detach().numpy()
    assert np.allclose(float_forward(S, W, ids), ref, atol=1e-3)
    qm = quantize(S, W, np.random.default_rng(0).integers(0, S.vocab, 24), lmax=16)
    N = 2
    text = qm.mlir(N)
    x = dict(qm.weights_for(S.n_layers))
    x.update(qm.step_inputs([5, 9], [3, 4]))
    mask = np.zeros((N, qm.lmax + N), np.int8)
    mask[:, :3] = 1
    mask[:, qm.lmax:] = causal_mask(N, 0)
    x["mask"] = mask
    rng = np.random.default_rng(1)
    from tspc.numerics import encode
    for l in range(S.n_layers):
        x[f"kcL{l}"] = encode(rng.normal(0, 20, (qm.lmax, S.kvd)), "e4m3")
        x[f"vcL{l}"] = encode(rng.normal(0, 20, (qm.lmax, S.kvd)), "e4m3")
    c = compile_mlir(text, cache=False)
    out, st = run(c, x)
    assert np.array_equal(out["out"], reference_all(text, x)["out"])


def test_fx_rejects_bias_projection():
    """Qwen2 的 q/k/v 投影带 bias:明确报“不支持”,而不是悄悄丢掉 bias。"""
    m = tiny("Qwen2ForCausalLM", "Qwen2Config")
    with pytest.raises(FxImportError, match="bias"):
        import_llama(m)


def test_fx_rejects_scaled_rope():
    """Llama 3 式的 RoPE 缩放:inv_freq 不是等比数列,明确报“不支持”。"""
    m = tiny(rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                           "original_max_position_embeddings": 64})
    with pytest.raises(FxImportError, match="inv_freq"):
        import_llama(m)
