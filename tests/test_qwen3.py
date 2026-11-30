"""Qwen3(LLaMA + 逐 head 的 q_norm / k_norm):HF 前端的浮点前向对上 transformers,量化后在模拟芯片上逐字节对拍。"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tspc import compile_mlir, run  # noqa: E402
from tspc.driver import reference_all  # noqa: E402
from tspc.frontend_hf import float_forward, from_model, quantize  # noqa: E402
from tspc.models import causal_mask  # noqa: E402
from tspc.numerics import encode  # noqa: E402


def tiny_qwen3():
    cfg = transformers.Qwen3Config(hidden_size=320, intermediate_size=640, num_hidden_layers=2, num_attention_heads=5,
                                   num_key_value_heads=1, head_dim=128, vocab_size=640, use_cache=False,
                                   rope_theta=1e6, tie_word_embeddings=False)
    torch.manual_seed(0)
    m = transformers.Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():                          # q_norm / k_norm 默认全 1,随机一下才测得到
        for l in m.model.layers:
            l.self_attn.q_norm.weight.mul_(1 + 0.3 * torch.randn(128))
            l.self_attn.k_norm.weight.mul_(1 + 0.3 * torch.randn(128))
    return m


def test_qwen3_float_and_chip():
    m = tiny_qwen3()
    S, W = from_model(m)
    assert S.qk_norm and S.head_dim == 128 and "qn" in W[0]
    ids = [3, 17, 200, 5, 9, 41]
    ref = m(torch.tensor([ids])).logits[0].detach().numpy()
    assert np.allclose(float_forward(S, W, ids), ref, atol=2e-3)
    qm = quantize(S, W, np.random.default_rng(0).integers(0, S.vocab, 24), lmax=16)
    N = 2
    text = qm.mlir(N)
    assert text.count("tsp.rmsnorm_head") == 2 * S.n_layers
    x = dict(qm.weights_for(S.n_layers))
    x.update(qm.step_inputs([5, 9], [3, 4]))
    mask = np.zeros((N, qm.lmax + N), np.int8)
    mask[:, :3] = 1
    mask[:, qm.lmax:] = causal_mask(N, 0)
    x["mask"] = mask
    rng = np.random.default_rng(1)
    for l in range(S.n_layers):
        x[f"kcL{l}"] = encode(rng.normal(0, 20, (qm.lmax, S.kvd)), "e4m3")
        x[f"vcL{l}"] = encode(rng.normal(0, 20, (qm.lmax, S.kvd)), "e4m3")
    c = compile_mlir(text, reuse_layers=True, cache=False)
    assert c.info is not None
    out, st = run(c, x)
    assert np.array_equal(out["out"], reference_all(text, x)["out"])
    assert st.cycles == c.sched.makespan
