"""矩阵乘的行切分(Megatron 式):o_proj 与 down 按 K 切到 stage 的各芯片,部分和一跳 all-reduce,残差加各芯片各做一遍。"""
import numpy as np
import pytest

from tspc import compile_mlir, run
from tspc.driver import reference_all
from tspc.models import LMConfig, lm_text
from tspc.numerics import decode
from test_stack import check, lm_inputs


def cfg_of(L, rs, shards=1):
    return LMConfig(n_layers=L, d=640, heads=8, kv_heads=4, head_dim=80, ffn=1280, row_shards=rs, attn_shards=shards)


@pytest.mark.parametrize("L,rs,chips,tp,shards", [(1, 2, 1, 1, 1), (2, 2, 2, 2, 1), (2, 4, 4, 4, 2)])
def test_rowsplit_byte_exact(L, rs, chips, tp, shards):
    cfg = cfg_of(L, rs, shards)
    text = lm_text(cfg, 1)
    c = compile_mlir(text, n_chips=chips, tp=tp, reuse_layers=False, cache=False)
    check(text, lm_inputs(cfg, 1), c)


def test_rowsplit_stacked_pipeline():
    """层模板复用 + 两个流水线 stage:残差流在每颗芯片上都有一份,边界层按 tile 分给各副本送到下一个 stage。"""
    cfg = cfg_of(4, 2)
    text = lm_text(cfg, 1)
    c = compile_mlir(text, n_chips=4, tp=2, reuse_layers=True, cache=False)
    assert c.info is not None and c.info["stages"] == 2
    check(text, lm_inputs(cfg, 1), c)


def test_rowsplit_numerics_close():
    """部分和舍入成 float32 再相加,与不切分时的输出只差个别码字。"""
    a, b = cfg_of(2, 0), cfg_of(2, 2)
    x = lm_inputs(a, 1)
    ra, rb = reference_all(lm_text(a, 1), x), reference_all(lm_text(b, 1), x)
    d = np.abs(ra["out"].astype(int) - rb["out"].astype(int))
    assert d.max() <= 1 and (d > 0).mean() < 0.05


@pytest.mark.parametrize("fmt", ["e4m3x2", "e4m3"])
def test_rowsplit_low_precision_partials(fmt):
    """部分和先乘 scale 再编码成 16 位(两个字节平面)/ FP8(一个):逐字节对拍;16 位时与不切分只差个别码字。"""
    cfg = cfg_of(2, 4, 2)
    cfg.row_fmt = fmt
    text = lm_text(cfg, 1)
    c = compile_mlir(text, n_chips=4, tp=4, reuse_layers=False, cache=False)
    x = lm_inputs(cfg, 1)
    check(text, x, c)
    d = np.abs(reference_all(text, x)["out"].astype(int) - reference_all(lm_text(cfg_of(2, 0, 2), 1), x)["out"].astype(int))
    assert d.max() <= (1 if fmt == "e4m3x2" else 4)


def test_rowsplit_per_channel_scales():
    """逐通道重量化(真实模型的写法)+ 行切分:float32 与 16 位部分和两种传输格式都逐字节对拍。"""
    rng = np.random.default_rng(3)
    for kf in ("", ', k_fmt = "e4m3x2"'):
        text = f"""
func.func @mlp(%x: tensor<1x640xf8E4M3FN>, %w: tensor<640x960xi8>, %s: tensor<960xf32>) -> tensor<1x960xf8E4M3FN> {{
  %c0 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<1x960xi32>
  %z = linalg.fill ins(%c0 : i32) outs(%e : tensor<1x960xi32>) -> tensor<1x960xi32>
  %a = linalg.matmul ins(%x, %w : tensor<1x640xf8E4M3FN>, tensor<640x960xi8>) outs(%z : tensor<1x960xi32>) -> tensor<1x960xi32>
  %y = "tsp.requant_pc"(%a, %s) <{{k_shards = 2 : i64{kf}}}> : (tensor<1x960xi32>, tensor<960xf32>) -> tensor<1x960xf8E4M3FN>
  func.return %y : tensor<1x960xf8E4M3FN>
}}
"""
        from tspc.numerics import encode
        x = {"x": encode(rng.normal(0, 30, (1, 640)), "e4m3"), "w": rng.integers(-127, 128, (640, 960), dtype=np.int8),
             "s": (rng.uniform(0.5, 2, 960) * 3e-4).astype(np.float32)}
        c = compile_mlir(text, n_chips=2, tp=2, cache=False)
        out, st = run(c, x)
        assert np.array_equal(out["out"], reference_all(text, x)["out"])
        assert st.cycles == c.sched.makespan


@pytest.mark.parametrize("kf", ["", "e4m3x2", "e4m3"])
def test_rowsplit_fold_norm_requant_r(kf):
    """行切分 + fold_norm(tsp.rms_r + tsp.requant_r) + 残差加融合:标量与逐通道 scale 均逐字节对拍。"""
    from tspc.numerics import encode
    rng = np.random.default_rng(11)
    kfmt = f', k_fmt = "{kf}"' if kf else ""
    text = f"""
func.func @f(%x: tensor<2x640xf8E4M3FN>, %w: tensor<640x640xi8>, %s: tensor<640xf32>) -> tensor<2x640xf8E4M3FN> {{
  %c0 = arith.constant 0 : i32
  %r = "tsp.rms_r"(%x) <{{scale_in = 5.0e-02 : f64, eps = 1.0e-05 : f64}}> : (tensor<2x640xf8E4M3FN>) -> tensor<2xf32>
  %e = tensor.empty() : tensor<2x640xi32>
  %z = linalg.fill ins(%c0 : i32) outs(%e : tensor<2x640xi32>) -> tensor<2x640xi32>
  %a = linalg.matmul ins(%x, %w : tensor<2x640xf8E4M3FN>, tensor<640x640xi8>) outs(%z : tensor<2x640xi32>) -> tensor<2x640xi32>
  %y = "tsp.requant_r"(%a, %r, %s) <{{k_shards = 2 : i64{kfmt}}}> : (tensor<2x640xi32>, tensor<2xf32>, tensor<640xf32>) -> tensor<2x640xf8E4M3FN>
  %o = "tsp.add"(%x, %y) <{{scale_a = 0.5 : f64, scale_b = 0.5 : f64}}> : (tensor<2x640xf8E4M3FN>, tensor<2x640xf8E4M3FN>) -> tensor<2x640xf8E4M3FN>
  func.return %o : tensor<2x640xf8E4M3FN>
}}
"""
    x = {"x": encode(rng.normal(0, 30, (2, 640)), "e4m3"), "w": rng.integers(-127, 128, (640, 640), dtype=np.int8),
         "s": (rng.uniform(0.5, 2, 640) * 3e-4).astype(np.float32)}
    c = compile_mlir(text, n_chips=2, tp=2, cache=False)
    out, st = run(c, x)
    assert np.array_equal(out["out"], reference_all(text, x)["out"])
    assert st.cycles == c.sched.makespan


@pytest.mark.parametrize("kf", ["", "e4m3x2", "e4m3"])
@pytest.mark.parametrize("fuse_add", [False, True])
def test_rowsplit_bias_byte_exact(kf, fuse_add):
    """行切分 + int32 bias(含 float32 / e4m3x2 / e4m3 部分和与残差加融合)逐字节对拍。"""
    from tspc.numerics import encode
    rng = np.random.default_rng(19)
    kfmt = f', k_fmt = "{kf}"' if kf else ""
    tail = ('  %o = "tsp.add"(%x, %y) <{scale_a = 0.5 : f64, scale_b = 0.5 : f64}> : '
            '(tensor<2x640xf8E4M3FN>, tensor<2x640xf8E4M3FN>) -> tensor<2x640xf8E4M3FN>\n'
            '  func.return %o : tensor<2x640xf8E4M3FN>') if fuse_add else '  func.return %y : tensor<2x640xf8E4M3FN>'
    text = f"""
func.func @f(%x: tensor<2x640xf8E4M3FN>, %w: tensor<640x640xi8>, %b: tensor<640xi32>) -> tensor<2x640xf8E4M3FN> {{
  %c0 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<2x640xi32>
  %z = linalg.fill ins(%c0 : i32) outs(%e : tensor<2x640xi32>) -> tensor<2x640xi32>
  %a = linalg.matmul ins(%x, %w : tensor<2x640xf8E4M3FN>, tensor<640x640xi8>) outs(%z : tensor<2x640xi32>) -> tensor<2x640xi32>
  %y = "tsp.requant"(%a, %b) <{{scale = 3.0e-04 : f64, k_shards = 2 : i64{kfmt}}}> : (tensor<2x640xi32>, tensor<640xi32>) -> tensor<2x640xf8E4M3FN>
{tail}
}}
"""
    x = {"x": encode(rng.normal(0, 30, (2, 640)), "e4m3"),
         "w": rng.integers(-127, 128, (640, 640), dtype=np.int8),
         "b": rng.integers(-20000, 20000, 640, dtype=np.int32)}
    c = compile_mlir(text, n_chips=2, tp=2, cache=False)
    out, st = run(c, x)
    assert np.array_equal(out["out"], reference_all(text, x)["out"])
    assert st.cycles == c.sched.makespan
