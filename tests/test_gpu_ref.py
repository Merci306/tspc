"""GPU 版参考矩阵乘与 numpy 版逐位相同(没有 CUDA 时跳过)。"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("没有 CUDA", allow_module_level=True)

from tspc import gpu_ref, numerics  # noqa: E402
from tspc.numerics import encode, matmul_real  # noqa: E402


@pytest.mark.parametrize("M,K,N", [(1, 4096, 1024), (16, 20480, 4096), (3, 12288, 320), (40, 320, 151936 // 8)])
@pytest.mark.parametrize("fx", ["e4m3", "i8"])
def test_int8_matmul_exact(M, K, N, fx):
    rng = np.random.default_rng(M + K)
    x = encode(rng.normal(0, 1, (M, K)) * np.exp2(rng.uniform(-6, 8, (M, K))), fx)
    w = rng.integers(-127, 128, (K, N)).astype(np.int8)
    want = matmul_real(x, fx, w, "i8")
    try:
        assert gpu_ref.enable()
        got = matmul_real(x, fx, w, "i8")
    finally:
        gpu_ref.disable()
    assert numerics.MATMUL_HOOK is None
    assert np.array_equal(got, want)
