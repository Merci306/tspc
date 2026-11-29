"""PyTorch 前端:导出 -> 编译 -> 模拟,与量化 IR 逐字节一致,且与 float 模型足够接近。"""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))


@pytest.mark.parametrize("chips", [1, 2])
def test_torch_block(chips):
    from torch_model import main
    exact, cos = main(chips)
    assert exact
    assert cos > 0.95
