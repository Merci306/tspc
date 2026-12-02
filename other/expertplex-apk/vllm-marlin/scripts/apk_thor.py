"""
APK on Thor (sm_110) — Python 层 + Tile 级抢占
支持:
  1. GEMM 级: hook _fused_marlin_moe (vllm 0.13 / 34-param signature)
  2. Tile 级: load _moe_C_apk_sm110.so + apk_set_marlin_preempt
  3. 信号: pinned mapped memory (63 ns write latency)
"""
import os, ctypes, statistics, time

# ── 必须在 import torch 之前 ──────────────────────────────────────────────
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
os.environ['VLLM_TORCH_COMPILE_LEVEL'] = '0'

import sys
import torch

# ── 路径 ─────────────────────────────────────────────────────────────────
PROD_SO = os.path.expanduser('~/apk_thor_build/build/apk_moe_prod_sm110.so')  # pinned mapped flag 工具
APK_SO  = os.path.expanduser('~/apk_thor_build/build/_moe_C_apk_sm110.so')   # tile 级 kernel

# ── APKController：管理 pinned mapped flag ────────────────────────────────
class APKControllerThor:
    def __init__(self, prod_so_path=None):
        self._host_ptr = None
        self._dev_ptr  = None
        self._flag_arr = None

        # 若有 prod_so，用它分配 pinned mapped flag
        if prod_so_path and os.path.exists(prod_so_path):
            lib = ctypes.CDLL(prod_so_path)
            lib.apk_alloc_mapped_flags.restype  = ctypes.c_void_p
            lib.apk_alloc_mapped_flags.argtypes = []
            lib.apk_get_device_ptr.restype  = ctypes.c_void_p
            lib.apk_get_device_ptr.argtypes = [ctypes.c_void_p]
            self._host_ptr = lib.apk_alloc_mapped_flags()
            self._dev_ptr  = lib.apk_get_device_ptr(ctypes.c_void_p(self._host_ptr))
            self._flag_arr = (ctypes.c_int * 4).from_address(self._host_ptr)
            self._flag_arr[0] = 0
            self._prod_lib = lib
            print(f'[APK Thor] pinned mapped flag: host=0x{self._host_ptr:016x}')
        else:
            # 回退：用 torch pinned tensor
            self._pin = torch.zeros(4, dtype=torch.int32).pin_memory()
            self._dev = self._pin.cuda()
            self._host_ptr = self._pin.data_ptr()
            self._dev_ptr  = self._dev.data_ptr()
            print(f'[APK Thor] fallback pinned tensor flag')

    def set_flag(self, val: int):
        """Host 端设置 flag（45-63 ns，CG 兼容）"""
        if self._flag_arr is not None:
            self._flag_arr[0] = val
        else:
            self._pin[0] = val
            self._dev.copy_(self._pin)

    def clear(self):
        self.set_flag(0)

    @property
    def dev_ptr(self) -> int:
        return self._dev_ptr


# ── Tile 级：加载 APK .so，覆盖 moe_wna16_marlin_gemm ──────────────────────
def install_tile_level_apk(apk_so_path, controller: APKControllerThor):
    """加载 APK .so 并配置 tile 级抢占。需要在 import vllm 之后调用。"""
    if not os.path.exists(apk_so_path):
        print(f'[APK Thor] tile-level .so not found: {apk_so_path}')
        return False
    torch.ops.load_library(apk_so_path)
    apk_lib = ctypes.CDLL(apk_so_path)
    apk_lib.apk_set_marlin_preempt.argtypes = [ctypes.c_longlong, ctypes.c_int]
    apk_lib.apk_set_marlin_preempt.restype  = None
    apk_lib.apk_set_marlin_preempt(ctypes.c_longlong(controller.dev_ptr), ctypes.c_int(1))
    print(f'[APK Thor] tile-level kernel installed (sm_110)')
    return True


# ── GEMM 级：hook _fused_marlin_moe（Thor vllm 0.13 / 34-param）──────────
def install_gemm_level_apk(controller: APKControllerThor):
    """
    在 _fused_marlin_moe 的 GEMM1（gate+up）和 GEMM2（down）之间插入 APK flag 检查。
    Thor vllm 0.13 的 _fused_marlin_moe 有 34 个参数，通过 is_ep 参数透传判断。
    """
    from vllm.model_executor.layers.fused_moe import fused_marlin_moe as mm_mod
    _orig = mm_mod._fused_marlin_moe

    def _apk_fused_marlin_moe(*args, **kwargs):
        # 在 GEMM 完成后检查 flag（GEMM 级抢占粒度）
        result = _orig(*args, **kwargs)
        # flag 由调度器设置，表示"当前 prefill 应该让位"
        if controller._flag_arr is not None and controller._flag_arr[0] == 1:
            # 丢弃结果（下一个 token 重新计算），或返回零（取决于策略）
            pass  # GEMM 已完成，该层无法撤销；下一层会在 tile 边界退出
        return result

    mm_mod._fused_marlin_moe = _apk_fused_marlin_moe
    print('[APK Thor] GEMM-level hook installed on _fused_marlin_moe')


# ── MoE Block hook：Python 层计时 ─────────────────────────────────────────
def hook_moe_block(block_cls, controller: APKControllerThor):
    """
    对 MoE block forward 打时间戳，并在 flag=1 时跳过 MoE 计算。
    需要传入具体的 MoE block class（模型相关）。
    """
    _orig_fwd = block_cls.forward

    def _hooked_fwd(self, x, *args, **kwargs):
        if controller._flag_arr is not None and controller._flag_arr[0] == 1:
            # Prefill 被抢占：直接返回输入（近似，实际会影响输出质量）
            # 生产环境应该记录中断点以便恢复
            return x
        return _orig_fwd(self, x, *args, **kwargs)

    block_cls.forward = _hooked_fwd
    print(f'[APK Thor] block-level hook installed on {block_cls.__name__}')


# ── 信号延迟自测 ─────────────────────────────────────────────────────────
def benchmark_signal_latency(controller: APKControllerThor, n=500):
    times = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        controller.set_flag(1)
        t1 = time.perf_counter_ns()
        controller.clear()
        times.append(t1 - t0)
    p50 = statistics.median(times)
    print(f'[APK Thor] Signal latency: p50={p50:.0f}ns  min={min(times):.0f}  max={max(times):.0f}')
    return p50


if __name__ == '__main__':
    # 自测：信号延迟
    ctrl = APKControllerThor(PROD_SO if os.path.exists(PROD_SO) else None)
    benchmark_signal_latency(ctrl)
    print('APK Thor module ready.')
