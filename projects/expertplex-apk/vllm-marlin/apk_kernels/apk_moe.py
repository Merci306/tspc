"""
APK (Adaptive Persistent Kernel) MoE Expert Layer for vLLM.

Implements tile-boundary preemption for MoE expert GEMM,
based on ExpertPlex (arXiv:2607.18002).

sm_120 (RTX 5090): mma.sync register accumulator -- directly compatible.
Two-level fan-out: CTA0 reads global flag (system-scope acquire),
broadcasts to all warps via shared memory (__syncthreads).

Usage:
    # In DeepseekV4MoE.__init__():
    self.apk_experts = APKMoEExpertLayer(
        num_experts=config.n_routed_experts,
        hidden_size=config.hidden_size,
        intermediate_size=config.moe_intermediate_size,
        device=torch.device("cuda"),
    )

    # In DeepseekV4MoE.forward():
    ctrl = get_preempt_controller(hidden_states.device)
    final = self.apk_experts.forward(
        hidden_states, topk_weights, topk_ids,
        is_prefill=not is_decode_step,
    )

    # From scheduler when decode request arrives:
    ctrl.request_preempt_to_decode()
    # ... run decode step ...
    ctrl.clear()
"""

import ctypes
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.utils.torch_utils import direct_register_custom_op

# ---------------------------------------------------------------------------
# Build / load CUDA extension
# ---------------------------------------------------------------------------

_KERNEL_DIR = Path(__file__).parent
_SO_PATH = _KERNEL_DIR / "apk_moe_gemm.so"


def _build_kernel() -> bool:
    src = _KERNEL_DIR / "apk_moe_gemm.cu"
    if not src.exists():
        return False
    if _SO_PATH.exists() and _SO_PATH.stat().st_mtime > src.stat().st_mtime:
        return True

    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    nvcc = Path(cuda_home) / "bin" / "nvcc"
    if not nvcc.exists():
        return False

    cap = torch.cuda.get_device_capability()
    arch_flag = f"-arch=sm_{cap[0]}{cap[1]}"

    cmd = (
        f"{nvcc} -O3 --shared -Xcompiler -fPIC "
        f"{arch_flag} "
        f"-I{cuda_home}/include "
        f"-lcuda -o {_SO_PATH} {src} 2>&1"
    )
    ret = os.system(cmd)
    return ret == 0


_lib: Optional[ctypes.CDLL] = None


def _get_lib() -> Optional[ctypes.CDLL]:
    global _lib
    if _lib is not None:
        return _lib
    if _build_kernel() and _SO_PATH.exists():
        try:
            lib = ctypes.CDLL(str(_SO_PATH))
            # Set arg types for type safety
            lib.apk_moe_gemm_launch.argtypes = [
                ctypes.c_void_p,   # hidden_states
                ctypes.c_void_p,   # w1
                ctypes.c_void_p,   # w2
                ctypes.c_void_p,   # output
                ctypes.c_void_p,   # topk_ids
                ctypes.c_void_p,   # topk_weights
                ctypes.c_int,      # num_tokens
                ctypes.c_int,      # hidden_size
                ctypes.c_int,      # intermediate_size
                ctypes.c_int,      # num_experts
                ctypes.c_int,      # topk
                ctypes.c_void_p,   # preempt_flags
                ctypes.c_int,      # is_prefill
                ctypes.c_void_p,   # stream
            ]
            lib.apk_moe_gemm_launch.restype = None
            lib.apk_request_preempt.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.apk_request_preempt.restype = None
            _lib = lib
        except OSError:
            pass
    return _lib


# ---------------------------------------------------------------------------
# Preemption controller
# ---------------------------------------------------------------------------

class APKPreemptionController:
    """
    Owns the device-side preemption flag tensor.

    Layout (1D int32 tensor, 4 elements):
      [0] = global_preempt_flag  (0=continue, 1=to_decode, 2=to_prefill)
      [1] = decode_tile_count    (informational)
      [2] = prefill_tile_count   (informational)
      [3] = reserved

    The kernel reads flags[0] with ACQUIRE semantics at every tile boundary.
    Writing from host uses cudaMemcpy (implicit sync at driver level).
    For lower latency, map the flag tensor as pinned memory -- see TODO below.
    """

    FLAG_CONTINUE   = 0
    FLAG_TO_DECODE  = 1
    FLAG_TO_PREFILL = 2

    def __init__(self, device: torch.device):
        self.flags = torch.zeros(4, dtype=torch.int32, device=device)
        self._device = device

    def request_preempt_to_decode(self):
        """Signal persistent prefill kernel to yield at next tile boundary."""
        lib = _get_lib()
        if lib is not None:
            lib.apk_request_preempt(
                ctypes.c_void_p(self.flags.data_ptr()),
                ctypes.c_int(self.FLAG_TO_DECODE),
            )
        else:
            self.flags[0] = self.FLAG_TO_DECODE

    def request_preempt_to_prefill(self):
        lib = _get_lib()
        if lib is not None:
            lib.apk_request_preempt(
                ctypes.c_void_p(self.flags.data_ptr()),
                ctypes.c_int(self.FLAG_TO_PREFILL),
            )
        else:
            self.flags[0] = self.FLAG_TO_PREFILL

    def clear(self):
        lib = _get_lib()
        if lib is not None:
            lib.apk_request_preempt(
                ctypes.c_void_p(self.flags.data_ptr()),
                ctypes.c_int(self.FLAG_CONTINUE),
            )
        else:
            self.flags[0] = self.FLAG_CONTINUE

    @property
    def flag_ptr(self) -> int:
        return self.flags.data_ptr()


_preempt_ctrl: Optional[APKPreemptionController] = None


def get_preempt_controller(device: torch.device) -> APKPreemptionController:
    global _preempt_ctrl
    if _preempt_ctrl is None:
        _preempt_ctrl = APKPreemptionController(device)
    return _preempt_ctrl


# ---------------------------------------------------------------------------
# Python reference implementation (no CUDA ext, for correctness testing)
# ---------------------------------------------------------------------------

def _apk_moe_reference(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    preempt_flags: torch.Tensor,
    is_prefill: bool,
) -> torch.Tensor:
    """
    Functionally correct pure-PyTorch implementation.
    No tile-boundary preemption; used for unit testing kernel correctness.

    hidden_states: (N, H)
    w1: (E, 2*I, H)   gate+up combined
    w2: (E, H, I)     down
    topk_weights: (N, K)
    topk_ids: (N, K)  int
    Returns: (N, H)
    """
    N, H = hidden_states.shape
    E, _, I = w2.shape[0], w2.shape[1], w2.shape[2]  # noqa: E741
    K = topk_ids.shape[1]

    output = torch.zeros_like(hidden_states)

    for tok in range(N):
        acc = torch.zeros(H, device=hidden_states.device, dtype=hidden_states.dtype)
        for k in range(K):
            eid = topk_ids[tok, k].item()
            wgt = topk_weights[tok, k].item()
            x = hidden_states[tok]           # (H,)
            # gate + up proj: w1[eid] is (2*I, H), transpose -> (H, 2*I)
            gate_up = w1[eid] @ x            # (2*I,)
            gate, up = gate_up.chunk(2, dim=0)
            h = F.silu(gate) * up            # (I,)
            # down proj: w2[eid] is (H, I)
            out = w2[eid] @ h                # (H,)
            acc += wgt * out
        output[tok] = acc

    return output


def _apk_moe_fake(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    preempt_flags: torch.Tensor,
    is_prefill: bool,
) -> torch.Tensor:
    # Shape inference for torch.compile
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="apk_moe_gemm",
    op_func=_apk_moe_reference,
    mutates_args=[],
    fake_impl=_apk_moe_fake,
)


# ---------------------------------------------------------------------------
# CUDA-accelerated dispatch (wraps ctypes call when .so is available)
# ---------------------------------------------------------------------------

def apk_moe_gemm_cuda(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    preempt_flags: torch.Tensor,
    is_prefill: bool,
) -> torch.Tensor:
    lib = _get_lib()
    if lib is None:
        # Fall back to reference implementation
        return torch.ops.vllm.apk_moe_gemm(
            hidden_states, w1, w2, topk_weights, topk_ids, preempt_flags, is_prefill
        )

    output = torch.zeros_like(hidden_states)
    N, H = hidden_states.shape
    E = w1.shape[0]
    I = w2.shape[2]  # intermediate_size
    K = topk_ids.shape[1]

    stream = torch.cuda.current_stream().cuda_stream

    lib.apk_moe_gemm_launch(
        ctypes.c_void_p(hidden_states.data_ptr()),
        ctypes.c_void_p(w1.data_ptr()),
        ctypes.c_void_p(w2.data_ptr()),
        ctypes.c_void_p(output.data_ptr()),
        ctypes.c_void_p(topk_ids.data_ptr()),
        ctypes.c_void_p(topk_weights.data_ptr()),
        ctypes.c_int(N),
        ctypes.c_int(H),
        ctypes.c_int(I),
        ctypes.c_int(E),
        ctypes.c_int(K),
        ctypes.c_void_p(preempt_flags.data_ptr()),
        ctypes.c_int(1 if is_prefill else 0),
        ctypes.c_void_p(stream),
    )
    return output


# ---------------------------------------------------------------------------
# APK-enabled MoE layer (drop-in for vLLM MoE expert block)
# ---------------------------------------------------------------------------

class APKMoEExpertLayer(nn.Module):
    """
    Drop-in replacement for a standard MoE expert block.

    Wraps expert weights and dispatches through the APK persistent kernel
    when the CUDA extension is compiled. Falls back to the Python reference
    implementation for debugging.

    Integration into DeepseekV4MoE:

        # In __init__:
        self.apk_experts = APKMoEExpertLayer(
            num_experts=config.n_routed_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            device=device,
        )

        # In forward (replace self.experts(...) call):
        ctrl = get_preempt_controller(hidden_states.device)
        final = self.apk_experts(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            is_prefill=is_prefill,
        )

        # From vLLM scheduler, when decode request arrives:
        ctrl.request_preempt_to_decode()
        # ... execute decode step ...
        ctrl.clear()
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        # Weight parameters -- populated by vLLM AutoWeightsLoader
        # w1: gate + up proj combined, layout (E, 2*I, H)
        self.w1 = nn.Parameter(
            torch.empty(num_experts, 2 * intermediate_size, hidden_size,
                        dtype=dtype, device=device),
            requires_grad=False,
        )
        # w2: down proj, layout (E, H, I)
        self.w2 = nn.Parameter(
            torch.empty(num_experts, hidden_size, intermediate_size,
                        dtype=dtype, device=device),
            requires_grad=False,
        )

        self._ctrl = get_preempt_controller(device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_prefill: bool = True,
    ) -> torch.Tensor:
        return apk_moe_gemm_cuda(
            hidden_states,
            self.w1,
            self.w2,
            topk_weights,
            topk_ids,
            self._ctrl.flags,
            is_prefill,
        )
