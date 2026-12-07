---
name: cuda132-get-int-b2-miscompile
description: "CUDA 13.2 NVVM 误编译 llama.cpp 的 get_int_b2,导致 IQ1_S/IQ2_S/IQ3_S 的 CUDA matmul 输出乱码;一行 __byte_perm 修复,以及判别方法"
type: project
---

CUDA 13.2 的 NVVM 会误编译 llama.cpp `vecdotq.cuh` 里的 `get_int_b2`(把两个 u16 拼成 int)：之后用 `((const uint8_t *)&x)[0]` 取字节时，生成的 PTX 直接 `cvt.u32.u16`，少了 `and 0xFF`，字节被当成 16 位。
后果：IQ1_S / IQ2_S / IQ3_S 的 MMVQ 和 MMQ 全错(NMSE 0.4–1.9，模型输出 `////` 或乱码)；IQ1_M、IQ2_XXS 正常，GET_ROWS 正常。5090 和 Thor 都中招(两边都用 13.2)。
修复：`return (int) __byte_perm((uint32_t) x16[2*i32], (uint32_t) x16[2*i32+1], 0x5410);`，2026-10-13 在 Thor 的 llama-dq 上验证：全量 test-backend-ops 16162/0。改前备份在 Thor 的 `~/iqfix-bak-20261013/`。

**Why:** 起初以为是 DQ 或 Thor FP4 移植引入的。判别的关键证据：同一源码用 `-G` 或 CUDA 13.0 编译结果正确；ptxas 的 `-O` 级别不影响结果 → 问题在前端。显式 uint32_t 强转修不好 → 不是有符号移位的 UB。把同样的写法单独放进一个小 kernel 编出来是对的，必须在原上下文里逐处替换才能定位。
**How to apply:** 任何用 CUDA 13.2 编译的 llama.cpp，只要 IQ 量化模型在 GPU 上出乱码而 CPU 正常，先查这个。补丁已打在 Thor 和 5090 的 llama-dq 上(2026-10-13，两边改前备份都在 `~/iqfix-bak-20261013/`)，两边的 IQ1_S/IQ3_S 端到端都已验证正确。怀疑编译器时：先对比 `-G` 和旧版 nvcc，再看 PTX 里有没有少掉的掩码。相关：[tcgen05-sync-granularity](tcgen05-sync-granularity.md)
