# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""A plain, unfused Gluon GEMM for gfx950: C = A @ B, FP32 accumulation.

Adapted from ``v0_naive`` of ROCm/gfx950-gluon-tutorials (MIT): one MFMA tile
per block and no pipelining, so it is slow, but it is short and correct for
every operand layout. It is the first kernel through the precompile step and
the XLA FFI launcher, and the reference those paths are checked with.

``A_KM`` and ``B_NK`` select the stored layouts: A is [M, K] (MK) or [K, M]
(KM), B is [K, N] (KN) or [N, K] (NK); C is [M, N]. The unit stride of each
operand is a constant and its leading dimension an argument, so no runtime
argument is 1 (Triton's JIT would turn such an argument into a constant).
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def plain_gemm(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    lda,
    ldb,
    ldc,
    A_KM: gl.constexpr,
    B_NK: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
):
    pid = gl.program_id(axis=0)
    num_pid_n = gl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    stride_am = 1 if A_KM else lda
    stride_ak = lda if A_KM else 1
    stride_bk = 1 if B_NK else ldb
    stride_bn = ldb if B_NK else 1

    load_a: gl.constexpr = gl.BlockedLayout(
        [1, 8], [512 // BLOCK_K, BLOCK_K // 8], [4, 1], [1, 0]
    )
    load_b: gl.constexpr = gl.BlockedLayout(
        [8, 1], [BLOCK_K // 8, 512 // BLOCK_K], [1, 4], [0, 1]
    )
    offs_am = gl.arange(0, BLOCK_M, gl.SliceLayout(1, load_a))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, load_a))
    offs_bn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, load_b))
    offs_bk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, load_b))
    rows_a = M - pid_m * BLOCK_M
    cols_b = N - pid_n * BLOCK_N

    a_ptrs = (
        a_ptr
        + pid_m * BLOCK_M * stride_am
        + offs_am[:, None] * stride_am
        + offs_ak[None, :] * stride_ak
    )
    b_ptrs = (
        b_ptr
        + pid_n * BLOCK_N * stride_bn
        + offs_bk[:, None] * stride_bk
        + offs_bn[None, :] * stride_bn
    )

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[2, 2]
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)

    for k in range(0, gl.cdiv(K, BLOCK_K)):
        k_left = K - k * BLOCK_K
        ga = gl.load(
            a_ptrs,
            mask=(offs_am[:, None] < rows_a) & (offs_ak[None, :] < k_left),
            other=0.0,
        )
        gb = gl.load(
            b_ptrs,
            mask=(offs_bk[:, None] < k_left) & (offs_bn[None, :] < cols_b),
            other=0.0,
        )
        acc = gl.amd.cdna3.mfma(
            gl.convert_layout(ga, dot_a), gl.convert_layout(gb, dot_b), acc
        )
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = acc.to(c_ptr.dtype.element_ty)
    offs_cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mfma))
    offs_cn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfma))
    c_ptrs = (
        c_ptr
        + (pid_m * BLOCK_M + offs_cm[:, None]) * ldc
        + pid_n * BLOCK_N
        + offs_cn[None, :]
    )
    gl.store(c_ptrs, c, mask=(offs_cm[:, None] < rows_a) & (offs_cn[None, :] < cols_b))


BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 64
NUM_WARPS = 4


def grid(M: int, N: int) -> int:
    """Blocks of a launch: one per BLOCK_M x BLOCK_N tile of C."""
    return -(-M // BLOCK_M) * -(-N // BLOCK_N)
