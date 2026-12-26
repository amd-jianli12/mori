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
"""The GEMM core: a four-wave gfx950 BF16 tile, for the weight gradient
``C = A[K, M]^T @ B[K, N]`` (``tile_km_kn_at``) and the data gradient
``C = A[M, K] @ B[N, K]^T`` (``tile_mk_nk_at``).

Derived from the intra-wave a16w16 ``v9_beyond_hotloop`` kernel and the
XCD-aware ``get_pids`` of ROCm/gfx950-gluon-tutorials (MIT). The ``KM,KN`` tile
is as adapted in jax-titan (MIT) to load both operands in their stored layouts
straight into LDS, so a weight gradient needs no transpose; the ``MK,NK`` tile
is v9's own layout. Both compute one explicit tile, so a persistent kernel can
loop over tiles and act after each one.

A 256x256 tile is four 128x128 quadrants on four waves (2x2), accumulated in
FP32 over 64-deep K steps with double-buffered LDS filled by async copies. A
narrow tile is its left half (256x128, ``_tile_narrow_at``), for launches whose
whole tiles would leave CUs idle (``narrow``), bit for bit the same results. The
shape is compile-time: M may end in a partial tile (masked A loads and C
stores, compiled only when needed); N a multiple of 128 and at least 256 (a
last half tile starts at N - 256, over its neighbour's right half, and stores
its own half), and K a multiple of 128 and at least 512 (at 256 the masked tile
spills). C is
row-major ``[M, N]`` in the output's dtype.
"""

import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.cdna3 import buffer_store, mfma
from triton.experimental.gluon.language.amd.cdna4 import async_copy

from mori.ops._gluon_gemm import geometry
from mori.ops._gluon_gemm.geometry import (  # noqa: F401 (re-exported)
    BLOCK_K,
    BLOCK_M,
    BLOCK_N,
    COMPILE_OPTIONS,
    NARROW_SPLIT_MIN_STEPS,
    NUM_WARPS,
    NUM_XCDS,
    SK_MIN_STEPS,
    SPLIT_MIN_STEPS,
    TAIL_MIN_STEPS,
    narrow,
    narrow_split_workspace,
    narrow_splits,
    narrow_workers,
    split_k,
    split_k_workspace,
    stream_k_tiles,
    stream_k_workspace,
    tail_splits,
    tail_workspace,
    workers,
)

# Re-exported by assignment: the kernels' parameter of the same name shadows it.
GROUP_SIZE_M = geometry.GROUP_SIZE_M
WARPS_M = gl.constexpr(2)
WARPS_N = gl.constexpr(2)
# The same, as kernels read module globals.
_BLOCK_M = gl.constexpr(BLOCK_M)
_BLOCK_N = gl.constexpr(BLOCK_N)
_BLOCK_K = gl.constexpr(BLOCK_K)
_NUM_XCDS = gl.constexpr(NUM_XCDS)
_SK_MIN_STEPS = gl.constexpr(SK_MIN_STEPS)
_MFMA = gl.constexpr(
    gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=False, warps_per_cta=[2, 2]
    )
)
# The accumulators' layout when B is stored [N, K] (_tile_at's B_NK).
_MFMA_T = gl.constexpr(
    gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[2, 2]
    )
)


@gluon.jit
def get_pids(
    m,
    n,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    grid_mn: gl.constexpr,
    num_xcds: gl.constexpr,
    group_size_m: gl.constexpr,
    tile_id,
):
    """Maps an explicit logical tile to an XCD-local swizzled M/N tile."""
    pid = tile_id
    num_pid_m = gl.cdiv(m, block_m)
    num_pid_n = gl.cdiv(n, block_n)
    if num_xcds != 1:
        pids_per_xcd = (grid_mn + num_xcds - 1) // num_xcds
        tall_xcds = grid_mn % num_xcds
        tall_xcds = num_xcds if tall_xcds == 0 else tall_xcds
        xcd = pid % num_xcds
        local_pid = pid // num_xcds
        if xcd < tall_xcds:
            pid = xcd * pids_per_xcd + local_pid
        else:
            pid = (
                tall_xcds * pids_per_xcd
                + (xcd - tall_xcds) * (pids_per_xcd - 1)
                + local_pid
            )
    if group_size_m == 1:
        return pid // num_pid_n, pid % num_pid_n
    num_pid_in_group = group_size_m * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * group_size_m
    group_m = min(num_pid_m - first_pid_m, group_size_m)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_m)
    pid_n = (pid % num_pid_in_group) // group_m
    return pid_m, pid_n


@gluon.jit
def _wait_vmem(depth: gl.constexpr):
    async_copy.wait_group(depth)


@gluon.jit
def _load(dest, base, offsets, mask, masked: gl.constexpr):
    if masked:
        async_copy.buffer_load_to_shared(dest, base, offsets, mask=mask, other=0.0)
    else:
        async_copy.buffer_load_to_shared(dest, base, offsets)
    async_copy.commit_group()


@gluon.jit
def _store(acc, ptr, offsets, mask, masked: gl.constexpr, layout: gl.constexpr):
    c = gl.convert_layout(acc.to(ptr.dtype.element_ty), layout=layout)
    if masked:
        buffer_store(ptr=ptr, offsets=offsets, stored_value=c, mask=mask)
    else:
        buffer_store(ptr=ptr, offsets=offsets, stored_value=c)


@gluon.jit
def tile_km_kn(
    a_ptr,
    b_ptr,
    c_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    grid_mn: gl.constexpr,
    num_xcds: gl.constexpr,
    group_size_m: gl.constexpr,
    tile_id,
):
    """Stores tile ``tile_id`` of ``A[K, M]^T @ B[K, N]`` in the XCD-aware
    order; returns its (M, N) tile."""
    pid_m, pid_n = get_pids(
        m, n, block_m, block_n, grid_mn, num_xcds, group_size_m, tile_id
    )
    tile_km_kn_at(
        a_ptr,
        b_ptr,
        c_ptr,
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        pid_m,
        pid_n,
        0,
        k // block_k,
        False,
    )
    return pid_m, pid_n


@gluon.jit
def _lds(smem, layout: gl.constexpr, TRANSPOSED: gl.constexpr):
    """An MFMA operand from LDS; an M/N-contiguous one goes through the
    transposed reads."""
    if TRANSPOSED:
        return async_copy.load_shared_relaxed(smem, layout)
    else:
        return smem.load(layout)


@gluon.constexpr_function
def _load_a_layout(block_m, block_k, A_KM):
    """The registers of A's direct-to-LDS copies: half a tile of M (``A_KM``: M-contiguous)."""
    return (
        gl.DistributedLinearLayout(
            reg_bases=[[1, 0], [2, 0], [4, 0], [0, 4], [0, 8]],
            lane_bases=[[8, 0], [16, 0], [32, 0], [64, 0], [0, 16], [0, 32]],
            warp_bases=[[0, 1], [0, 2]],
            block_bases=[],
            shape=[block_m // 2, block_k],
        )
        if A_KM
        else gl.DistributedLinearLayout(
            reg_bases=[[0, 1], [0, 2], [0, 4], [4, 0], [8, 0]],
            lane_bases=[[0, 8], [0, 16], [0, 32], [16, 0], [32, 0], [64, 0]],
            warp_bases=[[1, 0], [2, 0]],
            block_bases=[],
            shape=[block_m // 2, block_k],
        )
    )


@gluon.constexpr_function
def _load_b_layout(block_n, block_k, B_NK):
    """The registers of B's direct-to-LDS copies: half a tile of N (``B_NK``: K-contiguous)."""
    return (
        gl.DistributedLinearLayout(
            reg_bases=[[1, 0], [2, 0], [4, 0], [0, 4], [0, 8]],
            lane_bases=[[8, 0], [16, 0], [32, 0], [0, 16], [0, 32], [0, 64]],
            warp_bases=[[0, 1], [0, 2]],
            block_bases=[],
            shape=[block_k, block_n // 2],
        )
        if B_NK
        else gl.DistributedLinearLayout(
            reg_bases=[[0, 1], [0, 2], [0, 4], [4, 0], [8, 0]],
            lane_bases=[[0, 8], [0, 16], [0, 32], [0, 64], [16, 0], [32, 0]],
            warp_bases=[[1, 0], [2, 0]],
            block_bases=[],
            shape=[block_k, block_n // 2],
        )
    )


@gluon.constexpr_function
def _shared_a_layout(block_m, block_k, A_KM):
    """A's padded LDS layout (half a tile of M)."""
    return (
        gl.PaddedSharedLayout(
            [[512, 16]],
            [
                [1, 0],
                [2, 0],
                [4, 0],
                [8, 0],
                [16, 0],
                [32, 0],
                [64, 0],
                [0, 16],
                [0, 32],
                [0, 1],
                [0, 2],
                [0, 8],
                [0, 4],
            ],
            [],
            [block_m // 2, block_k],
        )
        if A_KM
        else gl.PaddedSharedLayout(
            [[512, 16]],
            [
                [0, 1],
                [0, 2],
                [0, 4],
                [0, 8],
                [0, 16],
                [0, 32],
                [16, 0],
                [32, 0],
                [64, 0],
                [1, 0],
                [2, 0],
                [4, 0],
                [8, 0],
            ],
            [],
            [block_m // 2, block_k],
        )
    )


@gluon.constexpr_function
def _shared_b_layout(block_n, block_k, B_NK):
    """B's padded LDS layout (half a tile of N)."""
    return (
        gl.PaddedSharedLayout(
            [[512, 16]],
            [
                [1, 0],
                [2, 0],
                [4, 0],
                [8, 0],
                [16, 0],
                [32, 0],
                [0, 16],
                [0, 32],
                [0, 64],
                [0, 1],
                [0, 2],
                [0, 4],
                [0, 8],
            ],
            [],
            [block_k, block_n // 2],
        )
        if B_NK
        else gl.PaddedSharedLayout(
            [[512, 16]],
            [
                [0, 1],
                [0, 2],
                [0, 4],
                [0, 8],
                [0, 16],
                [0, 32],
                [0, 64],
                [16, 0],
                [32, 0],
                [1, 0],
                [2, 0],
                [8, 0],
                [4, 0],
            ],
            [],
            [block_k, block_n // 2],
        )
    )


@gluon.jit
def _tile_at(
    a_ptr,
    b_ptr,
    c_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    pid_m,
    pid_n,
    k_begin,
    k_iters,
    PART: gl.constexpr,
    A_KM: gl.constexpr,
    B_NK: gl.constexpr,
):
    """The (pid_m, pid_n) tile of ``A @ B`` with A stored ``[K, M]`` (A_KM) or
    ``[M, K]``, B stored ``[N, K]`` (B_NK) or ``[K, N]``, all row-major, over K
    steps ``[k_begin, k_begin + k_iters)`` (``k_iters`` even, at least 4):
    stores it into C ``[M, N]``, or with PART returns its four FP32 quadrants
    (top-left, bottom-left, top-right, bottom-right) instead."""
    # A partial last M tile masks its A loads and C stores. Masks on N as well
    # (both held through the K loop) spill, and clamped offsets cannot be
    # proven contiguous for the direct-to-LDS copies. So N is whole tiles, or
    # ends half a tile past them: the last tile then starts at N - BLOCK_N,
    # over its neighbour's right half (a clamped base keeps the offsets
    # contiguous), and stores only its own right half.
    half: gl.constexpr = n % block_n != 0
    gl.static_assert(
        n % (block_n // 2) == 0 and n >= block_n,
        "N: a multiple of BLOCK_N / 2, at least BLOCK_N",
    )
    gl.static_assert(not (half and PART), "Stream-K partials need N in whole tiles")
    gl.static_assert(k % (2 * block_k) == 0 and k >= 8 * block_k, "K: 128 * j, >= 512")
    mask_m: gl.constexpr = m % block_m != 0
    # An M/N-contiguous operand is read with ds_read_b64_tr_b16. Each
    # direct-to-LDS copy writes a 1 KiB chunk: 128 M/N elements of K rows c,
    # c + 16, c + 32, c + 48 (256 B apart, so on the same banks), 32 B of
    # padding after it. Half a transposed read takes K rows {0..3, 8..11} of a
    # 32-deep slice; numbering the chunks by K bits 1, 2, 8, 4 puts those rows
    # in chunks 0..7, eight different 8-bank groups. With K bits 1, 2 inside a
    # chunk instead, half a read hit four rows on the same banks. A
    # K-contiguous operand keeps v9's layouts.
    load_a: gl.constexpr = _load_a_layout(block_m, block_k, A_KM)
    load_b: gl.constexpr = _load_b_layout(block_n, block_k, B_NK)
    shared_a: gl.constexpr = _shared_a_layout(block_m, block_k, A_KM)
    shared_b: gl.constexpr = _shared_b_layout(block_n, block_k, B_NK)
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=B_NK, warps_per_cta=[2, 2]
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=8
    )
    dot_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=8
    )
    # Element strides: between M rows and K steps of A, N columns and K steps
    # of B.
    a_row: gl.constexpr = 1 if A_KM else k
    a_k: gl.constexpr = m if A_KM else 1
    b_col: gl.constexpr = k if B_NK else 1
    b_k: gl.constexpr = 1 if B_NK else n

    buffers: gl.constexpr = 2
    smem_a_top = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [buffers, block_m // 2, block_k], shared_a
    )
    smem_a_bottom = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [buffers, block_m // 2, block_k], shared_a
    )
    smem_b_left = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [buffers, block_k, block_n // 2], shared_b
    )
    smem_b_right = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [buffers, block_k, block_n // 2], shared_b
    )

    offs_am = gl.arange(0, block_m // 2, gl.SliceLayout(1, load_a))
    offs_ak = gl.arange(0, block_k, gl.SliceLayout(0, load_a))
    offs_bn = gl.arange(0, block_n // 2, gl.SliceLayout(0, load_b))
    offs_bk = gl.arange(0, block_k, gl.SliceLayout(1, load_b))
    rows_left = m - pid_m * block_m
    n0 = gl.minimum(pid_n * block_n, n - block_n) if half else pid_n * block_n
    a_top_mask = (offs_am[:, None] < rows_left) & (offs_ak[None, :] < block_k)
    a_bottom_mask = (offs_am[:, None] + block_m // 2 < rows_left) & (
        offs_ak[None, :] < block_k
    )
    a_base = a_ptr + pid_m * block_m * a_row + k_begin * block_k * a_k
    b_base = b_ptr + n0 * b_col + k_begin * block_k * b_k
    a_top_offsets = offs_am[:, None] * a_row + offs_ak[None, :] * a_k
    a_bottom_offsets = a_top_offsets + (block_m // 2) * a_row
    b_left_offsets = offs_bk[:, None] * b_k + offs_bn[None, :] * b_col
    b_right_offsets = b_left_offsets + (block_n // 2) * b_col
    a_top_next = a_top_offsets + block_k * a_k
    a_bottom_next = a_bottom_offsets + block_k * a_k
    b_left_next = b_left_offsets + block_k * b_k
    b_right_next = b_right_offsets + block_k * b_k

    acc_tl = gl.zeros((block_m // 2, block_n // 2), gl.float32, mfma_layout)
    acc_bl = gl.zeros((block_m // 2, block_n // 2), gl.float32, mfma_layout)
    acc_tr = gl.zeros((block_m // 2, block_n // 2), gl.float32, mfma_layout)
    acc_br = gl.zeros((block_m // 2, block_n // 2), gl.float32, mfma_layout)
    iterations = k_iters

    _load(smem_b_left.index(0), b_base, b_left_offsets, None, False)
    _load(smem_a_top.index(0), a_base, a_top_offsets, a_top_mask, mask_m)
    _load(smem_a_bottom.index(0), a_base, a_bottom_offsets, a_bottom_mask, mask_m)
    _load(smem_b_right.index(0), b_base, b_right_offsets, None, False)
    _load(smem_b_left.index(1), b_base, b_left_next, None, False)
    _load(smem_a_top.index(1), a_base, a_top_next, a_top_mask, mask_m)
    _load(smem_a_bottom.index(1), a_base, a_bottom_next, a_bottom_mask, mask_m)
    _load(smem_b_right.index(1), b_base, b_right_next, None, False)
    a_base += block_k * a_k * 2
    b_base += block_k * b_k * 2
    _wait_vmem(6)
    b_left = _lds(smem_b_left.index(0), dot_b, not B_NK)
    a_top = _lds(smem_a_top.index(0), dot_a, A_KM)
    gl.assume(iterations > 3)

    for _ in range(0, iterations - 2, 2):
        acc_tl = mfma(a_top, b_left, acc_tl, cd_regclass="a")
        _wait_vmem(5)
        a_bottom = _lds(smem_a_bottom.index(0), dot_a, A_KM)
        _load(smem_b_left.index(0), b_base, b_left_offsets, None, False)

        acc_bl = mfma(a_bottom, b_left, acc_bl, cd_regclass="a")
        _wait_vmem(5)
        b_right = _lds(smem_b_right.index(0), dot_b, not B_NK)
        _load(smem_a_top.index(0), a_base, a_top_offsets, a_top_mask, mask_m)

        acc_tr = mfma(a_top, b_right, acc_tr, cd_regclass="a")
        _wait_vmem(5)
        b_left = _lds(smem_b_left.index(1), dot_b, not B_NK)
        _load(smem_a_bottom.index(0), a_base, a_bottom_offsets, a_bottom_mask, mask_m)

        acc_br = mfma(a_bottom, b_right, acc_br, cd_regclass="a")
        _wait_vmem(5)
        a_top = _lds(smem_a_top.index(1), dot_a, A_KM)
        _load(smem_b_right.index(0), b_base, b_right_offsets, None, False)

        acc_tl = mfma(a_top, b_left, acc_tl, cd_regclass="a")
        _wait_vmem(5)
        a_bottom = _lds(smem_a_bottom.index(1), dot_a, A_KM)
        _load(smem_b_left.index(1), b_base, b_left_next, None, False)

        acc_bl = mfma(a_bottom, b_left, acc_bl, cd_regclass="a")
        _wait_vmem(5)
        b_right = _lds(smem_b_right.index(1), dot_b, not B_NK)
        _load(smem_a_top.index(1), a_base, a_top_next, a_top_mask, mask_m)

        acc_tr = mfma(a_top, b_right, acc_tr, cd_regclass="a")
        _wait_vmem(5)
        b_left = _lds(smem_b_left.index(0), dot_b, not B_NK)
        _load(smem_a_bottom.index(1), a_base, a_bottom_next, a_bottom_mask, mask_m)

        acc_br = mfma(a_bottom, b_right, acc_br, cd_regclass="a")
        _wait_vmem(5)
        a_top = _lds(smem_a_top.index(0), dot_a, A_KM)
        _load(smem_b_right.index(1), b_base, b_right_next, None, False)
        a_base += block_k * a_k * 2
        b_base += block_k * b_k * 2

    store_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [4, 1], [1, 0])
    offs_cm = gl.arange(0, block_m // 2, gl.SliceLayout(1, store_layout))
    offs_cn = gl.arange(0, block_n // 2, gl.SliceLayout(0, store_layout))
    offsets = n * offs_cm[:, None] + offs_cn[None, :]
    top_rows = (offs_cm[:, None] < rows_left) & (offs_cn[None, :] < block_n)
    bottom_rows = (offs_cm[:, None] + block_m // 2 < rows_left) & (
        offs_cn[None, :] < block_n
    )
    base = c_ptr + pid_m * block_m * n + n0
    bottom = base + (block_m // 2) * n
    right: gl.constexpr = block_n // 2
    # A clamped last tile leaves its left half to the tile before it.
    mask_left: gl.constexpr = mask_m or half
    left = n0 == pid_n * block_n
    top_left = (top_rows & left) if half else top_rows
    bottom_left = (bottom_rows & left) if half else bottom_rows

    acc_tl = mfma(a_top, b_left, acc_tl, cd_regclass="a")
    _wait_vmem(5)
    local_index = (iterations - 2) % 2
    a_bottom = _lds(smem_a_bottom.index(local_index), dot_a, A_KM)
    acc_bl = mfma(a_bottom, b_left, acc_bl, cd_regclass="a")
    _wait_vmem(4)
    b_right = _lds(smem_b_right.index(local_index), dot_b, not B_NK)
    acc_tr = mfma(a_top, b_right, acc_tr, cd_regclass="a")
    _wait_vmem(3)
    global_index = 1 - local_index
    b_left = _lds(smem_b_left.index(global_index), dot_b, not B_NK)
    acc_br = mfma(a_bottom, b_right, acc_br, cd_regclass="a")
    _wait_vmem(2)
    a_top = _lds(smem_a_top.index(global_index), dot_a, A_KM)

    acc_tl = mfma(a_top, b_left, acc_tl, cd_regclass="a")
    _wait_vmem(1)
    a_bottom = _lds(smem_a_bottom.index(global_index), dot_a, A_KM)
    acc_bl = mfma(a_bottom, b_left, acc_bl, cd_regclass="a")
    _wait_vmem(0)
    b_right = _lds(smem_b_right.index(global_index), dot_b, not B_NK)
    if PART:
        acc_tr = mfma(a_top, b_right, acc_tr, cd_regclass="a")
        acc_br = mfma(a_bottom, b_right, acc_br, cd_regclass="a")
        return acc_tl, acc_bl, acc_tr, acc_br
    else:
        _store(acc_tl, base, offsets, top_left, mask_left, store_layout)
        acc_tr = mfma(a_top, b_right, acc_tr, cd_regclass="a")
        _store(acc_bl, bottom, offsets, bottom_left, mask_left, store_layout)
        acc_br = mfma(a_bottom, b_right, acc_br, cd_regclass="a")
        _store(acc_tr, base + right, offsets, top_rows, mask_m, store_layout)
        _store(acc_br, bottom + right, offsets, bottom_rows, mask_m, store_layout)


@gluon.jit
def _tile_narrow_at(
    a_ptr,
    b_ptr,
    c_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    pid_m,
    pid_n,
    k_begin,
    k_iters,
    A_KM: gl.constexpr,
    B_NK: gl.constexpr,
    PART: gl.constexpr,
):
    """``_tile_at``'s left half: the (pid_m, pid_n) tile of ``block_m`` rows and
    ``block_n / 2`` columns (two quadrants, top-left and bottom-left, on the
    same layouts), for grids too small to fill the GPU with whole tiles. N is a
    multiple of ``block_n / 2``, so no tile is clamped; M may end in a partial
    tile. K steps ``[k_begin, k_begin + k_iters)``, ``k_iters`` even, at least 4;
    with PART, returns its two FP32 quadrants (top, bottom) instead of storing
    them. Three regions a K step (B, A's top and bottom halves),
    double-buffered; four copies in flight, each buffer refilled once the MFMA
    that read it has issued."""
    gl.static_assert(n % (block_n // 2) == 0, "N: a multiple of BLOCK_N / 2")
    gl.static_assert(k % (2 * block_k) == 0 and k >= 8 * block_k, "K: 128 * j, >= 512")
    mask_m: gl.constexpr = m % block_m != 0
    load_a: gl.constexpr = _load_a_layout(block_m, block_k, A_KM)
    load_b: gl.constexpr = _load_b_layout(block_n, block_k, B_NK)
    shared_a: gl.constexpr = _shared_a_layout(block_m, block_k, A_KM)
    shared_b: gl.constexpr = _shared_b_layout(block_n, block_k, B_NK)
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=B_NK, warps_per_cta=[2, 2]
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=8
    )
    dot_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=8
    )
    a_row: gl.constexpr = 1 if A_KM else k
    a_k: gl.constexpr = m if A_KM else 1
    b_col: gl.constexpr = k if B_NK else 1
    b_k: gl.constexpr = 1 if B_NK else n
    width: gl.constexpr = block_n // 2

    buffers: gl.constexpr = 2
    smem_a_top = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [buffers, block_m // 2, block_k], shared_a
    )
    smem_a_bottom = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [buffers, block_m // 2, block_k], shared_a
    )
    smem_b = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [buffers, block_k, width], shared_b
    )

    offs_am = gl.arange(0, block_m // 2, gl.SliceLayout(1, load_a))
    offs_ak = gl.arange(0, block_k, gl.SliceLayout(0, load_a))
    offs_bn = gl.arange(0, width, gl.SliceLayout(0, load_b))
    offs_bk = gl.arange(0, block_k, gl.SliceLayout(1, load_b))
    rows_left = m - pid_m * block_m
    n0 = pid_n * width
    a_top_mask = (offs_am[:, None] < rows_left) & (offs_ak[None, :] < block_k)
    a_bottom_mask = (offs_am[:, None] + block_m // 2 < rows_left) & (
        offs_ak[None, :] < block_k
    )
    a_base = a_ptr + pid_m * block_m * a_row + k_begin * block_k * a_k
    b_base = b_ptr + n0 * b_col + k_begin * block_k * b_k
    a_top_offsets = offs_am[:, None] * a_row + offs_ak[None, :] * a_k
    a_bottom_offsets = a_top_offsets + (block_m // 2) * a_row
    b_offsets = offs_bk[:, None] * b_k + offs_bn[None, :] * b_col
    a_top_next = a_top_offsets + block_k * a_k
    a_bottom_next = a_bottom_offsets + block_k * a_k
    b_next = b_offsets + block_k * b_k

    acc_t = gl.zeros((block_m // 2, width), gl.float32, mfma_layout)
    acc_b = gl.zeros((block_m // 2, width), gl.float32, mfma_layout)
    iterations = k_iters

    _load(smem_b.index(0), b_base, b_offsets, None, False)
    _load(smem_a_top.index(0), a_base, a_top_offsets, a_top_mask, mask_m)
    _load(smem_a_bottom.index(0), a_base, a_bottom_offsets, a_bottom_mask, mask_m)
    _load(smem_b.index(1), b_base, b_next, None, False)
    _load(smem_a_top.index(1), a_base, a_top_next, a_top_mask, mask_m)
    _load(smem_a_bottom.index(1), a_base, a_bottom_next, a_bottom_mask, mask_m)
    a_base += block_k * a_k * 2
    b_base += block_k * b_k * 2
    _wait_vmem(4)
    b = _lds(smem_b.index(0), dot_b, not B_NK)
    a_top = _lds(smem_a_top.index(0), dot_a, A_KM)
    gl.assume(iterations > 3)

    for _ in range(0, iterations - 2, 2):
        acc_t = mfma(a_top, b, acc_t, cd_regclass="a")
        _wait_vmem(3)
        a_bottom = _lds(smem_a_bottom.index(0), dot_a, A_KM)
        _load(smem_b.index(0), b_base, b_offsets, None, False)

        acc_b = mfma(a_bottom, b, acc_b, cd_regclass="a")
        _wait_vmem(3)
        b = _lds(smem_b.index(1), dot_b, not B_NK)
        _load(smem_a_top.index(0), a_base, a_top_offsets, a_top_mask, mask_m)
        _wait_vmem(3)
        a_top = _lds(smem_a_top.index(1), dot_a, A_KM)
        _load(smem_a_bottom.index(0), a_base, a_bottom_offsets, a_bottom_mask, mask_m)

        acc_t = mfma(a_top, b, acc_t, cd_regclass="a")
        _wait_vmem(3)
        a_bottom = _lds(smem_a_bottom.index(1), dot_a, A_KM)
        _load(smem_b.index(1), b_base, b_next, None, False)

        acc_b = mfma(a_bottom, b, acc_b, cd_regclass="a")
        _wait_vmem(3)
        b = _lds(smem_b.index(0), dot_b, not B_NK)
        _load(smem_a_top.index(1), a_base, a_top_next, a_top_mask, mask_m)
        _wait_vmem(3)
        a_top = _lds(smem_a_top.index(0), dot_a, A_KM)
        _load(smem_a_bottom.index(1), a_base, a_bottom_next, a_bottom_mask, mask_m)
        a_base += block_k * a_k * 2
        b_base += block_k * b_k * 2

    store_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [4, 1], [1, 0])
    offs_cm = gl.arange(0, block_m // 2, gl.SliceLayout(1, store_layout))
    offs_cn = gl.arange(0, width, gl.SliceLayout(0, store_layout))
    offsets = n * offs_cm[:, None] + offs_cn[None, :]
    top_rows = (offs_cm[:, None] < rows_left) & (offs_cn[None, :] < width)
    bottom_rows = (offs_cm[:, None] + block_m // 2 < rows_left) & (
        offs_cn[None, :] < width
    )
    base = c_ptr + pid_m * block_m * n + n0
    bottom = base + (block_m // 2) * n

    acc_t = mfma(a_top, b, acc_t, cd_regclass="a")
    _wait_vmem(3)
    local_index = (iterations - 2) % 2
    a_bottom = _lds(smem_a_bottom.index(local_index), dot_a, A_KM)
    acc_b = mfma(a_bottom, b, acc_b, cd_regclass="a")
    global_index = 1 - local_index
    _wait_vmem(2)
    b = _lds(smem_b.index(global_index), dot_b, not B_NK)
    _wait_vmem(1)
    a_top = _lds(smem_a_top.index(global_index), dot_a, A_KM)
    acc_t = mfma(a_top, b, acc_t, cd_regclass="a")
    _wait_vmem(0)
    a_bottom = _lds(smem_a_bottom.index(global_index), dot_a, A_KM)
    if PART:
        acc_b = mfma(a_bottom, b, acc_b, cd_regclass="a")
        return acc_t, acc_b
    else:
        _store(acc_t, base, offsets, top_rows, mask_m, store_layout)
        acc_b = mfma(a_bottom, b, acc_b, cd_regclass="a")
        _store(acc_b, bottom, offsets, bottom_rows, mask_m, store_layout)


@gluon.jit
def tile_km_kn_at(
    a_ptr,
    b_ptr,
    c_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    pid_m,
    pid_n,
    k_begin,
    k_iters,
    PART: gl.constexpr,
):
    """The (pid_m, pid_n) tile of ``A[K, M]^T @ B[K, N]`` (the weight gradient's layouts); see _tile_at."""
    if PART:
        return _tile_at(
            a_ptr,
            b_ptr,
            c_ptr,
            m,
            n,
            k,
            block_m,
            block_n,
            block_k,
            pid_m,
            pid_n,
            k_begin,
            k_iters,
            True,
            True,
            False,
        )
    else:
        _tile_at(
            a_ptr,
            b_ptr,
            c_ptr,
            m,
            n,
            k,
            block_m,
            block_n,
            block_k,
            pid_m,
            pid_n,
            k_begin,
            k_iters,
            False,
            True,
            False,
        )


@gluon.jit
def tile_mk_kn_at(
    a_ptr,
    b_ptr,
    c_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    pid_m,
    pid_n,
    k_begin,
    k_iters,
    PART: gl.constexpr,
):
    """The (pid_m, pid_n) tile of ``A[M, K] @ B[K, N]`` (the forward's layouts); see _tile_at."""
    if PART:
        return _tile_at(
            a_ptr,
            b_ptr,
            c_ptr,
            m,
            n,
            k,
            block_m,
            block_n,
            block_k,
            pid_m,
            pid_n,
            k_begin,
            k_iters,
            True,
            False,
            False,
        )
    else:
        _tile_at(
            a_ptr,
            b_ptr,
            c_ptr,
            m,
            n,
            k,
            block_m,
            block_n,
            block_k,
            pid_m,
            pid_n,
            k_begin,
            k_iters,
            False,
            False,
            False,
        )


@gluon.jit
def _partial_offsets(
    block_m: gl.constexpr, block_n: gl.constexpr, B_NK: gl.constexpr = False
):
    """Element offsets of one quadrant in the accumulators' MFMA layout (the
    transposed one for B stored [N, K]): a reader in the same layout gets
    back exactly the elements each thread wrote."""
    mfma: gl.constexpr = _MFMA_T if B_NK else _MFMA
    offs_m = gl.arange(0, block_m // 2, gl.SliceLayout(1, mfma))
    offs_n = gl.arange(0, block_n // 2, gl.SliceLayout(0, mfma))
    return offs_m[:, None] * (block_n // 2) + offs_n[None, :]


@gluon.jit
def _sum_parts(first, splits: gl.constexpr, stride: gl.constexpr, B_NK: gl.constexpr):
    """One quadrant summed over the parts' partials, in part order."""
    offs = _partial_offsets(_BLOCK_M, _BLOCK_N, B_NK)
    acc = gl.load(first + offs)
    for p in range(1, splits):
        acc += gl.load(first + p * stride + offs)
    return acc


@gluon.jit
def store_parts(
    first,
    splits: gl.constexpr,
    stride: gl.constexpr,
    c_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    pid_m,
    pid_n,
    B_NK: gl.constexpr = False,
):
    """Stores the (pid_m, pid_n) tile of C from its ``splits`` partials, the
    first at ``first`` and the next ones ``stride`` elements apart, a
    quadrant at a time, so only one quadrant is held in registers; ``B_NK``
    as the GEMM that wrote them."""
    store_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [4, 1], [1, 0])
    mask_m: gl.constexpr = m % _BLOCK_M != 0
    quadrant: gl.constexpr = (_BLOCK_M // 2) * (_BLOCK_N // 2)
    offs_cm = gl.arange(0, _BLOCK_M // 2, gl.SliceLayout(1, store_layout))
    offs_cn = gl.arange(0, _BLOCK_N // 2, gl.SliceLayout(0, store_layout))
    offsets = n * offs_cm[:, None] + offs_cn[None, :]
    rows_left = m - pid_m * _BLOCK_M
    top_rows = (offs_cm[:, None] < rows_left) & (offs_cn[None, :] < _BLOCK_N)
    bottom_rows = (offs_cm[:, None] + _BLOCK_M // 2 < rows_left) & (
        offs_cn[None, :] < _BLOCK_N
    )
    base = c_ptr + pid_m * _BLOCK_M * n + pid_n * _BLOCK_N
    bottom = base + (_BLOCK_M // 2) * n
    right: gl.constexpr = _BLOCK_N // 2
    acc = _sum_parts(first, splits, stride, B_NK)
    _store(acc, base, offsets, top_rows, mask_m, store_layout)
    acc = _sum_parts(first + quadrant, splits, stride, B_NK)
    _store(acc, bottom, offsets, bottom_rows, mask_m, store_layout)
    acc = _sum_parts(first + 2 * quadrant, splits, stride, B_NK)
    _store(acc, base + right, offsets, top_rows, mask_m, store_layout)
    acc = _sum_parts(first + 3 * quadrant, splits, stride, B_NK)
    _store(acc, bottom + right, offsets, bottom_rows, mask_m, store_layout)


@gluon.jit
def split_k_part(
    a_ptr,
    b_ptr,
    c_ptr,
    ws_ptr,
    ctr_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    REM: gl.constexpr,
    SPLITS: gl.constexpr,
    A_KM: gl.constexpr,
    B_NK: gl.constexpr,
    part,
    r,
    pid_m,
    pid_n,
):
    """Part ``part`` (of SPLITS, along K) of tile ``r`` of the REM tiles a
    launch splits, at (pid_m, pid_n). Returns whether this part completed the
    tile: its worker then stores the tile into C, the parts summed in part
    order (deterministic whichever part finishes last). Partials go through
    ``ws_ptr`` (FP32, REM * SPLITS tiles), counts through ``ctr_ptr`` (one
    int32 per tile, zero between calls). Every tile's part p covers the same K
    steps, so parts running together share their A and B slices in L2 as a
    data-parallel wave does; K goes out in pairs of steps, the first
    ``longer`` parts one pair more."""
    k_steps: gl.constexpr = K // _BLOCK_K
    quadrant: gl.constexpr = (_BLOCK_M // 2) * (_BLOCK_N // 2)
    pairs: gl.constexpr = k_steps // 2
    share: gl.constexpr = pairs // SPLITS
    longer: gl.constexpr = pairs % SPLITS
    k_begin = 2 * (part * share + gl.where(part < longer, part, longer))
    k_iters = 2 * (share + gl.where(part < longer, 1, 0))
    acc_tl, acc_bl, acc_tr, acc_br = _tile_at(
        a_ptr,
        b_ptr,
        a_ptr,
        M,
        N,
        K,
        _BLOCK_M,
        _BLOCK_N,
        _BLOCK_K,
        pid_m,
        pid_n,
        k_begin,
        k_iters,
        True,
        A_KM,
        B_NK,
    )
    offs = _partial_offsets(_BLOCK_M, _BLOCK_N, B_NK)
    mine = ws_ptr + (part * REM + r) * (4 * quadrant)
    gl.store(mine + offs, acc_tl)
    gl.store(mine + quadrant + offs, acc_bl)
    gl.store(mine + 2 * quadrant + offs, acc_tr)
    gl.store(mine + 3 * quadrant + offs, acc_br)
    gl.barrier()
    count = gl.atomic_add(ctr_ptr + r, 1, sem="acq_rel", scope="gpu") + 1
    done = count == SPLITS
    if done:
        gl.barrier()
        gl.atomic_xchg(ctr_ptr + r, 0, sem="relaxed", scope="gpu")
        first = ws_ptr + r * (4 * quadrant)
        store_parts(first, SPLITS, REM * 4 * quadrant, c_ptr, M, N, pid_m, pid_n, B_NK)
    return done


@gluon.jit
def _store_narrow_parts(
    first,
    splits: gl.constexpr,
    stride: gl.constexpr,
    c_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    pid_m,
    pid_n,
    B_NK: gl.constexpr,
):
    """``store_parts`` for a narrow tile: its two quadrants (top, bottom)
    summed over the parts' partials, in part order."""
    store_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [4, 1], [1, 0])
    mask_m: gl.constexpr = m % _BLOCK_M != 0
    width: gl.constexpr = _BLOCK_N // 2
    quadrant: gl.constexpr = (_BLOCK_M // 2) * width
    offs_cm = gl.arange(0, _BLOCK_M // 2, gl.SliceLayout(1, store_layout))
    offs_cn = gl.arange(0, width, gl.SliceLayout(0, store_layout))
    offsets = n * offs_cm[:, None] + offs_cn[None, :]
    rows_left = m - pid_m * _BLOCK_M
    top_rows = (offs_cm[:, None] < rows_left) & (offs_cn[None, :] < width)
    bottom_rows = (offs_cm[:, None] + _BLOCK_M // 2 < rows_left) & (
        offs_cn[None, :] < width
    )
    base = c_ptr + pid_m * _BLOCK_M * n + pid_n * width
    acc = _sum_parts(first, splits, stride, B_NK)
    _store(acc, base, offsets, top_rows, mask_m, store_layout)
    acc = _sum_parts(first + quadrant, splits, stride, B_NK)
    _store(acc, base + (_BLOCK_M // 2) * n, offsets, bottom_rows, mask_m, store_layout)


@gluon.jit
def split_k_narrow_part(
    a_ptr,
    b_ptr,
    c_ptr,
    ws_ptr,
    ctr_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    REM: gl.constexpr,
    SPLITS: gl.constexpr,
    B_NK: gl.constexpr,
    part,
    r,
    pid_m,
    pid_n,
):
    """``split_k_part`` on narrow tiles (MK layouts): part ``part`` of narrow
    tile ``r`` of REM, its two quadrants' partials at ``ws_ptr`` (FP32,
    REM * SPLITS narrow tiles), the last part to arrive summing them in part
    order. Returns whether this part completed the tile."""
    k_steps: gl.constexpr = K // _BLOCK_K
    quadrant: gl.constexpr = (_BLOCK_M // 2) * (_BLOCK_N // 2)
    pairs: gl.constexpr = k_steps // 2
    share: gl.constexpr = pairs // SPLITS
    longer: gl.constexpr = pairs % SPLITS
    k_begin = 2 * (part * share + gl.where(part < longer, part, longer))
    k_iters = 2 * (share + gl.where(part < longer, 1, 0))
    acc_t, acc_b = _tile_narrow_at(
        a_ptr,
        b_ptr,
        a_ptr,
        M,
        N,
        K,
        _BLOCK_M,
        _BLOCK_N,
        _BLOCK_K,
        pid_m,
        pid_n,
        k_begin,
        k_iters,
        False,
        B_NK,
        True,
    )
    offs = _partial_offsets(_BLOCK_M, _BLOCK_N, B_NK)
    mine = ws_ptr + (part * REM + r) * (2 * quadrant)
    gl.store(mine + offs, acc_t)
    gl.store(mine + quadrant + offs, acc_b)
    gl.barrier()
    count = gl.atomic_add(ctr_ptr + r, 1, sem="acq_rel", scope="gpu") + 1
    done = count == SPLITS
    if done:
        gl.barrier()
        gl.atomic_xchg(ctr_ptr + r, 0, sem="relaxed", scope="gpu")
        first = ws_ptr + r * (2 * quadrant)
        _store_narrow_parts(
            first, SPLITS, REM * 2 * quadrant, c_ptr, M, N, pid_m, pid_n, B_NK
        )
    return done


@gluon.jit
def stream_k_part(
    a_ptr,
    b_ptr,
    c_ptr,
    ws_ptr,
    ctr_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    WORKERS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    worker,
):
    """The Stream-K tail: worker ``worker``'s part of the tiles left after the
    full waves, split along K (``split_k_part``, the weight gradient's
    layouts). Part-major: worker w takes part w // rem of left tile w % rem,
    and with rem a multiple of NUM_XCDS a worker's tile is one get_pids puts
    on the worker's XCD. Returns ``(pid_m, pid_n, done)``. Partials go through
    ``ws_ptr`` (FP32, ``WORKERS`` tiles), counts through ``ctr_ptr`` (one
    int32 per remaining tile, zero between calls)."""
    grid_mn: gl.constexpr = gl.cdiv(M, _BLOCK_M) * gl.cdiv(N, _BLOCK_N)
    dp_tiles: gl.constexpr = (grid_mn // WORKERS) * WORKERS
    rem: gl.constexpr = grid_mn - dp_tiles
    k_steps: gl.constexpr = K // _BLOCK_K
    splits: gl.constexpr = min(WORKERS // rem, k_steps // _SK_MIN_STEPS)
    part = worker // rem
    r = worker % rem
    pid_m, pid_n = get_pids(
        M, N, _BLOCK_M, _BLOCK_N, grid_mn, _NUM_XCDS, GROUP_SIZE_M, dp_tiles + r
    )
    done = split_k_part(
        a_ptr,
        b_ptr,
        c_ptr,
        ws_ptr,
        ctr_ptr,
        M,
        N,
        K,
        rem,
        splits,
        True,
        False,
        part,
        r,
        pid_m,
        pid_n,
    )
    return pid_m, pid_n, done


@gluon.jit
def gemm_km_kn(
    a_ptr,
    b_ptr,
    c_ptr,
    ws_ptr,
    ctr_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    WORKERS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    SK: gl.constexpr,
):
    """A persistent GEMM over the tiles of ``A[K, M]^T @ B[K, N]``: block b
    computes tiles b, b + WORKERS, ...; with SK the tiles left after the full
    waves are split along K over all the blocks (Stream-K), through ``ws_ptr``
    and ``ctr_ptr`` (see stream_k_part), when each gets at least two parts."""
    grid_mn: gl.constexpr = gl.cdiv(M, _BLOCK_M) * gl.cdiv(N, _BLOCK_N)
    # The partials need N in whole tiles; a left tile split in fewer than two
    # parts gains nothing: no tail then either.
    left: gl.constexpr = (
        grid_mn % WORKERS if (SK and grid_mn > WORKERS and N % _BLOCK_N == 0) else 0
    )
    rem: gl.constexpr = (
        left
        if left and min(WORKERS // left, (K // _BLOCK_K) // _SK_MIN_STEPS) >= 2
        else 0
    )
    dp_tiles: gl.constexpr = grid_mn - rem
    tile_id = gl.program_id(0)
    while tl.condition(tile_id < dp_tiles, disable_licm=True):
        tile_km_kn(
            a_ptr,
            b_ptr,
            c_ptr,
            M,
            N,
            K,
            _BLOCK_M,
            _BLOCK_N,
            _BLOCK_K,
            grid_mn,
            _NUM_XCDS,
            GROUP_SIZE_M,
            tile_id,
        )
        tile_id += WORKERS
    if rem > 0:
        splits: gl.constexpr = min(WORKERS // rem, (K // _BLOCK_K) // _SK_MIN_STEPS)
        worker = gl.program_id(0)
        if worker < rem * splits:
            stream_k_part(
                a_ptr,
                b_ptr,
                c_ptr,
                ws_ptr,
                ctr_ptr,
                M,
                N,
                K,
                WORKERS,
                GROUP_SIZE_M,
                worker,
            )


@gluon.jit
def tile_mk_nk_at(
    a_ptr,
    b_ptr,
    c_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    block_m: gl.constexpr,
    block_n: gl.constexpr,
    block_k: gl.constexpr,
    pid_m,
    pid_n,
    k_begin,
    k_iters,
    PART: gl.constexpr,
):
    """The (pid_m, pid_n) tile of ``A[M, K] @ B[N, K]^T`` (the data gradient's layouts); see _tile_at."""
    if PART:
        return _tile_at(
            a_ptr,
            b_ptr,
            c_ptr,
            m,
            n,
            k,
            block_m,
            block_n,
            block_k,
            pid_m,
            pid_n,
            k_begin,
            k_iters,
            True,
            False,
            True,
        )
    else:
        _tile_at(
            a_ptr,
            b_ptr,
            c_ptr,
            m,
            n,
            k,
            block_m,
            block_n,
            block_k,
            pid_m,
            pid_n,
            k_begin,
            k_iters,
            False,
            False,
            True,
        )


@gluon.jit
def gemm_mk(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    WORKERS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    B_NK: gl.constexpr,
):
    """A persistent GEMM over the tiles of ``A[M, K] @ B``, B stored ``[N, K]``
    (B_NK: the data gradient's layouts) or ``[K, N]`` (the forward's): block b
    computes tiles b, b + WORKERS, ... in the XCD-aware order."""
    grid_mn: gl.constexpr = gl.cdiv(M, _BLOCK_M) * gl.cdiv(N, _BLOCK_N)
    tile_id = gl.program_id(0)
    while tl.condition(tile_id < grid_mn, disable_licm=True):
        pid_m, pid_n = get_pids(
            M, N, _BLOCK_M, _BLOCK_N, grid_mn, _NUM_XCDS, GROUP_SIZE_M, tile_id
        )
        _tile_at(
            a_ptr,
            b_ptr,
            c_ptr,
            M,
            N,
            K,
            _BLOCK_M,
            _BLOCK_N,
            _BLOCK_K,
            pid_m,
            pid_n,
            0,
            K // _BLOCK_K,
            False,
            False,
            B_NK,
        )
        tile_id += WORKERS


@gluon.jit
def tile_mk_narrow_at(
    a_ptr,
    b_ptr,
    c_ptr,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    pid_m,
    pid_n,
    k_begin,
    k_iters,
    B_NK: gl.constexpr,
):
    """The (pid_m, pid_n) BLOCK_M x BLOCK_N / 2 tile of ``A[M, K] @ B``, B stored
    ``[N, K]`` (B_NK) or ``[K, N]``; see _tile_narrow_at."""
    _tile_narrow_at(
        a_ptr,
        b_ptr,
        c_ptr,
        m,
        n,
        k,
        _BLOCK_M,
        _BLOCK_N,
        _BLOCK_K,
        pid_m,
        pid_n,
        k_begin,
        k_iters,
        False,
        B_NK,
        False,
    )


@gluon.jit
def gemm_mk_narrow(
    a_ptr,
    b_ptr,
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    WORKERS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    B_NK: gl.constexpr,
):
    """``gemm_mk`` on tiles of BLOCK_M x BLOCK_N / 2 (``_tile_narrow_at``), for
    grids whose whole tiles leave CUs idle."""
    width: gl.constexpr = _BLOCK_N // 2
    grid_mn: gl.constexpr = gl.cdiv(M, _BLOCK_M) * (N // width)
    tile_id = gl.program_id(0)
    while tl.condition(tile_id < grid_mn, disable_licm=True):
        pid_m, pid_n = get_pids(
            M, N, _BLOCK_M, width, grid_mn, _NUM_XCDS, GROUP_SIZE_M, tile_id
        )
        _tile_narrow_at(
            a_ptr,
            b_ptr,
            c_ptr,
            M,
            N,
            K,
            _BLOCK_M,
            _BLOCK_N,
            _BLOCK_K,
            pid_m,
            pid_n,
            0,
            K // _BLOCK_K,
            False,
            B_NK,
            False,
        )
        tile_id += WORKERS


@gluon.jit
def gemm_mk_tail(
    a_ptr,
    b_ptr,
    c_ptr,
    ws_ptr,
    ctr_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    WORKERS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    B_NK: gl.constexpr,
    TAIL: gl.constexpr,
):
    """``gemm_mk`` with the tiles left after the full waves split into TAIL
    parts along K (``split_k_part``, partials at ``ws_ptr``, counts at
    ``ctr_ptr``), part-major over the blocks: block w takes part w // rem of
    left tile w % rem. The same arithmetic as a gathered GEMM's Stream-K
    tail (``tile.tail_splits``)."""
    grid_mn: gl.constexpr = gl.cdiv(M, _BLOCK_M) * gl.cdiv(N, _BLOCK_N)
    rem: gl.constexpr = grid_mn % WORKERS
    dp_tiles: gl.constexpr = grid_mn - rem
    tile_id = gl.program_id(0)
    while tl.condition(tile_id < dp_tiles, disable_licm=True):
        pid_m, pid_n = get_pids(
            M, N, _BLOCK_M, _BLOCK_N, grid_mn, _NUM_XCDS, GROUP_SIZE_M, tile_id
        )
        _tile_at(
            a_ptr,
            b_ptr,
            c_ptr,
            M,
            N,
            K,
            _BLOCK_M,
            _BLOCK_N,
            _BLOCK_K,
            pid_m,
            pid_n,
            0,
            K // _BLOCK_K,
            False,
            False,
            B_NK,
        )
        tile_id += WORKERS
    worker = gl.program_id(0)
    if worker < rem * TAIL:
        r = worker % rem
        pid_m, pid_n = get_pids(
            M, N, _BLOCK_M, _BLOCK_N, grid_mn, _NUM_XCDS, GROUP_SIZE_M, dp_tiles + r
        )
        split_k_part(
            a_ptr,
            b_ptr,
            c_ptr,
            ws_ptr,
            ctr_ptr,
            M,
            N,
            K,
            rem,
            TAIL,
            False,
            B_NK,
            worker // rem,
            r,
            pid_m,
            pid_n,
        )


@gluon.jit
def gemm_mk_split(
    a_ptr,
    b_ptr,
    c_ptr,
    ws_ptr,
    ctr_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    SPLITS: gl.constexpr,
    B_NK: gl.constexpr,
):
    """``C = A @ B`` (A ``[M, K]``, B ``[N, K]`` or ``[K, N]``) with every
    tile split into SPLITS parts along K (``split_k_part``), one per block:
    ``cdiv(M, 256) * cdiv(N, 256) * SPLITS`` blocks. The same arithmetic as a
    gathered GEMM's split, whatever its tile order."""
    m_tiles: gl.constexpr = gl.cdiv(M, _BLOCK_M)
    rem: gl.constexpr = m_tiles * gl.cdiv(N, _BLOCK_N)
    w = gl.program_id(0)
    r = w % rem
    split_k_part(
        a_ptr,
        b_ptr,
        c_ptr,
        ws_ptr,
        ctr_ptr,
        M,
        N,
        K,
        rem,
        SPLITS,
        False,
        B_NK,
        w // rem,
        r,
        r % m_tiles,
        r // m_tiles,
    )


@gluon.jit
def gemm_mk_narrow_split(
    a_ptr,
    b_ptr,
    c_ptr,
    ws_ptr,
    ctr_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    SPLITS: gl.constexpr,
    B_NK: gl.constexpr,
):
    """``gemm_mk_split`` on narrow tiles (``split_k_narrow_part``):
    ``cdiv(M, 256) * (N / 128) * SPLITS`` blocks."""
    m_tiles: gl.constexpr = gl.cdiv(M, _BLOCK_M)
    rem: gl.constexpr = m_tiles * (N // (_BLOCK_N // 2))
    w = gl.program_id(0)
    r = w % rem
    split_k_narrow_part(
        a_ptr,
        b_ptr,
        c_ptr,
        ws_ptr,
        ctr_ptr,
        M,
        N,
        K,
        rem,
        SPLITS,
        B_NK,
        w // rem,
        r,
        r % m_tiles,
        r // m_tiles,
    )
