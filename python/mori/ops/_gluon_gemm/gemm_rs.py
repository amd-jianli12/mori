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
"""GEMM + reduce-scatter of a weight gradient, in Gluon, on the fusion hooks.

Rank ``r`` of ``P`` computes ``C_r = X_r[K, M]^T @ dY_r[K, N]`` and receives
rows ``[r*M/P, (r+1)*M/P)`` of ``sum over ranks of C_r``: the row bands an even
split of M gives, as XLA's reduce-scatter does, whether or not a band is whole
tiles. Four kernels, on one stream, per call:

1. ``gemm``: the GEMM core writes C into this rank's input region of the window;
   after each tile, ``cco_fusion_gemm_ar_tile_done`` counts it on the chunks
   its rows touch (a tile holding rows of two bands counts on both), and the
   block that completes a chunk puts it into the destination's receive slot
   for this rank, one SDMA queue per link.
2. ``drain``: lane ``p`` waits for the copies on peer ``p``'s queue, then
   stores this call's epoch into ``p``'s drain flag for this rank, and every
   lane spins until the peers' flags in this rank's window reach it: every band
   this rank receives has landed.
3. ``reduce``: sums the ``P`` copies of this rank's band (its own from the
   input region) in FP32, in rank order, and rounds once to BF16.
4. ``barrier``: the same flags again, so no rank's next call refills a receive
   slot a peer is still reducing from (upstream's ``rs_barrier``).

The rank comes from the DevComm at run time, so one code object serves every
device of a process. Epochs advance on the device, in the window. The window
must be uncached (``mori.cco`` allocates it so by default), so the reduce reads
what the copy engines wrote, and its control region starts zeroed.
"""


import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from mori.ir.gluon import cco
from mori.ops._gluon_gemm import tile
from mori.ops._gluon_gemm.gemm_rs_layout import (  # noqa: F401 (re-exported)
    BARRIER_FLAG_DELTA,
    DRAIN_FLAG_DELTA,
    EPOCH_DELTA,
    LOCK_DELTA,
    MAX_CHUNKS,
    MAX_QUEUES,
    MAX_SK_TILES,
    MAX_SLOTS,
    MAX_WORLD,
    QUEUES,
    REDUCE_BLOCK,
    SK_COUNTER_DELTA,
    Layout,
    control_area,
    control_stride,
    queue_state_off,
)

_LOCK_DELTA = gl.constexpr(LOCK_DELTA)
_DRAIN_FLAG_DELTA = gl.constexpr(DRAIN_FLAG_DELTA)
_BARRIER_FLAG_DELTA = gl.constexpr(BARRIER_FLAG_DELTA)
_EPOCH_DELTA = gl.constexpr(EPOCH_DELTA)


@gluon.jit
def _post(
    dev_comm,
    win,
    pid_m,
    rank,
    recv_dst,
    slot_off,
    in_off,
    M: gl.constexpr,
    N: gl.constexpr,
    SLICE_ROWS: gl.constexpr,
    M_TILES_PER_CHUNK: gl.constexpr,
    N_BLOCKS: gl.constexpr,
    CHUNKS: gl.constexpr,
    SLICE_BYTES: gl.constexpr,
    CHUNK_BYTES: gl.constexpr,
    QUEUES_: gl.constexpr,
    EMIT_PUT: gl.constexpr,
    CTR_ORDER: gl.constexpr,
):
    """Counts a stored tile of M tile row ``pid_m`` on its chunks (N_BLOCKS
    tiles a row); the block that completes a chunk puts it to its owner."""
    cco.fusion_gemm_ar_tile_done(
        dc=dev_comm,
        win=win,
        block_m=pid_m,
        rank=rank,
        m=M,
        slice_rows=SLICE_ROWS,
        block_rows=tile._BLOCK_M,
        n_blocks=N_BLOCKS,
        m_tiles_per_chunk=M_TILES_PER_CHUNK,
        chunks=CHUNKS,
        counter_off=slot_off,
        lock_off=slot_off + _LOCK_DELTA,
        queues=QUEUES_,
        emit_put=EMIT_PUT,
        ctr_order=CTR_ORDER,
        s0_src=in_off,
        s0_src_peer=SLICE_BYTES,
        s0_dst=recv_dst,
        s0_chunk=CHUNK_BYTES,
        s0_width=CHUNK_BYTES,
    )


@gluon.jit
def gemm(
    dev_comm,
    win,
    x_ptr,
    dy_ptr,
    c_ptr,
    walk_ptr,
    ws_ptr,
    ctr_ptr,
    slot_off,
    data_off,
    HOOK: gl.constexpr,
    EMIT_PUT: gl.constexpr,
    WALK: gl.constexpr,
    SK: gl.constexpr,
    NARROW: gl.constexpr,
    N_BLOCKS: gl.constexpr,
    CTR_ORDER: gl.constexpr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    WORKERS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    SLICE_ROWS: gl.constexpr,
    M_TILES_PER_CHUNK: gl.constexpr,
    CHUNKS: gl.constexpr,
    SLICE_BYTES: gl.constexpr,
    CHUNK_BYTES: gl.constexpr,
    RECV_DELTA: gl.constexpr,
    QUEUES_: gl.constexpr,
):
    """The GEMM into the input region, posting each completed chunk.

    WALK 1 takes the M tile rows in the order of ``walk_ptr`` (Layout.walk:
    chunk-major, so chunks go out while the GEMM runs), each row's tiles in
    column order; WALK 0 keeps the core's XCD-aware order, and with SK splits
    the tiles left after the full waves along K as tile.gemm_km_kn does,
    through ``ws_ptr`` and ``ctr_ptr``, posting each where it completes. With
    NARROW the tiles are BLOCK_M x BLOCK_N / 2 (``tile.narrow``: grids whose
    whole tiles would leave CUs idle), N_BLOCKS of them a row, no tail. HOOK
    0 drops the tail and EMIT_PUT 0 its puts, to measure what each costs the
    GEMM. CTR_ORDER is the chunk counters' ordering (the hook's ctr_order): 3,
    acquire-release, publishes the C stores of a cached window to the copy
    engines, at the price of an L2 writeback and invalidate per tile; in an
    uncached window the stores are in memory once the hook has retired them,
    so 0, relaxed, is enough.

    ``c_ptr`` is this rank's input region (the window's local address plus
    ``data_off``, the region's offset: Layout.input_off; ``slot_off`` is its
    control slot's), an argument rather than computed from the window here: a base
    pointer returned by a CCO call is not known to be wave-uniform, and every
    buffer store through it then cost the GEMM about 15%."""
    rank = cco.DevComm.rank(dev_comm)
    recv_dst = (data_off + RECV_DELTA).to(gl.uint64) + rank.to(gl.uint64) * SLICE_BYTES
    grid_mn: gl.constexpr = gl.cdiv(M, tile._BLOCK_M) * N_BLOCKS
    # The Stream-K tail as tile.gemm_km_kn takes it.
    left: gl.constexpr = (
        grid_mn % WORKERS
        if (SK and not NARROW and grid_mn > WORKERS and N % tile._BLOCK_N == 0)
        else 0
    )
    rem: gl.constexpr = (
        left
        if left
        and min(WORKERS // left, (K // tile._BLOCK_K) // tile._SK_MIN_STEPS) >= 2
        else 0
    )
    gl.static_assert(rem == 0 or WALK == 0, "Stream-K takes the core's tile order")
    dp_tiles: gl.constexpr = grid_mn - rem
    tile_id = gl.program_id(0)
    n_tiles: gl.constexpr = N_BLOCKS
    m_tiles: gl.constexpr = gl.cdiv(M, tile._BLOCK_M)
    while tl.condition(tile_id < dp_tiles, disable_licm=True):
        if NARROW:
            if WALK == 1:
                pid_m = gl.load(walk_ptr + rank * m_tiles + tile_id // n_tiles)
                pid_n = tile_id % n_tiles
            else:
                pid_m, pid_n = tile.get_pids(
                    M,
                    N,
                    tile._BLOCK_M,
                    tile._BLOCK_N // 2,
                    grid_mn,
                    tile._NUM_XCDS,
                    GROUP_SIZE_M,
                    tile_id,
                )
            tile._tile_narrow_at(
                x_ptr,
                dy_ptr,
                c_ptr,
                M,
                N,
                K,
                tile._BLOCK_M,
                tile._BLOCK_N,
                tile._BLOCK_K,
                pid_m,
                pid_n,
                0,
                K // tile._BLOCK_K,
                True,
                False,
                False,
            )
        elif WALK == 1:
            pid_m = gl.load(walk_ptr + rank * m_tiles + tile_id // n_tiles)
            pid_n = tile_id % n_tiles
            tile.tile_km_kn_at(
                x_ptr,
                dy_ptr,
                c_ptr,
                M,
                N,
                K,
                tile._BLOCK_M,
                tile._BLOCK_N,
                tile._BLOCK_K,
                pid_m,
                pid_n,
                0,
                K // tile._BLOCK_K,
                False,
            )
        else:
            pid_m, pid_n = tile.tile_km_kn(
                x_ptr,
                dy_ptr,
                c_ptr,
                M,
                N,
                K,
                tile._BLOCK_M,
                tile._BLOCK_N,
                tile._BLOCK_K,
                grid_mn,
                tile._NUM_XCDS,
                GROUP_SIZE_M,
                tile_id,
            )
        if HOOK:
            _post(
                dev_comm,
                win,
                pid_m,
                rank,
                recv_dst,
                slot_off,
                data_off,
                M,
                N,
                SLICE_ROWS,
                M_TILES_PER_CHUNK,
                N_BLOCKS,
                CHUNKS,
                SLICE_BYTES,
                CHUNK_BYTES,
                QUEUES_,
                EMIT_PUT,
                CTR_ORDER,
            )
        tile_id += WORKERS
    if rem > 0:
        splits: gl.constexpr = min(
            WORKERS // rem, (K // tile._BLOCK_K) // tile._SK_MIN_STEPS
        )
        worker = gl.program_id(0)
        if worker < rem * splits:
            pid_m, _, done = tile.stream_k_part(
                x_ptr,
                dy_ptr,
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
            if HOOK:
                if done:
                    _post(
                        dev_comm,
                        win,
                        pid_m,
                        rank,
                        recv_dst,
                        slot_off,
                        data_off,
                        M,
                        N,
                        SLICE_ROWS,
                        M_TILES_PER_CHUNK,
                        N_BLOCKS,
                        CHUNKS,
                        SLICE_BYTES,
                        CHUNK_BYTES,
                        QUEUES_,
                        EMIT_PUT,
                        CTR_ORDER,
                    )


@gluon.jit
def _flag_barrier(dev_comm, win, WORLD, flags_off, epoch_off, QUEUES_, drain):
    """Lane p < WORLD (p != rank) signals peer p with this call's epoch, after
    the copies on p's queue when `drain`; then all wait for every peer. The
    flags (one per source) and the epoch are at window offsets ``flags_off``
    and ``epoch_off``."""
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [1], [0])
    rank = cco.DevComm.rank(dev_comm)
    lane = gl.arange(0, 64, layout)
    is_peer = (lane < WORLD) & (lane != rank)
    peer = gl.where(is_peer, lane, (rank + 1) % WORLD)
    mine = cco.Window.lsa_ptr(win, rank, 0)
    epoch_ptr = (mine + epoch_off).to(gl.pointer_type(gl.uint32), bitcast=True)
    epoch = gl.load(epoch_ptr, volatile=True) + 1
    if drain:
        cco.Sdma.quiet_queue(dev_comm, peer, peer % QUEUES_)
    flag_off = flags_off + rank.to(gl.uint64) * 4
    theirs = cco.Window.lsa_ptr(win, peer, flag_off).to(
        gl.pointer_type(gl.uint32), bitcast=True
    )
    gl.atomic_xchg(theirs, epoch + lane * 0, mask=is_peer, sem="release", scope="sys")
    ours = (mine + flags_off).to(gl.pointer_type(gl.uint32), bitcast=True) + lane
    behind = gl.sum((lane == 0).to(gl.int32), axis=0)
    while behind > 0:
        seen = gl.atomic_add(ours, 0, mask=is_peer, sem="acquire", scope="sys")
        late = is_peer & ((seen - epoch).to(gl.int32) < 0)
        behind = gl.sum(late.to(gl.int32), axis=0)
    gl.store(epoch_ptr + lane * 0, epoch + lane * 0, mask=lane == 0)


@gluon.jit
def drain(dev_comm, win, slot_off, WORLD: gl.constexpr, QUEUES_: gl.constexpr):
    _flag_barrier(
        dev_comm,
        win,
        WORLD,
        slot_off + _DRAIN_FLAG_DELTA,
        slot_off + _EPOCH_DELTA,
        QUEUES_,
        True,
    )


@gluon.jit
def barrier(dev_comm, win, slot_off, WORLD: gl.constexpr, QUEUES_: gl.constexpr):
    _flag_barrier(
        dev_comm,
        win,
        WORLD,
        slot_off + _BARRIER_FLAG_DELTA,
        slot_off + _EPOCH_DELTA + 4,
        QUEUES_,
        False,
    )


@gluon.jit
def reduce(
    dev_comm,
    win,
    out_ptr,
    data_off,
    WORLD: gl.constexpr,
    SLICE_ELEMS: gl.constexpr,
    SLICE_BYTES: gl.constexpr,
    RECV_DELTA: gl.constexpr,
    BLOCK: gl.constexpr,
):
    """out = bf16(sum over sources s, in order, of fp32(copy s of my band));
    ``data_off`` is the region's input offset (Layout.input_off)."""
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [4], [0])
    rank = cco.DevComm.rank(dev_comm)
    mine = cco.Window.lsa_ptr(win, rank, 0)
    offs = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout)
    mask = offs < SLICE_ELEMS
    acc = gl.zeros([BLOCK], gl.float32, layout)
    own = data_off.to(gl.uint64) + rank.to(gl.uint64) * SLICE_BYTES
    recv = data_off.to(gl.uint64) + RECV_DELTA
    for s in gl.static_range(WORLD):
        off = gl.where(rank == s, own, recv + s * SLICE_BYTES)
        src = (mine + off).to(gl.pointer_type(gl.bfloat16), bitcast=True)
        acc += gl.load(src + offs, mask=mask, other=0.0).to(gl.float32)
    gl.store(out_ptr + offs, acc.to(gl.bfloat16), mask=mask)
