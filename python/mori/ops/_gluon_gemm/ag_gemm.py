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
"""All-gather + GEMM for FSDP's data gradient and forward, in Gluon on the
fusion hooks.

Each rank holds its rows of a weight, ``W_r [N / P, K]`` (FSDP shards a
weight's first axis), and its tokens' output gradient ``dY [M, K]``; it needs
``dX = dY @ W^T`` with the whole ``W [N, K]``. The window holds the gathered
weight as one row-major ``[N, K]`` tensor, rank ``s``'s rows in slot ``s``,
so the GEMM's B operand is that region whatever the source of a row:

    [ control slots | gathered W: [P][N / P][K] bf16 ]

Per call: ``copy_shard`` takes the call's place on its queue and writes this
rank's rows into its own slot; ``post`` (or the GEMM's block 0) puts them into
slot ``rank`` of every peer's window, in ``chunks`` row bands, each followed by
a remote signal on the same queue (upstream's ``cco_fusion_a2a_gemm_post`` with
one source for every peer), and returns without waiting, so the gathers can
start well before the GEMM that consumes them; the GEMM takes its tiles in the
core's order and waits before each tile until every source of its weight rows
has signalled the last chunk they need
(``cco_fusion_ag_gemm_wait_rows``); ``close`` meets every rank at a barrier, so
a call refills a slot only once every rank has finished reading it.

Sites may share a queue: its copy engine then moves their gathers one after
another, in the order they started and each at the engine's full rate, rather
than side by side, so gathers started well ahead land in the order their GEMMs
need them. A source's signal counter on the queue counts its chunks of every
site, so a call's gate counts from a base: the chunks this rank had posted on
the queue when the call started, which every source had posted too, since every
rank starts the same calls in the same order. ``copy_shard`` takes it from the
queue's running count and stores it for the gate. The window is uncached, so
the gate needs no acquire fence and the tiles keep their L2. The signal
counters belong to the device communicator, which creates them at zero: no
other user may post remote signals to this rank on these queues.

The forward, ``Y [M, N] = X [M, K] @ W [K, N]`` with W sharded on its K rows,
gathers the same way into a ``[K, N]`` region and runs ``gemm_fwd``: every tile
reads all K rows, so its gate waits for the whole gather (done already when
the gather started a GEMM ahead), and the tiles keep the core's XCD-aware
order.
"""


from triton.experimental import gluon
from triton.experimental.gluon import language as gl
import triton.language as tl

from mori.ir.gluon import cco
from mori.ops._gluon_gemm import gemm_rs, tile
from mori.ops._gluon_gemm.ag_gemm_layout import (  # noqa: F401 (re-exported)
    BAR_DELTA,
    COPY_BLOCK,
    EPOCH_DELTA,
    MAX_CHUNKS,
    SK_COUNTER_DELTA,
    Layout,
)

_BAR_DELTA = gl.constexpr(BAR_DELTA)
_EPOCH_DELTA = gl.constexpr(EPOCH_DELTA)
_SK_COUNTER_DELTA = gl.constexpr(SK_COUNTER_DELTA)


@gluon.jit
def _copy_rows(
    dev_comm, w_ptr, gathered_ptr, SHARD_ELEMS: gl.constexpr, BLOCK: gl.constexpr
):
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [4], [0])
    rank = cco.DevComm.rank(dev_comm)
    offs = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout)
    keep = offs < SHARD_ELEMS
    rows = gl.load(w_ptr + offs, mask=keep)
    gl.store(gathered_ptr + rank.to(gl.int64) * SHARD_ELEMS + offs, rows, mask=keep)


@gluon.jit
def _reserve(
    win,
    rank,
    slot_off,
    WORLD: gl.constexpr,
    CHUNKS: gl.constexpr,
    POSTED_OFF: gl.constexpr,
):
    """This call's place on its queue (block 0 of the start, before any of its
    puts): the chunks this rank has posted on the queue so far, which every
    rank has posted in the same order, become the base the gate counts every
    source's chunks from; the count moves past this call's."""
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    lane = gl.arange(0, 256, layout)
    mine = cco.Window.lsa_ptr(win, rank, 0)
    posted = (mine + POSTED_OFF).to(gl.pointer_type(gl.uint32), bitcast=True)
    old = gl.atomic_add(
        posted + lane * 0,
        gl.full([256], CHUNKS, gl.uint32, layout),
        mask=lane == 0,
        sem="relaxed",
        scope="gpu",
    )
    base = gl.sum(gl.where(lane == 0, old, 0), axis=0)
    bases = (mine + slot_off).to(gl.pointer_type(gl.uint32), bitcast=True)
    gl.store(bases + lane, base + gl.zeros([256], gl.uint32, layout), mask=lane < WORLD)


@gluon.jit
def _start(
    dev_comm,
    win,
    w_ptr,
    gathered_ptr,
    slot_off,
    SHARD_ELEMS: gl.constexpr,
    BLOCK: gl.constexpr,
    WORLD: gl.constexpr,
    CHUNKS: gl.constexpr,
    POSTED_OFF: gl.constexpr,
):
    if gl.program_id(0) == 0:
        _reserve(win, cco.DevComm.rank(dev_comm), slot_off, WORLD, CHUNKS, POSTED_OFF)
    _copy_rows(dev_comm, w_ptr, gathered_ptr, SHARD_ELEMS, BLOCK)


@gluon.jit
def copy_shard(
    dev_comm,
    win,
    w_ptr,
    gathered_ptr,
    slot_off,
    SHARD_ELEMS: gl.constexpr,
    BLOCK: gl.constexpr,
    WORLD: gl.constexpr,
    CHUNKS: gl.constexpr,
    POSTED_OFF: gl.constexpr,
):
    """The call's first kernel: its place on the queue (``_reserve``), then
    this rank's weight rows into its own slot of the gathered region
    (``gathered_ptr``: the window's local address of slot 0). ``slot_off`` is
    the site's control slot (Layout.slot_off)."""
    _start(
        dev_comm,
        win,
        w_ptr,
        gathered_ptr,
        slot_off,
        SHARD_ELEMS,
        BLOCK,
        WORLD,
        CHUNKS,
        POSTED_OFF,
    )


@gluon.jit
def copy_shard_when(
    dev_comm,
    win,
    w_ptr,
    gathered_ptr,
    when_ptr,
    slot_off,
    SHARD_ELEMS: gl.constexpr,
    BLOCK: gl.constexpr,
    WORLD: gl.constexpr,
    CHUNKS: gl.constexpr,
    POSTED_OFF: gl.constexpr,
):
    """copy_shard if the int32 at ``when_ptr`` is non-zero."""
    if gl.load(when_ptr) != 0:
        _start(
            dev_comm,
            win,
            w_ptr,
            gathered_ptr,
            slot_off,
            SHARD_ELEMS,
            BLOCK,
            WORLD,
            CHUNKS,
            POSTED_OFF,
        )


@gluon.jit
def _post(
    dev_comm,
    win,
    rank,
    data_off,
    WORLD: gl.constexpr,
    CHUNKS: gl.constexpr,
    SHARD_BYTES: gl.constexpr,
    CHUNK_BYTES: gl.constexpr,
    QID: gl.constexpr,
):
    """This rank's slot into slot ``rank`` of every peer's window, chunk by
    chunk on queue QID, each with a remote signal; returns without waiting.
    Block-cooperative (block 0's lanes, one per peer). ``data_off`` is the
    gathered region's offset in the window (Layout.data_base)."""
    mine = data_off.to(gl.uint64) + rank.to(gl.uint64) * SHARD_BYTES
    cco.fusion_ag_gemm_post_signal(
        dc=dev_comm,
        win=win,
        rank=rank,
        ws=WORLD,
        chunks=CHUNKS,
        qid=QID,
        s0_src=mine,
        s0_dst=mine,
        s0_chunk=CHUNK_BYTES,
        s0_width=CHUNK_BYTES,
    )


@gluon.jit
def post(
    dev_comm,
    win,
    data_off,
    WORLD: gl.constexpr,
    CHUNKS: gl.constexpr,
    SHARD_BYTES: gl.constexpr,
    CHUNK_BYTES: gl.constexpr,
    QID: gl.constexpr,
):
    """The gathers' start on their own (one block, a lane per peer), so they
    can run ahead of the GEMM that consumes them (gemm_dgrad with POST 0)."""
    _post(
        dev_comm,
        win,
        cco.DevComm.rank(dev_comm),
        data_off,
        WORLD,
        CHUNKS,
        SHARD_BYTES,
        CHUNK_BYTES,
        QID,
    )


@gluon.jit
def post_when(
    dev_comm,
    win,
    when_ptr,
    data_off,
    WORLD: gl.constexpr,
    CHUNKS: gl.constexpr,
    SHARD_BYTES: gl.constexpr,
    CHUNK_BYTES: gl.constexpr,
    QID: gl.constexpr,
):
    """post if the int32 at ``when_ptr`` is non-zero: with copy_shard_when, a
    start a device-side predicate skips (the last step of a prefetch across
    scan iterations) with no host round trip. Nothing may consume a skipped
    start."""
    if gl.load(when_ptr) != 0:
        _post(
            dev_comm,
            win,
            cco.DevComm.rank(dev_comm),
            data_off,
            WORLD,
            CHUNKS,
            SHARD_BYTES,
            CHUNK_BYTES,
            QID,
        )


@gluon.jit
def _wait_tile_rows(
    dev_comm,
    win,
    rank,
    pid_n,
    slot_off,
    N: gl.constexpr,
    WIDTH: gl.constexpr,
    SHARD_ROWS: gl.constexpr,
    CHUNK_ROWS: gl.constexpr,
    QID: gl.constexpr,
):
    """The data gradient's gate: until every source of the rows N tile
    ``pid_n`` (WIDTH rows; a whole last tile clamped to N) reads has signalled
    the last chunk they need."""
    lo = gl.minimum(pid_n * WIDTH, N - WIDTH)
    cco.fusion_ag_gemm_wait_rows(
        dc=dev_comm,
        win=win,
        rank=rank,
        lo=lo,
        hi=lo + WIDTH,
        band_rows=SHARD_ROWS,
        chunk_rows=CHUNK_ROWS,
        qid=QID,
        sig_base_off=slot_off,
        acquire=0,
    )


@gluon.jit
def _wait_all_rows(
    dev_comm,
    win,
    rank,
    slot_off,
    K: gl.constexpr,
    SHARD_ROWS: gl.constexpr,
    CHUNK_ROWS: gl.constexpr,
    QID: gl.constexpr,
):
    """The forward's gate: until the whole gather has landed."""
    cco.fusion_ag_gemm_wait_rows(
        dc=dev_comm,
        win=win,
        rank=rank,
        lo=0,
        hi=K,
        band_rows=SHARD_ROWS,
        chunk_rows=CHUNK_ROWS,
        qid=QID,
        sig_base_off=slot_off,
        acquire=0,
    )


@gluon.jit
def _counters(win, rank, slot_off):
    return cco.Window.lsa_ptr(win, rank, slot_off + _SK_COUNTER_DELTA).to(
        gl.pointer_type(gl.int32), bitcast=True
    )


@gluon.jit
def gemm_dgrad(
    dev_comm,
    win,
    dy_ptr,
    w_ptr,
    c_ptr,
    ws_ptr,
    slot_off,
    data_off,
    POST: gl.constexpr,
    GATE: gl.constexpr,
    NARROW: gl.constexpr,
    SPLITS: gl.constexpr,
    TAIL: gl.constexpr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    WORKERS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    WORLD: gl.constexpr,
    SHARD_ROWS: gl.constexpr,
    CHUNK_ROWS: gl.constexpr,
    CHUNKS: gl.constexpr,
    SHARD_BYTES: gl.constexpr,
    CHUNK_BYTES: gl.constexpr,
    QID: gl.constexpr,
):
    """``dX[M, N] = dY[M, K] @ W[N, K]^T`` from the gathered weight at
    ``w_ptr`` (the window's local address of slot 0), as its rows arrive.
    With POST, block 0 first posts this rank's rows to every peer; without,
    the post kernel did. The tiles go in the GEMM core's XCD-aware order, so
    tiles that read the same rows share an XCD's L2 (an N-tile-major walk
    across XCDs made the GEMM 16-18% slower); each waits for the sources of
    its rows, so a gather that has landed costs nothing and one in flight
    holds the tiles that need it. With SPLITS > 1 every tile is split along
    K, a part per block (``tile.split_k_part``; partials at ``ws_ptr``,
    counters in the site's control slot), the tiles from this rank's band
    onward. With NARROW, tiles of BLOCK_M x BLOCK_N / 2 in the same order
    (``tile.narrow``: grids whose whole tiles would leave CUs idle). With
    TAIL > 1 the whole tiles left after the full waves are split into TAIL
    parts along K over the blocks (``tile.tail_splits``; partials at
    ``ws_ptr``, counters in the site's control slot), each part gated as its
    tile is. GATE 0 drops the wait, for the negative control."""
    rank = cco.DevComm.rank(dev_comm)
    if POST:
        if gl.program_id(0) == 0:
            _post(
                dev_comm,
                win,
                rank,
                data_off,
                WORLD,
                CHUNKS,
                SHARD_BYTES,
                CHUNK_BYTES,
                QID,
            )
    m_tiles: gl.constexpr = gl.cdiv(M, tile._BLOCK_M)
    n_tiles: gl.constexpr = gl.cdiv(N, tile._BLOCK_N)
    width: gl.constexpr = tile._BLOCK_N // 2  # a narrow tile's
    own = (rank * SHARD_ROWS) // tile._BLOCK_N
    if SPLITS > 1 and NARROW:
        rem_narrow: gl.constexpr = m_tiles * (N // width)
        part = gl.program_id(0) // rem_narrow
        r = gl.program_id(0) % rem_narrow
        pid_m = r % m_tiles
        pid_n = r // m_tiles
        if GATE:
            _wait_tile_rows(
                dev_comm,
                win,
                rank,
                pid_n,
                slot_off,
                N,
                width,
                SHARD_ROWS,
                CHUNK_ROWS,
                QID,
            )
        tile.split_k_narrow_part(
            dy_ptr,
            w_ptr,
            c_ptr,
            ws_ptr,
            _counters(win, rank, slot_off),
            M,
            N,
            K,
            rem_narrow,
            SPLITS,
            True,
            part,
            r,
            pid_m,
            pid_n,
        )
        return
    if SPLITS > 1:
        rem: gl.constexpr = m_tiles * n_tiles
        part = gl.program_id(0) // rem
        r = gl.program_id(0) % rem
        pid_m = r % m_tiles
        pid_n = (own + r // m_tiles) % n_tiles
        if GATE:
            _wait_tile_rows(
                dev_comm,
                win,
                rank,
                pid_n,
                slot_off,
                N,
                tile._BLOCK_N,
                SHARD_ROWS,
                CHUNK_ROWS,
                QID,
            )
        tile.split_k_part(
            dy_ptr,
            w_ptr,
            c_ptr,
            ws_ptr,
            _counters(win, rank, slot_off),
            M,
            N,
            K,
            rem,
            SPLITS,
            False,
            True,
            part,
            r,
            pid_m,
            pid_n,
        )
        return
    if NARROW:
        grid_narrow: gl.constexpr = m_tiles * (N // width)
        tile_id = gl.program_id(0)
        while tl.condition(tile_id < grid_narrow, disable_licm=True):
            pid_m, pid_n = tile.get_pids(
                M,
                N,
                tile._BLOCK_M,
                width,
                grid_narrow,
                tile._NUM_XCDS,
                GROUP_SIZE_M,
                tile_id,
            )
            if GATE:
                _wait_tile_rows(
                    dev_comm,
                    win,
                    rank,
                    pid_n,
                    slot_off,
                    N,
                    width,
                    SHARD_ROWS,
                    CHUNK_ROWS,
                    QID,
                )
            tile.tile_mk_narrow_at(
                dy_ptr, w_ptr, c_ptr, M, N, K, pid_m, pid_n, 0, K // tile._BLOCK_K, True
            )
            tile_id += WORKERS
        return
    grid_mn: gl.constexpr = m_tiles * n_tiles
    tail_tiles: gl.constexpr = grid_mn % WORKERS if TAIL > 1 else 0
    dp_tiles: gl.constexpr = grid_mn - tail_tiles
    tile_id = gl.program_id(0)
    while tl.condition(tile_id < dp_tiles, disable_licm=True):
        pid_m, pid_n = tile.get_pids(
            M,
            N,
            tile._BLOCK_M,
            tile._BLOCK_N,
            grid_mn,
            tile._NUM_XCDS,
            GROUP_SIZE_M,
            tile_id,
        )
        if GATE:
            _wait_tile_rows(
                dev_comm,
                win,
                rank,
                pid_n,
                slot_off,
                N,
                tile._BLOCK_N,
                SHARD_ROWS,
                CHUNK_ROWS,
                QID,
            )
        tile.tile_mk_nk_at(
            dy_ptr,
            w_ptr,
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
        tile_id += WORKERS
    if TAIL > 1:
        worker = gl.program_id(0)
        if worker < tail_tiles * TAIL:
            r = worker % tail_tiles
            pid_m, pid_n = tile.get_pids(
                M,
                N,
                tile._BLOCK_M,
                tile._BLOCK_N,
                grid_mn,
                tile._NUM_XCDS,
                GROUP_SIZE_M,
                dp_tiles + r,
            )
            if GATE:
                _wait_tile_rows(
                    dev_comm,
                    win,
                    rank,
                    pid_n,
                    slot_off,
                    N,
                    tile._BLOCK_N,
                    SHARD_ROWS,
                    CHUNK_ROWS,
                    QID,
                )
            tile.split_k_part(
                dy_ptr,
                w_ptr,
                c_ptr,
                ws_ptr,
                _counters(win, rank, slot_off),
                M,
                N,
                K,
                tail_tiles,
                TAIL,
                False,
                True,
                worker // tail_tiles,
                r,
                pid_m,
                pid_n,
            )


@gluon.jit
def gemm_fwd(
    dev_comm,
    win,
    x_ptr,
    w_ptr,
    c_ptr,
    ws_ptr,
    slot_off,
    data_off,
    POST: gl.constexpr,
    GATE: gl.constexpr,
    NARROW: gl.constexpr,
    SPLITS: gl.constexpr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    WORKERS: gl.constexpr,
    GROUP_SIZE_M: gl.constexpr,
    WORLD: gl.constexpr,
    SHARD_ROWS: gl.constexpr,
    CHUNK_ROWS: gl.constexpr,
    CHUNKS: gl.constexpr,
    SHARD_BYTES: gl.constexpr,
    CHUNK_BYTES: gl.constexpr,
    QID: gl.constexpr,
):
    """``Y[M, N] = X[M, K] @ W[K, N]`` from the gathered weight at ``w_ptr``
    (the forward: FSDP shards W's K rows, so the gathered rows are K). Every
    tile reads all K rows, so it waits for the whole gather before its first B
    load, which a gather started ahead of the GEMM has already finished; the
    tiles keep the core's XCD-aware order. With POST, block 0 first posts this
    rank's rows. With SPLITS > 1 every tile is split along K, a part per block
    (as in gemm_dgrad); with NARROW, tiles of BLOCK_M x BLOCK_N / 2 (as in
    gemm_dgrad). GATE 0 drops the wait, for the negative control."""
    rank = cco.DevComm.rank(dev_comm)
    width: gl.constexpr = tile._BLOCK_N // 2  # a narrow tile's
    if POST:
        if gl.program_id(0) == 0:
            _post(
                dev_comm,
                win,
                rank,
                data_off,
                WORLD,
                CHUNKS,
                SHARD_BYTES,
                CHUNK_BYTES,
                QID,
            )
    grid_mn: gl.constexpr = gl.cdiv(M, tile._BLOCK_M) * gl.cdiv(N, tile._BLOCK_N)
    if SPLITS > 1 and NARROW:
        m_narrow: gl.constexpr = gl.cdiv(M, tile._BLOCK_M)
        rem_narrow: gl.constexpr = m_narrow * (N // width)
        part = gl.program_id(0) // rem_narrow
        r = gl.program_id(0) % rem_narrow
        if GATE:
            _wait_all_rows(
                dev_comm, win, rank, slot_off, K, SHARD_ROWS, CHUNK_ROWS, QID
            )
        tile.split_k_narrow_part(
            x_ptr,
            w_ptr,
            c_ptr,
            ws_ptr,
            _counters(win, rank, slot_off),
            M,
            N,
            K,
            rem_narrow,
            SPLITS,
            False,
            part,
            r,
            r % m_narrow,
            r // m_narrow,
        )
        return
    if SPLITS > 1:
        r = gl.program_id(0) % grid_mn
        pid_m, pid_n = tile.get_pids(
            M, N, tile._BLOCK_M, tile._BLOCK_N, grid_mn, tile._NUM_XCDS, GROUP_SIZE_M, r
        )
        if GATE:
            _wait_all_rows(
                dev_comm, win, rank, slot_off, K, SHARD_ROWS, CHUNK_ROWS, QID
            )
        tile.split_k_part(
            x_ptr,
            w_ptr,
            c_ptr,
            ws_ptr,
            _counters(win, rank, slot_off),
            M,
            N,
            K,
            grid_mn,
            SPLITS,
            False,
            False,
            gl.program_id(0) // grid_mn,
            r,
            pid_m,
            pid_n,
        )
        return
    if NARROW:
        grid_narrow: gl.constexpr = gl.cdiv(M, tile._BLOCK_M) * (N // width)
        tile_id = gl.program_id(0)
        while tl.condition(tile_id < grid_narrow, disable_licm=True):
            pid_m, pid_n = tile.get_pids(
                M,
                N,
                tile._BLOCK_M,
                width,
                grid_narrow,
                tile._NUM_XCDS,
                GROUP_SIZE_M,
                tile_id,
            )
            if GATE:
                _wait_all_rows(
                    dev_comm, win, rank, slot_off, K, SHARD_ROWS, CHUNK_ROWS, QID
                )
            tile.tile_mk_narrow_at(
                x_ptr, w_ptr, c_ptr, M, N, K, pid_m, pid_n, 0, K // tile._BLOCK_K, False
            )
            tile_id += WORKERS
        return
    tile_id = gl.program_id(0)
    while tl.condition(tile_id < grid_mn, disable_licm=True):
        pid_m, pid_n = tile.get_pids(
            M,
            N,
            tile._BLOCK_M,
            tile._BLOCK_N,
            grid_mn,
            tile._NUM_XCDS,
            GROUP_SIZE_M,
            tile_id,
        )
        if GATE:
            _wait_all_rows(
                dev_comm, win, rank, slot_off, K, SHARD_ROWS, CHUNK_ROWS, QID
            )
        tile.tile_mk_kn_at(
            x_ptr,
            w_ptr,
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
        tile_id += WORKERS


@gluon.jit
def close(dev_comm, win, slot_off, WORLD: gl.constexpr):
    """Closes a call (one wave): every rank meets at a barrier, which advances
    the epoch, so no rank refills the region before every rank has read it.
    Nothing is drained: the next start's puts queue behind this call's, and
    its base counts them."""
    gemm_rs._flag_barrier(
        dev_comm, win, WORLD, slot_off + _BAR_DELTA, slot_off + _EPOCH_DELTA, 1, False
    )
