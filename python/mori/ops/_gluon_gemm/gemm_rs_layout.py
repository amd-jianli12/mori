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
"""The window layout of a GEMM + reduce-scatter call site (``gemm_rs``): the
control area's slots and per-queue state, and ``Layout``, a site's offsets and
the kernels' constants. Free of Triton (``gemm_rs`` re-exports it)."""

import dataclasses

from mori.ops._gluon_gemm import geometry as tile

QUEUES = 1
REDUCE_BLOCK = 2048
#: Chunks per destination a control slot has counters for.
MAX_CHUNKS = 64
#: Control slots at the start of the window, one per call site in flight.
MAX_SLOTS = 16
_ALIGN = 4096


#: Ranks a control slot has room for.
MAX_WORLD = 64
#: Stream-K tile counters a control slot has room for: the GEMM's tail splits
#: fewer tiles than it has workers.
MAX_SK_TILES = 256


def _align(x: int, a: int = _ALIGN) -> int:
    return -(-x // a) * a


def control_stride() -> int:
    """Bytes of one control slot."""
    return _align(_align(MAX_WORLD * MAX_CHUNKS * 4, 256) + 4 * 256 + MAX_SK_TILES * 4)


#: A control slot's fields from its base (Layout's docstring); the kernels
#: take the slot's base as an argument.
LOCK_DELTA = _align(MAX_WORLD * MAX_CHUNKS * 4, 256)
DRAIN_FLAG_DELTA = LOCK_DELTA + 256
BARRIER_FLAG_DELTA = DRAIN_FLAG_DELTA + 256
EPOCH_DELTA = BARRIER_FLAG_DELTA + 256
SK_COUNTER_DELTA = EPOCH_DELTA + 256


#: SDMA queues the window keeps state for after the control slots.
MAX_QUEUES = 64


def queue_state_off() -> int:
    """Offset of the per-queue state after the control slots: for queue q, a
    uint32 at ``queue_state_off() + 4 q``, the count of chunks this rank has
    posted on it (ag_gemm's gathers, which may share a queue)."""
    return MAX_SLOTS * control_stride()


def control_area() -> int:
    """Bytes of the window's control slots and per-queue state, from offset
    0."""
    return queue_state_off() + _align(MAX_QUEUES * 4)


@dataclasses.dataclass(frozen=True)
class Layout:
    """The window of one GEMM + reduce-scatter call site, as byte offsets.

    The window starts with MAX_SLOTS control slots, each chunk counters
    ``[P][MAX_CHUNKS]`` | submit locks ``[P]`` | drain flags ``[P]`` | barrier
    flags ``[P]`` | two epochs | Stream-K tile counters ``[MAX_SK_TILES]``, at
    offsets that do not depend on the shape;
    ``slot`` picks this site's. Data never lands in the control area, so it
    stays as the kernels leave it (counters back at zero, flags and epochs only
    advancing) for the site's next call of any shape, once zeroed when the
    window is made. The data come at ``data_base``: input ``[M, N]`` |
    receive ``[P][M/P, N]`` (slot ``s`` holds source ``s``'s copy of this
    rank's band). Sites whose calls may be in flight at once (a start not yet
    done) need their own slot and data. ``bytes`` is the layout's end offset.
    """

    m: int
    n: int
    world: int
    m_tiles_per_chunk: int = 2
    slot: int = 0
    data_base: int = -1

    def __post_init__(self):
        if self.m % self.world:
            raise ValueError(f"M={self.m} must divide over {self.world} ranks")
        if self.n % (tile.BLOCK_N // 2) or self.n < tile.BLOCK_N:
            raise ValueError(
                f"N={self.n} must be a multiple of {tile.BLOCK_N // 2}, at least {tile.BLOCK_N}"
            )
        if self.chunks > MAX_CHUNKS:
            raise ValueError(f"{self.chunks} chunks per band, at most {MAX_CHUNKS}")
        if not 0 <= self.slot < MAX_SLOTS:
            raise ValueError(f"slot={self.slot} not in [0, {MAX_SLOTS})")
        if self.data_base < 0:
            object.__setattr__(self, "data_base", control_area())
        if self.data_base < control_area() or self.data_base % _ALIGN:
            raise ValueError(
                f"data_base={self.data_base}: a multiple of {_ALIGN} past the "
                f"control area ({control_area()} bytes)"
            )

    @property
    def slice_rows(self) -> int:
        return self.m // self.world

    @property
    def slice_bytes(self) -> int:
        return self.slice_rows * self.n * 2

    @property
    def chunk_rows(self) -> int:
        return self.m_tiles_per_chunk * tile.BLOCK_M

    @property
    def chunks(self) -> int:
        return -(-self.slice_rows // self.chunk_rows)

    @property
    def chunk_bytes(self) -> int:
        return self.chunk_rows * self.n * 2

    @property
    def m_tiles(self) -> int:
        return -(-self.m // tile.BLOCK_M)

    def walk(self, rank: int) -> list[int]:
        """Rank ``rank``'s order of the M tile rows: chunk-major, destinations
        rotated from ``rank + 1`` with its own band last in each round, so
        chunks complete, and go out, while the GEMM runs; each row once, at the
        first chunk it touches."""
        order, seen = [], set()
        for c in range(self.chunks):
            for j in range(1, self.world + 1):
                d = (rank + j) % self.world
                lo = d * self.slice_rows + c * self.chunk_rows
                hi = min(lo + self.chunk_rows, (d + 1) * self.slice_rows)
                for t in range(lo // tile.BLOCK_M, -(-hi // tile.BLOCK_M)):
                    if lo < hi and t not in seen:
                        seen.add(t)
                        order.append(t)
        return order

    def walks(self) -> list[list[int]]:
        """Every rank's walk, rank-major: the GEMM's ``walk_ptr`` table."""
        return [self.walk(r) for r in range(self.world)]

    @property
    def slot_off(self) -> int:
        """The control slot's base, which the kernels take as an argument."""
        return self.slot * control_stride()

    @property
    def counter_off(self) -> int:
        return self.slot_off

    @property
    def lock_off(self) -> int:
        return self.slot_off + LOCK_DELTA

    @property
    def drain_flag_off(self) -> int:
        return self.slot_off + DRAIN_FLAG_DELTA

    @property
    def barrier_flag_off(self) -> int:
        return self.slot_off + BARRIER_FLAG_DELTA

    @property
    def epoch_off(self) -> int:
        return self.slot_off + EPOCH_DELTA

    @property
    def sk_counter_off(self) -> int:
        return self.slot_off + SK_COUNTER_DELTA

    @property
    def control_bytes(self) -> int:
        return control_stride()

    @property
    def input_off(self) -> int:
        return self.data_base

    @property
    def recv_delta(self) -> int:
        """The receive area's offset from the input's (the kernels' RECV_DELTA)."""
        return _align(self.m * self.n * 2)

    @property
    def recv_off(self) -> int:
        return self.input_off + self.recv_delta

    @property
    def bytes(self) -> int:
        return _align(self.recv_off + self.world * self.slice_bytes)

    def narrow(self) -> bool:
        """Whether the GEMM takes narrow tiles (``tile.narrow``: whole tiles
        would leave CUs idle), without a Stream-K tail."""
        return tile.narrow(self.m, self.n)

    def workers(self) -> int:
        """The GEMM's blocks: one per CU, at most one per tile."""
        if self.narrow():
            return tile.narrow_workers(self.m, self.n)
        return tile.workers(self.m, self.n)

    def n_blocks(self) -> int:
        """The GEMM's tiles along N, as the chunk counters count them."""
        if self.narrow():
            return self.n // (tile.BLOCK_N // 2)
        return -(-self.n // tile.BLOCK_N)

    def sk_workspace(self, k: int, sk: int) -> int:
        """FP32 elements of the GEMM's Stream-K partials (0 without a tail)."""
        if not sk or self.narrow():
            return 0
        return tile.stream_k_workspace(self.m, self.n, tile.workers(self.m, self.n), k)[
            0
        ]

    def gemm_constexprs(
        self,
        k: int,
        walk: int = 1,
        hook: int = 1,
        put: int = 1,
        sk: int = 0,
        ctr_order: int = 3,
    ) -> dict:
        return dict(
            HOOK=hook,
            EMIT_PUT=put,
            WALK=walk,
            SK=sk,
            NARROW=int(self.narrow()),
            N_BLOCKS=self.n_blocks(),
            CTR_ORDER=ctr_order,
            M=self.m,
            N=self.n,
            K=k,
            WORKERS=self.workers(),
            GROUP_SIZE_M=tile.GROUP_SIZE_M,
            SLICE_ROWS=self.slice_rows,
            M_TILES_PER_CHUNK=self.m_tiles_per_chunk,
            CHUNKS=self.chunks,
            SLICE_BYTES=self.slice_bytes,
            CHUNK_BYTES=self.chunk_bytes,
            RECV_DELTA=self.recv_delta,
            QUEUES_=QUEUES,
        )

    def flags_constexprs(self) -> dict:
        """The drain's and the barrier's."""
        return dict(WORLD=self.world, QUEUES_=QUEUES)

    def reduce_constexprs(self) -> dict:
        return dict(
            WORLD=self.world,
            SLICE_ELEMS=self.slice_rows * self.n,
            SLICE_BYTES=self.slice_bytes,
            RECV_DELTA=self.recv_delta,
            BLOCK=REDUCE_BLOCK,
        )

    def reduce_grid(self) -> int:
        return -(-self.slice_rows * self.n // REDUCE_BLOCK)
