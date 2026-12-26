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
"""The window layout of an all-gather + GEMM call site (``ag_gemm``): ``Layout``,
a site's offsets, grids and the kernels' constants. Free of Triton (``ag_gemm``
re-exports it)."""

import dataclasses

from mori.ops._gluon_gemm import gemm_rs_layout as gemm_rs
from mori.ops._gluon_gemm import geometry as tile

#: Chunks a shard is posted in at most.
MAX_CHUNKS = 16
COPY_BLOCK = 4096
#: A site's control slot from its base: the gate's per-source bases
#: [MAX_WORLD] | barrier flags [MAX_WORLD] | the epoch | the split's tile
#: counters [MAX_SK_TILES]. The kernels take the slot's base as an argument.
BAR_DELTA = gemm_rs.MAX_WORLD * 4
EPOCH_DELTA = 2 * gemm_rs.MAX_WORLD * 4
SK_COUNTER_DELTA = EPOCH_DELTA + 256


@dataclasses.dataclass(frozen=True)
class Layout:
    """The window of one all-gather + GEMM call site, as byte offsets.

    In the site's control slot: the base its gate counts every source's
    chunks from ``[MAX_WORLD]`` | barrier flags ``[MAX_WORLD]`` | the epoch.
    The gathered weight comes at ``data_base``: ``[world][n / world][k]``
    BF16, rank ``s``'s rows in slot ``s``. The site posts on SDMA queue
    ``queue``, which other sites may share (queue 0 is the reduce-scatter's):
    the queue's running count of the chunks this rank has posted on it, at
    ``posted_off``, gives each call's base. ``bytes`` is the layout's end
    offset."""

    n: int
    k: int
    world: int
    chunks: int = 1
    slot: int = 0
    data_base: int = -1
    queue: int = 1

    def __post_init__(self):
        if self.n % self.world:
            raise ValueError(f"N={self.n} must divide over {self.world} ranks")
        if not 1 <= self.chunks <= MAX_CHUNKS or self.shard_rows % self.chunks:
            raise ValueError(
                f"{self.chunks} chunks must divide the {self.shard_rows}-row shard "
                f"(at most {MAX_CHUNKS})"
            )
        if self.world > gemm_rs.MAX_WORLD:
            raise ValueError(f"at most {gemm_rs.MAX_WORLD} ranks")
        if not 0 <= self.slot < gemm_rs.MAX_SLOTS:
            raise ValueError(f"slot={self.slot} not in [0, {gemm_rs.MAX_SLOTS})")
        if self.data_base < 0:
            object.__setattr__(self, "data_base", gemm_rs.control_area())
        if self.data_base < gemm_rs.control_area() or self.data_base % 4096:
            raise ValueError(
                f"data_base={self.data_base}: a multiple of 4096 past the control "
                f"area ({gemm_rs.control_area()} bytes)"
            )
        if self.control_used > gemm_rs.control_stride():
            raise ValueError("the control slot is too small")
        if not 0 <= self.queue < gemm_rs.MAX_QUEUES:
            raise ValueError(f"queue={self.queue} not in [0, {gemm_rs.MAX_QUEUES})")

    @property
    def shard_rows(self) -> int:
        return self.n // self.world

    @property
    def shard_bytes(self) -> int:
        return self.shard_rows * self.k * 2

    @property
    def chunk_rows(self) -> int:
        return self.shard_rows // self.chunks

    @property
    def chunk_bytes(self) -> int:
        return self.chunk_rows * self.k * 2

    @property
    def slot_off(self) -> int:
        """The control slot's base, which the kernels take as an argument."""
        return self.slot * gemm_rs.control_stride()

    @property
    def sig_base_off(self) -> int:
        return self.slot_off

    @property
    def bar_off(self) -> int:
        return self.slot_off + BAR_DELTA

    @property
    def epoch_off(self) -> int:
        return self.slot_off + EPOCH_DELTA

    @property
    def posted_off(self) -> int:
        return gemm_rs.queue_state_off() + 4 * self.queue

    @property
    def sk_counter_off(self) -> int:
        return self.slot_off + SK_COUNTER_DELTA

    @property
    def control_used(self) -> int:
        return self.sk_counter_off + gemm_rs.MAX_SK_TILES * 4 - self.sig_base_off

    def _gemm_shape(self, m: int, fwd: bool) -> tuple:
        return (m, self.k, self.n) if fwd else (m, self.n, self.k)

    def narrow(self, m: int, fwd: bool = False) -> bool:
        """Whether the consumer's GEMM takes tiles of BLOCK_M x BLOCK_N / 2
        (``tile.narrow``: grids whose whole tiles leave CUs idle)."""
        mm, nn, _ = self._gemm_shape(m, fwd)
        return tile.narrow(mm, nn)

    def splits(self, m: int, fwd: bool = False) -> int:
        """The parts along K the consumer's GEMM splits every tile into (1:
        none; ``tile.narrow_splits`` on narrow tiles, ``tile.split_k`` on
        whole ones)."""
        if self.narrow(m, fwd):
            return tile.narrow_splits(*self._gemm_shape(m, fwd))
        return tile.split_k(*self._gemm_shape(m, fwd))

    def tail(self, m: int, fwd: bool = False) -> int:
        """The parts along K the data gradient's GEMM splits the whole tiles
        left after its full waves into (``tile.tail_splits``; 1: none). The
        forward, whose tiles gate on each K segment, takes none."""
        if fwd or self.narrow(m, fwd) or self.splits(m, fwd) > 1:
            return 1
        return tile.tail_splits(*self._gemm_shape(m, fwd))

    def workers(self, m: int, fwd: bool = False) -> int:
        """The persistent loop's blocks: one per CU, at most one per tile."""
        mm, nn, _ = self._gemm_shape(m, fwd)
        if self.narrow(m, fwd):
            return tile.narrow_workers(mm, nn)
        return tile.workers(mm, nn)

    def grid(self, m: int, fwd: bool = False) -> int:
        """The consumer GEMM's blocks: one per part when split, else the
        persistent loop's."""
        mm, nn, _ = self._gemm_shape(m, fwd)
        splits = self.splits(m, fwd)
        if splits == 1:
            return self.workers(m, fwd)
        width = tile.BLOCK_N // 2 if self.narrow(m, fwd) else tile.BLOCK_N
        return -(-mm // tile.BLOCK_M) * -(-nn // width) * splits

    def partials(self, m: int, fwd: bool = False) -> int:
        """FP32 elements of the split's or the tail's partials (0 without
        either)."""
        splits = self.splits(m, fwd)
        if splits == 1:
            if self.tail(m, fwd) > 1:
                return tile.tail_workspace(*self._gemm_shape(m, fwd))
            return 0
        if self.narrow(m, fwd):
            return tile.narrow_split_workspace(*self._gemm_shape(m, fwd), splits)
        return tile.split_k_workspace(*self._gemm_shape(m, fwd))

    @property
    def bytes(self) -> int:
        return -(-(self.data_base + self.world * self.shard_bytes) // 4096) * 4096

    def copy_constexprs(self) -> dict:
        return dict(
            SHARD_ELEMS=self.shard_rows * self.k,
            BLOCK=COPY_BLOCK,
            WORLD=self.world,
            CHUNKS=self.chunks,
            POSTED_OFF=self.posted_off,
        )

    def copy_grid(self) -> int:
        return -(-self.shard_rows * self.k // COPY_BLOCK)

    def post_constexprs(self) -> dict:
        return dict(
            WORLD=self.world,
            CHUNKS=self.chunks,
            SHARD_BYTES=self.shard_bytes,
            CHUNK_BYTES=self.chunk_bytes,
            QID=self.queue,
        )

    def gemm_constexprs(self, m: int, post: int = 1, gate: int = 1) -> dict:
        return dict(
            POST=post,
            GATE=gate,
            NARROW=int(self.narrow(m)),
            SPLITS=self.splits(m),
            TAIL=self.tail(m),
            M=m,
            N=self.n,
            K=self.k,
            WORKERS=self.workers(m),
            GROUP_SIZE_M=tile.GROUP_SIZE_M,
            WORLD=self.world,
            SHARD_ROWS=self.shard_rows,
            CHUNK_ROWS=self.chunk_rows,
            CHUNKS=self.chunks,
            SHARD_BYTES=self.shard_bytes,
            CHUNK_BYTES=self.chunk_bytes,
            QID=self.queue,
        )

    def fwd_constexprs(self, m: int, post: int = 1, gate: int = 1) -> dict:
        """The forward's GEMM on this gathered weight: its rows are the GEMM's
        K, its columns the GEMM's N."""
        return dict(
            POST=post,
            GATE=gate,
            NARROW=int(self.narrow(m, fwd=True)),
            SPLITS=self.splits(m, fwd=True),
            M=m,
            N=self.k,
            K=self.n,
            WORKERS=self.workers(m, fwd=True),
            GROUP_SIZE_M=tile.GROUP_SIZE_M,
            WORLD=self.world,
            SHARD_ROWS=self.shard_rows,
            CHUNK_ROWS=self.chunk_rows,
            CHUNKS=self.chunks,
            SHARD_BYTES=self.shard_bytes,
            CHUNK_BYTES=self.chunk_bytes,
            QID=self.queue,
        )

    def close_constexprs(self) -> dict:
        return dict(WORLD=self.world)
