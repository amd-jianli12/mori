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
"""The GEMM core's tile geometry, for the host: its block sizes and the grids,
Stream-K tails and K splits a launch takes. Free of Triton, so a launcher can
compute a kernel's constants without importing the kernels (``tile`` re-exports
all of it)."""

BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 64
NUM_WARPS = 4
NUM_XCDS = 8
GROUP_SIZE_M = 4
# K steps a Stream-K part takes at least: a shorter part saves less than
# writing and reading back its partial costs (two 16-step parts per tile
# slowed the fused down-projection GEMM at K = 2,048).
SK_MIN_STEPS = 24
# Triton backend options of every kernel built on the tile: the MFMA-aware
# instruction scheduler the tile's software pipeline is written for.
COMPILE_OPTIONS = {"schedule_hint": "mfma-schedule"}


def stream_k_tiles(M: int, N: int, workers: int, K: int = 1 << 30) -> int:
    """Tiles the Stream-K tail splits: 0 when the tiles fill whole waves or a
    left tile would get fewer than two parts of SK_MIN_STEPS K steps (no
    gain, only the fixup), and when N ends in a half tile."""
    if N % BLOCK_N:
        return 0
    tiles = -(-M // BLOCK_M) * -(-N // BLOCK_N)
    rem = tiles % workers if tiles > workers else 0
    return rem if rem and min(workers // rem, K // BLOCK_K // SK_MIN_STEPS) >= 2 else 0


def stream_k_workspace(M: int, N: int, workers: int, K: int) -> tuple:
    """(FP32 elements, int32 counters) the Stream-K tail of an M x N x K
    launch on ``workers`` blocks uses, (0, 0) without one. The counters must
    be zero before the first launch; every launch leaves them zero."""
    rem = stream_k_tiles(M, N, workers, K)
    if not rem:
        return 0, 0
    splits = min(workers // rem, K // BLOCK_K // SK_MIN_STEPS)
    return rem * splits * BLOCK_M * BLOCK_N, rem


#: K steps from which a gathered GEMM's whole tiles left after its full waves
#: are split along K (a Stream-K tail): with fewer, the partials and the parts'
#: lower rate cost more than the wave saved (8192x5120 data gradients: 7%
#: faster at 428 steps, 4-7% slower at 80 and 112).
TAIL_MIN_STEPS = 256


def tail_splits(M: int, N: int, K: int, cus: int = 256) -> int:
    """Parts a gathered GEMM splits the whole tiles left after its full waves
    into along K (1: none): N in whole tiles, more tiles than CUs, at least
    TAIL_MIN_STEPS K steps, and, as for ``stream_k_tiles``, at least two parts
    of SK_MIN_STEPS steps each."""
    tiles = -(-M // BLOCK_M) * -(-N // BLOCK_N)
    steps = K // BLOCK_K
    if N % BLOCK_N or tiles <= cus or tiles % cus == 0 or steps < TAIL_MIN_STEPS:
        return 1
    parts = min(cus // (tiles % cus), steps // SK_MIN_STEPS)
    return parts if parts >= 2 else 1


def tail_workspace(M: int, N: int, K: int, cus: int = 256) -> int:
    """FP32 elements of a gathered GEMM's Stream-K tail partials (0 without
    one)."""
    parts = tail_splits(M, N, K, cus)
    tiles = -(-M // BLOCK_M) * -(-N // BLOCK_N)
    return (tiles % cus) * parts * BLOCK_M * BLOCK_N if parts > 1 else 0


#: K steps a part of a split takes at least, when the tiles leave CUs idle.
SPLIT_MIN_STEPS = 24


def split_k(M: int, N: int, K: int, cus: int = 256) -> int:
    """Parts a launch with fewer tiles than half the CUs splits every tile
    into along K (1: no split), so the parts fill the CUs; at least
    SPLIT_MIN_STEPS K steps a part. N in whole tiles."""
    tiles = -(-M // BLOCK_M) * -(-N // BLOCK_N)
    if N % BLOCK_N or 2 * tiles > cus:
        return 1
    return max(1, min(cus // tiles, K // BLOCK_K // SPLIT_MIN_STEPS))


def split_k_workspace(M: int, N: int, K: int) -> int:
    """FP32 elements of the partials a split launch uses (0 without one)."""
    splits = split_k(M, N, K)
    tiles = -(-M // BLOCK_M) * -(-N // BLOCK_N)
    return tiles * splits * BLOCK_M * BLOCK_N if splits > 1 else 0


def workers(M: int, N: int, cus: int = 256) -> int:
    """Blocks of a persistent launch: one per CU, at most one per tile."""
    return min(cus, -(-M // BLOCK_M) * -(-N // BLOCK_N))


def narrow(M: int, N: int, cus: int = 256) -> bool:
    """Whether a launch takes tiles of BLOCK_M x BLOCK_N / 2
    (``_tile_narrow_at``): its whole tiles would fill at most half the CUs and
    N is a multiple of BLOCK_N / 2. There they beat both whole tiles and a K
    split of whole tiles (2048x2048x2048 MK,NK: 27.8 us, against 41.6 whole
    and 52.0 split in two); with more tiles, whole ones win (2048x5120x7168:
    128 against 147)."""
    tiles = -(-M // BLOCK_M) * -(-N // BLOCK_N)
    return N % (BLOCK_N // 2) == 0 and 2 * tiles <= cus


def narrow_workers(M: int, N: int, cus: int = 256) -> int:
    """Blocks of a persistent launch on narrow tiles."""
    return min(cus, -(-M // BLOCK_M) * (N // (BLOCK_N // 2)))


#: K steps from which narrow tiles split: in a fused GEMM the tiles that read
#: the last rows to land set its end, and a split shortens each part's work
#: after them. The 1B's gate+up data gradient (172 steps) ran 1.06x of serial
#: RCCL + hipBLASLt on narrow tiles split in two, 0.99x on whole tiles split in
#: four; its QKV data gradient (48 steps) 0.95x unsplit, 0.90x split in two.
NARROW_SPLIT_MIN_STEPS = 64


def narrow_splits(M: int, N: int, K: int, cus: int = 256) -> int:
    """Parts along K a launch on narrow tiles splits each into (1: none): from
    NARROW_SPLIT_MIN_STEPS K steps, when the narrow tiles fill at most half the
    CUs, as many as fill them, parts of at least SPLIT_MIN_STEPS steps."""
    tiles = -(-M // BLOCK_M) * (N // (BLOCK_N // 2))
    steps = K // BLOCK_K
    if 2 * tiles > cus or steps < NARROW_SPLIT_MIN_STEPS:
        return 1
    return max(1, min(cus // tiles, steps // SPLIT_MIN_STEPS))


def narrow_split_workspace(M: int, N: int, K: int, splits: int) -> int:
    """FP32 elements of a split's partials on narrow tiles."""
    tiles = -(-M // BLOCK_M) * (N // (BLOCK_N // 2))
    return tiles * splits * BLOCK_M * (BLOCK_N // 2) if splits > 1 else 0
