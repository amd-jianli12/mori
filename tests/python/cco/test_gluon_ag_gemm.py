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
"""The Gluon all-gather + GEMM for FSDP's data gradient
(mori.ops._gluon_gemm.ag_gemm), one torchrun spawn of gluon_ag_gemm_worker.py
per case: bit-exact against the split path, on shards that are and are not
whole tiles, and a negative control that has to read stale rows without the
gate."""

from pathlib import Path

import pytest

from .test_gluon_gemm_rs import _needs
from .test_gluon_gemm_rs import _spawn as _spawn_worker

WORKER = Path(__file__).with_name("gluon_ag_gemm_worker.py")
SITES_WORKER = Path(__file__).with_name("gluon_ag_gemm_sites_worker.py")


def _spawn(world, **env):
    return _spawn_worker(world, worker=WORKER, **env)


def _exact(ranks, calls=3):
    return all([c["exact"] for c in r["calls"]] == [True] * calls for r in ranks)


@pytest.mark.parametrize("world", [2, 4, 8])
def test_shards_of_whole_tiles_are_exact(world):
    _needs(world)
    ranks = _spawn(world, AG_SHAPE="1024,2048,512")
    assert all(r["uncached"] for r in ranks)
    assert _exact(ranks), ranks


@pytest.mark.parametrize("chunks", [1, 2])
def test_shards_that_straddle_tiles_are_exact(chunks):
    _needs(8)
    # 5,120 rows over 8 ranks: shards of 640, so tiles hold two ranks' rows.
    ranks = _spawn(8, AG_SHAPE="1024,5120,1024", AG_CHUNKS=chunks)
    assert _exact(ranks), ranks


def test_the_gathers_started_by_their_own_kernel_are_exact():
    _needs(8)
    ranks = _spawn(8, AG_SHAPE="1024,5120,1024", AG_CHUNKS=2, AG_POST=0)
    assert _exact(ranks), ranks


def test_without_the_gate_a_held_rank_rows_are_read_stale():
    _needs(8)
    held = _spawn(8, AG_HOLD_RANK=3)
    assert _exact(held), held
    broken = _spawn(8, AG_HOLD_RANK=3, AG_GATE=0)
    others = [r for r in broken if r["rank"] != 3]
    assert not _exact(others), broken


@pytest.mark.parametrize("post", [1, 0], ids=["post-in-gemm", "post-kernel"])
def test_the_forward_on_the_gathered_weight_is_exact(post):
    _needs(8)
    # X[1024, 5120] @ W[5120, 1024]: W's 5,120 K rows in shards of 640.
    ranks = _spawn(
        8, AG_MODE="fwd", AG_SHAPE="1024,1024,5120", AG_CHUNKS=2, AG_POST=post
    )
    assert _exact(ranks), ranks


def test_the_forward_without_the_gate_reads_stale_rows():
    _needs(8)
    env = dict(AG_MODE="fwd", AG_SHAPE="1024,1024,5120", AG_HOLD_RANK=3)
    assert _exact(_spawn(8, **env))
    broken = _spawn(8, AG_GATE=0, **env)
    assert not _exact([r for r in broken if r["rank"] != 3]), broken


def test_a_start_skipped_on_the_device_moves_nothing():
    _needs(8)
    ranks = _spawn(8, AG_SHAPE="1024,5120,1024", AG_CHUNKS=2, AG_POST=0, AG_WHEN=1)
    assert all(r["skipped_untouched"] for r in ranks), ranks
    assert _exact(ranks), ranks


@pytest.mark.parametrize("chunks", [1, 2])
def test_a_half_last_tile_is_exact(chunks):
    _needs(8)
    # 1,664 rows: six tiles and a half, shards of 208; the last tile starts at
    # row 1,408, over the sixth tile's right half, and waits for ranks 6 and 7.
    ranks = _spawn(8, AG_SHAPE="1024,1664,512", AG_CHUNKS=chunks)
    assert _exact(ranks), ranks


@pytest.mark.parametrize("sites", [2, 3])
def test_sites_sharing_a_queue_a_call_ahead_stay_exact_under_skew(sites):
    _needs(8)
    # Every site's next gather is in flight while the others' are consumed,
    # all on queue 1, and one rank posts its chunks late.
    ranks = _spawn_worker(8, worker=SITES_WORKER, AG_SITES=sites, AG_HOLD_RANK=3)
    assert _exact(ranks, calls=sites * 3), ranks


@pytest.mark.parametrize(
    "mode,shape",
    [("dgrad", "1024,1024,12288"), ("fwd", "1024,8192,1024")],
    ids=["dgrad", "fwd"],
)
def test_a_split_along_k_is_exact(mode, shape):
    _needs(8)
    # GEMMs of 1024x1024 over 12,288 (dgrad) or 8,192 (fwd) K: 32 narrow tiles
    # for 256 CUs, each split in 8 or 5 parts (the reference splits whole tiles
    # the same way: the same arithmetic per element).
    ranks = _spawn(8, AG_MODE=mode, AG_SHAPE=shape, AG_CHUNKS=2)
    assert _exact(ranks), ranks


def test_a_stream_k_tail_is_exact():
    _needs(8)
    # 8192x5120 over 16,384 K: 640 whole tiles for 256 CUs, the 128 left after
    # two full waves split in two along K (tile.tail_splits), each part gated
    # on its tile's rows.
    ranks = _spawn(8, AG_MODE="dgrad", AG_SHAPE="8192,5120,16384", AG_CHUNKS=2)
    assert _exact(ranks), ranks


@pytest.mark.parametrize(
    "mode,shape,chunks",
    [
        ("dgrad", "2048,2048,2048", 1),
        ("dgrad", "2000,2048,2048", 2),
        ("fwd", "2048,2048,3072", 1),
    ],
    ids=["dgrad", "dgrad-partial-M", "fwd"],
)
def test_narrow_tiles_are_exact(mode, shape, chunks):
    _needs(8)
    # The 1B's grids: 64 or 96 whole tiles for 256 CUs, so the GEMM takes
    # 256x128 tiles (tile.narrow), each gated on its own rows (dgrad).
    ranks = _spawn(8, AG_MODE=mode, AG_SHAPE=shape, AG_CHUNKS=chunks)
    assert _exact(ranks), ranks
