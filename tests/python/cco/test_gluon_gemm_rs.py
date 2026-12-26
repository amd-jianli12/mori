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
"""The Gluon GEMM + reduce-scatter (mori.ops._gluon_gemm.gemm_rs), one torchrun
spawn of gluon_gemm_rs_worker.py per case: bit-exact against the split path on
bands that are and are not whole tiles, on narrow tiles (the small shapes) and
whole ones, and a negative control that has to corrupt without the closing
barrier."""

import json
import os
import sys
import time
from pathlib import Path

import pytest
import torch

from . import kfd_settle

WORKER = Path(__file__).with_name("gluon_gemm_rs_worker.py")
_SETTLE_SECONDS = 15
_QUEUE_EXHAUSTED = "anvil.cpp"


def _spawn(world, last=False, worker=WORKER, **env_extra):
    env = os.environ.copy()
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    env.update({k: str(v) for k, v in env_extra.items()})
    result = kfd_settle.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={world}",
            str(worker),
        ],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    out = result.stdout + result.stderr
    if result.returncode != 0 and _QUEUE_EXHAUSTED in out and not last:
        time.sleep(_SETTLE_SECONDS * 3)
        return _spawn(world, last=True, worker=worker, **env_extra)
    assert result.returncode == 0, out[-8000:]
    (line,) = [ln for ln in out.splitlines() if ln.startswith("RESULT_JSON ")]
    return json.loads(line.removeprefix("RESULT_JSON "))["ranks"]


def _needs(world):
    if torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} GPUs")
    pytest.importorskip("triton.experimental.gluon")


@pytest.mark.parametrize("m,world", [(13696, 8), (5120, 8), (1600, 8), (4096, 4)])
def test_walk_takes_every_row_once_peers_first(m, world):
    pytest.importorskip("triton.experimental.gluon")
    from mori.ops._gluon_gemm import gemm_rs

    lay = gemm_rs.Layout(m, 512, world)
    for rank in range(world):
        walk = lay.walk(rank)
        assert sorted(walk) == list(range(lay.m_tiles))
        first_peer = (rank + 1) % world
        assert walk[0] == first_peer * lay.slice_rows // 256


@pytest.mark.parametrize(
    "m,n,narrow,workers,n_blocks",
    [
        (1600, 512, True, 28, 4),
        (11264, 640, False, 132, 3),
        (4352, 4096, False, 256, 16),
    ],
)
def test_narrow_tiles_on_grids_that_leave_cus_idle(m, n, narrow, workers, n_blocks):
    pytest.importorskip("triton.experimental.gluon")
    from mori.ops._gluon_gemm import gemm_rs

    lay = gemm_rs.Layout(m, n, 8)
    assert (lay.narrow(), lay.workers(), lay.n_blocks()) == (narrow, workers, n_blocks)


@pytest.mark.parametrize("world", [2, 4, 8])
def test_bands_that_are_not_whole_tiles_are_exact(world):
    _needs(world)
    ranks = _spawn(world, RS_SHAPE=f"{200 * world},512,1024")
    assert all(r["uncached"] for r in ranks)
    for r in ranks:
        assert [c["exact"] for c in r["calls"]] == [True] * 3, r


def test_bands_of_whole_tiles_are_exact():
    _needs(8)
    ranks = _spawn(8, RS_SHAPE="4096,512,1024")
    for r in ranks:
        assert [c["exact"] for c in r["calls"]] == [True] * 3, r


def test_shapes_share_one_window():
    _needs(8)
    ranks = _spawn(8, RS_SHAPE="1600,512,1024;4096,512,1024;1600,768,512", RS_CALLS=6)
    for r in ranks:
        assert [c["exact"] for c in r["calls"]] == [True] * 6, r


def test_stream_k_tail_posts_its_tiles_exactly():
    _needs(8)
    # In the core's order: 17 x 16 = 272 tiles, 16 left after a full wave and
    # split in 2 along K, bands of 544 rows; the other shape has no tail, and
    # the tail's counters must be back at zero for its next call.
    ranks = _spawn(8, RS_SHAPE="4352,4096,3072;1600,512,1024", RS_CALLS=4, RS_WALK=0)
    for r in ranks:
        assert [c["exact"] for c in r["calls"]] == [True] * 4, r


@pytest.mark.parametrize("walk", [1, 0], ids=["chunk-major", "core-order"])
def test_a_half_last_n_tile_is_exact(walk):
    _needs(8)
    # N = 640: two tiles and a half (the 13B gate and up projections' 13,696 at
    # small scale), on 44 x 3 whole tiles (fewer would take narrow ones, five
    # along N); bands of 1,408 rows. The Stream-K tail stays off.
    ranks = _spawn(8, RS_SHAPE="11264,640,1024", RS_WALK=walk)
    assert all(c["exact"] for r in ranks for c in r["calls"]), ranks


def test_without_the_closing_barrier_a_held_rank_reads_refilled_slots():
    _needs(8)
    held = _spawn(8, RS_SHAPE="1600,512,1024", RS_HOLD_RANK=3)
    assert all(c["exact"] for r in held for c in r["calls"]), held
    broken = _spawn(8, RS_SHAPE="1600,512,1024", RS_HOLD_RANK=3, RS_NO_BARRIER=1)
    assert not all(c["exact"] for c in broken[3]["calls"]), broken[3]
