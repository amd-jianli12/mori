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
"""Shipped code objects (mori.ops._gluon_gemm.store): a stored variant loads
without compiling, a store of other sources is not used, MORI_DISABLE_JIT
refuses a missing variant, and the support matrix covers the XLA pass's calls."""

from pathlib import Path

import pytest

from mori.ops._gluon_gemm import specs, store, support

SPEC = specs.rs_done(2048, 3072, 8)[0]  # the drain: quick to compile


@pytest.fixture
def fresh(monkeypatch):
    store.load.cache_clear()
    yield monkeypatch
    store.load.cache_clear()


@pytest.fixture(scope="module")
def shipped(tmp_path_factory):
    pytest.importorskip("triton.experimental.gluon")
    out = tmp_path_factory.mktemp("aot")
    store.ship([SPEC], out, jobs=1)
    return out


def _no_compile(*_):
    raise AssertionError("compiled")


def test_a_shipped_variant_loads_without_compiling(shipped, fresh):
    fresh.setenv("MORI_GLUON_AOT_DIR", str(shipped))
    fresh.setattr(store, "_compile", _no_compile)
    art = store.load(SPEC)
    assert shipped in art.code_object.parents
    assert art.manifest["name"] == "drain"
    assert art.code_object.read_bytes()[:4] == b"\x7fELF"


def test_a_store_of_other_sources_is_not_used(shipped, fresh):
    fresh.setenv("MORI_GLUON_AOT_DIR", str(shipped))
    fresh.setattr(store, "sources_key", lambda arch: "other-sources")
    fresh.setattr(store, "_compile", lambda *_: "compiled")
    assert store.load(SPEC) == "compiled"


def test_without_jit_a_missing_variant_fails(tmp_path, fresh):
    fresh.setenv("MORI_GLUON_AOT_DIR", str(tmp_path))
    fresh.setenv("MORI_DISABLE_JIT", "1")
    fresh.setattr(store, "_compile", _no_compile)
    with pytest.raises(FileNotFoundError, match="mori.ops._gluon_gemm.gemm_rs:drain"):
        store.load(SPEC)


RESOLVE_WITHOUT_TRITON = """
import json, sys
import mori.jax.fused as fused

class Workspace:
    uncached = True

class State:
    workspace = Workspace()

fused._state = lambda: State()
region = dict(world=8, slot=0, data_offset=0, workspace=1 << 30)
gather = dict(region, queue=1, chunks=1)
calls = [
    ("gather_start", dict(gather, n=5504, k=2048)),
    ("gather_start", dict(gather, n=5504, k=2048, when=1)),
    ("matmul_gathered", dict(gather, m=2048, n=2048, k=5504)),
    ("matmul_gathered_t", dict(gather, m=2048, n=5504, k=2048)),
    ("rs_start", dict(region, m=5504, n=2048, k=2048, walk=0, region_bytes=1 << 40)),
    ("rs_done", dict(region, m=5504, n=2048, after=0)),
]
objects = []
for op, params in calls:
    attrs = fused.resolve(op, params)
    objects += [str(attrs[f"k{i}_code_object"]) for i in range(int(attrs["kernels"]))]
triton = [m for m in sys.modules if m.split(".")[0] == "triton"]
print("RESULT " + json.dumps({"objects": objects, "triton": triton}))
"""


def test_the_runtime_needs_no_triton(tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("triton.experimental.gluon")
    import json
    import os
    import subprocess
    import sys

    weights = ((5504, 2048),)  # the 1B's down projection
    out = tmp_path / "aot"
    store.ship(support.specs_for(weights, 2048, 8), out, jobs=4)
    fake = tmp_path / "no-triton" / "triton"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text('raise ImportError("Triton is not installed")\n')
    env = dict(os.environ, MORI_GLUON_AOT_DIR=str(out), MORI_DISABLE_JIT="1")
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(fake.parent), env.get("PYTHONPATH")) if p
    )
    run = subprocess.run(
        [sys.executable, "-c", RESOLVE_WITHOUT_TRITON],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    (line,) = [ln for ln in run.stdout.splitlines() if ln.startswith("RESULT ")]
    result = json.loads(line.removeprefix("RESULT "))
    assert result["triton"] == []
    assert len(result["objects"]) == 12  # 2 x 2 gather starts, 2 x 2 consumers, 1 + 3
    assert all(Path(o).is_relative_to(out) for o in result["objects"])


@pytest.mark.parametrize("model,tokens", [("1b", 2048), ("70b", 2048)])
def test_the_matrix_covers_the_pass_calls(model, tokens, monkeypatch):
    pytest.importorskip("jax")
    from mori.jax import fused
    from mori.ops._gluon_gemm.compile import KernelArtifact

    loaded = []

    def record(spec):
        loaded.append(spec)
        manifest = {
            "name": spec.name,
            "symbol": spec.name,
            "num_warps": spec.num_warps,
            "warp_size": 64,
            "shared": 0,
            "args": [{"name": n, "type": t} for n, t in spec.signature],
            "global_scratch_size": 0,
            "global_scratch_align": 1,
            "profile_scratch_size": 0,
            "profile_scratch_align": 1,
        }
        return KernelArtifact(Path(f"/shipped/{spec.name}.hsaco"), manifest)

    class Workspace:
        uncached = True

    class State:
        workspace = Workspace()

    for f in (fused._start, fused._done, fused._gather_start):
        f.cache_clear()
    fused._gathered_matmul.cache_clear()
    fused._gathered_matmul_fwd.cache_clear()
    monkeypatch.setattr(fused, "load", record)
    monkeypatch.setattr(fused, "_state", lambda: State())
    region = dict(world=8, slot=0, data_offset=0, workspace=1 << 30)
    for rows, cols in support.MODELS[model]:
        gather = dict(region, queue=1, chunks=1)
        fused.resolve("gather_start", dict(gather, n=rows, k=cols))
        fused.resolve("gather_start", dict(gather, n=rows, k=cols, when=1))
        fused.resolve("matmul_gathered", dict(gather, m=tokens, n=cols, k=rows))
        fused.resolve("matmul_gathered_t", dict(gather, m=tokens, n=rows, k=cols))
        rs = dict(region, m=rows, n=cols)
        fused.resolve("rs_start", dict(rs, k=tokens, walk=0, region_bytes=1 << 40))
        fused.resolve("rs_done", dict(rs, after=0))
    for f in (fused._start, fused._done, fused._gather_start):
        f.cache_clear()
    fused._gathered_matmul.cache_clear()
    fused._gathered_matmul_fwd.cache_clear()
    assert loaded
    assert set(loaded) <= set(support.specs_for(support.MODELS[model], tokens, 8))
