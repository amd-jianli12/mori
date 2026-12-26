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
"""Code objects for kernel specs (:mod:`mori.ops._gluon_gemm.specs`): shipped
with the build, else compiled into MORI's JIT cache.

:func:`load` looks in a store made ahead of time, ``MORI_GLUON_AOT_DIR`` then
``<package>/aot``, under ``<arch>/<sources>/<variant>/``: ``<sources>``
fingerprints what the code objects are made of (:func:`sources_key`: the
kernels' and bindings' sources and the CCO device library's build key),
``<variant>`` the spec (:func:`variant`). A store of other sources has no such
directory and is never used: a code object built against another device
library corrupts memory rather than fails. On a miss it compiles into the JIT
cache, which needs Triton, unless ``MORI_DISABLE_JIT`` is set. :func:`ship`
makes a store (``python -m mori.ops._gluon_gemm.aot`` for the support matrix).
"""

import functools
import hashlib
import importlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from mori.ops._gluon_gemm.specs import KernelSpec

_AOT_ENV = "MORI_GLUON_AOT_DIR"
_PACKAGE = Path(__file__).resolve().parent
_MORI = _PACKAGE.parent.parent
#: What a code object is made of besides Triton and its LLVM: the kernels'
#: modules, the Gluon bindings of the CCO device API and the hooks' signatures.
_SOURCES = (
    *(
        f"ops/_gluon_gemm/{m}.py"
        for m in (
            "tile",
            "gemm_rs",
            "ag_gemm",
            "geometry",
            "gemm_rs_layout",
            "ag_gemm_layout",
            "specs",
            "compile",
        )
    ),
    "ir/gluon",
    "cco/device/ops.py",
    "cco/device/fusion_abi.py",
)


def default_dir() -> Path:
    """Where ``python -m mori.ops._gluon_gemm.aot`` writes by default."""
    return _PACKAGE / "aot"


def _roots() -> list:
    env = os.environ.get(_AOT_ENV)
    return [Path(env)] if env else [default_dir()]


@functools.cache
def sources_key(arch: str) -> str:
    """The fingerprint of the installed sources a store must be built from."""
    from mori.cco.device import bitcode
    from mori.jit.config import get_mori_source_root

    h = hashlib.sha256()
    for source in _SOURCES:
        path = _MORI / source
        files = sorted(path.rglob("*.py")) if path.is_dir() else [path]
        for f in files:
            h.update(str(f.relative_to(_MORI)).encode())
            h.update(f.read_bytes())
    root = get_mori_source_root()
    h.update(
        (bitcode.build_dir(Path("."), arch, root).name if root else "none").encode()
    )
    return h.hexdigest()[:16]


def variant(spec: KernelSpec, arch: str, warp_size: int = 64) -> str:
    """The directory name of ``spec``'s code object for ``arch``."""
    text = json.dumps(
        [
            spec.fn,
            [list(p) for p in spec.signature],
            [(k, repr(v)) for k, v in spec.constexprs],
            spec.num_warps,
            [(k, repr(v)) for k, v in spec.options],
            arch,
            warp_size,
        ]
    )
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _shipped(spec: KernelSpec, arch: str, warp_size: int):
    from mori.ops._gluon_gemm.compile import KernelArtifact

    where = Path(arch) / sources_key(arch) / variant(spec, arch, warp_size)
    for root in _roots():
        code_object = root / where / f"{spec.name}.hsaco"
        manifest = root / where / f"{spec.name}.json"
        if code_object.is_file() and manifest.is_file():
            return KernelArtifact(code_object, json.loads(manifest.read_text()))
    return None


def _kernel(fn: str):
    module, name = fn.split(":")
    return getattr(importlib.import_module(module), name)


def _compile(spec: KernelSpec, arch: str, warp_size: int):
    from mori.ir.gluon import cco as gcco
    from mori.ops._gluon_gemm.compile import compile_kernel

    return compile_kernel(
        _kernel(spec.fn),
        signature=dict(spec.signature),
        constexprs=dict(spec.constexprs),
        num_warps=spec.num_warps,
        arch=arch,
        warp_size=warp_size,
        extern_libs=gcco.get_extern_libs(),
        options=dict(spec.options),
    )


@functools.cache
def load(spec: KernelSpec, arch: str = "gfx950", warp_size: int = 64):
    """The code object and manifest of ``spec``'s variant (a KernelArtifact):
    shipped, else compiled."""
    found = _shipped(spec, arch, warp_size)
    if found is not None:
        return found
    if os.environ.get("MORI_DISABLE_JIT", "").lower() in ("1", "true", "on"):
        raise FileNotFoundError(
            f"no shipped code object for {spec.fn} {dict(spec.constexprs)} on {arch} "
            f"in {[str(r) for r in _roots()]}, and MORI_DISABLE_JIT is set: build "
            "it with python -m mori.ops._gluon_gemm.aot"
        )
    return _compile(spec, arch, warp_size)


def _ship_one(spec: KernelSpec, arch: str, warp_size: int, dest: str):
    art = _compile(spec, arch, warp_size)
    out = Path(dest) / variant(spec, arch, warp_size)
    out.mkdir(parents=True, exist_ok=True)
    for src in (art.code_object, art.code_object.with_suffix(".json")):
        tmp = out / f"{src.name}.tmp{os.getpid()}"
        tmp.write_bytes(src.read_bytes())
        tmp.replace(out / src.name)
    return spec.fn


def ship(specs, out: Path, arch: str = "gfx950", warp_size: int = 64, jobs=None):
    """Compiles ``specs`` into a store at ``out`` (one directory per variant,
    kept if already there) for the installed sources; returns the store's
    directory for them. Compiles in ``jobs`` processes."""
    dest = Path(out) / arch / sources_key(arch)
    todo = [
        s
        for s in dict.fromkeys(specs)
        if not (dest / variant(s, arch, warp_size) / f"{s.name}.json").is_file()
    ]
    if todo:
        with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
            for f in [
                pool.submit(_ship_one, s, arch, warp_size, str(dest)) for s in todo
            ]:
                f.result()
    return dest
