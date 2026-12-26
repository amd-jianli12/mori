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
"""Precompiling Gluon kernels into MORI's JIT cache.

A Gluon kernel that an XLA FFI handler launches must exist as a code object
before the program runs: the C++ side only loads it. :func:`compile_kernel`
compiles one variant of a Gluon JIT function and stores, under
``<MORI_JIT_CACHE_DIR>/gluon/<arch>/<key>/``, the code object and a manifest of
what a launcher needs: the kernel symbol, the runtime arguments in launch
order, shared memory, warps, the warp size, and the sizes of the two hidden
scratch arguments Triton's HIP launcher appends after the kernel's own.

The variant is fixed by an explicit signature, not by the argument values as in
Triton's JIT: pointers are assumed 16-byte aligned (as Triton and jax-triton
assume for arrays) and no scalar is specialized, so a launch must not rely on
a scalar being 1 or divisible by 16.
"""

import dataclasses
import functools
import hashlib
import json
import os
from pathlib import Path

from mori.jit.cache import get_cache_root

MANIFEST_VERSION = 1


@dataclasses.dataclass(frozen=True)
class KernelArtifact:
    """A precompiled kernel: its code object, its manifest and, when compiled in
    this process rather than found in the cache, Triton's CompiledKernel."""

    code_object: Path
    manifest: dict
    compiled: object = None


def _signature(fn, signature: dict, constexprs: dict) -> dict:
    """Every parameter of ``fn`` in order: its type, or ``constexpr``."""
    out = {}
    for param in fn.params:
        name = param.name
        if name in constexprs:
            out[name] = "constexpr"
        elif name in signature:
            out[name] = signature[name]
        else:
            raise ValueError(
                f"{fn.__name__}: parameter {name!r} has no type in signature and no "
                "constexpr value"
            )
    extra = set(signature) - set(out)
    if extra:
        raise ValueError(f"{fn.__name__}: no parameters {sorted(extra)}")
    return out


@functools.cache
def _digest(path: str, mtime_ns: int, size: int) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _libs(extern_libs: dict | None) -> list:
    """A launch's extern libraries by content, so a variant's key does not
    depend on where a library lies and changes when the library does."""
    out = []
    for name, path in sorted((extern_libs or {}).items()):
        st = os.stat(path)
        out.append((name, _digest(str(path), st.st_mtime_ns, st.st_size)))
    return out


def _key(
    fn, full_signature, constexprs, num_warps, arch, warp_size, extern_libs, options
):
    import triton

    text = json.dumps(
        [
            fn.cache_key,
            full_signature,
            sorted((k, repr(v)) for k, v in constexprs.items()),
            num_warps,
            arch,
            warp_size,
            triton.__version__,
            _libs(extern_libs),
            sorted((k, repr(v)) for k, v in options.items()),
        ]
    )
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def compile_kernel(
    fn,
    *,
    signature: dict,
    constexprs: dict | None = None,
    num_warps: int = 4,
    arch: str = "gfx950",
    warp_size: int = 64,
    extern_libs: dict | None = None,
    options: dict | None = None,
    name: str | None = None,
    launchable: bool = False,
) -> KernelArtifact:
    """Compile ``fn`` (a ``@gluon.jit`` function) for one variant, or find it in
    the cache.

    ``signature`` maps each runtime parameter to its Triton type (``"*bf16"``,
    ``"i32"``, ...); ``constexprs`` maps each constexpr parameter to its value;
    ``extern_libs`` is a launch's ``{name: bitcode path}``, as
    ``mori.ir.gluon.cco.get_extern_libs()`` returns; ``options`` are further
    Triton backend options (``{"schedule_hint": "mfma-schedule"}``).
    ``launchable`` also returns Triton's CompiledKernel when the variant is
    already in the cache (Triton's own cache makes that cheap), for callers
    that launch it from Python rather than through an FFI target.
    """
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.experimental.gluon._runtime import GluonASTSource

    constexprs = dict(constexprs or {})
    options = dict(options or {})
    full = _signature(fn, signature, constexprs)
    key = _key(fn, full, constexprs, num_warps, arch, warp_size, extern_libs, options)
    name = name or fn.__name__
    out = get_cache_root() / "gluon" / arch / key
    code_object, manifest_path = out / f"{name}.hsaco", out / f"{name}.json"
    if code_object.exists() and manifest_path.exists() and not launchable:
        return KernelArtifact(code_object, json.loads(manifest_path.read_text()))

    params = [p.name for p in fn.params]
    attrs = {
        (i,): [["tt.divisibility", 16]]
        for i, p in enumerate(params)
        if full[p].startswith("*")
    }
    backend = {**options, "num_warps": num_warps}
    if extern_libs:
        backend["extern_libs"] = tuple(extern_libs.items())
    compiled = triton.compile(
        GluonASTSource(fn, full, constexprs, attrs),
        target=GPUTarget("hip", arch, warp_size),
        options=backend,
    )
    md = compiled.metadata
    manifest = {
        "version": MANIFEST_VERSION,
        "name": name,
        "symbol": md.name,
        "arch": arch,
        "warp_size": md.warp_size,
        "num_warps": md.num_warps,
        "shared": md.shared,
        "args": [
            {"name": p, "type": full[p]} for p in params if full[p] != "constexpr"
        ],
        "constexprs": {k: repr(v) for k, v in constexprs.items()},
        "options": {k: repr(v) for k, v in options.items()},
        "global_scratch_size": md.global_scratch_size,
        "global_scratch_align": md.global_scratch_align,
        "profile_scratch_size": md.profile_scratch_size,
        "profile_scratch_align": md.profile_scratch_align,
        "triton_version": triton.__version__,
    }
    out.mkdir(parents=True, exist_ok=True)
    # Write then rename, so a concurrent reader never sees half a file.
    for path, data in (
        (code_object, compiled.asm["hsaco"]),
        (manifest_path, json.dumps(manifest, indent=1, sort_keys=True).encode()),
    ):
        tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
        tmp.write_bytes(data)
        tmp.replace(path)
    return KernelArtifact(code_object, manifest, compiled)
