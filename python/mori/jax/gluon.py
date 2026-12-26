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
"""Launching precompiled Gluon kernels from JAX through XLA FFI.

:func:`call` launches a kernel that ``mori.ops._gluon_gemm.compile`` compiled
ahead of time. The FFI target ``mori_gluon_call`` loads the code object once
per device and launches it on XLA's stream; the kernel's arguments must be the
operand pointers, the result pointers and the 32-bit scalars, in that order.
With ``cco=True`` the target is ``mori_gluon_cco_call``, which passes first the
DevComm and workspace window that ``mori.jax.cco.init`` set up for the device.
:func:`chain` launches several kernels in order in one custom call
(``mori_gluon_cco_chain``), each with its own argument recipe (:class:`Step`).
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np

TARGET = "mori_gluon_call"
CCO_TARGET = "mori_gluon_cco_call"
CHAIN_TARGET = "mori_gluon_cco_chain"
#: A step argument ``(SCRATCH, bytes)``: scratch XLA allocates for the launch.
SCRATCH = "scratch"
#: A step argument ``(I64, value)``: a 64-bit integer argument.
I64 = "i64"

DEV_COMM = "dev_comm"
WINDOW = "window"

_POINTER_TYPES = {
    "*bf16": jnp.bfloat16,
    "*fp16": jnp.float16,
    "*fp32": jnp.float32,
    "*i32": jnp.int32,
}


def _check(manifest, operands, results, scalars, cco):
    args = manifest["args"]
    kinds = [a["type"] for a in args]
    n_cco = 2 if cco else 0
    n_ptr = len(operands) + len(results)
    if (
        len(args) != n_cco + n_ptr + len(scalars)
        or any(t not in ("u64", "i64") for t in kinds[:n_cco])
        or any(t != "i32" for t in kinds[n_cco + n_ptr :])
    ):
        handles = "the DevComm and window handles (64-bit), then " if cco else ""
        raise ValueError(
            f"{manifest['name']} takes {kinds}; {CCO_TARGET if cco else TARGET} "
            f"passes {handles}{len(operands)} operand and {len(results)} result "
            f"pointers, then {len(scalars)} i32 scalars"
        )
    for arg, x in zip(args[n_cco:], list(operands) + list(results)):
        want = _POINTER_TYPES.get(arg["type"])
        if want is None or jnp.dtype(x.dtype) != jnp.dtype(want):
            raise ValueError(
                f"{manifest['name']}: {arg['name']} is {arg['type']}, got {x.dtype}"
            )


def call(
    artifact,
    grid,
    *operands,
    out_shape,
    scalars=(),
    cco: bool = False,
    has_side_effect: bool = False,
):
    """Launch ``artifact`` (a ``KernelArtifact``) on ``grid`` blocks.

    ``out_shape`` is a ``jax.ShapeDtypeStruct`` or a sequence of them, as for
    ``jax.ffi.ffi_call``; ``scalars`` are the kernel's trailing i32 arguments.
    ``cco`` passes the device's CCO handles first (see ``mori.jax.cco``);
    ``has_side_effect`` keeps a call whose results are unused, or that has
    none, such as one that only writes peers' windows.
    """
    m = artifact.manifest
    results = list(out_shape) if isinstance(out_shape, (list, tuple)) else [out_shape]
    _check(m, operands, results, scalars, cco)
    grid = tuple(grid) if isinstance(grid, (list, tuple)) else (grid,)
    grid = grid + (1,) * (3 - len(grid))
    target = CCO_TARGET if cco else TARGET
    return jax.ffi.ffi_call(target, out_shape, has_side_effect=has_side_effect)(
        *operands,
        code_object=str(artifact.code_object),
        symbol=m["symbol"],
        num_warps=np.int32(m["num_warps"]),
        warp_size=np.int32(m["warp_size"]),
        shared=np.int32(m["shared"]),
        grid=np.asarray(grid, np.int64),
        scalars=np.asarray(scalars, np.int32),
        global_scratch_size=np.int64(m["global_scratch_size"]),
        global_scratch_align=np.int64(m["global_scratch_align"]),
        profile_scratch_size=np.int64(m["profile_scratch_size"]),
        profile_scratch_align=np.int64(m["profile_scratch_align"]),
    )


@functools.cache
def plain_gemm_artifact(a_km: bool = False, b_nk: bool = False):
    """The plain Gluon GEMM, BF16, for one pair of operand layouts."""
    from mori.ops._gluon_gemm import plain
    from mori.ops._gluon_gemm.compile import compile_kernel

    signature = dict.fromkeys(("a_ptr", "b_ptr", "c_ptr"), "*bf16")
    signature.update(dict.fromkeys(("M", "N", "K", "lda", "ldb", "ldc"), "i32"))
    return compile_kernel(
        plain.plain_gemm,
        signature=signature,
        constexprs=dict(
            A_KM=a_km,
            B_NK=b_nk,
            BLOCK_M=plain.BLOCK_M,
            BLOCK_N=plain.BLOCK_N,
            BLOCK_K=plain.BLOCK_K,
        ),
        num_warps=plain.NUM_WARPS,
    )


def plain_matmul(a, b, *, a_km: bool = False, b_nk: bool = False):
    """C = A @ B with the plain Gluon GEMM, in BF16.

    ``a`` is stored [M, K], or [K, M] with ``a_km``; ``b`` is stored [K, N], or
    [N, K] with ``b_nk``. Returns C as [M, N].
    """
    from mori.ops._gluon_gemm import plain

    M, K = a.shape[::-1] if a_km else a.shape
    N = b.shape[0] if b_nk else b.shape[1]
    if (b.shape[1] if b_nk else b.shape[0]) != K:
        raise ValueError(f"contracting dimensions differ: {a.shape} and {b.shape}")
    return call(
        plain_gemm_artifact(a_km, b_nk),
        plain.grid(M, N),
        a,
        b,
        out_shape=jax.ShapeDtypeStruct((M, N), jnp.bfloat16),
        scalars=(M, N, K, a.shape[1], b.shape[1], N),
    )


@dataclasses.dataclass(frozen=True)
class Step:
    """One kernel of a :func:`chain`.

    ``args`` are the kernel's runtime arguments before its i32 ``scalars``, in
    order, each ``DEV_COMM``, ``WINDOW`` (the handle), ``("window", offset)``
    (the window's local address plus ``offset``, a pointer), ``("scratch",
    bytes)`` (scratch XLA allocates for the launch), ``("i64", value)`` (a
    64-bit integer argument) or an int ``b``, the chain's buffer ``b`` (its
    operands, then its results).
    """

    artifact: object
    grid: object
    args: tuple
    scalars: tuple = ()


def _recipe(step, n_buffers):
    codes, offsets = [], []
    for a in step.args:
        if a == DEV_COMM:
            codes.append(0)
        elif a == WINDOW:
            codes.append(1)
        elif isinstance(a, tuple) and a[0] == WINDOW:
            codes.append(2)
            offsets.append(a[1])
        elif isinstance(a, tuple) and a[0] == SCRATCH:
            codes.append(-1)
            offsets.append(a[1])
        elif isinstance(a, tuple) and a[0] == I64:
            codes.append(-2)
            offsets.append(a[1])
        elif isinstance(a, int) and 0 <= a < n_buffers:
            codes.append(3 + a)
        else:
            raise ValueError(f"{step.artifact.manifest['name']}: bad argument {a!r}")
    m = step.artifact.manifest
    want = len(step.args) + len(step.scalars)
    if len(m["args"]) != want or any(
        a["type"] != "i32" for a in m["args"][len(step.args) :]
    ):
        raise ValueError(
            f"{m['name']} takes {[a['type'] for a in m['args']]}; the step passes "
            f"{len(step.args)} arguments and {len(step.scalars)} i32 scalars"
        )
    return codes, offsets


def chain(steps, *operands, out_shape, has_side_effect=False):
    """Launch ``steps`` in order on XLA's stream, in one custom call.

    ``out_shape`` is as for ``jax.ffi.ffi_call``; buffers are numbered
    operands first, then results.
    """
    results = list(out_shape) if isinstance(out_shape, (list, tuple)) else [out_shape]
    attrs = chain_attrs(steps, len(operands) + len(results))
    return jax.ffi.ffi_call(CHAIN_TARGET, out_shape, has_side_effect=has_side_effect)(
        *operands, **attrs
    )


def chain_attrs(steps, n_buffers: int) -> dict:
    """The attributes of a ``mori_gluon_cco_chain`` call launching ``steps``
    on ``n_buffers`` buffers (operands, then results)."""
    attrs = {"kernels": np.int32(len(steps))}
    for i, step in enumerate(steps):
        codes, offsets = _recipe(step, n_buffers)
        m = step.artifact.manifest
        grid = (
            tuple(step.grid) if isinstance(step.grid, (list, tuple)) else (step.grid,)
        )
        k = f"k{i}_"
        attrs.update(
            {
                k + "code_object": str(step.artifact.code_object),
                k + "symbol": m["symbol"],
                k + "num_warps": np.int32(m["num_warps"]),
                k + "warp_size": np.int32(m["warp_size"]),
                k + "shared": np.int32(m["shared"]),
                k + "grid": np.asarray(grid + (1,) * (3 - len(grid)), np.int64),
                k + "scalars": np.asarray(step.scalars, np.int32),
                k + "recipe": np.asarray(codes, np.int32),
                k + "offsets": np.asarray(offsets, np.int64),
                k + "global_scratch_size": np.int64(m["global_scratch_size"]),
                k + "global_scratch_align": np.int64(m["global_scratch_align"]),
                k + "profile_scratch_size": np.int64(m["profile_scratch_size"]),
                k + "profile_scratch_align": np.int64(m["profile_scratch_align"]),
            }
        )
    return attrs
