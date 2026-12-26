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
"""The kernels the fused operators launch, one spec per variant: what a
launcher compiles or finds shipped (:func:`mori.ops._gluon_gemm.store.load`)
and what a build ships. A spec names its kernel as ``module:function`` and
depends only on the operator's shape and options, not on where its region
lies (the kernels take their window offsets as arguments), so one spec serves
every call site of a shape. Free of Triton.
"""

import dataclasses

from mori.ops._gluon_gemm import ag_gemm_layout, gemm_rs_layout, geometry

_AG = "mori.ops._gluon_gemm.ag_gemm"
_RS = "mori.ops._gluon_gemm.gemm_rs"
_HANDLES = (("dev_comm", "u64"), ("win", "u64"))


@dataclasses.dataclass(frozen=True)
class KernelSpec:
    """One variant of a Gluon kernel that links MORI's CCO device library:
    ``fn`` is ``module:function``; ``signature`` its runtime parameters'
    types and ``constexprs`` its constants, as ``(name, value)`` pairs
    (constants sorted); ``options`` further Triton backend options."""

    fn: str
    signature: tuple
    constexprs: tuple
    num_warps: int
    options: tuple = ()

    @staticmethod
    def of(fn: str, signature, constexprs: dict, num_warps: int, options=None):
        return KernelSpec(
            fn,
            tuple(signature),
            tuple(sorted(constexprs.items())),
            num_warps,
            tuple(sorted((options or {}).items())),
        )

    @property
    def name(self) -> str:
        return self.fn.rsplit(":", 1)[1]


def _gemm(fn, signature, constexprs):
    return KernelSpec.of(
        fn, signature, constexprs, geometry.NUM_WARPS, geometry.COMPILE_OPTIONS
    )


def rs_start(m: int, n: int, k: int, world: int, walk: int, uncached: bool):
    """The weight gradient's start: the GEMM of ``X[K, M]^T @ dY[K, N]`` that
    posts its bands (gemm_rs.gemm; the chunk counters relaxed in an uncached
    window, acquire-release in a cached one)."""
    lay = gemm_rs_layout.Layout(m, n, world)
    sk = int(walk == 0)
    return _gemm(
        f"{_RS}:gemm",
        _HANDLES
        + (
            ("x_ptr", "*bf16"),
            ("dy_ptr", "*bf16"),
            ("c_ptr", "*bf16"),
            ("walk_ptr", "*i32"),
            ("ws_ptr", "*fp32"),
            ("ctr_ptr", "*i32"),
            ("slot_off", "i64"),
            ("data_off", "i64"),
        ),
        lay.gemm_constexprs(k, walk=walk, sk=sk, ctr_order=0 if uncached else 3),
    )


def rs_done(m: int, n: int, world: int):
    """The weight gradient's done half: drain, reduce, barrier."""
    lay = gemm_rs_layout.Layout(m, n, world)
    flags = _HANDLES + (("slot_off", "i64"),)
    return (
        KernelSpec.of(f"{_RS}:drain", flags, lay.flags_constexprs(), 1),
        KernelSpec.of(
            f"{_RS}:reduce",
            _HANDLES + (("out_ptr", "*bf16"), ("data_off", "i64")),
            lay.reduce_constexprs(),
            4,
        ),
        KernelSpec.of(f"{_RS}:barrier", flags, lay.flags_constexprs(), 1),
    )


def gather_start(n: int, k: int, world: int, chunks: int, queue: int, when: bool):
    """A gather's start of an ``[N, K]`` weight: the shard copy and the post,
    both skipped on a zero predicate if ``when``."""
    lay = ag_gemm_layout.Layout(n, k, world, chunks=chunks, queue=queue)
    pred = (("when_ptr", "*i32"),) if when else ()
    suffix = "_when" if when else ""
    return (
        KernelSpec.of(
            f"{_AG}:copy_shard{suffix}",
            _HANDLES
            + (("w_ptr", "*bf16"), ("gathered_ptr", "*bf16"))
            + pred
            + (("slot_off", "i64"),),
            lay.copy_constexprs(),
            4,
        ),
        KernelSpec.of(
            f"{_AG}:post{suffix}",
            _HANDLES + pred + (("data_off", "i64"),),
            lay.post_constexprs(),
            1,
        ),
    )


def gathered_matmul(
    m: int, n: int, k: int, world: int, chunks: int, queue: int, fwd: bool
):
    """A gather's consumer: the gated GEMM and the call's close. The data
    gradient (``fwd`` False) is ``dY[M, K] @ W[N, K]^T``, the forward
    ``X[M, K] @ W[K, N]`` with W's K rows gathered."""
    rows, cols = (k, n) if fwd else (n, k)
    lay = ag_gemm_layout.Layout(rows, cols, world, chunks=chunks, queue=queue)
    gemm = _gemm(
        f"{_AG}:{'gemm_fwd' if fwd else 'gemm_dgrad'}",
        _HANDLES
        + (
            ("x_ptr" if fwd else "dy_ptr", "*bf16"),
            ("w_ptr", "*bf16"),
            ("c_ptr", "*bf16"),
            ("ws_ptr", "*fp32"),
            ("slot_off", "i64"),
            ("data_off", "i64"),
        ),
        (lay.fwd_constexprs if fwd else lay.gemm_constexprs)(m, post=0),
    )
    close = KernelSpec.of(
        f"{_AG}:close", _HANDLES + (("slot_off", "i64"),), lay.close_constexprs(), 1
    )
    return gemm, close
