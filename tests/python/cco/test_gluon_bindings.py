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

import pytest

pytest.importorskip("triton.experimental.gluon")

from triton.compiler.errors import CompilationError  # noqa: E402
from triton.experimental import gluon  # noqa: E402
from triton.experimental.gluon import language as gl  # noqa: E402

from mori.cco.device.ops import CCO_DEVICE_FUNCTIONS  # noqa: E402
from mori.ir.gluon import cco  # noqa: E402
from mori.ir.triton import cco as triton_cco  # noqa: E402


def _public(namespace):
    return {name for name in vars(namespace) if not name.startswith("_")}


def test_cco_device_calls_are_exported_to_gluon():
    calls = {
        name
        for name, meta in CCO_DEVICE_FUNCTIONS.items()
        if meta["family"] != "sdma_fusion"
    }
    assert calls <= set(cco.__all__)
    for name in calls:
        assert callable(getattr(cco, name))


def test_gluon_facades_match_the_triton_facades():
    for namespace in ("DevComm", "Window", "Sdma"):
        assert _public(getattr(cco, namespace)) == _public(
            getattr(triton_cco, namespace)
        ), namespace


def test_gluon_launches_link_the_bitcode_triton_launches_link():
    assert cco.get_extern_libs() == triton_cco.get_extern_libs()


@gluon.jit
def lsa_copy_kernel(dev_comm, win, peer: gl.constexpr, N: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [1], [0])
    me = cco.DevComm.lsa_rank(dev_comm)
    src = cco.Window.lsa_ptr(win, me, 0).to(gl.pointer_type(gl.uint32), bitcast=True)
    dst = cco.Window.lsa_ptr(win, peer, 0).to(gl.pointer_type(gl.uint32), bitcast=True)
    offs = gl.arange(0, N, layout=layout)
    gl.store(dst + offs, gl.load(src + offs))


def test_lsa_copy_links_the_cco_wrappers():
    # The README's Gluon example: the wrappers resolve from the CCO bitcode
    # (an unresolved one fails to compile) and the copy stores to global memory.
    compiled = lsa_copy_kernel.warmup(
        (1 << 40) + 3,
        (1 << 40) + 5,
        peer=1,
        N=256,
        grid=(1,),
        extern_libs=cco.get_extern_libs(),
        num_warps=1,
    )
    assert "global_store" in compiled.asm["amdgcn"]


@gluon.jit
def sdma_constant_flags_kernel(dev_comm, dst, src):
    cco.Sdma.put_ptr(dev_comm, 1, dst, src, 4096, 0, remote_signal=True)


@gluon.jit
def sdma_runtime_flags_kernel(dev_comm, dst, src, flags):
    cco.sdma_put_ptr_thread(dev_comm, 1, dst, src, 4096, 0, flags)


def test_sdma_constant_flags_fold_to_one_instantiation():
    # As in Triton: the namespace passes SdmaFlags as a constant, so the
    # wrapper's dispatch over every instantiation compiles away; a runtime
    # `flags` keeps all of them.
    def instructions(kernel, *args):
        compiled = kernel.warmup(
            *args, grid=(1,), extern_libs=cco.get_extern_libs(), num_warps=1
        )
        return sum(
            1
            for line in compiled.asm["amdgcn"].splitlines()
            if line.startswith("\t") and not line.lstrip().startswith((".", ";"))
        )

    handle = (1 << 40) + 3
    constant = instructions(sdma_constant_flags_kernel, handle, handle, handle)
    runtime = instructions(sdma_runtime_flags_kernel, handle, handle, handle, 12345)
    assert constant * 4 < runtime, (constant, runtime)


@gluon.jit
def invalid_constexpr_axis_kernel(dev_comm, window, axis: gl.constexpr):
    if axis == 0:
        cco.Sdma.quiet(dev_comm, 0, coop=-1)
    elif axis == 1:
        cco.Sdma.put_ptr(
            dev_comm, 0, window, window, 8, coop=cco.CoopScope.WARP, same_queue=True
        )
    else:
        cco.Sdma.put(
            dev_comm, 0, window, 0, window, 0, 8, signal=True, local_signal=True
        )


@pytest.mark.parametrize(
    "axis,error",
    [
        (0, "SDMA coop must be"),
        (1, "SDMA same_queue requires"),
        (2, "pass signal or local_signal, not both"),
    ],
)
def test_gluon_facades_reject_invalid_constexpr_axes(axis, error):
    with pytest.raises(CompilationError) as exc_info:
        invalid_constexpr_axis_kernel.warmup(
            0,
            0,
            axis=axis,
            grid=(1,),
            extern_libs=cco.get_extern_libs(),
            num_warps=1,
        )
    messages = []
    exc = exc_info.value
    while exc is not None:
        messages.append(str(exc))
        exc = exc.__cause__
    assert error in "\n".join(messages)
