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
"""Gluon bindings for the CCO LSA and SDMA device APIs.

Example::

    from triton.experimental import gluon
    from mori.ir.gluon import cco

    @gluon.jit
    def kernel(dev_comm, window):
        rank = cco.DevComm.lsa_rank(dev_comm)
        peer_ptr = cco.Window.lsa_ptr(window, rank, 0)

    kernel[(1,)](dc.ptr, win.handle, extern_libs=cco.get_extern_libs())

The flat functions cover the CCO device API, GDA included, with the names of
:mod:`mori.ir.triton.cco`. The ``DevComm``, ``Window`` and ``Sdma`` namespaces
are Triton's, for Gluon kernels. The fusion hooks (``fusion_*``,
docs/fused-hooks.md) take keyword arguments only, as in Triton.
"""

from .ops import *  # noqa: F401,F403
from .ops import __all__ as _ops_all
from .handles import DevComm, Sdma, Window
from .runtime import get_cco_extern_libs, get_extern_libs

__all__ = _ops_all + [
    "DevComm",
    "Window",
    "Sdma",
    "get_extern_libs",
    "get_cco_extern_libs",
]
