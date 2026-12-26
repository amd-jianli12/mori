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

import jax  # noqa: F401
from mori.cpp import (
    mori_ep_handler,
    mori_ep_type_info,
    mori_fused_op_handler,
    mori_fused_set_resolver,
    mori_gluon_cco_handler,
    mori_gluon_chain_handler,
    mori_gluon_chain_type_info,
    mori_gluon_handler,
    mori_gluon_type_info,
    preload_kernels,
)
from .ops import *

# note this used to work for jax-0.7.1
# jax.ffi.register_ffi_type_id("mori_ep", mori_ep_type_id(), platform="ROCM")
jax.ffi.register_ffi_type("mori_ep", mori_ep_type_info(), platform="ROCM")
jax.ffi.register_ffi_target("mori_ep", mori_ep_handler(), platform="ROCM")
jax.ffi.register_ffi_type("mori_gluon_call", mori_gluon_type_info(), platform="ROCM")
jax.ffi.register_ffi_target("mori_gluon_call", mori_gluon_handler(), platform="ROCM")
jax.ffi.register_ffi_target(
    "mori_gluon_cco_call", mori_gluon_cco_handler(), platform="ROCM"
)
jax.ffi.register_ffi_type(
    "mori_gluon_cco_chain", mori_gluon_chain_type_info(), platform="ROCM"
)
jax.ffi.register_ffi_target(
    "mori_gluon_cco_chain", mori_gluon_chain_handler(), platform="ROCM"
)
# A fused operator named by its attributes; its chain (the type registered
# above) is resolved by mori.jax.fused.resolve when XLA instantiates the call.
jax.ffi.register_ffi_target("mori_fused_op", mori_fused_op_handler(), platform="ROCM")


def _resolve(op, params):
    from mori.jax import cco, fused

    if not cco.states():
        # Code an XLA pass emitted, before anything set CCO up: every device of
        # the job, the control area and the data bytes the pass laid its
        # regions out in.
        import numpy as np
        from jax.sharding import Mesh

        from mori.ops._gluon_gemm import gemm_rs_layout

        if "workspace" not in params:
            raise ValueError(
                f"mori_fused_op {op!r}: CCO is not set up and the call names no workspace"
            )
        mesh = Mesh(np.array(jax.devices()), ("fsdp",))
        data = int(params["workspace"])
        cco.init(
            mesh, workspace_bytes=gemm_rs_layout.control_area() + data, sdma_queues=2
        )
    return fused.resolve(op, params)


mori_fused_set_resolver(_resolve)
