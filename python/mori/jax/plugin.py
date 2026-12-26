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
"""The ``jax_plugins`` entry point: JAX calls :func:`initialize` when it
discovers plugins at startup. With MORI's XLA pass on
(``--xla_gpu_experimental_mori_fused_fsdp`` in ``XLA_FLAGS``, an XLA built with
it), it imports ``mori.jax``, which registers the FFI targets the pass's
``mori_fused_op`` custom calls name and the resolver that picks their kernels,
so a program runs the fused operators without importing MORI; the resolver sets
up CCO on first use, with the workspace the calls name."""

import os
import re

_FLAG = re.compile(r"--xla_gpu_experimental_mori_fused_fsdp(=(true|1))?(\s|$)")


def initialize():
    if _FLAG.search(os.environ.get("XLA_FLAGS", "")):
        import mori.jax  # noqa: F401
