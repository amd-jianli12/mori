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
"""mori.jax.cco.init sizes the communicator's per-rank address range from the
workspace: a workspace past the communicator's default range (4 GiB) still
allocates, as a 70B model's fused layers need (about 4.8 GiB)."""

import jax
import numpy as np
import pytest
from jax.sharding import Mesh


def test_a_workspace_past_the_default_range_allocates():
    from mori.cco import Communicator
    from mori.jax import cco

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("needs two or more GPUs")
    workspace = Communicator.DEFAULT_PER_RANK_VMM + (512 << 20)
    states = cco.init(Mesh(np.array(devices), ("x",)), workspace_bytes=workspace)
    try:
        assert all(s.workspace.size == workspace for s in states.values())
    finally:
        cco.finalize()
