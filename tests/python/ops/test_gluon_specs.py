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
"""The fused operators' kernel specs (mori.ops._gluon_gemm.specs): free of
Triton, and naming kernels that take exactly the parameters they declare."""

import ast
import importlib
from pathlib import Path

import pytest

from mori.ops._gluon_gemm import specs

PACKAGE = Path(specs.__file__).parent
TRITON_FREE = ("specs", "geometry", "gemm_rs_layout", "ag_gemm_layout")


@pytest.mark.parametrize("module", TRITON_FREE)
def test_imports_no_triton(module):
    tree = ast.parse((PACKAGE / f"{module}.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
            if node.module == "mori.ops._gluon_gemm":
                names = [f"mori.ops._gluon_gemm.{a.name}" for a in node.names]
        else:
            continue
        for name in names:
            assert not name.startswith("triton"), (module, name)
            if name.startswith("mori."):
                assert name.rsplit(".", 1)[1] in TRITON_FREE, (module, name)


def _all_specs():
    out = []
    for m, n, k in ((2048, 3072, 2048), (5120, 27392, 8192), (13696, 5120, 2048)):
        out.append(specs.rs_start(m, n, k, 8, 0, True))
        out.extend(specs.rs_done(m, n, 8))
        for when in (False, True):
            out.extend(specs.gather_start(m, n, 8, 1, 1, when))
        for fwd in (False, True):
            out.extend(specs.gathered_matmul(k, m, n, 8, 1, 1, fwd))
    return out


def test_specs_match_their_kernels_parameters():
    pytest.importorskip("triton.experimental.gluon")
    for spec in _all_specs():
        module, name = spec.fn.split(":")
        params = [p.name for p in getattr(importlib.import_module(module), name).params]
        constexprs = dict(spec.constexprs)
        assert [p for p in params if p not in constexprs] == [
            n for n, _ in spec.signature
        ], spec.fn
        assert set(constexprs) <= set(params), spec.fn
