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
"""The support matrix: the models a build ships code objects for, and the
kernel specs the XLA pass's calls on them need. Free of Triton.

A model is its FSDP linear layers' weights as FSDP stores them, ``[rows,
cols]`` sharded on the rows. For each weight the pass emits a gather's start
(``n`` the rows, ``k`` the columns; with a predicate where it rotates a loop),
the forward's consumer (``X[T, rows] @ W``), the data gradient's (``dY[T, cols]
@ W^T``) and the weight gradient's start and done (``X^T @ dY``, ``m`` the rows,
``k`` the tokens), on the operators' support only.
"""

from mori.ops._gluon_gemm import specs

#: The target models' weights, (rows, columns) per linear in the order a block
#: calls them: a 1B; a 13B with gate and up fused and with them separate; a 70B.
MODELS = {
    "1b": ((2048, 3072), (2048, 2048), (2048, 11008), (5504, 2048)),
    "13b": ((5120, 7168), (5120, 5120), (5120, 27392), (13696, 5120)),
    "13b-unfused": ((5120, 7168), (5120, 5120), (5120, 13696), (13696, 5120)),
    "70b": ((8192, 10240), (8192, 8192), (8192, 28672), (28672, 8192)),
}
#: (model, tokens per GPU, world) a build ships: the geometries measured on
#: one node of 8 GPUs.
SHIPPED = (
    ("1b", 2048, 8),
    ("1b", 8192, 8),
    ("13b", 2048, 8),
    ("13b", 8192, 8),
    ("13b", 16384, 8),
    ("13b-unfused", 2048, 8),
    ("13b-unfused", 16384, 8),
    ("70b", 2048, 8),
    ("70b", 4096, 8),
)


def _gathered(n: int, k: int, rows: int, world: int) -> bool:
    """The pass's support of a gathered GEMM: ``n`` x ``k`` the GEMM's N and
    K, the weight's rows split evenly."""
    return rows % world == 0 and k % 128 == 0 and k >= 512 and n % 128 == 0 and n >= 256


def specs_for(weights, tokens: int, world: int) -> list:
    """The kernel specs of the pass's calls on ``weights`` at ``tokens`` per
    GPU over ``world`` ranks (the weight gradient in the core's order, its
    window uncached), each once."""
    out = []
    for rows, cols in weights:
        fwd = _gathered(cols, rows, rows, world)
        dgrad = _gathered(rows, cols, rows, world)
        if fwd or dgrad:
            for when in (False, True):
                out += specs.gather_start(rows, cols, world, 1, 1, when)
        if fwd:
            out += specs.gathered_matmul(tokens, cols, rows, world, 1, 1, True)
        if dgrad:
            out += specs.gathered_matmul(tokens, rows, cols, world, 1, 1, False)
        if (
            rows % world == 0
            and cols % 128 == 0
            and cols >= 256
            and tokens % 128 == 0
            and tokens >= 512
        ):
            out.append(specs.rs_start(rows, cols, tokens, world, 0, True))
            out += specs.rs_done(rows, cols, world)
    return list(dict.fromkeys(out))


def shipped_specs(models=None) -> list:
    """Every spec of SHIPPED (or of the named models only), each once."""
    out = []
    for model, tokens, world in SHIPPED:
        if models is None or model in models:
            out += specs_for(MODELS[model], tokens, world)
    return list(dict.fromkeys(out))
