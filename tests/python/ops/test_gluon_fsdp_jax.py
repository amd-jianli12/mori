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
"""mori.jax.fsdp: a scanned block of FSDP linear layers on the fused operators
against the same block on XLA's matmuls (loss and gradients, BF16 tolerance),
twice in a row, on every GPU of the process."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

LAYERS, BATCH, SEQ, D, F = 3, 8, 512, 512, 1024
WEIGHTS = {"w_up": (D, F), "w_down": (F, D)}


@pytest.fixture(scope="module")
def setup():
    from mori.jax import cco, fsdp

    devices = jax.devices()
    if len(devices) < 2 or BATCH % len(devices):
        pytest.skip("needs 2, 4 or 8 GPUs")
    mesh = Mesh(np.array(devices), ("fsdp",))
    workspace = fsdp.Block(mesh, WEIGHTS, layers=LAYERS).workspace_bytes
    cco.init(mesh, workspace_bytes=workspace, sdma_queues=2)
    yield mesh
    cco.finalize()


def _params(mesh, seed):
    spec = NamedSharding(mesh, P(None, "fsdp", None))
    keys = jax.random.split(jax.random.key(seed), len(WEIGHTS))
    return {
        name: jax.jit(
            lambda k=k, s=shape: (
                jax.random.normal(k, (LAYERS, *s), jnp.float32) / np.sqrt(s[0])
            ).astype(jnp.bfloat16),
            out_shardings=spec,
        )()
        for k, (name, shape) in zip(keys, WEIGHTS.items())
    }


def _inputs(mesh, seed):
    return jax.jit(
        lambda: jax.random.normal(jax.random.key(seed), (BATCH, SEQ, D), jnp.bfloat16),
        out_shardings=NamedSharding(mesh, P("fsdp", None, None)),
    )()


def _loss(x):
    return jnp.mean(jnp.square(x.astype(jnp.float32)))


def _reference(params, x):
    def body(x, lp):
        h = jax.nn.silu(x @ lp["w_up"])
        return x + h @ lp["w_down"], None

    x, _ = jax.lax.scan(body, x, params)
    return _loss(x)


def _fused(block, params, x):
    carry = block.begin(params)

    def body(state, lp):
        x, carry = state
        lin = block.layer(carry, lp, lp["idx"])
        h = jax.nn.silu(lin("w_up", x))
        return (x + lin("w_down", h), lin.carry), None

    xs = {**params, "idx": jnp.arange(LAYERS)}
    (x, carry), _ = jax.lax.scan(body, (x, carry), xs)
    return _loss(block.end(x, carry))


def _rel(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize(
    "backward,gathered",
    [("linear", None), ("layer", None), ("linear", ("w_up",)), ("layer", ("w_down",))],
    ids=[
        "linear-ahead",
        "layer-ahead",
        "linear-ahead-down-on-xla",
        "layer-ahead-up-on-xla",
    ],
)
def test_a_block_matches_xla_twice(setup, backward, gathered):
    from mori.jax import fsdp

    mesh = setup
    block = fsdp.Block(
        mesh, WEIGHTS, layers=LAYERS, backward=backward, gathered=gathered
    )
    fused = jax.jit(jax.value_and_grad(lambda p, x: _fused(block, p, x)))
    reference = jax.jit(jax.value_and_grad(_reference))
    for seed in range(2):
        params, x = _params(mesh, seed), _inputs(mesh, 100 + seed)
        loss, grads = fused(params, x)
        want_loss, want_grads = reference(params, x)
        assert abs(float(loss) - float(want_loss)) <= 1e-2 * abs(float(want_loss))
        for name in WEIGHTS:
            assert grads[name].sharding.spec == params[name].sharding.spec
            assert _rel(grads[name], want_grads[name]) < 2e-2, name
