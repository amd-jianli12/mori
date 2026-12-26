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
"""The ``mori_fused_op`` FFI target, the form an XLA pass emits (an operator
named by its attributes, its kernels resolved when XLA instantiates the call),
against the same operators through mori.jax.fused, bit for bit."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from mori.ops._gluon_gemm import ag_gemm, gemm_rs

TOKEN = jax.ShapeDtypeStruct((1,), jnp.int32)
RS = (1600, 512, 1024)  # the weight gradient's M, N, K
GATHERED = {"matmul_gathered_t": (2048, 8192), "matmul_gathered": (8192, 2048)}


def _regions(world):
    """Every site of this module in one layout: sites of different kinds must
    not share a control slot (each leaves its own state there)."""
    from mori.jax import fused

    rs, *gathers = fused.regions([RS[:2]], world, gathers=list(GATHERED.values()))
    return rs, dict(zip(GATHERED, gathers))


@pytest.fixture(scope="module")
def mesh():
    import mori.jax  # noqa: F401  (registers the FFI targets)
    from mori.jax import cco

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("needs two or more GPUs")
    m = Mesh(np.array(devices), ("x",))
    cco.init(m, workspace_bytes=256 << 20, sdma_queues=2)
    yield m
    cco.finalize()


def _op(name, operands, out_shape, **params):
    attrs = {k: np.int64(v) for k, v in params.items()}
    return jax.ffi.ffi_call("mori_fused_op", out_shape, has_side_effect=True)(
        *operands, op=name, **attrs
    )


def _smap(mesh, fn, n_in):
    return jax.jit(
        jax.shard_map(
            fn, mesh=mesh, in_specs=(P("x"),) * n_in, out_specs=P("x"), check_vma=False
        )
    )


def _normal(mesh, shape, seed):
    return jax.jit(
        lambda: jax.random.normal(jax.random.key(seed), shape, jnp.bfloat16),
        out_shardings=NamedSharding(mesh, P("x")),
    )()


@pytest.mark.parametrize("consumer", ["matmul_gathered_t", "matmul_gathered"])
def test_gathered_operators_match_fused(mesh, consumer):
    from mori.jax import fused

    world = mesh.devices.size
    m, n, k = 1024, 2048, 8192  # 64 narrow tiles over 128 K steps, split in 4
    fwd = consumer == "matmul_gathered"
    rows, cols = GATHERED[consumer]
    region = _regions(world)[1][consumer]
    slot, base, queue = region
    lay = ag_gemm.Layout(rows, cols, world, slot=slot, data_base=base, queue=queue)
    out = jax.ShapeDtypeStruct((m, n), jnp.bfloat16)
    assert lay.partials(m, fwd) > 0  # split: its partials in launch scratch
    a = _normal(mesh, (world * m, k), 1)
    w = _normal(mesh, (rows, cols), 2)
    offset = base - gemm_rs.control_area()  # the pass's data_offset
    region_params = dict(
        world=world, slot=slot, data_offset=offset, queue=queue, chunks=1
    )

    def via_op(a, w):
        token = _op("gather_start", (w,), TOKEN, n=rows, k=cols, **region_params)
        return _op(consumer, (token, a), out, m=m, n=n, k=k, **region_params)

    def via_fused(a, w):
        token = fused.all_gather_start(w, region=region)
        return getattr(fused, consumer)(token, a, n=n, k=k, region=region)

    got = np.asarray(_smap(mesh, via_op, 2)(a, w))
    want = np.asarray(_smap(mesh, via_fused, 2)(a, w))
    np.testing.assert_array_equal(got, want)


def test_reduce_scatter_matches_fused(mesh):
    from mori.jax import fused

    world = mesh.devices.size
    m, n, k = RS
    region = _regions(world)[0]
    slot, base = region
    x = _normal(mesh, (world * k, m), 3)
    dy = _normal(mesh, (world * k, n), 4)
    band = jax.ShapeDtypeStruct((m // world, n), jnp.bfloat16)
    params = dict(
        m=m, n=n, world=world, slot=slot, data_offset=base - gemm_rs.control_area()
    )

    def via_op(x, dy):
        # The GEMM core's order (walk 0): no walk table, partials in scratch.
        token = _op("rs_start", (x, dy), TOKEN, k=k, walk=0, **params)
        return _op("rs_done", (token, dy), band, after=1, **params)

    def via_fused(x, dy):
        token = fused.matmul_reduce_scatter_start(x, dy, region=region, walk=0)
        return fused.matmul_reduce_scatter_done(token, dy, m=m, n=n, k=k, region=region)

    got = np.asarray(_smap(mesh, via_op, 2)(x, dy))
    want = np.asarray(_smap(mesh, via_fused, 2)(x, dy))
    np.testing.assert_array_equal(got, want)


def test_an_unknown_op_fails_at_instantiation(mesh):
    world = mesh.devices.size
    with pytest.raises(Exception, match="unknown op"):
        _smap(mesh, lambda a: _op("matmul_nothing", (a,), TOKEN, world=world), 1)(
            _normal(mesh, (world * 8, 8), 5)
        )
