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
"""mori.jax.fused.all_gather_start / matmul_gathered_t (FSDP's data gradient on
a gathered weight) on the GPUs of one process."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("triton.experimental.gluon")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

from mori.ops._gluon_gemm import tile  # noqa: E402
from mori.ops._gluon_gemm.compile import compile_kernel  # noqa: E402


@pytest.fixture(scope="module")
def mesh():
    import mori.jax  # noqa: F401
    from mori.jax import cco

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("needs two or more GPUs")
    m = Mesh(np.array(devices), ("x",))
    cco.init(m, workspace_bytes=256 << 20, sdma_queues=2)
    yield m
    cco.finalize()


def _operands(mesh, m, n, k, seed):
    world = mesh.devices.size
    spec = NamedSharding(mesh, P("x"))
    kd, kw = jax.random.split(jax.random.key(seed))
    gen = lambda key, shape: jax.jit(  # noqa: E731
        lambda: jax.random.normal(key, shape, jnp.bfloat16), out_shardings=spec
    )()
    return gen(kd, (world * m, k)), gen(kw, (n, k))


def _shard_map(mesh, fn):
    return jax.jit(
        jax.shard_map(
            fn, mesh=mesh, in_specs=(P("x"), P("x")), out_specs=P("x"), check_vma=False
        )
    )


def _fused(mesh, dy, w, n, k, region, chunks=1):
    from mori.jax import fused

    def body(dy, w):
        token = fused.all_gather_start(w, region=region, chunks=chunks)
        return fused.matmul_gathered_t(
            token, dy, n=n, k=k, region=region, chunks=chunks
        )

    return _shard_map(mesh, body)(dy, w)


def _reference(mesh, dy, w, m, n, k, b_nk=True):
    """The split path with the same arithmetic: the weight gathered by XLA,
    the same GEMM core."""
    from mori.jax import gluon as mg

    core = compile_kernel(
        tile.gemm_mk,
        signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*bf16"},
        constexprs=dict(
            M=m,
            N=n,
            K=k,
            WORKERS=tile.workers(m, n),
            GROUP_SIZE_M=tile.GROUP_SIZE_M,
            B_NK=b_nk,
        ),
        num_warps=tile.NUM_WARPS,
        options=tile.COMPILE_OPTIONS,
    )

    def body(dy, w):
        whole = jax.lax.all_gather(w, "x", tiled=True)
        return mg.call(
            core,
            tile.workers(m, n),
            dy,
            whole,
            out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        )

    return _shard_map(mesh, body)(dy, w)


def _region(mesh, n, k):
    from mori.jax import fused

    (region,) = fused.regions([], mesh.devices.size, gathers=[(n, k)])
    return region


@pytest.mark.parametrize(
    "m,n,k,chunks",
    [
        (2048, 5120, 1024, 1),
        (2048, 5120, 1024, 2),
        (1024, 2048, 512, 1),
        (1024, 1664, 512, 1),
    ],
    ids=["shards-of-640-rows", "two-chunks", "whole-tile-shards", "half-last-tile"],
)
def test_matches_the_same_arithmetic_bit_for_bit(mesh, m, n, k, chunks):
    assert tile.split_k(m, n, k) == 1  # the reference does not split along K
    region = _region(mesh, n, k)
    for seed in range(2):
        dy, w = _operands(mesh, m, n, k, seed)
        got = np.asarray(_fused(mesh, dy, w, n, k, region, chunks))
        np.testing.assert_array_equal(got, np.asarray(_reference(mesh, dy, w, m, n, k)))


def test_matches_xla(mesh):
    m, n, k = 1024, 2048, 8192
    # 64 narrow tiles over 128 K steps, each split in 4: the partials through JAX.
    assert tile.narrow(m, n) and tile.narrow_splits(m, n, k) > 1
    dy, w = _operands(mesh, m, n, k, 7)
    got = np.asarray(_fused(mesh, dy, w, n, k, _region(mesh, n, k)).astype(jnp.float32))
    want = np.asarray((dy.astype(jnp.float32) @ w.astype(jnp.float32).T))
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    assert rel < 4e-3, rel


def test_narrow_tiles_match_the_same_arithmetic_and_xla(mesh):
    m, n, k = 1024, 5120, 3072
    # 80 whole tiles for 256 CUs: 160 narrow ones, unsplit, bit for bit the
    # whole tiles'.
    assert tile.narrow(m, n) and tile.narrow_splits(m, n, k) == 1
    region = _region(mesh, n, k)
    dy, w = _operands(mesh, m, n, k, 8)
    got = np.asarray(_fused(mesh, dy, w, n, k, region))
    np.testing.assert_array_equal(got, np.asarray(_reference(mesh, dy, w, m, n, k)))
    want = np.asarray((dy.astype(jnp.float32) @ w.astype(jnp.float32).T))
    rel = np.linalg.norm(got.astype(np.float32) - want) / np.linalg.norm(want)
    assert rel < 4e-3, rel


def test_two_sites_started_together_around_other_work(mesh):
    from mori.jax import fused

    world = mesh.devices.size
    (m, k), (n1, n2) = (1024, 512), (5120, 2048)  # unsplit, as the reference
    r1, r2 = fused.regions([], world, gathers=[(n1, k), (n2, k)])
    dy1, w1 = _operands(mesh, m, n1, k, 11)
    dy2, w2 = _operands(mesh, m, n2, k, 12)

    def body(dy1, w1, dy2, w2):
        t1 = fused.all_gather_start(w1, region=r1)
        t2 = fused.all_gather_start(w2, region=r2)
        busy = (dy1.astype(jnp.float32) * 2.0).astype(jnp.bfloat16)
        g2 = fused.matmul_gathered_t(t2, dy2, n=n2, k=k, region=r2)
        g1 = fused.matmul_gathered_t(t1, busy, n=n1, k=k, region=r1)
        return g1, g2

    g1, g2 = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"),) * 4,
            out_specs=(P("x"), P("x")),
            check_vma=False,
        )
    )(dy1, w1, dy2, w2)
    busy = (dy1.astype(jnp.float32) * 2.0).astype(jnp.bfloat16)
    np.testing.assert_array_equal(
        np.asarray(g1), np.asarray(_reference(mesh, busy, w1, m, n1, k))
    )
    np.testing.assert_array_equal(
        np.asarray(g2), np.asarray(_reference(mesh, dy2, w2, m, n2, k))
    )


def _forward(mesh, x, w, k, n, region):
    from mori.jax import fused

    def body(x, w):
        token = fused.all_gather_start(w, region=region)
        return fused.matmul_gathered(token, x, k=k, n=n, region=region)

    return _shard_map(mesh, body)(x, w)


@pytest.mark.parametrize(
    "m,n,k,exact",
    [(1024, 2048, 512, True), (1024, 1024, 8192, False)],
    ids=["narrow-bit-for-bit", "split-along-k"],
)
def test_the_forward_matches_the_same_arithmetic_and_xla(mesh, m, n, k, exact):
    # X[M, K] @ W[K, N], W's K rows sharded; 1024x2048x512 takes narrow tiles,
    # bit for bit the whole tiles'; 1024x1024x8192 has 32 narrow tiles over 128
    # K steps, so the fused GEMM splits each along K (tile.narrow_splits).
    assert (tile.split_k(m, n, k) == 1) == exact
    region = _region(mesh, k, n)
    # x [P*M, K] and W [K, N], both sharded on their rows.
    x, w_t = _operands(mesh, m, n, k, 21)
    w = jax.jit(lambda w: w.T.reshape(k, n), out_shardings=NamedSharding(mesh, P("x")))(
        w_t
    )
    got = np.asarray(_forward(mesh, x, w, k, n, region))
    if exact:
        want = _reference(mesh, x, w, m, n, k, b_nk=False)
        np.testing.assert_array_equal(got, np.asarray(want))
    exact = np.asarray(x.astype(jnp.float32) @ w.astype(jnp.float32))
    rel = np.linalg.norm(got.astype(np.float32) - exact) / np.linalg.norm(exact)
    assert rel < 4e-3, rel


def test_a_prefetch_across_scan_steps_skips_its_last_start(mesh):
    from mori.jax import fused

    world, steps = mesh.devices.size, 3
    m, n, k = 1024, 2048, 512
    region = _region(mesh, n, k)
    spec = NamedSharding(mesh, P(None, "x"))
    kd, kw = jax.random.split(jax.random.key(31))
    gen = lambda key, shape: jax.jit(  # noqa: E731
        lambda: jax.random.normal(key, shape, jnp.bfloat16), out_shardings=spec
    )()
    dys, ws = gen(kd, (steps, world * m, k)), gen(kw, (steps, n, k))
    dy_after, w_after = _operands(mesh, m, n, k, 32)

    def body(dys, ws, dy_after, w_after):
        def step(t, i):
            dy = jax.lax.dynamic_index_in_dim(dys, i, 0, False)
            out = fused.matmul_gathered_t(t, dy, n=n, k=k, region=region)
            nxt = jax.lax.dynamic_index_in_dim(
                ws, jnp.minimum(i + 1, steps - 1), 0, False
            )
            out, nxt = jax.lax.optimization_barrier((out, nxt))
            t = fused.all_gather_start(nxt, region=region, when=i < steps - 1)
            return t, out

        t0 = fused.all_gather_start(ws[0], region=region)
        _, outs = jax.lax.scan(step, t0, jnp.arange(steps))
        # The region's next call counts from where the skipped start left it.
        dy_after, w_after, outs = jax.lax.optimization_barrier(
            (dy_after, w_after, outs)
        )
        t = fused.all_gather_start(w_after, region=region)
        return outs, fused.matmul_gathered_t(t, dy_after, n=n, k=k, region=region)

    outs, after = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P(None, "x"), P(None, "x"), P("x"), P("x")),
            out_specs=(P(None, "x"), P("x")),
            check_vma=False,
        )
    )(dys, ws, dy_after, w_after)
    for i in range(steps):
        want = _reference(mesh, dys[i], ws[i], m, n, k)
        np.testing.assert_array_equal(np.asarray(outs[i]), np.asarray(want))
    want = _reference(mesh, dy_after, w_after, m, n, k)
    np.testing.assert_array_equal(np.asarray(after), np.asarray(want))


def test_refuses_a_workspace_too_small(mesh):
    from mori.jax import fused

    world = mesh.devices.size
    n, k = 16384, 16384  # a 512 MiB gathered weight
    (region,) = fused.regions([], world, gathers=[(n, k)])
    w = jnp.zeros((n // world, k), jnp.bfloat16)
    with pytest.raises(ValueError, match="needs a workspace"):
        fused.all_gather_start(w, region=region)
