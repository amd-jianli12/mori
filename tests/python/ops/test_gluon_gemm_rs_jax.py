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
"""mori.jax.fused.matmul_reduce_scatter on 8 GPUs in one process.

Checked bit for bit against the same arithmetic in JAX: the GEMM core on each
device (mori_gluon_call), its BF16 partials all-gathered and added in FP32 in
rank order, this device's band; and against XLA's jnp.dot + psum_scatter.
"""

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
    cco.init(m, workspace_bytes=512 << 20)
    yield m
    cco.finalize()


def _operands(mesh, m, n, k, seed):
    world = mesh.devices.size
    spec = NamedSharding(mesh, P("x"))
    kx, kd = jax.random.split(jax.random.key(seed))
    gen = lambda key, shape: jax.jit(  # noqa: E731
        lambda: jax.random.normal(key, shape, jnp.bfloat16), out_shardings=spec
    )()
    return gen(kx, (world * k, m)), gen(kd, (world * k, n))


def _reference(mesh, x, dy, m, n, k, sk=False):
    """The split path with the fused GEMM's arithmetic: the core on each rank
    (with the same Stream-K tail when ``sk``), its BF16 partials summed in FP32
    in rank order."""
    from mori.jax import gluon as mg

    world = mesh.devices.size
    workers = tile.workers(m, n)
    core = compile_kernel(
        tile.gemm_km_kn,
        signature={
            "a_ptr": "*bf16",
            "b_ptr": "*bf16",
            "c_ptr": "*bf16",
            "ws_ptr": "*fp32",
            "ctr_ptr": "*i32",
        },
        constexprs=dict(
            M=m,
            N=n,
            K=k,
            WORKERS=workers,
            GROUP_SIZE_M=tile.GROUP_SIZE_M,
            SK=sk,
        ),
        num_warps=tile.NUM_WARPS,
        options=tile.COMPILE_OPTIONS,
    )
    partials, counters = tile.stream_k_workspace(m, n, workers, k)

    def body(x, dy):
        # Buffers: x 0, dy 1, the tail's tile counters 2 (zero, and zero again
        # after the call), C 3, the tail's partials 4.
        c, _ = mg.chain(
            (mg.Step(core, workers, (0, 1, 3, 4, 2)),),
            x,
            dy,
            jnp.zeros((max(1, counters),), jnp.int32),
            out_shape=(
                jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((max(1, partials),), jnp.float32),
            ),
        )
        parts = jax.lax.all_gather(c, "x")
        acc = parts[0].astype(jnp.float32)
        for s in range(1, world):
            acc = acc + parts[s].astype(jnp.float32)
        rows = m // world
        band = jax.lax.dynamic_slice_in_dim(acc, jax.lax.axis_index("x") * rows, rows)
        return band.astype(jnp.bfloat16)

    return jax.jit(
        jax.shard_map(body, mesh=mesh, in_specs=(P("x"), P("x")), out_specs=P("x"))
    )(x, dy)


def _fused(mesh, x, dy, walk=1):
    from mori.jax.fused import matmul_reduce_scatter

    return jax.jit(
        jax.shard_map(
            lambda x, dy: matmul_reduce_scatter(x, dy, walk=walk),
            mesh=mesh,
            in_specs=(P("x"), P("x")),
            out_specs=P("x"),
        )
    )(x, dy)


@pytest.mark.parametrize(
    "m,n,k",
    [(1600, 512, 1024), (4096, 512, 1024), (13696, 5120, 8192)],
    ids=["bands-of-200-rows", "whole-tile-bands", "13696x5120x8192"],
)
@pytest.mark.parametrize("walk", [1, 0], ids=["chunk-major", "core-order"])
def test_matches_the_same_arithmetic_bit_for_bit(mesh, m, n, k, walk):
    # The core's order (walk 0) takes the Stream-K tail where the tile count
    # leaves one (13696x5120: 56 tiles after four full waves).
    for seed in range(2):
        x, dy = _operands(mesh, m, n, k, seed)
        got = np.asarray(_fused(mesh, x, dy, walk))
        want = _reference(mesh, x, dy, m, n, k, sk=walk == 0)
        np.testing.assert_array_equal(got, np.asarray(want))


def test_start_and_done_around_other_work_and_another_site(mesh):
    from mori.jax import fused

    world = mesh.devices.size
    (m1, n1, k), (m2, n2) = (1600, 512, 1024), (4096, 768)
    off = fused.regions([(m1, n1), (m2, n2)], world)
    x1, dy1 = _operands(mesh, m1, n1, k, 11)
    x2, dy2 = _operands(mesh, m2, n2, k, 12)

    def body(x1, dy1, x2, dy2):
        t1 = fused.matmul_reduce_scatter_start(x1, dy1, region=off[0])
        t2 = fused.matmul_reduce_scatter_start(x2, dy2, region=off[1])
        between = jnp.dot(x1, x1.T)
        b1 = fused.matmul_reduce_scatter_done(
            t1, between, m=m1, n=n1, k=k, region=off[0]
        )
        b2 = fused.matmul_reduce_scatter_done(t2, m=m2, n=n2, k=k, region=off[1])
        return b1, b2

    got1, got2 = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(P("x"),) * 4, out_specs=(P("x"), P("x"))
        )
    )(x1, dy1, x2, dy2)
    np.testing.assert_array_equal(
        np.asarray(got1), np.asarray(_reference(mesh, x1, dy1, m1, n1, k))
    )
    np.testing.assert_array_equal(
        np.asarray(got2), np.asarray(_reference(mesh, x2, dy2, m2, n2, k))
    )


def test_matches_xla_psum_scatter(mesh):
    m, n, k = 1600, 512, 1024
    x, dy = _operands(mesh, m, n, k, 7)
    xla = jax.jit(
        jax.shard_map(
            lambda x, dy: jax.lax.psum_scatter(
                jnp.dot(x.T, dy, preferred_element_type=jnp.float32),
                "x",
                scatter_dimension=0,
                tiled=True,
            ),
            mesh=mesh,
            in_specs=(P("x"), P("x")),
            out_specs=P("x"),
        )
    )(x, dy)
    got = np.asarray(_fused(mesh, x, dy).astype(jnp.float32))
    ref = np.asarray(xla)
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 4e-3


def test_refuses_a_workspace_too_small(mesh):
    from mori.jax.fused import matmul_reduce_scatter

    world = mesh.devices.size
    x = jnp.zeros((world * 512, 65536), jnp.bfloat16)
    dy = jnp.zeros((world * 512, 4096), jnp.bfloat16)
    f = jax.shard_map(
        matmul_reduce_scatter, mesh=mesh, in_specs=(P("x"), P("x")), out_specs=P("x")
    )
    with pytest.raises(ValueError, match="needs a workspace"):
        jax.jit(f).lower(x, dy)


def _worker(rank, processes, port, results):
    import os
    import socket  # noqa: F401
    import traceback

    try:
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        import jax

        jax.distributed.initialize(
            coordinator_address=f"localhost:{port}",
            num_processes=processes,
            process_id=rank,
            local_device_ids=[rank],
        )
        import mori.jax  # noqa: F401
        from mori.jax import cco

        m_ = Mesh(np.array(jax.devices()), ("x",))
        cco.init(m_, workspace_bytes=64 << 20)
        m, n, k = 1600, 512, 1024
        x, dy = _operands(m_, m, n, k, 3)
        got, ref = _fused(m_, x, dy), _reference(m_, x, dy, m, n, k)
        for a, b in zip(got.addressable_shards, ref.addressable_shards):
            np.testing.assert_array_equal(np.asarray(a.data), np.asarray(b.data))
        cco.finalize()
        jax.distributed.shutdown()
        results.put((rank, None))
    except Exception:
        results.put((rank, traceback.format_exc()))


def test_matches_across_eight_processes():
    import multiprocessing
    import socket

    if len(jax.devices()) < 8:
        pytest.skip("needs 8 GPUs")
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    ctx = multiprocessing.get_context("spawn")
    results = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, 8, port, results)) for r in range(8)]
    for p in procs:
        p.start()
    try:
        errors = {}
        for _ in procs:
            rank, err = results.get(timeout=600)
            if err:
                errors[rank] = err
        assert not errors, "\n".join(f"rank {r}:\n{e}" for r, e in errors.items())
    finally:
        for p in procs:
            p.join(timeout=60)
            if p.is_alive():
                p.kill()
