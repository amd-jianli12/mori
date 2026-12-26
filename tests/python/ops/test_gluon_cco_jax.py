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
"""Per-device CCO state for JAX (mori.jax.cco) and the mori_gluon_cco_call target.

An all-gather through the workspace windows checks the whole path: every rank
writes its shard into its slot of every peer's window through LSA pointers,
then, after the first call has finished everywhere, reads all slots of its own
window. One process driving all GPUs and several jax.distributed processes
(one or more GPUs each) are both tested.
"""

import multiprocessing
import os
import socket
import traceback

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("triton.experimental.gluon")

import jax.numpy as jnp  # noqa: E402
from jax.experimental import multihost_utils  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402
from triton.experimental import gluon  # noqa: E402
from triton.experimental.gluon import language as gl  # noqa: E402

from mori.ir.gluon import cco as gcco  # noqa: E402

SHARD = 3000
BLOCK = 2048


@gluon.jit
def lsa_push(dev_comm, win, x_ptr, n, BLOCK: gl.constexpr):
    """Write this rank's n values into slot `rank` of every LSA peer's window."""
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [4], [0])
    offs = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout)
    mask = offs < n
    x = gl.load(x_ptr + offs, mask=mask)
    me = gcco.DevComm.lsa_rank(dev_comm)
    for peer in range(gcco.DevComm.lsa_size(dev_comm)):
        slot = gcco.Window.lsa_ptr(win, peer, me.to(gl.int64) * n * 2)
        dst = slot.to(gl.pointer_type(gl.bfloat16), bitcast=True)
        gl.store(dst + offs, x, mask=mask)


@gluon.jit
def window_read(dev_comm, win, out_ptr, total, BLOCK: gl.constexpr):
    """Copy the first `total` values of this rank's own window."""
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [4], [0])
    offs = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout)
    mask = offs < total
    me = gcco.DevComm.lsa_rank(dev_comm)
    src = gcco.Window.lsa_ptr(win, me, 0).to(gl.pointer_type(gl.bfloat16), bitcast=True)
    gl.store(out_ptr + offs, gl.load(src + offs, mask=mask), mask=mask)


@gluon.jit
def window_copy(dev_comm, win, dst_ptr, src_ptr, n, BLOCK: gl.constexpr):
    """dst[i] = src[i]; one of the two is a window address."""
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [4], [0])
    offs = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout)
    mask = offs < n
    gl.store(dst_ptr + offs, gl.load(src_ptr + offs, mask=mask), mask=mask)


@gluon.jit
def halves(dev_comm, win, out_ptr, value):
    """out[0], out[1] = the low and high 32 bits of the 64-bit ``value``."""
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [1], [0])
    offs = gl.arange(0, 64, layout)
    lo = (value & 0xFFFFFFFF).to(gl.int32)
    hi = (value >> 32).to(gl.int32)
    gl.store(out_ptr + offs, gl.where(offs == 0, lo, hi), mask=offs < 2)


def _copy_artifact():
    from mori.ops._gluon_gemm.compile import compile_kernel

    return compile_kernel(
        window_copy,
        signature={
            "dev_comm": "u64",
            "win": "u64",
            "dst_ptr": "*bf16",
            "src_ptr": "*bf16",
            "n": "i32",
        },
        constexprs={"BLOCK": BLOCK},
        extern_libs=gcco.get_extern_libs(),
    )


def _artifacts():
    from mori.ops._gluon_gemm.compile import compile_kernel

    libs = gcco.get_extern_libs()
    sig = {"dev_comm": "u64", "win": "u64"}
    push = compile_kernel(
        lsa_push,
        signature={**sig, "x_ptr": "*bf16", "n": "i32"},
        constexprs={"BLOCK": BLOCK},
        extern_libs=libs,
    )
    read = compile_kernel(
        window_read,
        signature={**sig, "out_ptr": "*bf16", "total": "i32"},
        constexprs={"BLOCK": BLOCK},
        extern_libs=libs,
    )
    return push, read


def _all_gather(mesh, x):
    """The two-call all-gather over ``mesh`` (one axis "x"); returns, per
    device, its gathered copy: shape [devices, devices * SHARD]."""
    from mori.jax import gluon as mg

    push, read = _artifacts()
    world = mesh.devices.size
    blocks = -(-SHARD // BLOCK)

    def push_body(shard):
        mg.call(
            push,
            blocks,
            shard,
            out_shape=(),
            scalars=(SHARD,),
            cco=True,
            has_side_effect=True,
        )
        return shard

    def read_body(shard):
        out = mg.call(
            read,
            -(-world * SHARD // BLOCK),
            out_shape=jax.ShapeDtypeStruct((world * SHARD,), jnp.bfloat16),
            scalars=(world * SHARD,),
            cco=True,
        )
        return out[None]

    spec = dict(mesh=mesh, in_specs=P("x"), out_specs=P("x"))
    jax.jit(jax.shard_map(push_body, **spec))(x).block_until_ready()
    if jax.process_count() > 1:
        # block_until_ready waits for this process's devices only.
        multihost_utils.sync_global_devices("mori-cco-all-gather")
    return jax.jit(jax.shard_map(read_body, **spec))(x)


def _global_input(mesh):
    world = mesh.devices.size
    full = (np.arange(world * SHARD) % 251).astype(np.float32)
    x = jax.make_array_from_callback(
        (world * SHARD,),
        NamedSharding(mesh, P("x")),
        lambda idx: jnp.asarray(full[idx], jnp.bfloat16),
    )
    return full, x


@pytest.fixture(scope="module")
def cco_mesh():
    import mori.jax  # noqa: F401  (registers the FFI targets)
    from mori.jax import cco

    mesh = Mesh(np.array(jax.devices()), ("x",))
    cco.init(mesh, workspace_bytes=16 << 20)
    yield mesh
    cco.finalize()


def test_init_gives_every_device_its_rank(cco_mesh):
    from mori.jax import cco

    states = cco.states()
    devices = list(cco_mesh.devices.flat)
    assert sorted(states) == sorted(d.local_hardware_id for d in devices)
    for rank, device in enumerate(devices):
        s = states[device.local_hardware_id]
        assert (s.rank, s.world_size) == (rank, len(devices))
        assert (s.dev_comm.rank, s.dev_comm.world_size) == (rank, len(devices))
        assert s.dev_comm.lsa_size == len(devices)
        assert s.dev_comm.sdma_num_queue >= 1


def test_init_zeroes_the_workspace(cco_mesh):
    from mori.jax import gluon as mg

    art = _copy_artifact()
    n = 4096
    out = jax.ShapeDtypeStruct((n,), jnp.bfloat16)
    step = mg.Step(
        art, -(-n // BLOCK), (mg.DEV_COMM, mg.WINDOW, 0, (mg.WINDOW, 8 << 20)), (n,)
    )
    f = jax.jit(
        jax.shard_map(
            lambda: mg.chain([step], out_shape=out)[None],
            mesh=cco_mesh,
            in_specs=(),
            out_specs=P("x"),
        )
    )
    assert not np.asarray(f()).any()


def test_all_gather_through_peer_windows(cco_mesh):
    if cco_mesh.devices.size < 2:
        pytest.skip("needs two or more GPUs")
    full, x = _global_input(cco_mesh)
    gathered = np.asarray(_all_gather(cco_mesh, x).astype(jnp.float32))
    for row in gathered:
        np.testing.assert_array_equal(row, full)


def test_chain_runs_its_kernels_in_order_with_their_recipes(cco_mesh):
    from mori.jax import gluon as mg

    art = _copy_artifact()
    n = 5000
    off = 1 << 20
    grid = -(-n // BLOCK)
    steps = [
        mg.Step(art, grid, (mg.DEV_COMM, mg.WINDOW, (mg.WINDOW, off), 0), (n,)),
        mg.Step(art, grid, (mg.DEV_COMM, mg.WINDOW, 1, (mg.WINDOW, off)), (n,)),
    ]
    out = jax.ShapeDtypeStruct((n,), jnp.bfloat16)
    f = jax.jit(
        jax.shard_map(
            lambda x: mg.chain(steps, x[0], out_shape=out)[None],
            mesh=cco_mesh,
            in_specs=P("x"),
            out_specs=P("x"),
        )
    )
    for seed in range(2):
        x = jax.random.normal(
            jax.random.key(seed), (cco_mesh.devices.size, n), jnp.bfloat16
        )
        np.testing.assert_array_equal(np.asarray(f(x)), np.asarray(x))


def test_chain_passes_64_bit_integers(cco_mesh):
    from mori.jax import gluon as mg
    from mori.ops._gluon_gemm.compile import compile_kernel

    art = compile_kernel(
        halves,
        signature={"dev_comm": "u64", "win": "u64", "out_ptr": "*i32", "value": "i64"},
        num_warps=1,
        extern_libs=gcco.get_extern_libs(),
    )
    value = (5 << 32) + 0x23456789
    step = mg.Step(art, 1, (mg.DEV_COMM, mg.WINDOW, 0, (mg.I64, value)))
    f = jax.jit(
        jax.shard_map(
            lambda: mg.chain([step], out_shape=jax.ShapeDtypeStruct((2,), jnp.int32))[
                None
            ],
            mesh=cco_mesh,
            in_specs=(),
            out_specs=P("x"),
        )
    )
    for row in np.asarray(f()):
        assert row.tolist() == [0x23456789, 5]


def test_chain_checks_its_steps(cco_mesh):
    from mori.jax import gluon as mg

    art = _copy_artifact()
    out = jax.ShapeDtypeStruct((8,), jnp.bfloat16)
    x = jnp.zeros((8,), jnp.bfloat16)
    with pytest.raises(ValueError, match="bad argument 2"):
        mg.chain(
            [mg.Step(art, 1, (mg.DEV_COMM, mg.WINDOW, 2, 0), (8,))], x, out_shape=out
        )
    with pytest.raises(ValueError, match="1 i32 scalars"):
        mg.chain(
            [mg.Step(art, 1, (mg.DEV_COMM, mg.WINDOW, 1, 0, 0), (8,))], x, out_shape=out
        )


def test_cco_call_needs_init(cco_mesh):
    from mori import cpp
    from mori.jax import cco
    from mori.jax import gluon as mg

    _, read = _artifacts()
    device = jax.devices()[0]
    s = cco.states()[device.local_hardware_id]
    cpp.mori_gluon_clear_cco_device(device.local_hardware_id)
    try:
        f = jax.jit(
            lambda: mg.call(
                read,
                1,
                out_shape=jax.ShapeDtypeStruct((8,), jnp.bfloat16),
                scalars=(8,),
                cco=True,
            )
        )
        with jax.default_device(device):
            with pytest.raises(Exception, match="call mori.jax.cco.init"):
                f().block_until_ready()
    finally:
        cpp.mori_gluon_set_cco_device(
            device.local_hardware_id, s.dev_comm.ptr, s.window.handle, s.workspace.ptr
        )


def _free_port():
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        return sock.getsockname()[1]


def _worker(rank, processes, gpus_per_process, port, results):
    try:
        # The parent test process may hold most of each GPU's memory already.
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        import jax

        local = [rank * gpus_per_process + i for i in range(gpus_per_process)]
        # Every GPU stays visible and JAX takes this process's own, as in
        # test_dispatch_combine_jax.py (RCCL on ROCm 10.1 needs that).
        jax.distributed.initialize(
            coordinator_address=f"localhost:{port}",
            num_processes=processes,
            process_id=rank,
            local_device_ids=local,
        )
        import mori.jax  # noqa: F401
        from mori.jax import cco

        mesh = Mesh(np.array(jax.devices()), ("x",))
        states = cco.init(mesh, workspace_bytes=16 << 20)
        assert sorted(states) == local, (sorted(states), local)
        full, x = _global_input(mesh)
        gathered = _all_gather(mesh, x)
        for shard in gathered.addressable_shards:
            np.testing.assert_array_equal(
                np.asarray(shard.data.astype(jnp.float32))[0], full
            )
        cco.finalize()
        jax.distributed.shutdown()
        results.put((rank, None))
    except Exception:
        results.put((rank, traceback.format_exc()))


@pytest.mark.parametrize(
    "processes,gpus_per_process", [(8, 1), (2, 4)], ids=["8x1", "2x4"]
)
def test_all_gather_across_processes(processes, gpus_per_process):
    if processes * gpus_per_process > len(jax.devices()):
        pytest.skip(f"needs {processes * gpus_per_process} GPUs")
    ctx = multiprocessing.get_context("spawn")
    results = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(
            target=_worker, args=(r, processes, gpus_per_process, port, results)
        )
        for r in range(processes)
    ]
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
