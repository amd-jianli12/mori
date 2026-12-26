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
"""Per-device CCO state for JAX programs.

:func:`init` gives every device of a mesh that this process drives a CCO
communicator, one symmetric workspace window (zeroed) and a DevComm with
``sdma_queues`` SDMA queues per peer, and hands the DevComm, the window and its
local address to the FFI targets (``mori_gluon_cco_call``,
``mori_gluon_cco_chain``), which look them up by the device of the stream XLA
launches on. A device's rank is its position in ``mesh.devices.flat``.

All collective setup happens here, outside XLA: XLA instantiates a custom call
once per executable, without a device, so an FFI stage cannot create
per-device communicators. The unique ID goes from the process holding rank 0
to the others through ``jax.distributed``'s key-value store, as
``mori.jax.shmem_init_attr`` shares shmem's. Creating a communicator is
collective, so a process that drives several devices creates theirs on one
thread per device.
"""

import contextlib
import ctypes
import dataclasses
import itertools
import os
from concurrent.futures import ThreadPoolExecutor

import jax

from mori import cpp
from mori.cco.communicator import (
    AllocatedMemory,
    CCODevCommRequirements,
    Communicator,
    DevCommHandle,
    RegisteredWindow,
    UniqueId,
    get_unique_id,
)

DEFAULT_WORKSPACE_BYTES = 256 << 20


@dataclasses.dataclass
class DeviceState:
    """The CCO state of one device."""

    device: jax.Device
    rank: int
    world_size: int
    comm: Communicator
    workspace: AllocatedMemory
    window: RegisteredWindow
    dev_comm: DevCommHandle
    sdma_queues: int = 1


_states: dict[int, DeviceState] = {}
_generation = itertools.count()


@contextlib.contextmanager
def _on_device(ordinal: int):
    """Run on HIP device ``ordinal``: CCO uses the calling thread's device."""
    from mori.jit.hip_driver import _check, _get_hip_lib

    hip = _get_hip_lib()
    saved = ctypes.c_int(-1)
    _check(hip.hipGetDevice(ctypes.byref(saved)), "hipGetDevice")
    _check(hip.hipSetDevice(ctypes.c_int(ordinal)), "hipSetDevice")
    try:
        yield
    finally:
        hip.hipSetDevice(saved)


def _zero(ptr: int, nbytes: int) -> None:
    from mori.jit.hip_driver import _check, _get_hip_lib

    hip = _get_hip_lib()
    hip.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    _check(hip.hipMemset(ctypes.c_void_p(ptr), 0, ctypes.c_size_t(nbytes)), "hipMemset")


def _share_unique_id(owner: int, key: str, timeout_ms: int) -> UniqueId:
    if jax.process_count() == 1:
        return get_unique_id()
    from mori.jax.ops import get_distributed_client

    client = get_distributed_client()
    if jax.process_index() == owner:
        uid = get_unique_id()
        client.key_value_set_bytes(key, bytes(uid))
        return uid
    return UniqueId.from_bytes(client.blocking_key_value_get_bytes(key, timeout_ms))


def init(
    mesh,
    *,
    workspace_bytes: int = DEFAULT_WORKSPACE_BYTES,
    per_rank_vmm: int | None = None,
    sdma_queues: int = 1,
    timeout_ms: int = 120_000,
) -> dict[int, DeviceState]:
    """Collective: create the CCO state of this process's devices in ``mesh``.

    Every process of the job calls it with the same mesh. Returns the states
    by HIP device ordinal (``device.local_hardware_id``). With SDMA queues,
    MORI_ENABLE_SDMA is set to 1 unless it is set already: without it every
    SDMA put moves nothing, silently. ``per_rank_vmm``, the communicator's
    per-rank address range, defaults to twice the workspace plus 64 MiB, and
    at least the communicator's own default.
    """
    if per_rank_vmm is None:
        need = -(-(2 * workspace_bytes + (64 << 20)) // (2 << 20)) * (2 << 20)
        per_rank_vmm = max(Communicator.DEFAULT_PER_RANK_VMM, need)
    if sdma_queues:
        os.environ.setdefault("MORI_ENABLE_SDMA", "1")
    if _states:
        raise RuntimeError("mori.jax.cco is already initialized; call finalize()")
    devices = list(mesh.devices.flat)
    world = len(devices)
    mine = [
        (rank, d)
        for rank, d in enumerate(devices)
        if d.process_index == jax.process_index()
    ]
    key = f"mori/cco/unique_id/{next(_generation)}"
    uid = _share_unique_id(devices[0].process_index, key, timeout_ms)
    if not mine:
        return {}

    def create(rank_device):
        rank, device = rank_device
        with _on_device(device.local_hardware_id):
            comm = Communicator.init(world, rank, uid, per_rank_vmm)
            workspace = comm.alloc_mem(workspace_bytes)
            _zero(workspace.ptr, workspace_bytes)
            window = comm.register_window(workspace.ptr, workspace_bytes)
            reqs = CCODevCommRequirements()
            reqs.sdma_queue_count = sdma_queues
            dev_comm = comm.create_dev_comm(reqs)
        return DeviceState(
            device, rank, world, comm, workspace, window, dev_comm, sdma_queues
        )

    if len(mine) == 1:
        states = [create(mine[0])]
    else:
        with ThreadPoolExecutor(len(mine)) as pool:
            states = list(pool.map(create, mine))
    for s in states:
        ordinal = s.device.local_hardware_id
        cpp.mori_gluon_set_cco_device(
            ordinal, s.dev_comm.ptr, s.window.handle, s.workspace.ptr
        )
        _states[ordinal] = s
    return dict(_states)


def states() -> dict[int, DeviceState]:
    """The CCO state of this process's devices, by HIP device ordinal."""
    return dict(_states)


def finalize() -> None:
    """Release the state :func:`init` created on this process's devices."""
    for ordinal, s in list(_states.items()):
        cpp.mori_gluon_clear_cco_device(ordinal)
        with _on_device(ordinal):
            s.comm.destroy()
        del _states[ordinal]
