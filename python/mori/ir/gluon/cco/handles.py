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
"""Method-group facades for the Gluon CCO device API.

The ``DevComm``, ``Window`` and ``Sdma`` namespaces of
:mod:`mori.ir.triton.cco.handles`, with the same method names, arguments and
constexpr checks, for Gluon kernels: the raw ``dev_comm`` / window handle
remains the first argument.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from mori.cco.device.ops import CoopScope, SdmaFlags

from . import ops as raw

_COOP_THREAD = gl.constexpr(CoopScope.THREAD)
_COOP_WARP = gl.constexpr(CoopScope.WARP)
_COOP_BLOCK = gl.constexpr(CoopScope.BLOCK)
_FLAG_AGGREGATE = gl.constexpr(SdmaFlags.AGGREGATE)
_FLAG_SIGNAL_PER_COPY = gl.constexpr(SdmaFlags.SIGNAL_PER_COPY)
_FLAG_LOCAL_SIGNAL = gl.constexpr(SdmaFlags.LOCAL_SIGNAL)
_FLAG_REMOTE_SIGNAL = gl.constexpr(SdmaFlags.REMOTE_SIGNAL)
_FLAG_SAME_QUEUE = gl.constexpr(SdmaFlags.SAME_QUEUE)


# SDMA flags as keywords, folded into a constant SdmaFlags word so the
# wrapper's dispatch compiles away: local_signal, remote_signal, aggregate,
# signal_per_copy, same_queue. A signal is a trailing ATOMIC bumping
# signal_slot(<sender lsa rank>, qid): ours for local_signal, the peer's for
# remote_signal. put / get also take `signal`, the older name of local_signal; a
# call that names no signal keeps their old default, a local one.
@gluon.jit
def _sdma_ptr_op(
    op: gl.constexpr,
    dev_comm,
    peer,
    dst,
    src,
    nbytes,
    qid,
    coop: gl.constexpr,
    local_signal: gl.constexpr,
    remote_signal: gl.constexpr,
    aggregate: gl.constexpr,
    signal_per_copy: gl.constexpr,
    same_queue: gl.constexpr,
):
    gl.static_assert(
        coop == _COOP_THREAD or coop == _COOP_WARP or coop == _COOP_BLOCK,
        "SDMA coop must be CoopScope.THREAD, WARP, or BLOCK",
    )
    gl.static_assert(
        not same_queue or coop == _COOP_THREAD,
        "SDMA same_queue requires CoopScope.THREAD",
    )
    flags: gl.constexpr = (
        (_FLAG_LOCAL_SIGNAL if local_signal else 0)
        | (_FLAG_REMOTE_SIGNAL if remote_signal else 0)
        | (_FLAG_AGGREGATE if aggregate else 0)
        | (_FLAG_SIGNAL_PER_COPY if signal_per_copy else 0)
        | (_FLAG_SAME_QUEUE if same_queue else 0)
    )
    if op == "put":
        if coop == _COOP_THREAD:
            raw.sdma_put_ptr_thread(dev_comm, peer, dst, src, nbytes, qid, flags)
        elif coop == _COOP_WARP:
            raw.sdma_put_ptr_warp(dev_comm, peer, dst, src, nbytes, qid, flags)
        else:
            raw.sdma_put_ptr_block(dev_comm, peer, dst, src, nbytes, qid, flags)
    else:
        if coop == _COOP_THREAD:
            raw.sdma_get_ptr_thread(dev_comm, peer, dst, src, nbytes, qid, flags)
        elif coop == _COOP_WARP:
            raw.sdma_get_ptr_warp(dev_comm, peer, dst, src, nbytes, qid, flags)
        else:
            raw.sdma_get_ptr_block(dev_comm, peer, dst, src, nbytes, qid, flags)


@gluon.jit
def _sdma_put_ptr(
    dev_comm,
    peer,
    dst,
    src,
    nbytes,
    qid=0,
    coop: gl.constexpr = _COOP_THREAD,
    local_signal: gl.constexpr = False,
    remote_signal: gl.constexpr = False,
    aggregate: gl.constexpr = False,
    signal_per_copy: gl.constexpr = False,
    same_queue: gl.constexpr = False,
):
    # dst: peer's memory as mapped here (Window.lsa_ptr); src: ours. Unchecked.
    _sdma_ptr_op(
        "put",
        dev_comm,
        peer,
        dst,
        src,
        nbytes,
        qid,
        coop,
        local_signal,
        remote_signal,
        aggregate,
        signal_per_copy,
        same_queue,
    )


@gluon.jit
def _sdma_get_ptr(
    dev_comm,
    peer,
    dst,
    src,
    nbytes,
    qid=0,
    coop: gl.constexpr = _COOP_THREAD,
    local_signal: gl.constexpr = False,
    remote_signal: gl.constexpr = False,
    aggregate: gl.constexpr = False,
    signal_per_copy: gl.constexpr = False,
    same_queue: gl.constexpr = False,
):
    # dst: ours; src: peer's memory as mapped here (Window.lsa_ptr). Unchecked.
    _sdma_ptr_op(
        "get",
        dev_comm,
        peer,
        dst,
        src,
        nbytes,
        qid,
        coop,
        local_signal,
        remote_signal,
        aggregate,
        signal_per_copy,
        same_queue,
    )


@gluon.jit
def _sdma_put(
    dev_comm,
    peer,
    dst_win,
    dst_off,
    src_win,
    src_off,
    nbytes,
    qid=0,
    coop: gl.constexpr = _COOP_THREAD,
    signal: gl.constexpr = None,
    local_signal: gl.constexpr = None,
    remote_signal: gl.constexpr = None,
    aggregate: gl.constexpr = False,
    signal_per_copy: gl.constexpr = False,
    same_queue: gl.constexpr = False,
):
    gl.static_assert(
        signal is None or local_signal is None,
        "SDMA put: pass signal or local_signal, not both",
    )
    _sdma_ptr_op(
        "put",
        dev_comm,
        peer,
        raw.lsa_ptr(dst_win, peer, dst_off),
        raw.local_ptr(src_win, src_off),
        nbytes,
        qid,
        coop,
        (
            local_signal
            if local_signal is not None
            else (signal if signal is not None else remote_signal is None)
        ),
        remote_signal is not None and remote_signal,
        aggregate,
        signal_per_copy,
        same_queue,
    )


@gluon.jit
def _sdma_get(
    dev_comm,
    peer,
    dst_win,
    dst_off,
    src_win,
    src_off,
    nbytes,
    qid=0,
    coop: gl.constexpr = _COOP_THREAD,
    signal: gl.constexpr = None,
    local_signal: gl.constexpr = None,
    remote_signal: gl.constexpr = None,
    aggregate: gl.constexpr = False,
    signal_per_copy: gl.constexpr = False,
    same_queue: gl.constexpr = False,
):
    gl.static_assert(
        signal is None or local_signal is None,
        "SDMA get: pass signal or local_signal, not both",
    )
    _sdma_ptr_op(
        "get",
        dev_comm,
        peer,
        raw.local_ptr(dst_win, dst_off),
        raw.lsa_ptr(src_win, peer, src_off),
        nbytes,
        qid,
        coop,
        (
            local_signal
            if local_signal is not None
            else (signal if signal is not None else remote_signal is None)
        ),
        remote_signal is not None and remote_signal,
        aggregate,
        signal_per_copy,
        same_queue,
    )


@gluon.jit
def _sdma_commit(
    dev_comm,
    peer,
    qid=0,
    coop: gl.constexpr = _COOP_THREAD,
):
    gl.static_assert(
        coop == _COOP_THREAD or coop == _COOP_WARP or coop == _COOP_BLOCK,
        "SDMA coop must be CoopScope.THREAD, WARP, or BLOCK",
    )
    if coop == _COOP_THREAD:
        raw.sdma_commit_thread(dev_comm, peer, qid)
    elif coop == _COOP_WARP:
        raw.sdma_commit_warp(dev_comm, peer, qid)
    else:
        raw.sdma_commit_block(dev_comm, peer, qid)


@gluon.jit
def _sdma_quiet(
    dev_comm,
    peer,
    coop: gl.constexpr = _COOP_THREAD,
):
    gl.static_assert(
        coop == _COOP_THREAD or coop == _COOP_WARP or coop == _COOP_BLOCK,
        "SDMA coop must be CoopScope.THREAD, WARP, or BLOCK",
    )
    if coop == _COOP_THREAD:
        raw.sdma_quiet_thread(dev_comm, peer)
    elif coop == _COOP_WARP:
        raw.sdma_quiet_warp(dev_comm, peer)
    else:
        raw.sdma_quiet_block(dev_comm, peer)


class Window:
    """Namespace for operations on a ``ccoWindow_t`` handle."""

    lsa_ptr = staticmethod(raw.lsa_ptr)


class DevComm:
    """Namespace for fields on a device-resident ``ccoDevComm`` handle."""

    rank = staticmethod(raw.devcomm_rank)
    world_size = staticmethod(raw.devcomm_world_size)
    lsa_rank = staticmethod(raw.devcomm_lsa_rank)
    lsa_size = staticmethod(raw.devcomm_lsa_size)


class Sdma:
    """Namespace matching the FlyDSL and Triton ``Sdma`` method names."""

    put = staticmethod(_sdma_put)
    get = staticmethod(_sdma_get)
    commit = staticmethod(_sdma_commit)
    quiet = staticmethod(_sdma_quiet)
    quiet_queue = staticmethod(raw.sdma_quiet_queue)
    kick_queue = staticmethod(raw.sdma_kick_queue)
    put_ptr = staticmethod(_sdma_put_ptr)
    get_ptr = staticmethod(_sdma_get_ptr)
    wait_signal = staticmethod(raw.sdma_wait_signal)
    signal_slot = staticmethod(raw.sdma_signal_slot)


__all__ = ["DevComm", "Window", "Sdma", "CoopScope", "SdmaFlags"]
