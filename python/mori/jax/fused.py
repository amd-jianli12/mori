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
"""Fused GEMM + collective operators for JAX, on the Gluon kernels.

Call them inside ``jax.shard_map`` over the mesh ``mori.jax.cco.init`` set up;
each is ``mori_gluon_cco_chain`` custom calls on XLA's stream, and uses a
``region`` of the device's workspace window: a control slot and the offset of
its data (see :func:`regions`).
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np

from mori.jax import cco
from mori.jax import gluon as mg
from mori.ops._gluon_gemm import ag_gemm_layout, gemm_rs_layout, specs
from mori.ops._gluon_gemm.store import load


def _state():
    states = cco.states()
    if not states:
        raise RuntimeError("call mori.jax.cco.init(mesh) before a fused operator")
    return next(iter(states.values()))


DEFAULT_REGION = (0, gemm_rs_layout.control_area())


@functools.cache
def _layout(m: int, n: int, world: int, region: tuple) -> gemm_rs_layout.Layout:
    slot, data_base = region
    return gemm_rs_layout.Layout(m, n, world, slot=slot, data_base=data_base)


@functools.cache
def _start(
    m: int, n: int, k: int, world: int, region: tuple, walk: int, uncached: bool
):
    """The start half: its GEMM step, the walk table and the shape of the
    Stream-K partials. In an uncached window the chunk counters count relaxed
    (gemm_rs.gemm's CTR_ORDER)."""
    lay = _layout(m, n, world, region)
    sk = int(walk == 0)
    gemm = load(specs.rs_start(m, n, k, world, walk, uncached))
    # Start's buffers: x 0, dy 1, the walk table 2, the token 3 (unwritten),
    # the Stream-K partials 4 (scratch); the tail's tile counters live in the
    # control slot, which keeps them zero between calls.
    start = (
        mg.Step(
            gemm,
            lay.workers(),
            (
                mg.DEV_COMM,
                mg.WINDOW,
                0,
                1,
                (mg.WINDOW, lay.input_off),
                2,
                4,
                (mg.WINDOW, lay.sk_counter_off),
                (mg.I64, lay.slot_off),
                (mg.I64, lay.input_off),
            ),
        ),
    )
    partials = jax.ShapeDtypeStruct((max(1, lay.sk_workspace(k, sk)),), jnp.float32)
    return start, np.asarray(lay.walks(), np.int32), partials


@functools.cache
def _done(m: int, n: int, world: int, region: tuple):
    """The done half's kernels: drain, reduce, barrier (the same for every
    region)."""
    return tuple(load(spec) for spec in specs.rs_done(m, n, world))


def regions(shapes, world: int, gathers=()) -> list[tuple]:
    """Regions for :func:`matmul_reduce_scatter` call sites of these ``(M,
    N)`` shapes, then for :func:`all_gather_start` sites of gathered weights
    of these ``(rows, columns)`` (``(N, K)`` for :func:`matmul_gathered_t`,
    ``(K, N)`` for :func:`matmul_gathered`): control slots 0, 1, ... and their
    data one after another past the control area. The gather sites share SDMA
    queue 1 (``mori.jax.cco.init`` needs ``sdma_queues=2``), whose copy engine
    moves their gathers one after another in the order they start. A site
    whose start may be in flight while another site runs needs its own
    region."""
    out, at = [], gemm_rs_layout.control_area()
    for slot, (m, n) in enumerate(shapes):
        out.append((slot, at))
        at = gemm_rs_layout.Layout(m, n, world, slot=slot, data_base=at).bytes
    for i, (n, k) in enumerate(gathers):
        slot = len(shapes) + i
        out.append((slot, at, 1))
        at = ag_gemm_layout.Layout(n, k, world, slot=slot, data_base=at).bytes
    return out


def _check(x, dy):
    if x.dtype != jnp.bfloat16 or dy.dtype != jnp.bfloat16:
        raise ValueError(f"x and dy must be bfloat16, got {x.dtype} and {dy.dtype}")
    (k, m), (k_dy, n) = x.shape, dy.shape
    if k != k_dy:
        raise ValueError(f"x {x.shape} and dy {dy.shape} must share K")
    return m, n, k


def _site(m, n, region):
    """The site's layout on this mesh, once the workspace is known to hold
    it."""
    state = _state()
    lay = _layout(m, n, state.world_size, tuple(region))
    if lay.bytes > state.workspace.size:
        raise ValueError(
            f"matmul_reduce_scatter of {m}x{n} in region {tuple(region)} needs a "
            f"workspace of {lay.bytes} bytes; mori.jax.cco.init made "
            f"{state.workspace.size}"
        )
    return lay


TOKEN = jax.ShapeDtypeStruct((1,), jnp.int32)


def matmul_reduce_scatter_start(x, dy, *, region=DEFAULT_REGION, walk: int = 1):
    """Starts :func:`matmul_reduce_scatter`: the GEMM, whose chunks go to their
    ranks as they complete. Returns a token for
    :func:`matmul_reduce_scatter_done`; work traced between the two overlaps
    the transfer. ``walk`` 1 orders the tiles chunk-major, so chunks go out
    early; 0 keeps the GEMM core's order, faster when the transfer has other
    work to hide behind."""
    m, n, k = _check(x, dy)
    lay = _site(m, n, region)
    uncached = bool(_state().workspace.uncached)
    start, walks, partials = _start(m, n, k, lay.world, tuple(region), walk, uncached)
    token, _ = mg.chain(start, x, dy, jnp.asarray(walks), out_shape=(TOKEN, partials))
    return token


def matmul_reduce_scatter_done(
    token, *after, m: int, n: int, k: int, region=DEFAULT_REGION
):
    """Finishes :func:`matmul_reduce_scatter_start` of an ``[K, M]`` by
    ``[K, N]`` product in ``region``: waits for this rank's bands, reduces its
    own, guards the slots; returns the band. ``after`` are arrays it waits for
    (ordering only), such as the work meant to overlap the transfer."""
    lay = _site(m, n, region)
    return mg.chain(
        _done_steps(m, n, lay.world, tuple(region), len(after)),
        token,
        *after,
        out_shape=jax.ShapeDtypeStruct((lay.slice_rows, n), jnp.bfloat16),
    )


def _done_steps(m: int, n: int, world: int, region: tuple, n_after: int):
    """The done half's steps after the token and ``n_after`` arrays."""
    lay = _layout(m, n, world, region)
    drain, reduce, barrier = _done(m, n, world, region)
    band = 1 + n_after
    return (
        mg.Step(drain, 1, (mg.DEV_COMM, mg.WINDOW, (mg.I64, lay.slot_off))),
        mg.Step(
            reduce,
            lay.reduce_grid(),
            (mg.DEV_COMM, mg.WINDOW, band, (mg.I64, lay.input_off)),
        ),
        mg.Step(barrier, 1, (mg.DEV_COMM, mg.WINDOW, (mg.I64, lay.slot_off))),
    )


def matmul_reduce_scatter(x, dy, *, region=DEFAULT_REGION, walk: int = 1):
    """This device's band of ``sum over the mesh of x[K, M]^T @ dy[K, N]``.

    The weight gradient of an FSDP linear layer whose tokens (K) are sharded
    over the mesh: ``x`` and ``dy`` are this device's tokens, BF16, stored
    ``[K, M]`` and ``[K, N]``. Returns ``[M / P, N]`` BF16, rows ``r * M / P``
    onward on the device of rank ``r``, as ``jax.lax.psum_scatter`` over the
    mesh axis with ``scatter_dimension=0, tiled=True`` returns them; the
    partial products are added in FP32, in rank order. M must divide over the
    P devices, N be a multiple of 256, and K a multiple of 128 of at least 512.
    It is :func:`matmul_reduce_scatter_start` and
    :func:`matmul_reduce_scatter_done` back to back.
    """
    m, n, k = _check(x, dy)
    token = matmul_reduce_scatter_start(x, dy, region=region, walk=walk)
    return matmul_reduce_scatter_done(token, m=m, n=n, k=k, region=region)


@functools.cache
def _gather_layout(n: int, k: int, world: int, region: tuple, chunks: int):
    slot, data_base, queue = region
    return ag_gemm_layout.Layout(
        n, k, world, chunks=chunks, slot=slot, data_base=data_base, queue=queue
    )


def _gather_site(n, k, region, chunks):
    state = _state()
    lay = _gather_layout(n, k, state.world_size, tuple(region), chunks)
    if lay.queue >= state.sdma_queues:
        raise ValueError(
            f"a gather in region {tuple(region)} posts on SDMA queue {lay.queue}; "
            f"mori.jax.cco.init made {state.sdma_queues}"
        )
    if lay.bytes > state.workspace.size:
        raise ValueError(
            f"a gather of a {n}x{k} weight in region {tuple(region)} needs a "
            f"workspace of {lay.bytes} bytes; mori.jax.cco.init made "
            f"{state.workspace.size}"
        )
    return lay


@functools.cache
def _gather_start(
    n: int, k: int, world: int, region: tuple, chunks: int, when: bool = False
):
    """The gather's start: the shard copy and the post, both skipped on a
    zero predicate if ``when``."""
    lay = _gather_layout(n, k, world, region, chunks)
    copy, post = (
        load(spec) for spec in specs.gather_start(n, k, world, chunks, lay.queue, when)
    )
    # Buffers: this rank's rows 0, then the predicate 1 if when, then the
    # token (unwritten).
    at = (1,) if when else ()
    return (
        mg.Step(
            copy,
            lay.copy_grid(),
            (
                mg.DEV_COMM,
                mg.WINDOW,
                0,
                (mg.WINDOW, lay.data_base),
                *at,
                (mg.I64, lay.slot_off),
            ),
        ),
        mg.Step(post, 1, (mg.DEV_COMM, mg.WINDOW, *at, (mg.I64, lay.data_base))),
    )


def _partials(elements: int):
    """Scratch for a split GEMM's FP32 partials (one element unused without a
    split)."""
    return jax.ShapeDtypeStruct((max(1, elements),), jnp.float32)


@functools.cache
def _gathered_matmul(m: int, n: int, k: int, world: int, region: tuple, chunks: int):
    """The consumer: the gated GEMM and the call's close."""
    lay = _gather_layout(n, k, world, region, chunks)
    gemm, close = (
        load(spec)
        for spec in specs.gathered_matmul(m, n, k, world, chunks, lay.queue, False)
    )
    # Buffers: the token 0, dY 1, dX 2, the split's partials 3.
    return (
        mg.Step(
            gemm,
            lay.grid(m),
            (
                mg.DEV_COMM,
                mg.WINDOW,
                1,
                (mg.WINDOW, lay.data_base),
                2,
                3,
                (mg.I64, lay.slot_off),
                (mg.I64, lay.data_base),
            ),
        ),
        mg.Step(close, 1, (mg.DEV_COMM, mg.WINDOW, (mg.I64, lay.slot_off))),
    ), _partials(lay.partials(m))


@functools.cache
def _gathered_matmul_fwd(
    m: int, n: int, k: int, world: int, region: tuple, chunks: int
):
    """The forward's consumer: the gated GEMM on the gathered [K, N] weight and
    the call's close."""
    lay = _gather_layout(k, n, world, region, chunks)
    gemm, close = (
        load(spec)
        for spec in specs.gathered_matmul(m, n, k, world, chunks, lay.queue, True)
    )
    # Buffers: the token 0, X 1, Y 2, the split's partials 3.
    return (
        mg.Step(
            gemm,
            lay.grid(m, fwd=True),
            (
                mg.DEV_COMM,
                mg.WINDOW,
                1,
                (mg.WINDOW, lay.data_base),
                2,
                3,
                (mg.I64, lay.slot_off),
                (mg.I64, lay.data_base),
            ),
        ),
        mg.Step(close, 1, (mg.DEV_COMM, mg.WINDOW, (mg.I64, lay.slot_off))),
    ), _partials(lay.partials(m, fwd=True))


def all_gather_start(w, *, region, chunks: int = 1, when=None):
    """Starts gathering a weight sharded on its first axis over the mesh:
    ``w`` is this device's rows, ``[N / P, K]`` BF16. The copy engines put
    them into every peer's window, ``chunks`` row bands at a time, while the
    work traced up to the consumer (:func:`matmul_gathered_t` or
    :func:`matmul_gathered`) runs. Returns its token.

    ``when``, a boolean scalar, skips the gather where it is false, on the
    device: the last step of a prefetch across ``lax.scan`` iterations, where
    a ``lax.cond`` around the start would cost a host round trip per
    iteration on GPU. Nothing may consume a skipped start's token."""
    if w.dtype != jnp.bfloat16:
        raise ValueError(f"w must be bfloat16, got {w.dtype}")
    rows, k = w.shape
    world = _state().world_size
    lay = _gather_site(rows * world, k, region, chunks)
    steps = _gather_start(lay.n, k, world, tuple(region), chunks, when is not None)
    if when is None:
        return mg.chain(steps, w, out_shape=TOKEN)
    pred = jnp.asarray(when).astype(jnp.int32).reshape(1)
    return mg.chain(steps, w, pred, out_shape=TOKEN)


def matmul_gathered_t(token, dy, *, n: int, k: int, region, chunks: int = 1):
    """``dy @ W.T`` with ``W [N, K]`` the weight :func:`all_gather_start`
    gathers in ``region`` (FSDP's data gradient: ``dy [M, K]``, the result
    ``[M, N]`` BF16). Each tile waits only for the rows of W it reads; this
    device's own rows come first. N must be a multiple of 128 of at least 256
    and of P, K a multiple of 128 of at least 512."""
    if dy.dtype != jnp.bfloat16:
        raise ValueError(f"dy must be bfloat16, got {dy.dtype}")
    m, k_dy = dy.shape
    if k_dy != k:
        raise ValueError(f"dy {dy.shape} must have K={k}")
    world = _state().world_size
    _gather_site(n, k, region, chunks)
    steps, partials = _gathered_matmul(m, n, k, world, tuple(region), chunks)
    return mg.chain(
        steps,
        token,
        dy,
        out_shape=(jax.ShapeDtypeStruct((m, n), jnp.bfloat16), partials),
    )[0]


def matmul_gathered(token, x, *, k: int, n: int, region, chunks: int = 1):
    """``x @ W`` with ``W [K, N]`` the weight :func:`all_gather_start`
    gathers in ``region`` (FSDP's forward: W's K rows sharded over the mesh;
    ``x [M, K]``, the result ``[M, N]`` BF16). Every tile reads all of W, so
    it waits for the whole gather, which a gather started ahead of it has
    finished. N must be a multiple of 128 of at least 256, K a multiple of 128
    of at least 512 and of P."""
    if x.dtype != jnp.bfloat16:
        raise ValueError(f"x must be bfloat16, got {x.dtype}")
    m, k_x = x.shape
    if k_x != k:
        raise ValueError(f"x {x.shape} must have K={k}")
    world = _state().world_size
    _gather_site(k, n, region, chunks)
    steps, partials = _gathered_matmul_fwd(m, n, k, world, tuple(region), chunks)
    return mg.chain(
        steps,
        token,
        x,
        out_shape=(jax.ShapeDtypeStruct((m, n), jnp.bfloat16), partials),
    )[0]


def resolve(op: str, params: dict) -> dict:
    """The chain of the fused operator ``op`` with these integer parameters,
    as ``mori_gluon_cco_chain``'s attributes: what a ``mori_fused_op`` custom
    call (emitted by an XLA pass, which has the shapes but not the kernels)
    runs. A region is a control slot and ``data_offset``, from the start of the
    data area (past the control area); a call also names ``workspace``, the
    data bytes the pass laid its regions out in (for the setup on first use).
    Its buffers are those of the matching function here:

    - ``gather_start`` (n, the gathered rows; k, the columns; world, slot,
      data_offset, queue, chunks, when): the weight shard [, the predicate] ->
      the token;
    - ``matmul_gathered_t`` and ``matmul_gathered`` (m, n, k, world, slot,
      data_offset, queue, chunks): the token, dY or X -> the result (the
      split's partials in launch scratch);
    - ``rs_start`` (m, n, k, world, slot, data_offset, region_bytes; walk 0,
      the GEMM core's order): X, dY -> the token (the Stream-K partials in
      launch scratch);
    - ``rs_done`` (m, n, world, slot, data_offset, after): the token and
      ``after`` arrays -> this rank's band."""
    p = {k: int(v) for k, v in params.items()}
    known = (
        "gather_start",
        "matmul_gathered_t",
        "matmul_gathered",
        "rs_start",
        "rs_done",
    )
    if op not in known:
        raise ValueError(f"mori_fused_op: unknown op {op!r}")
    base = gemm_rs_layout.control_area() + p["data_offset"]
    if op in ("gather_start", "matmul_gathered_t", "matmul_gathered"):
        region = (p["slot"], base, p.get("queue", 1))
        chunks = p.get("chunks", 1)
    if op == "gather_start":
        when = bool(p.get("when", 0))
        steps = _gather_start(p["n"], p["k"], p["world"], region, chunks, when)
        return mg.chain_attrs(steps, 2 + int(when))
    if op in ("matmul_gathered_t", "matmul_gathered"):
        build = _gathered_matmul if op == "matmul_gathered_t" else _gathered_matmul_fwd
        (gemm, close), partials = build(
            p["m"], p["n"], p["k"], p["world"], region, chunks
        )
        # The partials, buffer 3 of the JAX op, as launch scratch.
        scratch = (mg.SCRATCH, 4 * partials.shape[0])
        gemm = dataclasses.replace(
            gemm, args=tuple(scratch if a == 3 else a for a in gemm.args)
        )
        return mg.chain_attrs((gemm, close), 3)
    region = (p["slot"], base)
    if op == "rs_start":
        if p.get("walk", 0) != 0:
            raise ValueError("mori_fused_op: rs_start takes walk 0 (no walk table)")
        uncached = bool(_state().workspace.uncached)
        (gemm,), _, partials = _start(
            p["m"], p["n"], p["k"], p["world"], region, 0, uncached
        )
        lay = _layout(p["m"], p["n"], p["world"], region)
        if "region_bytes" in p and lay.bytes - base > p["region_bytes"]:
            raise ValueError(
                f"mori_fused_op: rs_start's region needs {lay.bytes - base} bytes, "
                f"the caller gave it {p['region_bytes']}"
            )
        # The JAX op's buffers: X 0, dY 1, the walk table 2, the token 3, the
        # partials 4. Walk 0 does not read the table: any pointer.
        remap = {2: (mg.WINDOW, 0), 3: 2, 4: (mg.SCRATCH, 4 * partials.shape[0])}
        gemm = dataclasses.replace(
            gemm,
            args=tuple(remap.get(a, a) if isinstance(a, int) else a for a in gemm.args),
        )
        return mg.chain_attrs((gemm,), 3)
    if op == "rs_done":
        n_after = p.get("after", 0)
        steps = _done_steps(p["m"], p["n"], p["world"], region, n_after)
        return mg.chain_attrs(steps, 2 + n_after)
