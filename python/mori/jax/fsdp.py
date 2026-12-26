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
"""FSDP linear layers of a scanned block on MORI's fused operators.

Every weight of the block is sharded on its first axis over the mesh. Each
linear layer ``y = h @ W`` runs its forward and data gradient on the gathered
weight (``mori.jax.fused.matmul_gathered`` / ``matmul_gathered_t``) and its
weight gradient as GEMM + reduce-scatter (``matmul_reduce_scatter_start`` /
``_done``), with every gather started a layer ahead of its consumer:

- forward: the linear's forward consumes its site's gather of this layer's
  weight, then starts the site's gather of the next layer's (skipped on the
  device in the last layer);
- backward, ``backward="linear"`` (the default): the linear's backward starts
  the gather of the linear the backward reaches next, the one before it in
  the block (the first linear's starts the previous layer's last, skipped
  below layer 0), then consumes its own; ``backward="layer"``: the linear's
  backward consumes its site's gather, then starts the site's gather of the
  previous layer's weight. The backward's copy engines also carry the weight
  gradients' reduce-scatters, which a gather queue kept full a layer ahead
  slows where the GEMMs are short: in a 48-layer model's training step, a
  linear ahead was faster at 2,048 tokens per GPU (0.2444 against 0.2583 s)
  and a layer ahead at 8,192 (0.7064 against 0.7113 s).

The gathers share one SDMA queue, so they land in the order they start, which
is the order their GEMMs need them. The forward's tokens live in an int32
vector with a slot per site, which the scan carries; every forward consumer
takes the whole vector as its ordering operand, so XLA launches each start
before the next linear's GEMM rather than just before its own consumer. The
backward's travel as the cotangents of float32 carriers, one per site: a
site's carrier passes through its consumer, so the site's next start cannot
refill the region before the consumer has read it, and each start is pinned
before a weight gradient's GEMM, so XLA does not move it next to its consumer.
Usage::

    block = fsdp.Block(mesh, {"w_up": (d, f), "w_down": (f, d)}, layers=L)
    cco.init(mesh, workspace_bytes=block.workspace_bytes, sdma_queues=2)

    def loss_fn(params, x):
        carry = block.begin(params)              # the stacked weights [L, ...]
        def body(state, lp):
            x, carry = state
            lin = block.layer(carry, lp, lp["idx"])
            x = x + lin("w_down", jax.nn.silu(lin("w_up", x)))
            return (x, lin.carry), None
        xs = {**params, "idx": jnp.arange(L)}
        (x, carry), _ = jax.lax.scan(body, (x, carry), xs)
        x = block.end(x, carry)                  # required: starts the backward's first gathers
        return loss(x)

``begin`` and ``end`` must bracket the scan in the same traced function, and
every layer must call every linear once, in the order of ``weights``.
"""

import functools

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from mori.jax import fused
from mori.ops._gluon_gemm import ag_gemm, gemm_rs

_I32, _F32 = jnp.int32, jnp.float32


class Block:
    """The FSDP linear layers of one scanned block: their call sites in the
    workspace and the placement of their gathers.

    ``weights`` maps each linear's name to its global weight shape ``(rows,
    columns)``, in the order the block calls them; ``layers`` is the scan's
    length; ``walk`` the weight gradients' tile order
    (``matmul_reduce_scatter_start``); ``backward`` where the backward starts
    its gathers, ``"linear"`` or ``"layer"`` ahead (module docstring);
    ``gathered`` the linears whose data gradient runs on the gathered weight
    (all by default), the others' on XLA's (``dy @ w.T``, XLA gathering w),
    which keeps their gathers off the copy engines the backward's
    reduce-scatters also use."""

    def __init__(
        self,
        mesh,
        weights: dict,
        *,
        layers: int,
        walk: int = 0,
        backward="linear",
        gathered=None,
        axis=None,
    ):
        if backward not in ("linear", "layer"):
            raise ValueError(f"backward={backward!r}: 'linear' or 'layer'")
        gathered = frozenset(weights if gathered is None else gathered)
        if not gathered <= set(weights):
            raise ValueError(f"gathered={sorted(gathered)} not all in the weights")
        self.mesh = mesh
        self.axis = axis or mesh.axis_names[0]
        self.world = mesh.shape[self.axis]
        self.names = tuple(weights)
        self.shapes = {k: tuple(v) for k, v in weights.items()}
        self.layers = layers
        self.walk = walk
        self.backward = backward
        self.gathered = gathered
        shapes = [self.shapes[k] for k in self.names]
        regions = fused.regions(shapes, self.world, gathers=shapes)
        self._rs = dict(zip(self.names, regions[: len(shapes)]))
        self._ag = dict(zip(self.names, regions[len(shapes) :]))
        self._stacked = None

    @property
    def workspace_bytes(self) -> int:
        """The workspace ``mori.jax.cco.init`` needs for this block."""
        end = gemm_rs.control_area()
        for name in self.names:
            rows, cols = self.shapes[name]
            slot, base = self._rs[name]
            end = max(
                end,
                gemm_rs.Layout(rows, cols, self.world, slot=slot, data_base=base).bytes,
            )
            slot, base, queue = self._ag[name]
            lay = ag_gemm.Layout(
                rows, cols, self.world, slot=slot, data_base=base, queue=queue
            )
            end = max(end, lay.bytes)
        return end

    def _smap(self, fn, in_specs, out_specs):
        return jax.shard_map(
            fn, mesh=self.mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False
        )

    @functools.cache
    def _start(self, name: str, predicated: bool):
        region = self._ag[name]
        w_spec = P(self.axis, None)
        if predicated:

            def when(w, go):
                return fused.all_gather_start(w, region=region, when=go)

            return self._smap(when, (w_spec, P()), P(self.axis))

        def always(w):
            return fused.all_gather_start(w, region=region)

        return self._smap(always, (w_spec,), P(self.axis))

    def _act_spec(self, ndim: int):
        return P(self.axis, *([None] * (ndim - 1)))

    @functools.cache
    def _forward(self, name: str, ndim: int):
        rows, cols = self.shapes[name]
        region = self._ag[name]

        def fn(tokens, h):
            y = fused.matmul_gathered(
                tokens, h.reshape(-1, rows), k=rows, n=cols, region=region
            )
            return y.reshape(*h.shape[:-1], cols)

        spec = self._act_spec(ndim)
        return self._smap(fn, (P(self.axis, None), spec), spec)

    @functools.cache
    def _data_gradient(self, name: str, ndim: int):
        rows, cols = self.shapes[name]
        region = self._ag[name]

        def fn(tokens, dy):
            dh = fused.matmul_gathered_t(
                tokens, dy.reshape(-1, cols), n=rows, k=cols, region=region
            )
            return dh.reshape(*dy.shape[:-1], rows)

        spec = self._act_spec(ndim)
        return self._smap(fn, (P(self.axis), spec), spec)

    @functools.cache
    def _weight_gradient(self, name: str, ndim: int):
        rows, cols = self.shapes[name]
        region = self._rs[name]
        spec = self._act_spec(ndim)

        def start(h, dy):
            return fused.matmul_reduce_scatter_start(
                h.reshape(-1, rows), dy.reshape(-1, cols), region=region, walk=self.walk
            )

        def done(token, h, dh):
            return fused.matmul_reduce_scatter_done(
                token, dh, m=rows, n=cols, k=h.size // rows, region=region
            )

        return (
            self._smap(start, (spec, spec), P(self.axis)),
            self._smap(done, (P(self.axis), spec, spec), P(self.axis, None)),
        )

    def _backward_site(self, name: str) -> str:
        """The site whose gather this linear's backward starts."""
        if self.backward == "layer":
            return name
        return self.names[self.names.index(name) - 1]

    @functools.cache
    def _linear(self, name: str, ndim: int):
        """One linear layer as a custom VJP over (h, w, the forward tokens,
        the backward tokens' carrier, the weights the forward's and the
        backward's starts gather, and their predicates)."""
        slot = self.names.index(name)
        forward = self._forward(name, ndim)
        data_gradient = self._data_gradient(name, ndim)
        wg_start, wg_done = self._weight_gradient(name, ndim)
        start = self._start(name, True)
        bwd_site = self._backward_site(name)
        bwd_slot = self.names.index(bwd_site)
        bwd_start = self._start(bwd_site, True)
        ahead = self.backward == "linear"
        gathered = name in self.gathered
        starts = bwd_site in self.gathered  # whether this backward starts a gather

        @jax.custom_vjp
        def linear(h, w, fwd_tokens, bwd_carrier, w_next, w_prev, go_next, go_prev):
            out, _ = linear_fwd(
                h, w, fwd_tokens, bwd_carrier, w_next, w_prev, go_next, go_prev
            )
            return out

        def linear_fwd(h, w, fwd_tokens, bwd_carrier, w_next, w_prev, go_next, go_prev):
            y = forward(fwd_tokens, h)
            # The next layer's gather refills the site's region once this
            # GEMM (and its close) has read it.
            y, w_next = jax.lax.optimization_barrier((y, w_next))
            fwd_tokens = fwd_tokens.at[:, slot].set(start(w_next, go_next))
            return (y, fwd_tokens, bwd_carrier), (
                h,
                None if gathered else w,
                w_prev if starts else None,
                go_prev if starts else None,
            )

        def start_into(tokens, w_prev, go_prev):
            # The site's carrier has passed the site's last consumer.
            w_prev, after = jax.lax.optimization_barrier((w_prev, tokens[bwd_slot]))
            started = jax.lax.bitcast_convert_type(bwd_start(w_prev, go_prev), _F32)
            return tokens[:bwd_slot] + (started,) + tokens[bwd_slot + 1 :]

        def linear_bwd(res, cts):
            h, w, w_prev, go_prev = res
            dy, _, tokens = cts
            if (
                ahead and starts
            ):  # the next consumer's gather, pinned before this weight gradient's GEMM
                tokens = start_into(tokens, w_prev, go_prev)
                h, dy, pinned = jax.lax.optimization_barrier((h, dy, tokens[bwd_slot]))
                tokens = tokens[:bwd_slot] + (pinned,) + tokens[bwd_slot + 1 :]
            wg = wg_start(h, dy)
            dy, wg = jax.lax.optimization_barrier((dy, wg))
            if gathered:
                dh = data_gradient(jax.lax.bitcast_convert_type(tokens[slot], _I32), dy)
                dh, consumed = jax.lax.optimization_barrier((dh, tokens[slot]))
                tokens = tokens[:slot] + (consumed,) + tokens[slot + 1 :]
            else:
                dh = jnp.einsum("...n,kn->...k", dy, w)
            if (
                not ahead and starts
            ):  # the site's previous layer, once its region has been read,
                # pinned before whatever takes this linear's input gradient
                tokens = start_into(tokens, w_prev, go_prev)
                dh, pinned = jax.lax.optimization_barrier((dh, tokens[bwd_slot]))
                tokens = tokens[:bwd_slot] + (pinned,) + tokens[bwd_slot + 1 :]
            dw = wg_done(wg, h, dh)
            return dh, dw, None, tokens, None, None, None, None

        linear.defvjp(linear_fwd, linear_bwd)
        return linear

    def begin(self, stacked: dict):
        """Before the scan: keeps the stacked weights (``[layers, rows,
        columns]`` per name, no gradient through these copies) for the
        layers' next and previous weights, and starts layer 0's gathers.
        Returns the scan's token carry."""
        self._stacked = tuple(jax.lax.stop_gradient(stacked[k]) for k in self.names)
        tokens = jnp.stack(
            [self._start(k, False)(w[0]) for k, w in zip(self.names, self._stacked)],
            axis=1,
        )
        spec = NamedSharding(self.mesh, P(self.axis))
        carriers = tuple(
            jax.lax.with_sharding_constraint(jnp.zeros((self.world,), _F32), spec)
            for _ in self.names
        )
        return tokens, carriers

    def layer(self, carry, layer_weights: dict, index):
        """The linear layers of the layer ``index`` (a traced scalar: the
        scan's position), given the scan's carry and this layer's weights."""
        if self._stacked is None:
            raise RuntimeError("Block.layer before Block.begin")
        return _Layer(self, carry, layer_weights, index)

    def end(self, x, carry):
        """After the scan: ``x`` unchanged; in the backward, which runs this
        first, it starts the last layer's gathers for the data gradients."""
        _, carrier = carry
        last = tuple(w[self.layers - 1] for w in self._stacked)
        self._stacked = None
        return self._end()(x, carrier, last)

    @functools.cache
    def _end(self):
        # A layer ahead, every gathered site's last-layer gather; a linear
        # ahead, only the last linear's, the backward's first consumer.
        first = 0 if self.backward == "layer" else len(self.names) - 1
        starts = [self._start(k, False) for k in self.names]
        go = [i >= first and k in self.gathered for i, k in enumerate(self.names)]

        @jax.custom_vjp
        def end(x, carrier, last):
            return x

        def end_bwd(last, ct_x):
            tokens = tuple(
                starts[i](w) if go[i] else jnp.zeros((self.world,), _I32)
                for i, w in enumerate(last)
            )
            ct_x, tokens = jax.lax.optimization_barrier((ct_x, tokens))
            carriers = tuple(jax.lax.bitcast_convert_type(t, _F32) for t in tokens)
            return ct_x, carriers, (None,) * len(last)

        end.defvjp(lambda x, carrier, last: (x, last), end_bwd)
        return end


class _Layer:
    """One layer's linear layers: call ``lin(name, h)`` for each, in order,
    then hand ``lin.carry`` to the scan."""

    def __init__(self, block: Block, carry, weights: dict, index):
        self._block = block
        self._fwd_tokens, self._bwd_carrier = carry
        self._weights = weights
        last = block.layers - 1
        self._index = index
        self._next = jnp.minimum(index + 1, last)
        self._prev = jnp.maximum(index - 1, 0)
        self._go_next = index < last
        self._go_prev = index > 0

    def __call__(self, name: str, h):
        block = self._block
        slot = block.names.index(name)
        stacked = block._stacked[slot]
        w_next = jax.lax.dynamic_index_in_dim(stacked, self._next, 0, keepdims=False)
        # The weight the backward's start gathers, and whether it runs. A
        # linear ahead, it is this layer's previous linear's (its own weight,
        # which the backward keeps anyway, not a copy), but for the first.
        if block.backward == "linear" and slot > 0:
            w_prev = self._weights[block.names[slot - 1]]
            go_prev = self._index >= 0
        else:
            source = block._stacked[block.names.index(block._backward_site(name))]
            w_prev = jax.lax.dynamic_index_in_dim(source, self._prev, 0, keepdims=False)
            go_prev = self._go_prev
        y, self._fwd_tokens, self._bwd_carrier = block._linear(name, h.ndim)(
            h,
            self._weights[name],
            self._fwd_tokens,
            self._bwd_carrier,
            w_next,
            w_prev,
            self._go_next,
            go_prev,
        )
        return y

    @property
    def carry(self):
        return self._fwd_tokens, self._bwd_carrier
