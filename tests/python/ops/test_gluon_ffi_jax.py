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
"""The XLA FFI target that launches precompiled Gluon kernels, mori_gluon_call.

The same kernel launched through jax-triton is the reference for the launch
ABI: equal output bits and equal time mean the arguments, the hidden scratch
pointers and the launch configuration are those Triton's own launcher uses.
"""

import time

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("triton.experimental.gluon")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, PartitionSpec as P  # noqa: E402

import mori.jax  # noqa: E402,F401  (registers the FFI targets)
from mori.jax import gluon  # noqa: E402
from mori.ops._gluon_gemm import plain  # noqa: E402

LAYOUTS = [(False, False), (False, True), (True, False), (True, True)]
LAYOUT_IDS = ["MK,KN", "MK,NK", "KM,KN", "KM,NK"]


def _operands(M, N, K, a_km, b_nk, seed=0):
    ka, kb = jax.random.split(jax.random.key(seed))
    a = jax.random.normal(ka, (M, K), jnp.bfloat16)
    b = jax.random.normal(kb, (K, N), jnp.bfloat16)
    return a, b, (a.T if a_km else a), (b.T if b_nk else b)


def _matmul(a_km, b_nk):
    return jax.jit(lambda x, y: gluon.plain_matmul(x, y, a_km=a_km, b_nk=b_nk))


@pytest.mark.parametrize("a_km,b_nk", LAYOUTS, ids=LAYOUT_IDS)
@pytest.mark.parametrize("shape", [(512, 384, 320), (300, 200, 200)])
def test_plain_matmul_matches_jnp_dot(a_km, b_nk, shape):
    a, b, a_stored, b_stored = _operands(*shape, a_km, b_nk)
    c = _matmul(a_km, b_nk)(a_stored, b_stored)
    ref = jnp.dot(a, b, preferred_element_type=jnp.float32)
    assert c.shape == ref.shape and c.dtype == jnp.bfloat16
    err = jnp.max(jnp.abs(c.astype(jnp.float32) - ref)) / jnp.max(jnp.abs(ref))
    assert float(err) < 1e-2


def test_call_sites_keep_their_own_launch():
    a, b, _, b_nk = _operands(512, 384, 320, False, True)
    f = jax.jit(
        lambda x, y, y_nk: (
            gluon.plain_matmul(x, y),
            gluon.plain_matmul(x.T, y_nk, a_km=True, b_nk=True),
            gluon.plain_matmul(x[:300], y[:, :200]),
        )
    )
    ref = jnp.dot(a, b, preferred_element_type=jnp.float32)
    for c, r in zip(f(a, b, b_nk), (ref, ref, ref[:300, :200])):
        err = jnp.max(jnp.abs(c.astype(jnp.float32) - r)) / jnp.max(jnp.abs(r))
        assert c.shape == r.shape and float(err) < 1e-2


def test_plain_matmul_on_every_device():
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("needs two or more GPUs")
    n, (M, N, K) = len(devices), (512, 640, 384)
    a = jax.random.normal(jax.random.key(0), (n * M, K), jnp.bfloat16)
    b = jax.random.normal(jax.random.key(1), (n, K, N), jnp.bfloat16)
    f = jax.jit(
        jax.shard_map(
            lambda x, y: gluon.plain_matmul(x, y[0])[None],
            mesh=Mesh(np.array(devices), ("x",)),
            in_specs=(P("x"), P("x")),
            out_specs=P("x"),
        )
    )
    c = f(a, b).astype(jnp.float32)
    ref = jnp.einsum(
        "dmk,dkn->dmn", a.reshape(n, M, K).astype(jnp.float32), b.astype(jnp.float32)
    )
    assert float(jnp.max(jnp.abs(c - ref)) / jnp.max(jnp.abs(ref))) < 1e-2


def test_call_checks_the_signature():
    art = gluon.plain_gemm_artifact()
    a = jnp.zeros((256, 256), jnp.bfloat16)
    out = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    with pytest.raises(ValueError, match="then 5 i32 scalars"):
        gluon.call(art, 1, a, a, out_shape=out, scalars=(256,) * 5)
    with pytest.raises(ValueError, match=r"b_ptr is \*bf16, got float32"):
        gluon.call(art, 1, a, a.astype(jnp.float32), out_shape=out, scalars=(256,) * 6)
    with pytest.raises(ValueError, match="contracting dimensions differ"):
        gluon.plain_matmul(a, jnp.zeros((128, 256), jnp.bfloat16))


def _median_ms(f, *xs, n=50):
    for _ in range(5):
        f(*xs).block_until_ready()
    times = []
    for _ in range(n):
        start = time.perf_counter()
        f(*xs).block_until_ready()
        times.append(time.perf_counter() - start)
    return float(np.median(times)) * 1e3


@pytest.mark.parametrize("a_km,b_nk", [LAYOUTS[0], LAYOUTS[3]], ids=["MK,KN", "KM,NK"])
@pytest.mark.parametrize("shape", [(300, 200, 200), (4096, 4096, 4096)])
def test_same_kernel_through_jax_triton(a_km, b_nk, shape):
    jt = pytest.importorskip("jax_triton")

    def via_jax_triton(a, b):
        M, K = a.shape[::-1] if a_km else a.shape
        N = b.shape[0] if b_nk else b.shape[1]
        c = jax.new_ref(jnp.zeros((M, N), jnp.bfloat16))
        jt.triton_call(
            a,
            b,
            c,
            M,
            N,
            K,
            a.shape[1],
            b.shape[1],
            N,
            kernel=plain.plain_gemm,
            out_type=(),
            grid=(plain.grid(M, N),),
            num_warps=plain.NUM_WARPS,
            A_KM=a_km,
            B_NK=b_nk,
            BLOCK_M=plain.BLOCK_M,
            BLOCK_N=plain.BLOCK_N,
            BLOCK_K=plain.BLOCK_K,
        )
        return c[...]

    _, _, a_stored, b_stored = _operands(*shape, a_km, b_nk, seed=1)
    ours, theirs = _matmul(a_km, b_nk), jax.jit(via_jax_triton)
    np.testing.assert_array_equal(
        np.asarray(ours(a_stored, b_stored)), np.asarray(theirs(a_stored, b_stored))
    )
    t_ours = _median_ms(ours, a_stored, b_stored)
    t_theirs = _median_ms(theirs, a_stored, b_stored)
    assert (
        t_ours < 1.1 * t_theirs
    ), f"mori {t_ours:.3f} ms, jax-triton {t_theirs:.3f} ms"
