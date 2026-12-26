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
"""The plain Gluon GEMM and the step that precompiles Gluon kernels.

The kernel runs here through Triton's own launcher; the XLA FFI launcher is
tested against the same code object in tests/python/jax.
"""

import pytest
import torch

pytest.importorskip("triton.experimental.gluon")

from mori.ops._gluon_gemm import plain, tile  # noqa: E402
from mori.ops._gluon_gemm.compile import compile_kernel  # noqa: E402

SIGNATURE = {
    "a_ptr": "*bf16",
    "b_ptr": "*bf16",
    "c_ptr": "*bf16",
    "M": "i32",
    "N": "i32",
    "K": "i32",
    "lda": "i32",
    "ldb": "i32",
    "ldc": "i32",
}


def _constexprs(a_km=False, b_nk=False):
    return dict(
        A_KM=a_km,
        B_NK=b_nk,
        BLOCK_M=plain.BLOCK_M,
        BLOCK_N=plain.BLOCK_N,
        BLOCK_K=plain.BLOCK_K,
    )


def _compile(a_km=False, b_nk=False):
    return compile_kernel(
        plain.plain_gemm,
        signature=SIGNATURE,
        constexprs=_constexprs(a_km, b_nk),
        num_warps=plain.NUM_WARPS,
    )


@pytest.fixture(autouse=True)
def _private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("MORI_JIT_CACHE_DIR", str(tmp_path))


def test_manifest_describes_the_launch(tmp_path):
    art = _compile()
    m = art.manifest
    assert m["symbol"] == "plain_gemm"
    assert m["args"] == [{"name": k, "type": v} for k, v in SIGNATURE.items()]
    assert (m["arch"], m["warp_size"], m["num_warps"]) == ("gfx950", 64, 4)
    assert m["shared"] > 0
    for scratch in ("global", "profile"):
        assert m[f"{scratch}_scratch_size"] >= 0
        assert m[f"{scratch}_scratch_align"] >= 1
    assert art.code_object.is_relative_to(tmp_path / "gluon" / "gfx950")
    assert art.code_object.read_bytes()[:4] == b"\x7fELF"


def test_second_compile_comes_from_the_cache():
    first, second = _compile(), _compile()
    assert first.compiled is not None and second.compiled is None
    assert (second.code_object, second.manifest) == (
        first.code_object,
        first.manifest,
    )
    assert _compile(a_km=True).code_object != first.code_object


def test_extern_libraries_are_part_of_the_variant_by_content(tmp_path):
    from mori.ops._gluon_gemm import compile as gcompile

    def key(lib):
        return gcompile._key(
            plain.plain_gemm, {}, _constexprs(), 4, "gfx950", 64, {"lib": lib}, {}
        )

    a, b, c = tmp_path / "a.bc", tmp_path / "elsewhere" / "b.bc", tmp_path / "c.bc"
    b.parent.mkdir()
    a.write_bytes(b"one library")
    b.write_bytes(b"one library")
    c.write_bytes(b"another library")
    assert key(str(a)) == key(str(b))
    assert key(str(a)) != key(str(c))


def test_launchable_returns_the_kernel_from_the_cache():
    first = _compile()
    again = compile_kernel(
        plain.plain_gemm,
        signature=SIGNATURE,
        constexprs=_constexprs(),
        num_warps=plain.NUM_WARPS,
        launchable=True,
    )
    assert again.compiled is not None
    assert (again.code_object, again.manifest) == (first.code_object, first.manifest)


def test_options_are_part_of_the_variant():
    plain_variant = _compile()
    hinted = compile_kernel(
        plain.plain_gemm,
        signature=SIGNATURE,
        constexprs=_constexprs(),
        num_warps=plain.NUM_WARPS,
        options={"schedule_hint": "mfma-schedule"},
    )
    assert hinted.code_object != plain_variant.code_object
    assert hinted.manifest["options"] == {"schedule_hint": "'mfma-schedule'"}
    assert plain_variant.manifest["options"] == {}


def test_signature_must_cover_every_parameter():
    short = {k: v for k, v in SIGNATURE.items() if k != "ldc"}
    with pytest.raises(ValueError, match="'ldc' has no type"):
        compile_kernel(plain.plain_gemm, signature=short, constexprs=_constexprs())
    with pytest.raises(ValueError, match=r"no parameters \['bias'\]"):
        compile_kernel(
            plain.plain_gemm,
            signature={**SIGNATURE, "bias": "*bf16"},
            constexprs=_constexprs(),
        )


@pytest.mark.parametrize("a_km", [False, True], ids=["MK", "KM"])
@pytest.mark.parametrize("b_nk", [False, True], ids=["KN", "NK"])
@pytest.mark.parametrize("shape", [(512, 384, 320), (300, 200, 200)])
def test_plain_gemm_matches_torch(a_km, b_nk, shape):
    M, N, K = shape
    art = _compile(a_km, b_nk)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    a_stored = a.t().contiguous() if a_km else a
    b_stored = b.t().contiguous() if b_nk else b
    art.compiled[(plain.grid(M, N), 1, 1)](
        a_stored, b_stored, c, M, N, K, M if a_km else K, K if b_nk else N, N
    )
    ref = a.float() @ b.float()
    torch.testing.assert_close(c.float(), ref, atol=2e-2 * ref.abs().max(), rtol=0)


def _run_tile_gemm(M, N, K, workers=None, sk=False):
    workers = workers or tile.workers(M, N)
    art = compile_kernel(
        tile.gemm_km_kn,
        signature={
            "a_ptr": "*bf16",
            "b_ptr": "*bf16",
            "c_ptr": "*bf16",
            "ws_ptr": "*fp32",
            "ctr_ptr": "*i32",
        },
        constexprs=dict(
            M=M, N=N, K=K, WORKERS=workers, GROUP_SIZE_M=tile.GROUP_SIZE_M, SK=sk
        ),
        num_warps=tile.NUM_WARPS,
        options=tile.COMPILE_OPTIONS,
    )
    a = torch.randn(K, M, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    c = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    ws = torch.empty(workers * 4 * 128 * 128, device="cuda", dtype=torch.float32)
    ctr = torch.zeros(workers, device="cuda", dtype=torch.int32)
    art.compiled[(workers, 1, 1)](a, b, c, ws, ctr)
    return art, a.float().T @ b.float(), c.float(), ctr


@pytest.mark.parametrize(
    "shape",
    [(512, 512, 512), (384, 512, 1024), (13696, 5120, 8192), (384, 640, 1024)],
    ids=["whole-tiles", "partial-M", "13696x5120x8192", "half-last-N-tile"],
)
def test_tile_gemm_matches_torch(shape):
    _, ref, c, _ = _run_tile_gemm(*shape)
    torch.testing.assert_close(c, ref, atol=2e-2 * ref.abs().max(), rtol=0)


@pytest.mark.parametrize(
    "shape,workers",
    [((1792, 512, 3072), 4), ((1664, 512, 3072), 4), ((13696, 5120, 8192), 256)],
    ids=["2-tiles-left", "partial-M-left", "13696x5120x8192"],
)
def test_stream_k_tail_matches_torch_and_resets_its_counters(shape, workers):
    assert tile.stream_k_tiles(shape[0], shape[1], workers, shape[2]) > 0
    _, ref, c, ctr = _run_tile_gemm(*shape, workers=workers, sk=True)
    torch.testing.assert_close(c, ref, atol=2e-2 * ref.abs().max(), rtol=0)
    assert not ctr.any()


def test_stream_k_stays_off_when_a_left_tile_gets_one_part():
    assert tile.stream_k_tiles(5120, 5120, 256, 8192) == 0  # 144 left of 400
    assert tile.stream_k_tiles(5120, 7168, 256, 8192) == 48


def _run_mk(M, N, K, b_nk):
    art = compile_kernel(
        tile.gemm_mk,
        signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*bf16"},
        constexprs=dict(
            M=M,
            N=N,
            K=K,
            WORKERS=tile.workers(M, N),
            GROUP_SIZE_M=tile.GROUP_SIZE_M,
            B_NK=b_nk,
        ),
        num_warps=tile.NUM_WARPS,
        options=tile.COMPILE_OPTIONS,
    )
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(*((N, K) if b_nk else (K, N)), device="cuda", dtype=torch.bfloat16)
    c = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    art.compiled[(tile.workers(M, N), 1, 1)](a, b, c)
    return art, a.float() @ (b.float().T if b_nk else b.float()), c.float()


@pytest.mark.parametrize("b_nk", [True, False], ids=["MK,NK", "MK,KN"])
@pytest.mark.parametrize(
    "shape",
    [(512, 512, 512), (384, 512, 1024), (8192, 5120, 7168), (384, 640, 512)],
    ids=["whole-tiles", "partial-M", "8192x5120x7168", "half-last-N-tile"],
)
def test_mk_gemm_matches_torch_without_spills(shape, b_nk):
    art, ref, c = _run_mk(*shape, b_nk)
    torch.testing.assert_close(c, ref, atol=2e-2 * ref.abs().max(), rtol=0)
    assert art.compiled.n_spills == 0


@pytest.mark.parametrize("b_nk", [True, False], ids=["MK,NK", "MK,KN"])
@pytest.mark.parametrize(
    "shape", [(512, 512, 6144), (384, 768, 3072)], ids=["4-tiles", "partial-M"]
)
def test_a_split_along_k_matches_torch_without_spills(shape, b_nk):
    M, N, K = shape
    splits = tile.split_k(M, N, K)
    assert splits > 1
    art = compile_kernel(
        tile.gemm_mk_split,
        signature={
            "a_ptr": "*bf16",
            "b_ptr": "*bf16",
            "c_ptr": "*bf16",
            "ws_ptr": "*fp32",
            "ctr_ptr": "*i32",
        },
        constexprs=dict(M=M, N=N, K=K, SPLITS=splits, B_NK=b_nk),
        num_warps=tile.NUM_WARPS,
        options=tile.COMPILE_OPTIONS,
        launchable=True,
    )
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(*((N, K) if b_nk else (K, N)), device="cuda", dtype=torch.bfloat16)
    c = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    ws = torch.empty(
        tile.split_k_workspace(M, N, K), device="cuda", dtype=torch.float32
    )
    ctr = torch.zeros(256, device="cuda", dtype=torch.int32)
    blocks = -(-M // 256) * -(-N // 256) * splits
    for _ in range(2):  # the counters are back at zero for the next launch
        art.compiled[(blocks, 1, 1)](a, b, c, ws, ctr)
        torch.cuda.synchronize()
        ref = a.float() @ (b.float().T if b_nk else b.float())
        torch.testing.assert_close(c.float(), ref, atol=2e-2 * ref.abs().max(), rtol=0)
        assert int(ctr.abs().sum()) == 0
    assert art.compiled.n_spills == 0


@pytest.mark.parametrize("b_nk", [True, False], ids=["MK,NK", "MK,KN"])
@pytest.mark.parametrize(
    "shape",
    [(2048, 2048, 2048), (2000, 3072, 2048), (384, 640, 512)],
    ids=["1B-output", "partial-M", "N-in-half-tiles"],
)
def test_narrow_tiles_match_whole_tiles_bit_for_bit_without_spills(shape, b_nk):
    M, N, K = shape
    whole, _, _ = _run_mk(M, N, K, b_nk)
    narrow = compile_kernel(
        tile.gemm_mk_narrow,
        signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*bf16"},
        constexprs=dict(
            M=M,
            N=N,
            K=K,
            WORKERS=tile.narrow_workers(M, N),
            GROUP_SIZE_M=tile.GROUP_SIZE_M,
            B_NK=b_nk,
        ),
        num_warps=tile.NUM_WARPS,
        options=tile.COMPILE_OPTIONS,
    )
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(*((N, K) if b_nk else (K, N)), device="cuda", dtype=torch.bfloat16)
    c_whole = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    c_narrow = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    whole.compiled[(tile.workers(M, N), 1, 1)](a, b, c_whole)
    narrow.compiled[(tile.narrow_workers(M, N), 1, 1)](a, b, c_narrow)
    torch.cuda.synchronize()
    assert torch.equal(c_narrow, c_whole)
    ref = a.float() @ (b.float().T if b_nk else b.float())
    torch.testing.assert_close(
        c_narrow.float(), ref, atol=2e-2 * ref.abs().max(), rtol=0
    )
    assert narrow.compiled.n_spills == 0


@pytest.mark.parametrize("b_nk", [True, False], ids=["MK,NK", "MK,KN"])
@pytest.mark.parametrize(
    "shape", [(2048, 2048, 11008), (1000, 1024, 8192)], ids=["1B-gate-up", "partial-M"]
)
def test_a_narrow_split_matches_the_whole_split_bit_for_bit(shape, b_nk):
    M, N, K = shape
    splits = tile.narrow_splits(M, N, K)
    assert tile.narrow(M, N) and splits > 1
    split_sig = {
        "a_ptr": "*bf16",
        "b_ptr": "*bf16",
        "c_ptr": "*bf16",
        "ws_ptr": "*fp32",
        "ctr_ptr": "*i32",
    }
    cx = dict(M=M, N=N, K=K, SPLITS=splits, B_NK=b_nk)
    kw = dict(num_warps=tile.NUM_WARPS, options=tile.COMPILE_OPTIONS)
    narrow = compile_kernel(
        tile.gemm_mk_narrow_split, signature=split_sig, constexprs=cx, **kw
    )
    whole = compile_kernel(tile.gemm_mk_split, signature=split_sig, constexprs=cx, **kw)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(*((N, K) if b_nk else (K, N)), device="cuda", dtype=torch.bfloat16)
    m_tiles = -(-M // 256)
    narrow_ws = torch.empty(
        tile.narrow_split_workspace(M, N, K, splits), device="cuda", dtype=torch.float32
    )
    whole_ws = torch.empty(
        m_tiles * -(-N // 256) * splits * 256 * 256, device="cuda", dtype=torch.float32
    )
    ctr = torch.zeros(256, device="cuda", dtype=torch.int32)
    c_narrow = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    c_whole = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    whole.compiled[(m_tiles * -(-N // 256) * splits, 1, 1)](
        a, b, c_whole, whole_ws, ctr
    )
    for _ in range(2):  # the counters are back at zero for the next launch
        narrow.compiled[(m_tiles * (N // 128) * splits, 1, 1)](
            a, b, c_narrow, narrow_ws, ctr
        )
        torch.cuda.synchronize()
        assert torch.equal(c_narrow, c_whole)
        assert int(ctr.abs().sum()) == 0
    assert narrow.compiled.n_spills == 0


def test_the_down_projection_data_gradient_has_a_half_last_tile():
    # dX[8192, 13696] = dY @ W[13696, 5120]^T: 53 tiles and a half along N.
    art, ref, c = _run_mk(8192, 13696, 5120, True)
    torch.testing.assert_close(c, ref, atol=2e-2 * ref.abs().max(), rtol=0)
    assert art.compiled.n_spills == 0


@pytest.mark.parametrize(
    "shape,workers,sk",
    [
        ((512, 512, 512), None, False),
        ((384, 512, 1024), None, False),
        ((1664, 512, 3072), 4, True),
        ((13696, 5120, 8192), 256, True),
        ((5120, 13696, 8192), 256, True),
    ],
    ids=[
        "whole-tiles",
        "partial-M",
        "stream-k",
        "stream-k-13696x5120x8192",
        "half-N-5120x13696x8192-no-tail",
    ],
)
def test_tile_gemm_does_not_spill(shape, workers, sk):
    art, _, _, _ = _run_tile_gemm(*shape, workers=workers, sk=sk)
    assert art.compiled.n_spills == 0
    assert "scratch_" not in art.compiled.asm["amdgcn"].split(".end_amdhsa_kernel")[0]
