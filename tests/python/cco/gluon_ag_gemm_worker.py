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
"""One rank of the Gluon all-gather + GEMM (data gradient) test (torchrun).

Runs CALLS calls back to back with no host synchronisation, each with new
weight rows and output gradient, then checks every call's dX against the split
path with the same arithmetic: the weight gathered with torch.distributed, the
same GEMM core. Prints one RESULT_JSON line on rank 0 with every rank's result.

Environment: AG_MODE (dgrad, the default: dX[M, N] = dY[M, K] @ W[N, K]^T with
W's N rows gathered; fwd: Y[M, N] = X[M, K] @ W[K, N] with W's K rows
gathered), AG_SHAPE=M,N,K (default 1024,5120,1024: shards of 640 rows on 8
ranks, so tiles straddle two ranks' rows), AG_WHEN=1 (the predicated start
kernels, after one start skipped on the device, which must leave the region
alone; needs AG_POST=0), AG_CHUNKS (default 1), AG_CALLS
(default 3), AG_POST (default 1: the GEMM's block 0 posts; 0: the post kernel
does, before it). The negative control: AG_HOLD_RANK=r holds rank r on the GPU
before each of its shard copies and posts, and AG_GATE=0 drops the wait, so
the other ranks read r's rows of the call before.
"""

import json
import os
import time

import torch
import torch.distributed as dist

from mori.cco import CCODevCommRequirements, Communicator, UniqueId
from mori.ir.gluon import cco as gcco
from mori.ops._gluon_gemm import ag_gemm, gemm_rs, tile
from mori.ops._gluon_gemm.compile import compile_kernel
from mori.tensor_utils import from_gpu_ptr


def main():
    m, n, k = map(int, os.environ.get("AG_SHAPE", "1024,5120,1024").split(","))
    fwd = os.environ.get("AG_MODE", "dgrad") == "fwd"
    calls = int(os.environ.get("AG_CALLS", "3"))
    gate = int(os.environ.get("AG_GATE", "1"))
    post_in_gemm = int(os.environ.get("AG_POST", "1"))
    when = os.environ.get("AG_WHEN") == "1"
    assert not (when and post_in_gemm), "AG_WHEN starts the gathers by their own kernel"
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    # The gathered weight: [N, K] for the data gradient, [K, N] for the forward.
    rows, cols = (k, n) if fwd else (n, k)
    lay = ag_gemm.Layout(
        rows, cols, world, chunks=int(os.environ.get("AG_CHUNKS", "1"))
    )

    uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    vmm = -(-(2 * lay.bytes + (64 << 20)) // (2 << 20)) * (2 << 20)
    comm = Communicator.init(world, rank, UniqueId.from_bytes(uid[0]), per_rank_vmm=vmm)
    mem = comm.alloc_mem(lay.bytes)
    win = comm.register_window(mem.ptr, lay.bytes)
    reqs = CCODevCommRequirements()
    reqs.sdma_queue_count = lay.queue + 1
    dev_comm = comm.create_dev_comm(reqs)
    from_gpu_ptr(mem.ptr, (gemm_rs.control_area(),), torch.uint8).zero_()
    torch.cuda.synchronize()
    dist.barrier()

    libs = gcco.get_extern_libs()
    handles = {"dev_comm": "u64", "win": "u64"}
    pred = {"when_ptr": "*i32"} if when else {}
    copy = compile_kernel(
        ag_gemm.copy_shard_when if when else ag_gemm.copy_shard,
        signature={
            **handles,
            "w_ptr": "*bf16",
            "gathered_ptr": "*bf16",
            **pred,
            "slot_off": "i64",
        },
        constexprs=lay.copy_constexprs(),
        num_warps=4,
        extern_libs=libs,
        launchable=True,
    ).compiled
    gemm = compile_kernel(
        ag_gemm.gemm_fwd if fwd else ag_gemm.gemm_dgrad,
        signature={
            **handles,
            "x_ptr" if fwd else "dy_ptr": "*bf16",
            "w_ptr": "*bf16",
            "c_ptr": "*bf16",
            "ws_ptr": "*fp32",
            "slot_off": "i64",
            "data_off": "i64",
        },
        constexprs=(lay.fwd_constexprs if fwd else lay.gemm_constexprs)(
            m, post=post_in_gemm, gate=gate
        ),
        num_warps=tile.NUM_WARPS,
        extern_libs=libs,
        options=tile.COMPILE_OPTIONS,
        launchable=True,
    ).compiled
    post = compile_kernel(
        ag_gemm.post_when if when else ag_gemm.post,
        signature={**handles, **pred, "data_off": "i64"},
        constexprs=lay.post_constexprs(),
        num_warps=1,
        extern_libs=libs,
        launchable=True,
    ).compiled
    close = compile_kernel(
        ag_gemm.close,
        signature={**handles, "slot_off": "i64"},
        constexprs=lay.close_constexprs(),
        num_warps=1,
        extern_libs=libs,
        launchable=True,
    ).compiled
    # The reference does the same arithmetic as the gated GEMM, a split or a
    # Stream-K tail included.
    splits = lay.splits(m, fwd)
    tail = lay.tail(m, fwd)
    ref_args = ()
    if tail > 1:
        core = compile_kernel(
            tile.gemm_mk_tail,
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
                WORKERS=tile.workers(m, n),
                GROUP_SIZE_M=tile.GROUP_SIZE_M,
                B_NK=not fwd,
                TAIL=tail,
            ),
            num_warps=tile.NUM_WARPS,
            options=tile.COMPILE_OPTIONS,
            launchable=True,
        ).compiled
        ref_args = (
            torch.empty(lay.partials(m, fwd), device="cuda", dtype=torch.float32),
            torch.zeros(256, device="cuda", dtype=torch.int32),
        )
    elif splits > 1:
        core = compile_kernel(
            tile.gemm_mk_split,
            signature={
                "a_ptr": "*bf16",
                "b_ptr": "*bf16",
                "c_ptr": "*bf16",
                "ws_ptr": "*fp32",
                "ctr_ptr": "*i32",
            },
            constexprs=dict(M=m, N=n, K=k, SPLITS=splits, B_NK=not fwd),
            num_warps=tile.NUM_WARPS,
            options=tile.COMPILE_OPTIONS,
            launchable=True,
        ).compiled
        ref_args = (
            torch.empty(lay.partials(m, fwd), device="cuda", dtype=torch.float32),
            torch.zeros(256, device="cuda", dtype=torch.int32),
        )
    else:
        core = compile_kernel(
            tile.gemm_mk,
            signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*bf16"},
            constexprs=dict(
                M=m,
                N=n,
                K=k,
                WORKERS=tile.workers(m, n),
                GROUP_SIZE_M=tile.GROUP_SIZE_M,
                B_NK=not fwd,
            ),
            num_warps=tile.NUM_WARPS,
            options=tile.COMPILE_OPTIONS,
            launchable=True,
        ).compiled
    partials = torch.empty(
        max(1, lay.partials(m, fwd)), device="cuda", dtype=torch.float32
    )
    # The reference's own grid: whole tiles (split or persistent), whatever
    # tiles the gated GEMM takes (narrow ones give the same results).
    whole_tiles = -(-m // tile.BLOCK_M) * -(-n // tile.BLOCK_N)
    ref_grid = whole_tiles * splits if splits > 1 else tile.workers(m, n)

    dc, wh = dev_comm.ptr, win.handle
    gathered = from_gpu_ptr(mem.ptr + lay.data_base, (rows, cols), torch.bfloat16)
    gen = torch.Generator(device="cuda")
    plan = []
    for call in range(calls):
        gen.manual_seed(1000 * call + rank)
        w = torch.randn(
            lay.shard_rows, cols, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        dy = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
        out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        plan.append((w, dy, out))
    yes = torch.ones(1, device="cuda", dtype=torch.int32)
    go = (yes,) if when else ()
    untouched = None
    if when:  # a start skipped on the device must leave every slot alone
        gathered.fill_(7.0)
        torch.cuda.synchronize()
        dist.barrier()
        copy[(lay.copy_grid(), 1, 1)](
            dc, wh, plan[0][0], gathered, torch.zeros_like(yes), lay.slot_off
        )
        post[(1, 1, 1)](dc, wh, torch.zeros_like(yes), lay.data_base)
        torch.cuda.synchronize()
        time.sleep(0.2)
        dist.barrier()
        untouched = bool((gathered == 7.0).all())
        dist.barrier()
    hold = int(os.environ.get("AG_HOLD_RANK", "-1")) == rank
    for w, dy, out in plan:
        if hold:
            torch.cuda._sleep(200_000_000)
        copy[(lay.copy_grid(), 1, 1)](dc, wh, w, gathered, *go, lay.slot_off)
        if not post_in_gemm:
            post[(1, 1, 1)](dc, wh, *go, lay.data_base)
        gemm[(lay.grid(m, fwd), 1, 1)](
            dc, wh, dy, gathered, out, partials, lay.slot_off, lay.data_base
        )
        close[(1, 1, 1)](dc, wh, lay.slot_off)
    torch.cuda.synchronize()

    results = []
    for call, (w, dy, out) in enumerate(plan):
        shards = [torch.empty_like(w.cpu()) for _ in range(world)]
        dist.all_gather(shards, w.cpu())
        whole = torch.cat(shards).cuda()
        ref = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        core[(ref_grid, 1, 1)](dy, whole, ref, *ref_args)
        torch.cuda.synchronize()
        results.append(
            dict(
                call=call,
                exact=bool(torch.equal(out, ref)),
                mismatches=int((out != ref).sum()),
            )
        )
    per_rank = [None] * world
    dist.all_gather_object(
        per_rank,
        dict(
            rank=rank,
            uncached=bool(mem.uncached),
            skipped_untouched=untouched,
            calls=results,
        ),
    )
    if rank == 0:
        print(
            "RESULT_JSON " + json.dumps(dict(shape=[m, n, k], ranks=per_rank)),
            flush=True,
        )
    dev_comm.close()
    comm.destroy()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
