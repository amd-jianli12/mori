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
"""One rank of the Gluon GEMM + reduce-scatter test (torchrun).

Runs CALLS calls back to back with no host synchronisation, each with its own
operands, then checks every call's band against the split path with the same
arithmetic: the same GEMM core on each rank, its BF16 partials summed in FP32
in rank order. Prints one RESULT_JSON line on rank 0 with every rank's result.

Environment: RS_SHAPE=M,N,K (default 1600,512,1024: bands of 200 rows, so tiles
straddle bands), or several separated by ";", which the calls take in turn in
one window sharing its control region; RS_CALLS (default 3), RS_WALK (default 1, the chunk-major
walk; 0 the GEMM core's order). The negative control: RS_HOLD_RANK=r
holds rank r on the GPU before each of its reduces, and RS_NO_BARRIER=1 drops
the closing barrier, so the other ranks' next call refills r's receive slots
while r still reduces from them.
"""

import json
import os

import torch
import torch.distributed as dist

from mori.cco import CCODevCommRequirements, Communicator, UniqueId
from mori.ir.gluon import cco as gcco
from mori.ops._gluon_gemm import gemm_rs, tile
from mori.ops._gluon_gemm.compile import compile_kernel
from mori.tensor_utils import from_gpu_ptr


def _kernels(lay, k, walk, sk, ctr_order):
    libs = gcco.get_extern_libs()
    handles = {"dev_comm": "u64", "win": "u64"}
    gemm = compile_kernel(
        gemm_rs.gemm,
        signature={
            **handles,
            "x_ptr": "*bf16",
            "dy_ptr": "*bf16",
            "c_ptr": "*bf16",
            "walk_ptr": "*i32",
            "ws_ptr": "*fp32",
            "ctr_ptr": "*i32",
            "slot_off": "i64",
            "data_off": "i64",
        },
        constexprs=lay.gemm_constexprs(k, walk=walk, sk=sk, ctr_order=ctr_order),
        num_warps=tile.NUM_WARPS,
        extern_libs=libs,
        options=tile.COMPILE_OPTIONS,
        launchable=True,
    )
    flags = {
        name: compile_kernel(
            fn,
            signature={**handles, "slot_off": "i64"},
            constexprs=lay.flags_constexprs(),
            num_warps=1,
            extern_libs=libs,
            launchable=True,
        )
        for name, fn in (("drain", gemm_rs.drain), ("barrier", gemm_rs.barrier))
    }
    reduce = compile_kernel(
        gemm_rs.reduce,
        signature={**handles, "out_ptr": "*bf16", "data_off": "i64"},
        constexprs=lay.reduce_constexprs(),
        num_warps=4,
        extern_libs=libs,
        launchable=True,
    )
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
            M=lay.m,
            N=lay.n,
            K=k,
            WORKERS=tile.workers(lay.m, lay.n),
            GROUP_SIZE_M=tile.GROUP_SIZE_M,
            SK=sk,
        ),
        num_warps=tile.NUM_WARPS,
        options=tile.COMPILE_OPTIONS,
        launchable=True,
    )
    return gemm, flags["drain"], reduce, flags["barrier"], core


def main():
    shapes = [
        tuple(map(int, s.split(",")))
        for s in os.environ.get("RS_SHAPE", "1600,512,1024").split(";")
    ]
    calls = int(os.environ.get("RS_CALLS", "3"))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    lays = [gemm_rs.Layout(m, n, world) for m, n, _ in shapes]
    lay = max(lays, key=lambda la: la.bytes)

    uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    vmm = -(-(2 * lay.bytes + (64 << 20)) // (2 << 20)) * (2 << 20)
    comm = Communicator.init(world, rank, UniqueId.from_bytes(uid[0]), per_rank_vmm=vmm)
    mem = comm.alloc_mem(lay.bytes)
    win = comm.register_window(mem.ptr, lay.bytes)
    reqs = CCODevCommRequirements()
    reqs.sdma_queue_count = gemm_rs.QUEUES
    dev_comm = comm.create_dev_comm(reqs)
    from_gpu_ptr(mem.ptr + lay.counter_off, (lay.control_bytes,), torch.uint8).zero_()
    torch.cuda.synchronize()
    dist.barrier()

    walk = int(os.environ.get("RS_WALK", "1"))
    sk = int(walk == 0)
    ctr_order = 0 if mem.uncached else 3
    kernels = [
        tuple(k_.compiled for k_ in _kernels(la, k, walk, sk, ctr_order))
        for la, (_, _, k) in zip(lays, shapes)
    ]
    sk_partials = [
        torch.empty(max(1, la.sk_workspace(k, sk)), device="cuda", dtype=torch.float32)
        for la, (_, _, k) in zip(lays, shapes)
    ]
    dc, wh = dev_comm.ptr, win.handle
    walks = [torch.tensor(la.walks(), dtype=torch.int32, device="cuda") for la in lays]
    gen = torch.Generator(device="cuda")
    plan = []
    for call in range(calls):
        i = call % len(shapes)
        m, n, k = shapes[i]
        gen.manual_seed(1000 * call + rank)
        x = torch.randn(k, m, device="cuda", dtype=torch.bfloat16, generator=gen)
        dy = torch.randn(k, n, device="cuda", dtype=torch.bfloat16, generator=gen)
        out = torch.empty(lays[i].slice_rows, n, device="cuda", dtype=torch.bfloat16)
        plan.append((i, x, dy, out))
    hold = int(os.environ.get("RS_HOLD_RANK", "-1")) == rank
    closing_barrier = os.environ.get("RS_NO_BARRIER", "0") != "1"
    for i, x, dy, out in plan:
        la, (m, n, _) = lays[i], shapes[i]
        gemm, drain, reduce, barrier, _ = kernels[i]
        c_in = from_gpu_ptr(mem.ptr + la.input_off, (m, n), torch.bfloat16)
        sk_ctr = from_gpu_ptr(
            mem.ptr + la.sk_counter_off, (gemm_rs.MAX_SK_TILES,), torch.int32
        )
        gemm[(la.workers(), 1, 1)](
            dc,
            wh,
            x,
            dy,
            c_in,
            walks[i],
            sk_partials[i],
            sk_ctr,
            la.slot_off,
            la.input_off,
        )
        drain[(1, 1, 1)](dc, wh, la.slot_off)
        if hold:
            torch.cuda._sleep(200_000_000)
        reduce[(la.reduce_grid(), 1, 1)](dc, wh, out, la.input_off)
        if closing_barrier:
            barrier[(1, 1, 1)](dc, wh, la.slot_off)
    torch.cuda.synchronize()

    results = []
    for call, (i, x, dy, out) in enumerate(plan):
        la, (m, n, _) = lays[i], shapes[i]
        core = kernels[i][4]
        rows = slice(rank * la.slice_rows, (rank + 1) * la.slice_rows)
        c = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        ctr = torch.zeros(gemm_rs.MAX_SK_TILES, device="cuda", dtype=torch.int32)
        core[(tile.workers(m, n), 1, 1)](x, dy, c, sk_partials[i], ctr)
        partials = [torch.empty(m, n, dtype=torch.bfloat16) for _ in range(world)]
        dist.all_gather(partials, c.cpu())
        ref = torch.zeros(la.slice_rows, n, dtype=torch.float32)
        for p in partials:
            ref += p[rows].float()
        ref = ref.to(torch.bfloat16)
        got = out.cpu()
        results.append(
            dict(
                call=call,
                shape=list(shapes[i]),
                exact=bool(torch.equal(got, ref)),
                mismatches=int((got != ref).sum()),
                max_abs=float((got.float() - ref.float()).abs().max()),
            )
        )
    per_rank = [None] * world
    dist.all_gather_object(
        per_rank, dict(rank=rank, uncached=bool(mem.uncached), calls=results)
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
