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
"""torchrun worker: all-gather + GEMM sites sharing one SDMA queue, each
call's gather started a call ahead (the order mori.jax.fsdp.Block uses a layer
ahead): start every site's first gather, then per call and site consume the
site's gather and start its next. Every call is checked bit for bit against
the GEMM core on the whole weight.

Environment: AG_SHAPE=M,N,K (the data gradient, W's N rows gathered; default
1024,5120,1024), AG_SITES (default 2), AG_CALLS per site (default 3),
AG_HOLD_RANK (a rank that sleeps before each of its starts, so the others'
chunks land well before its own).
"""

import json
import os

import torch
import torch.distributed as dist

from mori.cco import CCODevCommRequirements, Communicator, UniqueId
from mori.ir.gluon import cco as gcco
from mori.ops._gluon_gemm import ag_gemm, gemm_rs, tile
from mori.ops._gluon_gemm.compile import compile_kernel
from mori.tensor_utils import from_gpu_ptr


def main():
    m, n, k = map(int, os.environ.get("AG_SHAPE", "1024,5120,1024").split(","))
    sites = int(os.environ.get("AG_SITES", "2"))
    calls = int(os.environ.get("AG_CALLS", "3"))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    lays, at = [], gemm_rs.control_area()
    for s in range(sites):
        lays.append(ag_gemm.Layout(n, k, world, slot=s, data_base=at, queue=1))
        at = lays[-1].bytes

    uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    vmm = -(-(2 * at + (64 << 20)) // (2 << 20)) * (2 << 20)
    comm = Communicator.init(world, rank, UniqueId.from_bytes(uid[0]), per_rank_vmm=vmm)
    mem = comm.alloc_mem(at)
    win = comm.register_window(mem.ptr, at)
    reqs = CCODevCommRequirements()
    reqs.sdma_queue_count = 2
    dev_comm = comm.create_dev_comm(reqs)
    from_gpu_ptr(mem.ptr, (gemm_rs.control_area(),), torch.uint8).zero_()
    torch.cuda.synchronize()
    dist.barrier()

    libs = gcco.get_extern_libs()
    handles = {"dev_comm": "u64", "win": "u64"}
    kernels = []
    for lay in lays:
        kernels.append(
            dict(
                copy=compile_kernel(
                    ag_gemm.copy_shard,
                    signature={
                        **handles,
                        "w_ptr": "*bf16",
                        "gathered_ptr": "*bf16",
                        "slot_off": "i64",
                    },
                    constexprs=lay.copy_constexprs(),
                    num_warps=4,
                    extern_libs=libs,
                    launchable=True,
                ).compiled,
                post=compile_kernel(
                    ag_gemm.post,
                    signature={**handles, "data_off": "i64"},
                    constexprs=lay.post_constexprs(),
                    num_warps=1,
                    extern_libs=libs,
                    launchable=True,
                ).compiled,
                gemm=compile_kernel(
                    ag_gemm.gemm_dgrad,
                    signature={
                        **handles,
                        "dy_ptr": "*bf16",
                        "w_ptr": "*bf16",
                        "c_ptr": "*bf16",
                        "ws_ptr": "*fp32",
                        "slot_off": "i64",
                        "data_off": "i64",
                    },
                    constexprs=lay.gemm_constexprs(m, post=0),
                    num_warps=tile.NUM_WARPS,
                    extern_libs=libs,
                    options=tile.COMPILE_OPTIONS,
                    launchable=True,
                ).compiled,
                close=compile_kernel(
                    ag_gemm.close,
                    signature={**handles, "slot_off": "i64"},
                    constexprs=lay.close_constexprs(),
                    num_warps=1,
                    extern_libs=libs,
                    launchable=True,
                ).compiled,
                gathered=from_gpu_ptr(mem.ptr + lay.data_base, (n, k), torch.bfloat16),
            )
        )
    # The reference does the same arithmetic as the gated GEMM, a split
    # included.
    splits = lays[0].splits(m)
    ref_args = ()
    if splits > 1:
        core = compile_kernel(
            tile.gemm_mk_split,
            signature={
                "a_ptr": "*bf16",
                "b_ptr": "*bf16",
                "c_ptr": "*bf16",
                "ws_ptr": "*fp32",
                "ctr_ptr": "*i32",
            },
            constexprs=dict(M=m, N=n, K=k, SPLITS=splits, B_NK=True),
            num_warps=tile.NUM_WARPS,
            options=tile.COMPILE_OPTIONS,
            launchable=True,
        ).compiled
        ref_args = (
            torch.empty(lays[0].partials(m), device="cuda", dtype=torch.float32),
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
                B_NK=True,
            ),
            num_warps=tile.NUM_WARPS,
            options=tile.COMPILE_OPTIONS,
            launchable=True,
        ).compiled
    partials = torch.empty(
        max(1, lays[0].partials(m)), device="cuda", dtype=torch.float32
    )

    dc, wh = dev_comm.ptr, win.handle
    gen = torch.Generator(device="cuda")
    plan = {}
    for s in range(sites):
        for call in range(calls):
            gen.manual_seed(10000 * s + 1000 * call + rank)
            w = torch.randn(
                lays[s].shard_rows,
                k,
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            dy = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
            plan[s, call] = (
                w,
                dy,
                torch.empty(m, n, device="cuda", dtype=torch.bfloat16),
            )
    hold = int(os.environ.get("AG_HOLD_RANK", "-1")) == rank

    def start(s, call):
        if hold:
            torch.cuda._sleep(100_000_000)
        kk = kernels[s]
        kk["copy"][(lays[s].copy_grid(), 1, 1)](
            dc, wh, plan[s, call][0], kk["gathered"], lays[s].slot_off
        )
        kk["post"][(1, 1, 1)](dc, wh, lays[s].data_base)

    def consume(s, call):
        kk = kernels[s]
        _, dy, out = plan[s, call]
        kk["gemm"][(lays[s].grid(m), 1, 1)](
            dc,
            wh,
            dy,
            kk["gathered"],
            out,
            partials,
            lays[s].slot_off,
            lays[s].data_base,
        )
        kk["close"][(1, 1, 1)](dc, wh, lays[s].slot_off)

    for s in range(sites):
        start(s, 0)
    for call in range(calls):
        for s in range(sites):
            consume(s, call)
            if call + 1 < calls:
                start(s, call + 1)
    torch.cuda.synchronize()

    results = []
    for (s, call), (w, dy, out) in sorted(plan.items()):
        shards = [torch.empty_like(w.cpu()) for _ in range(world)]
        dist.all_gather(shards, w.cpu())
        ref = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        core[(lays[0].grid(m), 1, 1)](dy, torch.cat(shards).cuda(), ref, *ref_args)
        torch.cuda.synchronize()
        results.append(
            dict(
                site=s,
                call=call,
                exact=bool(torch.equal(out, ref)),
                mismatches=int((out != ref).sum()),
            )
        )
    per_rank = [None] * world
    dist.all_gather_object(per_rank, dict(rank=rank, calls=results))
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
