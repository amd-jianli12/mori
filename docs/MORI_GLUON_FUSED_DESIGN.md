# Gluon fused GEMM + communication for JAX

This page is the design of MORI's Gluon fused GEMM and communication kernels and of the path that runs them from
JAX: what is built, why, how it fits together, and how to take it over. It is kept current with the code; the
status and the handover checklist are in [section 12](#12-status-and-handover-checklist).

The fused kernels overlap the collectives of fully sharded data parallel (FSDP) training with the GEMMs that need
or produce their data, the way MORI's fused operators do for PyTorch
([MORI-CCO-FUSED-OPS-GUIDE.md](MORI-CCO-FUSED-OPS-GUIDE.md)), and run them inside XLA programs through XLA FFI.
The GEMMs are written in Gluon, a third implementation beside the FlyDSL and Triton GEMMs of the existing
operators.

## 1. Scope and invariants

**Scope.** The operators that transformer training under FSDP needs, in BF16:

| Step | Operator | The GEMM |
|---|---|---|
| forward, `Y = X W` | all-gather of the weight shards + GEMM | consumes |
| data gradient, `dX = dY Wᵀ` | all-gather of the weight shards + GEMM | consumes |
| weight gradient, `dW = Xᵀ dY` | GEMM + reduce-scatter of `dW` | produces |

Hybrid sharding (HSDP: reduce-scatter in the node, all-reduce across nodes) and the cross-node transports follow
the single-node work. Other dtypes, MoE and inference shapes are out of scope until a workload asks for them.

**Invariants.** A change that breaks one of these needs a design change here first.

1. *Reuse upstream, add only what is missing.* The CCO device API, the fusion hooks
   ([fused-hooks.md](fused-hooks.md)) and the operators' protocols are used as they are; new hooks, gates and
   kernels are added only where the FSDP operators need something upstream lacks, and go upstream with the
   kernels.
2. *Nothing compiles while a JAX program runs.* Every kernel the FFI handlers launch is a code object compiled
   ahead of time with a pinned Triton ([section 4](#4-compile-pipeline)).
3. *No collective call inside XLA.* Communicators, windows and DevComms are created before the program runs
   ([section 6](#6-jax-api-and-bootstrap)); an FFI stage only looks them up.
4. *Kernels run on XLA's stream* with Triton's HIP launch ABI ([section 5](#5-runtime-and-ffi-handlers)), and a
   fused operator's results are the same, bit for bit, on every run.
5. *Each change is measured the way [`cco-fusion`](https://github.com/ROCm/mori/blob/main/.claude/agents/cco/cco-fusion.md) measures*: its correctness
   rules, its ISA check after every kernel change, its harness ([section 8](#8-testing-and-measurement)).

## 2. Layers

```text
 JAX program (jax.jit, shard_map)                       XLA rewrite (planned): all-gather -> dot and
   mori.jax.fused   all_gather_matmul,                   dot -> reduce-scatter matched in the HLO and
                    matmul_reduce_scatter, fsdp_linear   replaced by the same custom calls
                    (planned)
   mori.jax.gluon   call(): one launch of a precompiled kernel
   mori.jax.cco     init(mesh): per-device communicator, window, DevComm
        |  jax.ffi.ffi_call
 XLA FFI targets (src/pybind/pybind_xla_ffi_gluon.cpp)
   mori_gluon_call, mori_gluon_cco_call: instantiate (per-call-site state), execute (launch on XLA's stream)
        |  hipModuleLaunchKernel, Triton's launch ABI
 Code objects + manifests  <-  shipped (.store) or compiled (.compile)  <-  Gluon kernels
                                                                   GEMM core, fused epilogues and prologues,
                                                                   post-GEMM kernels (planned)
                                                                   mori.ir.gluon.cco: CCO device API, fusion hooks
 CCO (src/cco): LSA peer pointers, SDMA queues, signals, windows
```

| Layer | Where | State |
|---|---|---|
| Gluon CCO bindings | `python/mori/ir/gluon/cco/` | done |
| Fusion hooks from Gluon | `mori.ir.gluon.cco` (`fusion_module`), `HookLibrary.gluon` | done |
| Compile step, manifest, shipped code objects | `python/mori/ops/_gluon_gemm/compile.py`, `specs.py`, `store.py`, `support.py`, `aot.py` | done (section 4) |
| Plain (reference) GEMM | `python/mori/ops/_gluon_gemm/plain.py` | done |
| FFI targets | `src/pybind/pybind_xla_ffi_gluon.cpp` | done: `mori_gluon_call`, `mori_gluon_cco_call`, `mori_gluon_cco_chain`, `mori_fused_op` |
| JAX launch API | `python/mori/jax/gluon.py` | done |
| Bootstrap | `python/mori/jax/cco.py` | done (one node) |
| GEMM core, fused operators | `python/mori/ops/_gluon_gemm/`, `python/mori/jax/fused.py` | done (section 7) |
| XLA rewrite | the `MoriFusedFsdp` pass on our XLA branch, behind an XLA option | done (section 12) |

## 3. Gluon bindings for CCO

`mori.ir.gluon.cco` generates a Gluon builtin for every device function in `mori.cco.device.ops`, with the names
and arguments of `mori.ir.triton.cco`, and ports its `DevComm`, `Window` and `Sdma` namespaces, so a kernel moves
between the two languages without renaming its calls. Gluon compiles through Triton's AMD backend, so a launch
links the same bitcode (`get_extern_libs()`).

The fusion hooks (family `sdma_fusion`) are bound keyword-only, with the ABI check of the Triton bindings: a kernel
that links a bitcode whose ABI version differs from the bindings' fails to compile. `HookLibrary.gluon` gives the
bindings of a candidate hook library (`compile_hooks`), so a changed hook is tried from Gluon as it is from Triton
and FlyDSL ([fused-hooks.md](fused-hooks.md), "Trying a changed hook").

## 4. Compile pipeline

**Toolchain.** Triton is pinned to the tag `gfx950-tutorial-v3.0` of ROCm/triton (Triton 3.9.0), the version of
ROCm/gfx950-gluon-tutorials. Gluon's API changes between Triton versions, so every kernel here is compiled and
tested with that version only.

**One variant, one explicit signature.** `compile_kernel(fn, signature=..., constexprs=..., num_warps=...,
extern_libs=...)` compiles a `@gluon.jit` function for one variant. Unlike Triton's JIT, the variant does not depend
on the argument values:

- pointers are assumed 16-byte aligned (`tt.divisibility` 16), as Triton's JIT and jax-triton assume for arrays,
  and XLA's buffers are;
- no scalar is specialized: a launch never relies on a scalar being 1 or divisible by 16. Triton's JIT turns an
  integer argument equal to 1 into a constant, so a kernel takes its unit strides as constexprs per layout variant
  and its leading dimensions as arguments; the same kernel then compiles to the same binary under Triton's JIT
  (as jax-triton does) and here.

**Cache and manifest.** The code object and its manifest go to
`<MORI_JIT_CACHE_DIR>/gluon/<arch>/<key>/<name>.{hsaco,json}`; the key hashes the kernel's source, the signature,
the constexprs, the options, the target, the Triton version and the extern libraries by content (not by path, so the
key is the same wherever a library lies, and changes when it is rebuilt). Files are written then renamed, so a
concurrent reader never sees half a file. The manifest holds everything a launcher needs:

| Field | Meaning |
|---|---|
| `symbol` | the kernel's name in the code object |
| `args` | the runtime arguments in launch order, each `{name, type}` (`*bf16`, `i32`, `u64`, ...) |
| `num_warps`, `warp_size` | block = `num_warps * warp_size` threads (64 on CDNA) |
| `shared` | dynamic LDS bytes of the launch |
| `global_scratch_size/align`, `profile_scratch_size/align` | the two hidden scratch arguments (section 5) |
| `constexprs`, `arch`, `triton_version` | provenance |

**Kernel specs.** What an operator launches is listed by `specs.py`, free of Triton: one `KernelSpec` per kernel
(its function as `module:function`, the runtime parameters' types, the constexprs, warps and options) for each half
of each operator (`rs_start`, `rs_done`, `gather_start`, `gathered_matmul`). The fused kernels take their window
offsets as 64-bit arguments (a control slot's base and a region's data offset, section 7), so a spec depends only on
the operator's shape and options: one code object serves every call site of a shape. The layouts and the GEMM core's
geometry the specs compute from (`geometry.py`, `gemm_rs_layout.py`, `ag_gemm_layout.py`) import no Triton either;
the kernel modules re-export them.

**Shipped code objects.** `store.load(spec)` looks in a store made ahead of time, `MORI_GLUON_AOT_DIR` then the
package's `mori/ops/_gluon_gemm/aot`, under `<arch>/<sources>/<variant>/`. `<sources>` fingerprints what the code
objects are made of: the kernels' and layouts' modules, `specs.py` and `compile.py`, the Gluon CCO bindings, the
hooks' signatures and the CCO device library's build key. A store of other sources has no such directory and is
never used, since a code object built against another device library corrupts memory rather than fails (the CCO
bitcode's own rule). `<variant>` hashes the spec and the target. On a miss `load` compiles into the JIT cache, which
needs Triton, unless `MORI_DISABLE_JIT` is set. The fused operators' runtime (`mori.jax.fused`, the specs, the
layouts, the store) imports nothing of Triton's, so a job whose shapes are shipped needs neither Triton nor hipcc.

**The support matrix** (`support.py`): the target 1B, 13B (gate and up fused, and separate) and 70B models, at the
tokens per GPU measured on one node of 8, and `specs_for(weights, tokens, world)`, the specs of the XLA pass's calls
on a model's weights within the operators' support (as the pass checks it). For the 1B at 2,048 tokens it lists the
same 35 variants a training step through the pass compiles. `python -m mori.ops._gluon_gemm.aot` compiles the matrix
(148 variants, 5.6 MB) into the package or `--out`, in parallel processes (46 s on 32), and with `--clean` removes
the stores of other sources; a build with `MORI_GLUON_AOT_ARCHS` (for example `gfx950`) runs it and ships the store
as package data, which the sdist and git otherwise leave out. With the store, an empty JIT cache and
`MORI_DISABLE_JIT=1`, the 1B step through the pass reached its first step in 3.1 s (57.6 s compiling before), the
13B's in 3.3 s, at the same step times and losses, and the 1B ran the same with Triton not importable.

## 5. Runtime and FFI handlers

`src/pybind/pybind_xla_ffi_gluon.cpp`, built with `BUILD_XLA_FFI_OPS=ON` next to `mori_ep`, registers two targets
that share one instantiate stage and one state type (`GluonCallState`, registered with
`jax.ffi.register_ffi_type` under `mori_gluon_call`):

- `mori_gluon_call`: the kernel's arguments are the operand buffers, the result buffers and the i32 scalars, in
  that order;
- `mori_gluon_cco_call`: the same, after two 64-bit arguments, the device's DevComm (device copy) and workspace
  window handle (section 6).

**Instantiate.** XLA runs the instantiate stage once per call site when it builds the executable
(`CustomCallThunk::Create`), with no device and no stream, and may then run the executable on several devices of
the process. So the state holds only what is the same on every device: code object path, symbol, block, shared
memory, grid, scalars and scratch sizes, decoded from the call's attributes once. Per-device data (the loaded
function, CCO handles) is looked up at execution by the device of XLA's stream (`hipStreamGetDevice`).

**Execute.** Read the buffers, take the stream's device, resolve the function (loaded once per device and cached in
the state, behind a process-wide module cache: a module belongs to the device that was current when it was
loaded), and launch. The device switch is scoped so it does not leak into XLA's worker threads.

**Launch ABI** (Triton's HIP launcher at the pinned version, `third_party/amd/backend/driver.{c,py}`):

| | |
|---|---|
| load | `hipModuleLoad` + `hipModuleGetFunction`, per device |
| parameters | the kernel's runtime arguments in signature order, then `global_scratch`, then `profile_scratch` |
| scratch | null when the manifest's size is 0, otherwise `grid_x * grid_y * grid_z * size` bytes at the manifest's alignment, from XLA's scratch allocator for the duration of the call |
| launch | `hipModuleLaunchKernel(f, gx, gy, gz, warp_size * num_warps, 1, 1, shared, stream, params, nullptr)` |

The launcher was checked against Triton's own: the plain GEMM launched through `mori_gluon_call` and through
jax-triton gives bit-identical output and the same time on MI355X (300x200x200: 0.152 ms both; 4096³: 0.835 ms
both, median of 50).

**Not yet.** The targets are not marked command-buffer compatible (the first call on a device loads a module), and
they take only pointers followed by i32 scalars; the fused operators get their own targets when they need other
state (epochs, per-op windows).

## 6. JAX API and bootstrap

**Launch.** `mori.jax.gluon.call(artifact, grid, *operands, out_shape, scalars=(), cco=False,
has_side_effect=False)` checks the manifest against the operands, results and scalars (kinds, order, pointer
dtypes) and calls `jax.ffi.ffi_call`. Inside `shard_map` it runs on every device of the mesh.

**Bootstrap.** `mori.jax.cco.init(mesh, workspace_bytes=256 MiB)` is collective over the job: every process calls it
with the same mesh. For each device of the mesh the process drives, it creates a CCO `Communicator`, one symmetric
workspace window and a DevComm; a device's rank is its position in `mesh.devices.flat`. Then it registers the
DevComm and window handles with the FFI side by HIP device ordinal. `finalize()` releases them.

- The unique ID goes from the process holding rank 0 to the others through `jax.distributed`'s key-value store,
  under a key per `init`, as `mori.jax.shmem_init_attr` shares shmem's.
- Communicator creation is collective, so a process driving several devices creates theirs on one thread per
  device (CCO supports several ranks per process). One process per GPU, one process for all GPUs, and several
  processes with several GPUs each are all tested.
- Why outside XLA: the instantiate stage has no device (section 5), and a collective call in an XLA stage can
  deadlock against the other ranks' XLA threads.

**FSDP linear layers** (`mori.jax.fsdp.Block`). The linear layers of a scanned block, every weight sharded on
its first axis: `Block(mesh, {name: (rows, columns)}, layers=L, backward=, gathered=, walk=)` lays out their call
sites (`workspace_bytes` for `init`, `sdma_queues=2`); in the traced loss, `block.begin(stacked_weights)` before
the scan, `lin = block.layer(carry, layer_weights, index)` and `lin(name, h)` for each linear in the scan body,
`lin.carry` back to the scan, and `block.end(x, carry)` after it (required: its backward starts the backward's
first gathers). Section 7 describes the placement it implements.

Planned: XLA's own MORI communicator (`--xla_gpu_collectives_implementation=mori`) is reached through XLA's
collectives FFI extension instead of this bootstrap, once that interface is agreed; until then the two coexist.

## 7. Memory model and operator protocols

**Who owns what.** XLA owns the operands, the results and the scratch of each call; their buffers are not
symmetric, so peers never address them. CCO owns, per device, the workspace window (symmetric: the same offset is
valid on every rank, and peers reach it through `Window.lsa_ptr`) and the DevComm. Each fused operator takes its
staging buffers, counters and signal slots at fixed offsets of the workspace, so no allocation happens during a
call.

**Ordering.** A kernel's writes to a peer's window are visible to the peer once both sides agree, through a signal
or a flag in the kernel (the operators' protocols below) or a completed call followed by a host barrier (only in
tests). Within one process, waiting for a call on every device is that barrier; across processes it is not
(`multihost_utils.sync_global_devices`).

**Protocols (phase 1, to be specified with the kernels).** Each operator follows the produce, publish, transfer,
land, consume pipeline of [`cco-fusion`](https://github.com/ROCm/mori/blob/main/.claude/agents/cco/cco-fusion.md):

- GEMM + reduce-scatter (weight gradient): the GEMM produces row bands of `dW`; the last block to finish a band
  posts it to its owner with the walk and tail hooks of `gemm_ar` / `GemmReduceScatterOp`; a post-GEMM kernel
  reduces the landed bands. Gluon writes the reduce, drain and barrier kernels.
- All-gather + GEMM (forward and data gradient): weight shards land in the workspace while the GEMM consumes them;
  GEMM tiles wait per chunk on a gate. The data gradient reads the gathered weight transposed. The existing gates
  key a band by the row tile, and FSDP's shards are not whole tiles, so the hook library gets a gate keyed by rows
  and a poster that does not wait (ABI v3, below).

Each new hook or gate is specified here with its arguments and ABI before its first kernel.

**GEMM + reduce-scatter, as built** (`python/mori/ops/_gluon_gemm/gemm_rs.py`). Four kernels per call: the GEMM
writes C into the input region and calls `cco_fusion_gemm_ar_tile_done` after each tile (relaxed rows: bands of
any height); `drain` (lane p quiets peer p's queue, then an epoch flag at system scope, then a spin on every
peer's flag); `reduce` (FP32 sum of the P copies in rank order); `barrier` (the same flags, guarding slot reuse).
The tile walk is a per-rank table (chunk-major, destinations rotated from rank + 1, own band last). The window
is uncached; its control region comes first at shape-independent offsets, so every shape shares it. Results are
bit-exact against the same arithmetic (PyTorch on 2, 4 and 8 ranks, JAX in one process and across 8), and a held
rank without the closing barrier corrupts (negative control).

Alone, against hipBLASLt + RCCL (8 MI355X, max over ranks of the per-rank medians, 3 rounds): down projection
1.312 against 1.205 ms (0.92x), gate+up 0.92x, QKV 0.91x, output projection 0.83x; per kernel (down projection):
GEMM with the tail 1.214 ms (the core alone 0.99, hipBLASLt 0.82), drain 0.153, reduce 0.037, barrier 0.007.

**Control slots.** The window starts with 16 control slots of fixed size (`gemm_rs.control_area()`, about 320
KiB); data regions start past them and are never placed over them. A call site owns a region, a slot and a data
offset: its counters, locks and flags live in its slot, so a site's data can never overwrite another site's
counters, which a shared control block at a shape-dependent offset did (a hang, with stale counts). The kernels take
the slot's base and the data offset as 64-bit arguments (`slot_off`, `data_off`: the chain's recipe code -2); a
slot's fields sit at fixed deltas from its base (`LOCK_DELTA` ... `SK_COUNTER_DELTA` in `gemm_rs_layout`,
`BAR_DELTA` ... in `ag_gemm_layout`) and the receive area `RECV_DELTA` past the input, a constexpr of the shape.
Moving them from constexprs cost nothing measurable: the same VGPRs, and the 1B's and 13B's steps through the pass
within run-to-run noise.

**From JAX** (`mori.jax.fused`, two `mori_gluon_cco_chain` calls). `matmul_reduce_scatter_start(x, dy, region=,
walk=)` runs the GEMM with its hooks and returns a token; `matmul_reduce_scatter_done(token, *after, m=, n=, k=,
region=)` runs drain, reduce and barrier and returns this rank's band, after the arrays in `after` (ordering
only). Between the two, the copy engines move the chunks while XLA runs other work on its stream. A site whose
start may be in flight while another site runs needs its own region; `regions(shapes, world)` packs them.
`matmul_reduce_scatter` is the two back to back. `walk` picks the GEMM's tile order: 1 is the chunk-major walk
(chunks go out early: best when nothing hides the transfer), 0 is the core's own order (the GEMM at the core's
speed: down projection 1.069 against 1.214 ms, but its drain grows from 0.153 to 0.309 ms; best behind other
work).

In a copy of an FSDP training step of a dense transformer (48 layers, hidden 5,120, the four projection weight
gradients on the fused operator, latency-hiding scheduler on, one region per weight), each linear layer's
backward starts its weight gradient, computes the data gradient, and finishes the weight gradient after it:

```python
token = fused.matmul_reduce_scatter_start(h, dy, region=region, walk=0)
dy, token = jax.lax.optimization_barrier((dy, token))
dh = dy @ w.T
dw = fused.matmul_reduce_scatter_done(token, dh, m=m, n=n, k=k, region=region)
```

Step-time medians against the native step (hipBLASLt and XLA's reduce-scatter on RCCL), losses identical
throughout. The last three columns are interleaved, 3 repeats per arm; the others are single runs beside their
own native runs:

| Tokens per GPU | one call, walk 1 | split, walk 1 | split, walk 0 | + conflict-free LDS | + relaxed counters |
|---|---|---|---|---|---|
| 2,048 | +11% | | −4.7% | −6.3% | 0.2924 s against 0.3179 s, −8.0% |
| 8,192 | +10% | +5% | +0.2% | −1.6% | 0.7590 s against 0.7744 s, −2.0% |

One call per site left the operator's whole tail (drain, reduce, barrier: about 0.2 ms, 192 calls a step) on the
critical path; the split hides it, and walk 0 then wins because the transfer no longer needs to start early. The
LDS column is the same step after the core's LDS fix (below), which every fused call inherits; the last adds the
relaxed chunk counters (below). Walk 1 stays about 5% slower than walk 0 after both (0.795 against 0.757 s at
8,192 tokens).

**What the communication costs the step.** Ablations at 8,192 tokens per GPU (two runs each), switching parts of
the fused GEMM off in a copy of the step (results are then wrong; only the time counts): with the chunk counters
at the hook's default ordering, the full operator took 0.7643 s, with the hook counting but putting nothing
0.7527 s, without the hook 0.7438 s. The bookkeeping alone, about 46 µs a call, came from the counters'
acquire-release at agent scope: on gfx950 that writes back and invalidates the XCD's L2 (`buffer_wbl2 sc1`,
`buffer_inv sc1`) on every tile, about 135 times per XCD in a down-projection GEMM, each time dropping the A and B
slices the other tiles had cached. The release half publishes the C stores to the copy engines, which an
uncached window does not need: the hook retires every wave's stores (`s_waitcnt vmcnt(0)`, then a block barrier)
before counting, and uncached stores are in memory once retired; the counter's coherence comes from its scope.
So in an uncached window (the default) the counters count relaxed (`gemm_rs.gemm`'s `CTR_ORDER`), and the
fused GEMM kernel takes 0.456 against 0.475 ms (QKV), 0.892 against 0.910 (down), 1.617 against 1.699
(gate+up) and 0.344 against 0.350 (output projection) at K = 8,192. After that the same ablations give 0.7555,
0.7461 and 0.7447 s: the bookkeeping costs about 1.4 ms a step, the transfers about 9 ms (1.2%), most likely as
copy-engine traffic beside the data-gradient GEMMs that run while it drains (section 10's contention table).

**The GEMM core.** One Gluon tile serves every operator: 256x256x64, four waves, double-buffered LDS fed by async
copies, four 128x128 accumulator quadrants, an XCD-aware tile order, derived from the `v9_beyond_hotloop` kernel
of ROCm/gfx950-gluon-tutorials, built with Triton's `mfma-schedule` scheduling hint. It loads each operand in its
stored layout (`KM,KN` for the weight gradient, `MK,NK` for the data gradient, `MK,KN` for the forward), so no
operand is transposed; the `KM,KN` tile is in `python/mori/ops/_gluon_gemm/tile.py`. Model widths are not all
multiples of the tile (13,696 = 53.5 tiles): a partial last M tile masks its A loads and C stores. Masks on N too
(held through the K loop) spill, and clamping the offsets instead defeats the direct-to-LDS copies (their
contiguity can no longer be proven), so N is whole tiles for now; the layouts whose N is 13,696 need another way.

**LDS layouts.** Both `KM,KN` operands are M/N-contiguous, so the tile reads them from LDS with gfx950's
transposed `ds_read_b64_tr_b16`; v9's layouts are for K-contiguous operands. Each direct-to-LDS copy writes a
1 KiB chunk (128 M/N elements of four K rows, then 32 bytes of padding), and rows of one chunk are 256 bytes, one
bank period, apart. Half of a transposed read takes K rows {0..3, 8..11} of a 32-deep slice, so the chunks hold K
rows c, c+16, c+32, c+48 and are numbered by K bits 1, 2, 8, 4: those eight rows land in eight chunks, on eight
different 8-bank groups. With v9's arrangement the same reads had 2-way (A) and 4-way (B) conflicts, a third of
the kernel's cycles (rocprofv3 on 4096x8192x8192, two full waves):

| Counter | hipBLASLt | v9's layouts | these layouts |
|---|---|---|---|
| `SQ_LDS_BANK_CONFLICT` | 0.13 M | 68.2 M | 1.05 M |
| `SQ_LDS_CMD_FIFO_FULL` | 0.06 M | 40.7 M | 0.42 M |
| `GRBM_GUI_ACTIVE` (cycles, summed over XCDs) | 4.97 M | 6.50 M | 5.32 M |
| `SQ_VALU_MFMA_BUSY_CYCLES` | 538 M | 537 M | 537 M |

hipBLASLt's kernel for these shapes (from a kernel trace) is a Stream-K Tensile kernel with a 256x288 macro tile,
128x144 per wave, both operands direct to LDS and two global reads in flight; its main loop issues as many
transposed reads per MFMA as ours. Two things that look like causes are not: an accumulator's two MFMAs back to
back cost nothing (an MFMA-only microbenchmark runs 16.6 cycles per MFMA in either order), and the kernels'
clocks differ (hipBLASLt runs at 1.7-1.9 GHz, the core at 1.8-2.2 GHz, both power-limited on the long shapes).

**Stream-K tail.** When the tile count leaves the last wave partly idle (QKV: 560 tiles on 256 CUs), the core
runs the full waves data-parallel, then splits the leftover tiles along K over the workers (`tile.gemm_km_kn`,
`SK=True`). Worker w takes part w // rem of leftover tile w % rem, so every tile's part p covers the same K steps
at the same time: tiles that share an A or B slice read the same rows together and hit in L2, as in a
data-parallel wave (and when the leftover count is a multiple of 8, each tile is one the XCD-aware order puts on
its worker's XCD). K goes out in pairs of steps, as evenly as pairs allow. Each part writes its FP32 accumulators,
in the MFMA layout, to a scratch workspace and increments the tile's counter (acq_rel, agent scope); the part
that arrives last sums the partials in part order, so the result does not depend on arrival order, stores C a
quadrant at a time (holding all four spilled) and resets the counter for the next call. A part takes at least
`SK_MIN_STEPS` = 24 K steps, and a tile at least two parts, or the tail is off: a shorter part saves less than
writing and reading back its 256 KiB partial costs (two 16-step parts per tile slowed the fused down-projection
GEMM at K = 2,048, while the 25- to 64-step parts at K = 8,192 gain).

On one MI355X, against hipBLASLt (`torch.matmul`), 3 interleaved rounds, median of 100 launches each:

| Weight gradient `MxNxK` | hipBLASLt | core | core with the tail |
|---|---|---|---|
| 13696x5120x8192, down projection | 0.806 ms | 0.891 ms (0.90x) | 0.863 ms (0.93x) |
| 5120x27392x8192, gate+up | 1.674 ms | 1.612 ms (1.04x) | 1.585 ms (1.06x) |
| 5120x7168x8192, QKV | 0.407 ms | 0.476 ms (0.86x) | 0.430 ms (0.95x) |
| 5120x5120x8192, output projection | 0.321 ms | 0.317 ms (1.01x) | tail off: 144 tiles left would get one part each |

Summed over the four, the core with its tail takes 3.192 ms against hipBLASLt's 3.208 ms. In whole waves of
tiles (256, 512 and 768 tiles at K = 8,192) it is 1.09x, 1.05x and 1.05x of hipBLASLt; what is left on QKV and
the down projection is their tile counts' last wave (2.19 and 4.22 waves of 256x256 tiles, against 1.97 and
3.75 waves of hipBLASLt's 256x288). Without the scheduling hint the core was 0.63-0.81x.

The fused GEMM takes the same tail in the core's order: the counters live in the call site's control slot (zero
from the window's creation, zero after every call), the partials in scratch the caller provides (in JAX an extra
result of the start call), and the worker whose part completes a tile posts it. On 8 MI355X its GEMM kernel goes
from 0.527 to 0.477 ms (QKV) and from 0.983 to 0.917 ms (down projection) at K = 8,192. The training step above
does not move with it (0.7632 against 0.7631 s at 8,192 tokens per GPU): the fused GEMM is not on the step's
critical path, its communication is (above).

**Bands follow the caller's sharding.** In JAX the reduce-scatter's result has the sharding XLA gives it, an even
split of the scattered axis: for widths of 13,696 and 5,120 over 8 ranks, bands of 1,712 and 640 rows, which are
not multiples of 256. Chosen: a tile may straddle two destinations. The epilogue stores the tile once, to the
local input region, and the hook counts it on the chunks of both bands (upstream's relaxed rows), so bands of any
height work and the caller's sharding needs no change.

**The forward's and data gradient's tiles.** `tile._tile_at` takes the operand layouts as constexprs (A stored
`[K, M]` or `[M, K]`, B `[N, K]` or `[K, N]`) and picks, per operand, the load and LDS layouts (the conflict-free
chunk numbering above for an M/N-contiguous operand, v9's for a K-contiguous one), the strides and the LDS read;
`tile_km_kn_at` (weight gradient, the same instructions as before the change), `tile_mk_nk_at` (data gradient,
v9's own layouts) and `tile_mk_kn_at` (forward) are wrappers. Against hipBLASLt on one MI355X (3 rounds, median of
100): data gradient 8192x5120x7168 (QKV) 1.02x, 8192x5120x5120 (output) 1.04x, 8192x5120x27392 (gate+up, 2.5
waves) 0.92x; forward 8192x7168x5120 1.03x, 8192x5120x5120 1.08x, 8192x27392x5120 1.10x, 8192x5120x13696 (down)
0.97x; no spills. N may end half a tile past the whole tiles (the down projection's data gradient, N = 13,696):
the last tile clamps its base, a scalar, to N - 256, computes a full tile over its neighbour's right half with
the K loop unchanged, and stores only its right half (the left quadrants' stores take a scalar condition with
their row masks); with N in whole tiles it compiles as before. 2048x13696x5120 1.14x and 8192x13696x5120 1.11x
of hipBLASLt.

**All-gather + GEMM, as built** (`python/mori/ops/_gluon_gemm/ag_gemm.py`; `mori.jax.fused.all_gather_start`,
`matmul_gathered_t`, `matmul_gathered`). FSDP shards a weight's first axis, so the data gradient `dX = dY @ W^T`
(`dY [M, K]`, `W [N, K]`) and the forward `Y = X @ W` (`W [K, N]`) both need every rank's rows of W. The window
holds the gathered weight as one row-major tensor, rank s's rows in slot s, so the GEMM's B operand is that
region whatever the source of a row. Per call:

- `copy_shard` takes the call's place on its SDMA queue (below) and writes this rank's rows into its slot;
- `post` puts them into slot `rank` of every peer's window, one put per chunk with a trailing remote signal
  (`cco_fusion_ag_gemm_post_signal`), and returns at once;
- the consumer gates each tile before its first B load. `gemm_dgrad` takes the N tiles from this rank's band
  onward and waits for every source of the tile's rows (`cco_fusion_ag_gemm_wait_rows`, keyed by rows, so a tile
  holding two ranks' rows of 640-row shards waits for both). `gemm_fwd` reads all K rows in every tile, so each
  tile waits for the whole gather, which a gather started a GEMM ahead has finished, and keeps the core's
  XCD-aware order;
- `close` meets every rank at the epoch barrier, so a slot is refilled only once every rank has read it.

`all_gather_start(..., when=pred)` runs predicated copy and post kernels, which skip the whole start where a
device-side boolean is false: the last step of a prefetch across `lax.scan` iterations. A `lax.cond` would do it
with a host round trip per iteration (XLA's GPU conditional copies its predicate to the host and blocks); in the
replica the two timed the same (0.2713 and 0.2710 s at 2,048 tokens per GPU), so the predicate is for keeping the
loop free of host syncs. Four findings shaped the operator:

- The gathered operand stays in the uncached window: the MK core reads B from it as fast as from an ordinary
  buffer (0.406 against 0.409 ms on 8192x5120x7168, 0.802 against 0.804 on 8192x5120x13696), so the gate needs no
  acquire fence, which would write back and invalidate the XCD's L2 for every tile (the counters' lesson above).
- The poster must not wait. Upstream's `ag_gemm_post` quiets each put before its arrival flag, which suits block
  0 of a fused kernel; as a start of its own it held XLA's stream for the whole gather (the step at 8,192 tokens:
  0.7981 s). A remote signal, written by the copy engine after the bytes, removes the wait, as in `a2a_gemm`.
- Gathers share a queue. The signal counters are per (source, queue). With a queue per site and a snapshot of
  the counters at every close, gathers started ahead ran side by side on their queues and split the copy engines'
  bandwidth, so the gather a GEMM needed next landed late, and close's drain made each GEMM's close wait for the
  gather started before that GEMM. Now the sites share queue 1, whose engine moves their gathers one after
  another, in the order they start, each at full rate. The counters then count every site's chunks, so a call's
  gate counts from a base: the chunks this rank had posted on the queue when the call started, which every source
  had posted too, since every rank starts the same calls in the same order. `copy_shard`'s block 0 takes the base
  from the queue's running count (a uint32 per queue after the control slots) and stores it in the site's slot;
  `close` drains nothing (the next start's puts queue behind this call's, and the ring's flow control waits for
  space). A bench of the forward's chain without XLA (one layer's four linears, eight layers, 8 ranks, our GEMMs),
  ms per layer:

  | Tokens per GPU | gathers free | transfers, no gates | a linear ahead, a queue per site | a linear ahead, one queue | a layer ahead, one queue |
  |---|---|---|---|---|---|
  | 2,048 | 0.88 | 0.98 | 1.77 | 1.47 | 1.21 |
  | 8,192 | 3.13 | 3.24 | 3.85 | 3.51 | 3.31 |

  A layer's four gathers take 1.23 ms on their own (gate+up's 280 MB in 0.60 ms, 406 GB/s into each GPU, where
  RCCL's all-gather takes 0.70 ms), so at 2,048 tokens the last column is the copy engines' rate.
- XLA places a start late. A start constrained only to follow something lands just before its consumer, and
  the prefetch is lost (a layer ahead without pins: 0.2789 s at 2,048 tokens, against 0.2560 s a linear ahead).
  Each start is pinned with `optimization_barrier` to an input of the GEMM it has to precede.

It is bit-exact against the same arithmetic in PyTorch (2, 4 and 8 ranks; shards of whole tiles and of 640 rows,
in one and two chunks; the forward with 640-row K shards) and in JAX (both consumers, two sites on one queue
started together, a prefetch across scan steps that skips its last start, then a plain call on the same region),
and the negative controls (a held rank, no gate) read stale rows for both consumers; a start skipped on the device
leaves every slot as it was. `gemm_fwd` does not spill at the replica's shapes (456 registers).

**Placement in the training step.** The gathers start ahead of their consumers through tokens the step
carries. The copy of the FSDP step first did this by hand:

- Backward, a linear ahead: each linear's custom VJP carries a float32 dummy through the forward, so its
  cotangent reaches the linear before it in the backward; down's backward starts gate+up's gather, gate+up's
  starts the output projection's, the output projection's starts QKV's (the token travels as the cotangent,
  bitcast). The down projection's data gradient stays on XLA (below).
- Forward, a layer ahead per site: each linear's forward consumes its site's gather and then starts the same
  site's gather of the next layer's weight (a stop-gradient slice of the stacked parameters), pinned before the
  next linear's GEMM; the four tokens ride in the scan carry, layer 0's gathers start before the scan, and the
  last layer's starts are skipped on the device. The forward and the backward share the sites' regions, since
  each site strictly alternates start, consume and close, and the forward ends before the backward starts.

Step-time medians, interleaved, 3 repeats per arm, the same loss in every arm (the operators as they were then;
section 12 has today's steps):

| Tokens per GPU | native | fused weight gradients | + QKV, output and gate+up data gradients | + forward, a linear ahead | + forward, a layer ahead |
|---|---|---|---|---|---|
| 2,048 | 0.3181 s | 0.2926 s (−8.0%) | 0.2658 s (−16.4%) | 0.2555 s (−19.7%) | 0.2393 s (−24.8%) |
| 8,192 | 0.7756 s | 0.7572 s (−2.4%) | 0.7537 s (−2.8%) | 0.7179 s (−7.4%) | 0.7303 s (−5.8%) |

At 8,192 tokens both forward arms are bimodal (runs near 0.714-0.718 s or near 0.731 s), so the two placements
tie there. With the down projection's data gradient on the gathered weight too (its N needs the half tile
above; the token chain then runs across layers: QKV's backward starts the previous layer's down gather, skipped
on the device below layer 0, and the last layer's comes from a custom VJP after the scan whose backward runs
first), single runs: 0.7099 s at 8,192 tokens (−8.5%), but 0.2455 s at 2,048. The backward's gathers, a linear
ahead, then move as many bytes as the forward's (1.23 ms a layer) behind shorter cover: down's behind QKV's
backward, gate+up's behind down's. They need a layer ahead per site, as the forward has.

**`fsdp.Block`** packages the placement for any scanned block of FSDP linear layers (section 6). Per linear,
the forward and data gradient run on the gathered weight and the weight gradient as GEMM + reduce-scatter, a
region per weight, the gathers on the shared queue:

- Forward, a layer ahead per site: the scan carries an int32 token vector with a slot per site, and every forward
  consumer takes the whole vector as its ordering operand, so each start (written into its site's slot) launches
  before the next linear's GEMM without a separate pin.
- Backward: the tokens travel as the cotangents of float32 carriers, one per site. `backward="linear"`: a
  linear's backward starts the next backward consumer's gather (the first linear's, the previous layer's last),
  pinned before its weight-gradient GEMM; `backward="layer"`: a linear's backward starts its own site's gather of
  the previous layer once its consumer has read the region. A site's carrier passes through its consumer before
  the site's next start, which is what keeps a start from refilling a region in use: without that ordering the
  block's test caught a start overwriting the down projection's gathered weight while its data gradient read it
  (gradients off by 100%), a race the hand-written chain had too, hidden only by XLA's scheduling. One carrier
  for all sites was correct but slow: every start then waited for the previous linear's data gradient, and XLA
  ran that linear's reduce-scatter drain first.
- `gathered` picks the linears whose data gradient runs on the gathered weight; the others' runs on XLA's
  (`dy @ w.T`), with XLA's all-gather on CUs, which keeps those bytes off the copy engines the backward's
  reduce-scatters also use. A backward starts a gather only for a gathered consumer.
- A linear ahead, a backward's start reuses the same layer's weight, which the backward keeps anyway; a copy
  from the stacked weights there cost 2.4 GB of residuals in the 48-layer step.

Its test runs a three-layer block of two linears on every GPU against the same block on XLA's matmuls (loss,
gradients within 0.4%), twice in a row, for both placements and with one data gradient on XLA under each; the
fused program has none of XLA's all-gathers or reduce-scatters left. The replica on the block:

Interleaved, 3 repeats per arm, the same loss in every arm (mori `12051283`; the loss differs from native's in
the fifth significant digit, from the forward's GEMMs):

| Tokens per GPU | native | a linear ahead, down's data gradient on XLA | a linear ahead, all gathered | a layer ahead, all gathered |
|---|---|---|---|---|
| 2,048 | 0.3180 s | 0.2413 s (−24.1%) | 0.2448 s (−23.0%) | 0.2588 s (−18.6%) |
| 8,192 | 0.7749 s | 0.7402 s (−4.5%) | 0.7471 s (−3.6%) | 0.7121 s (−8.1%, two runs) |
| 16,384 (single runs) | 1.4258 s | 1.4019 s (−1.7%) | | 1.4005 s (−1.8%) |

At 8,192 tokens the fused arms' step times move between levels within a run (0.705-0.718 s and 0.745-0.749 s, in
stretches of several steps, native steady within 1 ms), so their medians depend on how long each run spends in the
slow level (section 11).

**Each operator alone**, against the same work done serially by RCCL and hipBLASLt (8 MI355X, max over ranks of
the per-rank medians, 3 interleaved rounds); the weight gradient in the core's order with its Stream-K tail, in the
uncached window with relaxed chunk counters, as the pass runs it:

| Weight | forward 2,048 / 8,192 / 16,384 tokens | data gradient | weight gradient |
|---|---|---|---|
| QKV (5120x7168) | 1.06x / 1.07x / 1.05x | 1.01x / 1.06x / 1.05x | 1.06x / 1.03x / 1.02x |
| output (5120x5120) | 1.00x / 1.06x / 1.05x | 1.03x / 1.05x / 1.04x | 1.14x / 1.09x / 1.03x |
| gate+up (5120x27392) | 1.12x / 1.08x / 1.04x | 1.06x / 1.01x / 1.07x | 1.08x / 1.08x / 1.08x |
| down (13696x5120) | 1.07x / 1.04x / 1.06x | 1.17x / 1.14x / 1.08x | 1.11x / 1.04x / 1.02x |

In a cached window, whose acquire-release counters write L2 back after every tile, the weight gradient is 3-9%
slower: 0.99-1.07x (QKV 1.00x / 0.99x / 0.99x, down 1.02x / 0.99x / 1.00x), the cells an earlier version of this
table had below 1.0x. The gathers alone are faster than RCCL's (above), so the forward and the data gradient, whose
GEMMs run at the core's speed once their rows land, gain by that margin. The data gradient's tiles go in the core's
XCD-aware order: an N-tile-major walk, meant to meet each tile's rows as they land, spread the M tiles of an N tile
over the 8 XCDs and cost its GEMM 16-18% in L2 misses (with the window holding the same values as a plain buffer:
the GEMMs' clock depends on the data, and an unwritten window reads as zeros).

**Other model sizes (phase 2).** The other target geometries, read from their training runs' hipBLASLt logs: a 1B model
(hidden 2,048, QKV 3,072, gate+up fused 11,008, down 5,504 x 2,048; 2,048 tokens per GPU), the 13B with gate
and up separate (two 5120 x 13696 weights; 16,384 tokens per GPU in their runs) and a 70B (hidden 8,192, QKV
10,240, gate and up 8192 x 28672 each, down 28672 x 8192; 2,048 tokens per GPU, 80 layers). Every weight fits
the operators (the half last N tile covers 13,696 and 5,504; the weight gradient takes it too); the 70B's five
call sites need 4.8 GiB of workspace, past the communicator's default address range, which `cco.init` now sizes
from the workspace. The replica in each geometry on `fsdp.Block` (single runs; losses equal to native's within
1e-4 relative):

| Model, tokens per GPU | native | backward a linear ahead | backward a layer ahead |
|---|---|---|---|
| 1B, 2,048 (24 layers) | 46.3 ms | 49.0 ms (+5.8%) | 49.1 ms (+6.0%) |
| 13B, gate and up separate, 2,048 | 0.3219 s | 0.2550 s (−20.8%) | 0.2778 s (−13.7%) |
| 13B, gate and up separate, 16,384 | 1.4029 s | 1.4884 s (+6.1%) | 1.4425 s (+2.8%) |
| 70B, 2,048 (80 layers, one node) | 1.6137 s | 1.0102 s (−37.4%) | 1.1089 s (−31.3%) |

Each operator alone against serial RCCL + hipBLASLt at those token counts: the 70B's 1.02-1.12x (forward and
data gradient) and 0.99-1.31x (weight gradient); the 13B's separate gate 1.04-1.13x, 0.94-0.98x and
0.95-1.02x; the 1B's weight gradients 0.99-1.06x, but its forward 0.82-1.03x and data gradient 0.68-0.97x. The
1B's GEMMs have too few 256x256 tiles for the GPU (its gate+up data gradient, 2048 x 2048 x 11008, has 64 for
256 CUs). So the gathered GEMMs now split every tile along K when the tiles fill less than half the CUs
(`tile.split_k`: up to CUs / tiles parts of at least 24 K steps, a part per block, the tile's gate first, the
last part to arrive summing the partials in part order; `tile.split_k_part` serves the weight gradient's
Stream-K tail too): the gate+up data gradient goes from 0.68x to 0.99x (4 parts), the down forward from 0.84x to
0.99x (3 parts), and the 1B step from 49.0 to 47.0 ms (native 46.2 ms). Parts of 8 K steps made the short-K
GEMMs slower (their partials' traffic outweighed the CUs gained), so the 1B's QKV and output GEMMs (K 2,048 and
3,072) stay unsplit at 0.74-0.88x, where the operator's fixed costs (two extra launches and the closing barrier
on a 30 µs GEMM) are what remains. Where the fused step loses (the 1B, and the 13B at 16,384
tokens, whose GEMMs dominate and whose collectives XLA already hides), the operators' GEMMs and fixed per-call
costs (four kernels and a barrier per gathered call) are what is left to win.

**What the gathers still cost.** The forward alone (the loss, no gradient), at 8,192 tokens per GPU: 149.0 ms
with the gathers free, 159.4 ms gathering zeros, 179.9 ms gathering the weights with no GEMM waiting, 185.0 ms as
built (native 229.6 ms). Waiting is down to 5 ms; the rest is the transfers themselves, and two thirds of it
depends on the bytes: moving random BF16 rather than zeros costs the forward 20 ms. With the GEMMs at the power
cap (section 10), that is power the links and memory take from the compute clock, not something a schedule
recovers; RCCL's gathers move the same bytes. At 2,048 tokens the forward is bound by the copy engines' rate
(61.7 ms as built, 47.1 ms free; a layer's gathers take 1.23 ms against about 1 ms of compute).

## 8. Testing and measurement

**Tests** (each needs idle GPUs; the multi-device ones use all eight):

| File | What it checks |
|---|---|
| `tests/python/cco/test_gluon_bindings.py` | the Gluon device API: exports, namespaces, extern libs, constant folding of flags, constexpr checks |
| `tests/python/cco/test_fusion_hooks.py` | the hooks from Gluon: keyword-only binding, ABI check, the device walk mirrors, candidate libraries |
| `tests/python/ops/test_gluon_gemm.py` | the compile step's manifest and cache (extern libraries keyed by content); the plain GEMM against torch for all layouts and ragged shapes; the GEMM core against torch, its Stream-K tail (results, counters reset, off when a tile would get one part) and no spills with or without the tail; narrow (256x128) tiles bit for bit against whole ones, unsplit and split along K |
| `tests/python/cco/test_gluon_gemm_rs.py` | GEMM + reduce-scatter from PyTorch on 2, 4 and 8 ranks: bit for bit against the same arithmetic, bands of any height and of whole tiles, shapes sharing a window, the walk tables, the Stream-K tail in the core's order (its counters back at zero for the next shape), narrow tiles on the small shapes (which grids take them, pinned by a layout test) and a half last N tile on whole ones, and a negative control (a held rank without the closing barrier corrupts) |
| `tests/python/ops/test_gluon_gemm_rs_jax.py` | `mori.jax.fused`: bit for bit against the same arithmetic for both tile orders, start and done interleaved across regions, against `jax.lax.psum_scatter`, the workspace check, and 8 `jax.distributed` processes |
| `tests/python/cco/test_gluon_ag_gemm.py` | all-gather + GEMM from PyTorch on 2, 4 and 8 ranks: the data gradient bit for bit against the same arithmetic (shards of whole tiles and of 640 rows, in one and two chunks, the post as a kernel of its own), the forward likewise, negative controls for both (a held rank without the gate reads stale rows), a start skipped on the device leaving every slot alone, narrow tiles in both directions, unsplit and split along K, and the data gradient's Stream-K tail |
| `tests/python/ops/test_gluon_ag_gemm_jax.py` | `all_gather_start` / `matmul_gathered_t` / `matmul_gathered`: bit for bit against the same arithmetic and against XLA, two sites on one queue started together around other work, a prefetch across scan steps that skips its last start, the workspace check |
| `tests/python/ops/test_gluon_fsdp_jax.py` | `mori.jax.fsdp.Block`: a scanned block's loss and gradients against XLA's, twice in a row, both backward placements, with and without data gradients on XLA |
| `tests/python/ops/test_gluon_fused_op_jax.py` | `mori_fused_op`, the form the XLA pass emits: the gathered GEMMs and both halves of the weight gradient (in the pass's form) bit for bit against the same operators through `mori.jax.fused`, and an unknown operator failing at instantiation |
| `tests/python/ops/test_gluon_cco_vmm_jax.py` | `mori.jax.cco.init` sizes the per-rank address range from the workspace: a workspace past the default 4 GiB allocates |
| `tests/python/ops/test_gluon_ffi_jax.py` | `mori_gluon_call` against `jnp.dot`, several call sites, all GPUs of a process, signature checks, and against jax-triton (bit-identical output, equal time) |
| `tests/python/ops/test_gluon_cco_jax.py` | `mori.jax.cco` and `mori_gluon_cco_call`: ranks, an all-gather through the workspace windows in one process and across `jax.distributed` processes (8x1 and 2x4), a chain's recipes and 64-bit integer arguments, and the error without `init` |
| `tests/python/ops/test_gluon_specs.py` | the kernel specs and layouts import no Triton; every spec matches its kernel's parameters |
| `tests/python/ops/test_gluon_store.py` | shipped code objects: a stored variant loads without compiling, a store of other sources is not used, `MORI_DISABLE_JIT` refuses a missing variant, the support matrix covers the pass's calls on the 1B and 70B, and the pass's operators resolve from a store in a process where Triton cannot be imported |

**Environment.** With TheRock ROCm 10.1 pip packages, JAX's profiler plugin registers rocprofiler-sdk in every
process, and rocprofiler-sdk then intercepts every HSA queue. A process that initialized HIP through torch before
JAX loaded code objects aborts at exit in `rocprofiler::code_object::shutdown` (`std::out_of_range`), after its tests
passed: set `ROCPROFILER_REGISTER_ENABLED=0` for test sessions. The same variable turns off GPU kernel tracing, so
leave it unset for profiles; step times are the same either way (measured on the end-to-end step: 22.0% and
10.4% overlap gains with it set, 22.0% and 10.3% without). The jax-triton cross-check needs jax-triton importable;
it is skipped otherwise.

**Measurement.** Kernels and operators are measured as [`cco-fusion`](https://github.com/ROCm/mori/blob/main/.claude/agents/cco/cco-fusion.md) says
(step 6): the max over ranks of the per-rank medians, at least three interleaved rounds, against the fastest
baseline (hipBLASLt + RCCL, and the split SDMA modes), with `tools/harness/cco/`. A Gluon kernel's ISA is checked
after every change (`compiled.asm["amdgcn"]`, `tools/harness/cco/isa_check.py`); Gluon and Triton traps go beside
the FlyDSL ones in [`toolchain.md`](https://github.com/ROCm/mori/blob/main/.claude/agents/cco/toolchain.md).
Hardware counters (`rocprofv3 --pmc`, e.g. `SQ_LDS_BANK_CONFLICT`, `SQ_VALU_MFMA_BUSY_CYCLES`, `GRBM_GUI_ACTIVE`)
are collected from a process that runs the kernel and hipBLASLt through torch only, without JAX, so profiling can
stay on (see Environment above).

**End to end.** The replica: an FSDP training step of a dense transformer, a 13B Llama-style model of 48 layers
(hidden size 5,120, QKV and gate+up projections fused, or gate and up separate) and 1B and 70B models of the same
structure, its attention replaced by an elementwise stand-in so that the step's GEMMs and collectives are what it
measures, rematerialized with JAX's `everything_saveable` policy, on one node of 8 GPUs with the target runs' XLA
flags (latency-hiding scheduler, pipelined collectives, loop double buffering). Step time is the median over the
timed steps, in interleaved repeats against native. Phase 0's figure of merit comes from profiles (eight processes,
one GPU each): the cost of GEMMs that overlap a collective, per GEMM launch the share of its time overlapping a
collective kernel (overlapping when at least 5%) and its time beyond the clean median of GEMMs of the same shape,
summed per step.

## 9. Extending it

**A kernel variant or shape.** Give the operator's spec in `specs.py` its signature and constexprs (a new signature
or constexprs gives a new variant), add the shape to the support matrix (`support.py`) if builds should ship it, and
test it against a reference in the same dtype. Keep unit strides as constexprs, and window offsets as arguments.

**A hook or gate.** Follow [fused-hooks.md](fused-hooks.md): add it to `src/cco/device/cco_fusion_hooks.hpp`, bump
`CCO_FUSION_ABI_VERSION` when a signature changes, regenerate the registry; the Gluon, Triton and FlyDSL bindings
come from the registry. Add its mirror to the walk tests and a negative control.

**An operator.** A Gluon kernel (or kernel pair) on the GEMM core; a JAX function in `mori.jax.fused` that lowers
to `mori_gluon_cco_call`, or to its own FFI target when it keeps state beyond the launch (an epoch per device, a
workspace region); a `jax.custom_vjp` when it is one half of an FSDP linear layer; tests that compare bit for bit
against the same-arithmetic split path and include a no-guard negative control; a bench on the harness.

## 10. Decisions with evidence

**Our launcher, not jax-triton.** The product path cannot depend on jax-triton, and fused operators need per-device
CCO handles that a generic Triton launcher cannot pass. The launcher was checked against Triton's own on the same
code object: bit-identical output, equal time (section 5).

**Device-independent instantiate state.** XLA calls the instantiate stage from `CustomCallThunk::Create`, once per
call site, with no device or stream (XLA's `custom_call_thunk.cc`), and runs the executable on every device of the
process; per-device data is therefore resolved at execution (section 5).

**Bootstrap outside XLA.** Communicator creation and window registration are collective and per device, which no
FFI stage can do safely (section 6).

**Stream-K over the leftover tiles only, in K lockstep, and nobody waits.** The classic hybrid, spreading the last
full wave together with the leftover tiles evenly over all workers in equal runs of K units, was built and
measured: correct, but every worker then starts at a different K offset, tiles that share A or B slices stop
sharing L2, and the K loop ran about 1.6 times slower per step (QKV 0.62 against 0.43 ms, output projection 0.54
against 0.32 ms, also with each XCD's runs kept to its own tiles; its K loops alone, without any partial traffic,
took 441 µs where the data-parallel phase took 326). So the tail splits only the leftover tiles, with every
tile's part p on the same K steps at the same time. Every part writes its partial and the last to arrive sums
them, rather than an owner waiting for the others: a waiting worker would need all workers resident at once,
which other kernels on the GPU (RCCL's, for one) do not guarantee.

**The gathers share one queue and count from bases.** A queue per site let gathers started ahead run side by
side and split the copy engines' bandwidth, and its per-site snapshot needed a drain at every close; with one
queue the engine moves the gathers in start order at full rate, and a gate counts from the base its start took
from the queue's running count (section 7, a bench of the forward's chain: with the gathers a linear ahead,
0.30 and 0.34 ms a layer faster at 2,048 and 8,192 tokens per GPU; with them a layer ahead, 0.43 and 0.16 ms
faster than a layer ahead on a queue per site). It needs every rank to start the same calls in the same order, which SPMD
programs do, and fewer SDMA queues besides (two per device, however many sites). Rejected: priorities between
per-site queues (the hardware has none to give), and starting each gather only when the one before has landed
(the start would have to wait on XLA's stream).

**Gathers a layer ahead in the forward, a linear ahead in the backward.** In the forward a layer ahead per site,
started right after the site's previous consumer, keeps the queue busy in consumption order (0.2392 against
0.2560 s at 2,048 tokens, single runs). In the backward, a linear ahead already hides the gathers behind the
weight-gradient GEMMs; a layer ahead there needs the next layer's weights and tokens carried across the backward
scan, left for `fsdp_linear`.

**Per-site carriers in the backward, and both placements.** A start must follow the previous consumer of its
own site and nothing else, so the backward's tokens ride one carrier per site (section 7); one carrier for all
sites tied each start to the previous linear's data gradient and, through XLA's ordering, to its reduce-scatter's
drain (0.2531 against 0.2551 s a linear ahead, and the race-free form of the hand-written chain). Neither
placement wins everywhere: with short GEMMs (2,048 tokens per GPU) a gather queue kept full a layer ahead slows
the backward's reduce-scatters, which share the copy engines; with long ones it hides more. So `backward` and
`gathered` are parameters, chosen per shape.

**No finer gate in the gathered GEMMs.** Alone, a gathered GEMM starts right after its gather, so a one-wave GEMM
(the 1B's) waits for the whole gather and then runs, and a K loop taking the forward's bands (or each band's chunks)
in their landing order would overlap the two. In the step the gathers start a layer ahead (a linear ahead in the
backward) and have landed by then. The 1B model's step through the pass with the forward's gates off took 0.0414 s
against 0.0415-0.0416 s gated at 2,048 tokens per GPU, and 0.0931-0.0935 s against 0.0940-0.0941 s at 8,192; with
the data gradient's gates off too, 0.0411 s and 0.0930-0.0933 s (two interleaved repeats, timing only). Every arm's
loss was the gated one's, so no GEMM read a row before it landed. The gates cost the step at most 1%, their checks,
which bounds what any finer gate could win, so none was built: the 1B's QKV data gradient and output forward stay
below 1.0x alone.

**Copy engines, not CUs, move the bytes.** The premise of the fused operators is that a GEMM slows down beside a
collective's CU kernels but not beside copy-engine traffic. Measured on 8 MI355X (GEMM shapes of a dense
transformer with hidden width 5,120 and FFN width 13,696 at 8,192 tokens per GPU; hipBLASLt through XLA; every GPU
running the GEMM; median over 40 launches on one GPU, 3 interleaved rounds; the RCCL arm runs one 268 MiB
all-gather beside each GEMM, the SDMA arms run MORI's `SdmaAllGatherOp` of 268 MiB back to back or paced, in a
second job):

| GEMM `MxNxK` (stored layouts) | alone | RCCL, ~225 GB/s | SDMA, 322 GB/s | SDMA, 165 GB/s | SDMA, 61 GB/s |
|---|---|---|---|---|---|
| 13696x5120x8192 (KM,KN), down-projection weight gradient | 0.814 ms | +45% | +3% | +1% | 0% |
| 8192x13696x5120 (MK,NK), down-projection data gradient | 0.848 ms | +47% | +12% | +9% | +2% |
| 8192x5120x13696 (MK,KN), down-projection forward | 0.775 ms | −1% | +31% | +51% | 0% |
| 8192x5120x27392 (MK,NK), gate+up data gradient | 1.470 ms | +36% | +30% | +8% | +2% |
| 8192x5120x7168 (MK,NK), QKV data gradient | 0.411 ms | +95% | +25% | +11% | −2% |
| 5120x27392x8192 (KM,KN), gate+up weight gradient | 1.655 ms | +1% | +2% | +15% (±13%) | +1% |
| 5120x7168x8192 (KM,KN), QKV weight gradient | 0.413 ms | +93% | +1% | 0% | −1% |
| 5120x5120x8192 (KM,KN), output-projection weight gradient | 0.315 ms | +131% | 0% | 0% | 0% |

Rates are bytes into each GPU per second. Clocks run higher beside RCCL than alone (the GEMMs alone are
power-limited 70-80% of the time), so the slowdowns are contention, not clocks. At the average collective rate of
a training step (about 60-100 GB/s) copy-engine traffic costs at most 2%; at the rate a fused operator reaches while
it moves a whole operand during one GEMM (150-170 GB/s), it depends on the GEMM: the weight gradients lose at most
3% (one noisy +15%), while RCCL slows three of the four by 45-131%; the forward of the down projection loses half
its speed. Hence the order of the work: the GEMM + reduce-scatter of the weight gradient first; before the
all-gather + GEMM operators of the forward and data gradient, the hooks get rate limiting or transfer placement
(spreading a transfer over the GEMMs that tolerate it).

## 11. Limitations and open issues

- The FFI targets are not command-buffer compatible; `mori_gluon_call` and `mori_gluon_cco_call` take pointers
  followed by i32 scalars only (section 5), a chain's steps also 64-bit integers.
- Code objects ship for the support matrix only (one node of 8, the target geometries at their measured tokens
  per GPU); another shape is compiled on first use, which needs Triton (section 4).
- The GEMM core is 0.93x and 0.95x of hipBLASLt on the down-projection and QKV weight gradients, whose tile
  counts end in a partly idle wave (hipBLASLt's 256x288 tile quantizes these two shapes better); 256x256 is the
  only tile so far (section 7).
- The chunk-major walk has no Stream-K tail; the core's order has it.
- `fsdp.Block`'s placement rests on `optimization_barrier` and custom VJPs: it holds for scanned blocks of linears
  called once each per layer, in a fixed order, and its best `backward` and `gathered` depend on the shape and are
  not chosen automatically. The XLA pass places the same operators itself (section 12, phase 3a) and picks the
  backward loops' rotation by a threshold, 4,096 tokens per GPU, measured on one geometry (hidden 5,120, MI355X);
  other hardware or widths may move it. The pass has no counterpart of `gathered` (a data gradient left on XLA).
- The pass is a prototype: while-loop unrolling is kept only below 4,096 tokens per GPU (it slows the steps with
  long GEMMs, section 12); kernels outside the shipped support matrix are compiled when XLA instantiates a call,
  under the GIL; its custom calls are not marked side-effecting, so a start whose token nothing reads is dead code
  (in a peeled last iteration, where the device would skip it anyway). Its options are XLA debug options, which
  jaxlib parses from `XLA_FLAGS` too, so jaxlib must come from the same XLA. Two layouts of regions in one workspace
  (two programs, or a program and an `fsdp.Block`) overlap: each lays out its own from the start of the data area.
- The pass rewrites what SPMD partitioning leaves in the FSDP form (the weight gathered). Where SPMD gathers the
  activations instead, it leaves the GEMM to XLA. Sharding propagation gives a dot whose operands are sharded on
  different dimensions the sharding of the larger operand, by global size: in a 70B geometry on 8 GPUs at 2,048
  tokens per GPU, the down projection's dY ([8 x 2048, 8192], 268 MB) is smaller than its weight (470 MB), so its
  data gradient comes out sharded on features (dY gathered over the batch, then an all-to-all), and one of gate
  and up's weight gradients follows that layout. The step there gains 11.4% against `fsdp.Block`'s 37.5%, which
  gathers every weight itself; at 4,096 tokens per GPU dY is the larger, all fifteen sites are rewritten and the
  step gains 28.0%. At 64 GPUs (eight nodes), dY is 2.1 GB at 2,048 tokens per GPU, larger than any weight.
  Forcing the weight form from the model (a sharding constraint on the weight) made SPMD gather whole stacked
  weights.
- N is whole tiles or ends half a tile past them (a multiple of 128): enough for these models, not for any
  width.
- The gathers' bytes cost compute clock at the power cap (section 7: 20 ms of the forward at 8,192 tokens per
  GPU), and at 2,048 tokens the forward is bound by the copy engines' rate. Neither is a scheduling problem.
- At 8,192 tokens per GPU the fused step's time moves between levels within a run (about 0.71 and 0.745 s, in
  stretches of several steps), which native's does not. Unexplained; the levels' discreteness points at the copy
  engines (for example the mapping of a device's 14 SDMA queues to engines changing at a runlist update, so that
  the gathers and the reduce-scatters share an engine or not) rather than at compute. In the XLA pass's runs
  (the replica's script, which records a run's fastest, median and slowest step) the medians sit within 2-4 ms
  of the fastest step at 4,096 and 8,192 tokens and the slowest step is up to 35 ms above (native's up to 18 ms):
  a slow level, if that is what it is, holds for a minority of steps there.
- `close` no longer drains its queue, so nothing re-rings a doorbell the engine missed: a remote signal behind a
  lost doorbell lands at the sender's next post on the queue or at the next runlist update (CCO's `waitSignal`
  note). The protocol before had the same exposure (consumers waited before the senders drained); a non-blocking
  kick (`ccoSdmaKickQueue`) in `close` would bound it if it shows up.
- The done half of the fused weight gradient (drain, reduce, barrier) runs on XLA's compute stream; the split
  hides it behind the next work, so a site with nothing to put between start and done pays it.
- A base pointer returned by a CCO call is not known to be wave-uniform: buffer operations through it cost a GEMM
  about 15%, so kernels take window addresses as arguments (`mori_gluon_cco_chain`'s recipe code 2).
- The workspace window has a fixed size per `init`.
- One node only; the cross-node transports come later.
- With rocprofiler-sdk's queue interception active (JAX's profiler plugin on TheRock ROCm 10.1 registers it unless
  `ROCPROFILER_REGISTER_ENABLED=0`), the replica's hand-placed step (`fsdp.Block`) hangs: every GPU logs "Async
  signal handler still waiting on signal". Suspected, not confirmed: with dispatches serialized across XLA's
  streams, a drain or barrier kernel spinning on a peer's flag and an RCCL kernel spinning on the matching
  collective of the other GPU wait for each other. The step through the XLA pass, whose placement orders our calls
  and keeps XLA's small collectives apart from them, profiles normally under the same setup (eight processes, one
  GPU each, the JAX profiler), at 2,048 and 8,192 tokens per GPU; phase 1's fourth criterion is measured that way
  (section 12).
- The end-to-end reference on XLA's own MORI collectives (`--xla_gpu_collectives_implementation=mori`) could not be
  run with the XLA build used here; the contention measurement above stands in for it.

## 12. Status and handover checklist

**Where it stands.** On one node of 8 MI355X, the replica's step with the XLA pass on (our XLA branch, all
defaults) against native on the same XLA, every geometry of the shipped support matrix, interleaved, two repeats
each, losses equal to the fourth decimal:

| Model | Tokens per GPU | native | the pass |
|---|---|---|---|
| 1B | 2,048 | 0.0427 s | 0.0370 s (−13.3%) |
| 1B | 8,192 | 0.0899 s | 0.0826 s (−8.1%) |
| 13B | 2,048 | 0.2979 s | 0.2168 s (−27.2%) |
| 13B | 8,192 | 0.7256 s | 0.6172 s (−14.9%) |
| 13B | 16,384 | 1.3438 s | 1.1511 s (−14.3%) |
| 13B, gate and up separate | 2,048 | 0.3106 s | 0.2193 s (−29.4%) |
| 13B, gate and up separate | 16,384 | 1.3187 s | 1.1679 s (−11.4%) |
| 70B | 2,048 | 1.5469 s | 1.2254 s (−20.8%) |
| 70B | 4,096 | 2.0441 s | 1.5416 s (−24.6%) |

Native here already has the XLA branch's changes for both paths (slices past the rematerialization barrier, a GEMM
in a dynamic-slice fusion costed as the GEMM, column reductions split for parallelism): against stock XLA the 13B's
native step took 0.3182 s at 2,048 tokens per GPU and 0.7756 s at 8,192. Phase 1's four exit criteria are met (the
fourth from a trace, below); phase 4 (RDMA, HSDP, 64 ranks) needs eight nodes.

**Done** (branch `jian/fused-gemm-comm`, on ROCm/mori `main` at `e91941aa`):

1. Gluon bindings for the CCO device API.
2. Gluon bindings for the CCO fusion hooks.
3. The compile step and the plain Gluon GEMM.
4. The `mori_gluon_call` FFI target and `mori.jax.gluon`.
5. Per-call-site launch state in the instantiate stage.
6. The per-device CCO bootstrap and `mori_gluon_cco_call`.
7. This design document.
8. Triton backend options in the compile step.
9. The GEMM core for `KM,KN` weight gradients (section 7).
10. GEMM + reduce-scatter for the weight gradient (section 7), its C pointer as an argument, the chunk-major
    walk, measurement switches, and the shared control region.
11. The chain FFI target (`mori_gluon_cco_chain`), SDMA queues and a zeroed workspace in the bootstrap, and
    `mori.jax.fused.matmul_reduce_scatter`.
12. Control slots, so call sites of different shapes share one window.
13. The start/done split of the fused weight gradient, and its tile order as a parameter.
14. A Stream-K tail in the GEMM core, its fixup a quadrant at a time, its parts in K lockstep and at least
    24 K steps long.
15. Conflict-free LDS layouts for the core's transposed operand reads.
16. The Stream-K tail in the fused GEMM (core order), and each half of the JAX operator compiled once.
17. Relaxed chunk counters in an uncached window.
18. The GEMM core's `MK,NK` (data gradient) and `MK,KN` (forward) tiles, one pipeline for all three layouts.
19. The hooks `cco_fusion_ag_gemm_post_signal` and `cco_fusion_ag_gemm_wait_rows` (ABI v3).
20. All-gather + GEMM for the data gradient (`ag_gemm`), on remote signals, and
    `mori.jax.fused.all_gather_start` / `matmul_gathered_t`.
21. The forward on the gathered weight (`gemm_fwd`) and `mori.jax.fused.matmul_gathered`.
22. A gather start skipped on the device (`all_gather_start(..., when=)`).
23. Gathers sharing one SDMA queue, each counted from the base its start takes.
24. A half last N tile in the GEMM core (the down projection's data gradient).
25. `mori.jax.fsdp.Block`: a scanned block's FSDP linear layers on the fused operators, with the gathers'
    placement in both directions.
26. A test of gather sites sharing a queue, a call ahead, under skew.
27. A half last N tile in the fused weight gradient; the workspace's address range sized from the workspace;
    the target 1B, 13B (gate and up separate) and 70B geometries measured (phase 2).
28. A K split in the gathered GEMMs when their tiles leave CUs idle.
29. The `mori_fused_op` FFI target (an operator named by its attributes, its chain resolved at instantiation by
    `mori.jax.fused.resolve`), launch scratch from XLA's allocator (recipe code -1), and the `jax_plugins` entry
    point `mori.jax.plugin`.
30. `rs_start` in the XLA pass's form (X, dY -> token; the core's tile order; partials in launch scratch; its
    region's size checked against the layout).
31. `mori_fused_op` regions as offsets into the data area, the workspace named by the calls and set up from it,
    and the plugin keyed on the pass's XLA option.
32. The data gradient's tiles in the GEMM core's XCD-aware order.
33. The core's operand layouts as constexpr functions, and a narrow (256x128) tile on them.
34. The gathered GEMMs on narrow tiles when whole ones would leave CUs idle.
35. Narrow tiles split along K in the gathered GEMMs from 64 K steps, in place of their whole-tile K split.
36. Narrow tiles in the fused weight gradient when whole ones would leave CUs idle.
37. 64-bit integer arguments in a chain step (recipe code -2).
38. The gathered operators' and the weight gradient's window offsets as kernel arguments.
39. Gluon variants keyed by their extern libraries' content.
40. The host-side layouts and the GEMM core's geometry in modules free of Triton.
41. The operators' kernels as specs (`specs.py`), which `mori.jax.fused` loads.
42. Shipped code objects: the store, the support matrix, `python -m mori.ops._gluon_gemm.aot` (with `--clean`) and
    `MORI_GLUON_AOT_ARCHS` in the build.
43. The fused operators' runtime without Triton.
44. A Stream-K tail in the data gradient's gathered GEMM at long K (`tile.tail_splits`, `tile.gemm_mk_tail`).

On our XLA branch (`mori-fused-pass`, from openxla/xla at `d23c30982a`, eleven commits, each with its tests in
`mori_fused_fsdp_test`, `sol_latency_estimator_test`, `optimization_barrier_slice_sinker_test` or
`tree_reduction_rewriter_test`): the `MoriFusedFsdp` pass, for the gathered weights' all-gather -> dot pairs, the
weight gradients' dot -> all-reduce -> dynamic slice, the loops' gathers a layer ahead, control edges only among its
own calls, its XLA debug options, and loops kept double-buffered where the GEMMs are short, with XLA's small
collectives kept off our calls; then, for both paths, a GEMM in a dynamic-slice fusion costed as the GEMM, the
rematerialization barrier's slices taken at its users, and column reductions on too few blocks split into row
groups; and a rotated backward loop's last gathers after their sites' reduce-scatters.

Measured: the contention of GEMMs with collectives and the order of the work it gives (section 10); the fused
weight gradient alone and in a training step, where it is now faster than the native step (section 7); the core
against hipBLASLt, with hardware counters (section 7); what the fused operator's communication costs the step,
by ablation (section 7); the fused data gradient alone and in the step; the gathers' placement, the shared queue
and what the gathers still cost, in a bench of the forward's chain and in the step (section 7); what XLA's remaining
collectives, the norms' gradients and the backward loop's copies cost the steps with long GEMMs, and the steps
without those copies and with the norms' column reductions split (section 12); phase 1's fourth criterion, from a
trace of the step through the pass (section 12).

Phase 1's exit criteria: the replica trains with every FSDP linear on the library (`fsdp.Block`), its loss
matching the native step's; every operator is at least 0.90x of serial hipBLASLt + RCCL at 2,048, 8,192 and
16,384 tokens per GPU (the table in section 7; the criterion is 0.8x); the step is faster than the baseline at
every size (the criterion is within 10%). The fourth, the cost of GEMMs beside collectives at most half of phase
0's, measured from a trace as phase 0 measured it (eight processes, one GPU each, the JAX profiler, three profiled
steps, rank 0), on the step through the XLA pass. Phase 0 counted, for each GEMM launch at least 5% under RCCL
kernels, its time beyond the clean median of the same GEMM in the overlap-off run; our fused GEMMs carry their
communication on the copy engines, so every launch counts, against the clean median of the hipBLASLt GEMM it
replaces. With today's stack (all of section 12's XLA changes), against today's overlap-off run:

| Tokens per GPU | native, GEMMs beside collectives | phase 0 | the pass, GEMM time beyond clean | its communication kernels |
|---|---|---|---|---|
| 2,048 | 57.2 ms/step (19.1%) | 59.6 ms (18.7%) | 13.4 ms/step (5.9%) | 37.1 ms/step |
| 8,192 | 64.3 ms/step (8.8%) | 65.2 ms (8.4%) | 15.2 ms/step (2.4%) | 32.9 ms/step |

So the criterion holds, at less than a quarter of phase 0's cost; none of the pass's GEMM time falls under RCCL
kernels (XLA's remaining collectives take 7-10 ms/step). The largest part is gate+up's data gradient, 17-20%
slower than clean hipBLASLt in the step. The communication kernels run on the compute stream, where phase 0's
measure has no counterpart (RCCL's ran beside the GEMMs): mostly waiting for the peers, the drains at 2,048 tokens
(15.7 ms/step) and the closes at 8,192 (17.0 ms/step), with the reductions 7 ms/step and the copies' and posts'
launches 6 ms/step. The steps in these profiled runs: the pass 0.2223 s and 0.6235 s against native 0.2967 s and
0.7251 s.

Where those kernels wait, across the eight traces (aligned on the barriers' exits: the processes' clocks differ by a
fixed offset, and every rank leaves a barrier at the same moment, within 2 µs). The drains at 2,048 tokens are no
skew: every rank spends the same 15.7 ms/step in them and they start within 3 µs of each other; they wait for the
bands. 13.5 ms of it is the output projection's (271 µs a drain), whose weight gradient is among a layer's last
GEMMs, with 400 µs of GEMMs before its done while the next layer's gathers, posted after each site's data gradient,
share the copy engines; the other sites' drains take 7-30 µs. The closes are skew: their arrivals spread by a median
43 µs at 8,192 tokens (20 µs at 2,048), and at 2,048 tokens GPUs 4-7 run their GEMMs about 3% slower and arrive last,
so the others wait (7-9 against 4 ms/step). In a rotated backward loop the last two sites' next-layer gathers (the
attention's, whose consumers come at the end of the next layer) therefore start after their own reduce-scatters
finish (`--xla_gpu_experimental_mori_fused_late_backward_gathers`, 2 by default): the output projection's drains
drop to 105 µs, and through the pass at 2,048 tokens per GPU, against the old order, interleaved, two repeats each,
the same losses: the 13B 0.2245 -> 0.2167 s (−3.5%), the 70B 1.2522 -> 1.2250 s (−2.2%), the 1B −0.1%, the
separate-gate 13B 0.0%. All four sites' gathers moved make the 13B 4.7% slower (the MLP's weights are needed at the
start of the next layer). The closes' systematic part follows the slowest GPU's GEMMs; per-GEMM barriers turn the
rest, the jitter between ranks, into waiting, which double-buffered regions with the reuse checked at the next
write could avoid (a protocol change, not made).

Gate+up's data gradient, 17-20% over clean hipBLASLt in the step, is mostly the core's tiles. Alone, GEMM against
GEMM (ours with its gather landed, its gate's counts met), every gathered GEMM of 160 whole tiles at 2,048 tokens per
GPU (M = 2,048, N = 5,120: the 13B's output projection and QKV data gradients and output projection forward, down's
forward, gate+up's data gradient) runs 0.87-0.94x of hipBLASLt: those tiles leave 96 of 256 CUs idle. At 8,192 tokens
gate+up's data gradient runs 0.93x (640 tiles, 2.5 waves, K = 27,392) and down's forward 0.96x; in the step gate+up's
loses about 10% more to its gate and the copies beside it. hipBLASLt picks tiles that fill the waves there: 160x256
(N x M) at 2,048 tokens, 256 tiles, and 224x384 for gate+up's data gradient at 8,192, 506 tiles. What the core has
does not: every tile split along K in three (`tile.split_k_part`) made the 160-tile GEMMs 10-60% slower (the partials'
traffic, and parts that run below a tile's rate); narrow tiles with the leftover ones split along K, emulated with
two launches, 3% faster for gate+up's data gradient but 8-15% slower for the shorter K; at 8,192 tokens, whole tiles
with the last 128 split in two, 7% faster for gate+up's data gradient (1.5178 against 1.6329 ms, hipBLASLt 1.5053) but
4-7% slower at K = 7,168 and 5,120. So a Stream-K tail pays only at long K, and the 2,048-token GEMMs need a tile 160
wide (N = 5,120 in 32 tiles, one wave), about 0.3 ms a 13B layer. The data gradient's gathered GEMM now takes the
tail from 256 K steps (`tile.tail_splits`; in the support matrix, only the 13B's gate+up at 8,192 tokens, its 128
left tiles split in two): our GEMM 1.6141 -> 1.4776 ms alone (1.021x of hipBLASLt), the fused operator 2.2081 ->
2.0789 ms (1.075x of serial RCCL + hipBLASLt), and the 13B's step through the pass at 8,192 tokens 0.6236 -> 0.6155 s
(−1.3%, two interleaved repeats each, the same loss).

**Phase 5 (one node, in progress).** The data gradient in the core's order made every 13B and 70B forward and data
gradient at least 1.0x of serial RCCL + hipBLASLt alone (the table in section 7; the 70B 1.02-1.14x, the 13B's
separate gate 1.03-1.13x), and the step faster: the replica through the pass 0.2365 s at 2,048 tokens
per GPU and 0.6687 s at 8,192 (two runs each; −25.7% and −13.8% against native, from −23.9% and −10.2%), the same
losses. Below 1.0x alone: three of the 13B's weight-gradient cells (0.98-0.99x, measured in the cached window; in
the uncached one the pass uses they are 1.02x and up, section 7), and the 1B's small operators (QKV and output
0.74-0.88x, gate+up's data gradient and down's forward 0.99x), whose time is fixed per call: each dependent kernel
costs 4.5-5.5 µs on this stack, and a gathered site launches four.

Measures tried against the rest, each measured alone and not kept:

- The close folded into the consumer GEMM's last block (a counter in the site's control slot): 0.6 µs faster to
  7.2 µs slower per call. Queued kernels cost the GPU little between them (the 4.5-5.5 µs above is the host's
  launch rate, through PyTorch), and a "last block" counter in the uncached window costs about 12 ns per block
  (0.6 µs at 64 blocks, 3 µs at 256, 14 µs at 1,024).
- The gathers posted over two or three SDMA queues (upstream's `cco_fusion_a2a_gemm_post`, destination p on queue
  p % queues): the same time as one queue for every weight (gate+up 0.6035 against 0.6032 ms; the 1B's 8.4 MB
  0.047 ms), three queues a little slower. A rank's copy rate is not one engine's: about 400 GB/s in per GPU is
  the node's, and the small gathers are latency-bound (ours 0.0415 ms, RCCL's 0.0421 ms for the 1B's output
  weight).
- K splits of 16 steps a part for the 1B's short-K GEMMs: slower (the output's data gradient 52.0 against
  39.6 µs), the partials' traffic outweighing the CUs gained.

The core on small grids was the rest: the 1B's GEMMs at M = N = 2,048 are 64 tiles of 256x256 for 256 CUs, 0.65-0.89x
of hipBLASLt alone. A narrow tile, the whole tile's left half (256x128: the top-left and bottom-left quadrants on the
same layouts, three regions a K step, four copies in flight), gives each launch twice the tiles and computes every
element in the same order, so its results are bit for bit the whole tiles'. Alone, against hipBLASLt: the 1B's
output data gradient 1.161x (whole 0.777x), QKV data gradient 1.080x, gate+up data gradient 1.089x, output forward
1.168x, QKV forward 1.312x, down forward 1.299x; with more whole tiles, whole ones win (2048x5120x7168: 0.915x
whole, 0.800x narrow). The gathered GEMMs take narrow tiles when their whole tiles would fill at most half the CUs
(`tile.narrow`), and from 64 K steps split them along K (`tile.narrow_splits`: as many parts as fill the CUs, at
least 24 K steps each). Whole tiles that end in a partial wave split the tiles left over along K from 256 K steps
(`tile.tail_splits`, the data gradient only; section 12). In a fused GEMM the tiles that read the last rows to land
set its end, and a narrow tile's
parts shorten the work after them by more than whole tiles split over every CU: the 1B's gate+up data gradient
(172 K steps) ran 1.060x of serial RCCL + hipBLASLt on narrow tiles split in two, 0.986x on whole tiles split in
four and 0.931x on narrow tiles unsplit; its QKV data gradient (48 steps) 0.95x unsplit, 0.90x split in two. The
weight gradient's GEMM takes narrow tiles by the same rule (`gemm_rs.Layout.narrow`; grids that small have no
Stream-K tail), its chunk counters counting a row's narrow tiles: the 1B's QKV weight gradient 1.247x (1.068x on
whole tiles) and output 1.177x (0.977x) at 2,048 tokens per GPU, 1.252x (0.937x) and 1.127x (0.826x) at 8,192.
Forced onto larger grids, narrow tiles lose or barely win: the 1B's gate+up weight gradient (344 whole tiles)
3.4% faster at 2,048 tokens but 2.7% slower at 8,192, its down (176) 12-23% slower, the 13B's up to 62% slower.

The 1B's operators alone at 2,048 tokens per GPU, against serial RCCL + hipBLASLt: forward QKV 1.03x, output
0.98x, down 1.05x, gate+up 1.03x; data gradient QKV 0.96x, output 1.00x, gate+up 1.06x, down 1.06x; weight
gradient QKV 1.25x, output 1.18x, gate+up 1.09x, down 1.11x. The 1B model's step through the pass (3 interleaved
repeats): 0.0418 s against native's 0.0463 s at 2,048 tokens per GPU (−9.7%, from −3.5% before narrow tiles),
0.0940 s against 0.0997 s at 8,192 (−5.7%, from −3.6% before narrow weight gradients), the fused path's loss. Still
below 1.0x alone: the 1B's QKV data gradient (48 K steps on 128 narrow tiles, too short to split) and output
forward, one-wave GEMMs that wait for their gathers when measured alone; in the step those gathers have landed
before the GEMMs start (section 10, no finer gate).

**Next.** For phase 5, nothing the step would see: every operator is at least 1.0x alone except the 1B's two whose
gathers the step hides (section 10), and the gates' own checks, at most 1% of the 1B step, could overlap the tiles'
first loads. For the pass: the GEMMs SPMD partitions by gathering activations (section 11). From the step's trace
(section 12): the closes' waits (rank jitter behind per-GEMM barriers, 15 ms/step at 8,192 tokens per GPU;
double-buffered regions checked at reuse) and the drains left at 2,048 tokens (8 ms/step). Not pursued: a tile 160
wide for the 160-tile GEMMs at 2,048 tokens (about 0.3 ms a 13B layer) fits only hidden sizes in multiples of 160,
and power-of-2 tiles cannot replace it: smaller ones give 320 or 640 tiles, no better waves at a lower rate, and
padding adds work rather than tiles. Then the step-time levels at 8,192 tokens; the operators' fixed per-call costs
(the short-K 1B GEMMs).

**Phase 3a design (in progress).** The goal: the unmodified training step, on our jaxlib, uses the fused
operators with an install and an XLA flag. What the pass has to work with, from the replica's dumps:

- Right after SPMD partitioning, inside the scan's loop bodies, the patterns are plain: the forward is
  `all-gather(w_shard), dimensions={0}` followed by `dot(x, ag)` contracting the gathered rows
  (`rhs_contracting_dims={0}`): `matmul_gathered`; the data gradient is the same all-gather followed by
  `dot(dy, ag)` contracting its columns (`rhs_contracting_dims={1}`): `matmul_gathered_t`. The weight gradient
  is `dot(h, dy)` contracting the tokens, an `all-reduce` of the [M, N] sum over every partition, and a
  `dynamic-slice` of this rank's rows: the reduce-scatter XLA's `ReduceScatterCreator` makes of it later.
- By the end of XLA's pipeline the same step has the weights' all-gathers combined into tuples, each layer's
  gradient reduce-scatters combined into one, and the dots rewritten into hipBLASLt calls, so the pass runs
  early, right after partitioning.

The pass (XLA GPU compiler, behind a flag): match those patterns against a support matrix (dtypes, shapes the
operators take, one mesh axis), replace them with the library's custom calls, fall back otherwise; give every
site a region in the workspace (sites in flight together get distinct ones, as `fused.regions` does); and place
the starts as `fsdp.Block` does, which inside the loop means rotating it: each iteration starts the next
iteration's gathers once its own consumers have read the regions, the first before the loop, the last skipped
on the device (`all_gather_start(..., when=)`), the tokens in the loop state. XLA's latency-hiding scheduler
must not move the starts back next to their consumers (section 7: XLA places a start constrained only to follow
something just before its consumer), so the starts are pinned in the HLO the pass emits, as the barriers do in
JAX. Kernels: the pass cannot compile Gluon, so it uses code objects shipped for the support matrix, looked up by
shape; the kernels take the window offsets of their region as arguments, so code objects are per shape only
(section 4). Bootstrap:
a `jax_plugins` module registers the FFI targets and runs `mori.jax.cco.init` at JAX startup with a workspace
sized by an environment variable, the unique ID through `jax.distributed`'s key-value store; once agreed with
XLA's MORI integration, the custom calls take XLA's MORI communicator instead.

As built (the pass on our XLA branch, `MoriFusedFsdp` in `xla/backends/gpu/transforms`, behind
`--xla_gpu_experimental_mori_fused_fsdp`, with `..._workspace_bytes` (default 2 GiB of data),
`..._rotate_forward_loops`, `..._rotate_backward_below_tokens`, `..._unroll_loops`, `..._unroll_below_tokens` and
`..._small_collectives_off`): the pass emits `mori_fused_op` custom calls that name the operator and its integer
parameters (op, M, N, K, world, a region as a control slot and an offset into MORI's data area, the workspace's data
bytes), and MORI resolves each call's chain when XLA instantiates it, through a Python resolver
(`mori.jax.fused.resolve`; the instantiate stage runs with the GIL released, so it takes it), from the shipped store
or compiled on first use (section 4). A split GEMM's or a Stream-K tail's partials come from XLA's FFI scratch
allocator (the chain's recipe code -1), so the pass need not know the split. Right after SPMD partitioning it
rewrites, each site with a region in program order:

- the forward's and data gradient's all-gather -> dot pairs, into `gather_start` and `matmul_gathered` or
  `matmul_gathered_t`;
- the weight gradient's dot -> all-reduce -> dynamic slice, matched with XLA's `MatchReduceScatter` (the matcher
  `ReduceScatterCreator` uses), into `rs_start` on h and dY as 2-D arrays (the core's tile order) and an `rs_done`
  that replaces the slice; the region's size goes along as `region_bytes`, which the resolver checks against
  `gemm_rs.Layout`.

It places them with control dependencies, among its own calls only (XLA's later passes rewrite dots, and an
instruction that replaces one inherits its control edges, which then keep it from being removed):

- each `rs_start` before the data gradient of its layer (the other GEMM on dY, when it is fused) and that GEMM
  before the `rs_done`,
  so the bands move while the data gradient runs (left alone, the scheduler put each done right after its start:
  0.3079 against 0.2845 s at 2,048 tokens per GPU, 0.7439 against 0.7036 s at 8,192);
- in a loop, the gathers a layer ahead: each site's token joins the loop state, the body's start gathers the next
  iteration's shard (its slice cloned at the induction variable plus one, through the rematerialization's
  optimization barrier) once its consumer has read the region and before the next site's consumer, skipped on
  the device in the last iteration (`when`: the induction variable plus one at most its last value), and the
  first iteration's starts run before the loop;
- in a computation it does not rotate, every start before the first consumer, chained in the consumers' order
  (left alone, the scheduler put each start just before its consumer: 0.3434 against 0.3200 s).

Forward loops always rotate. Backward loops rotate below 4,096 tokens per GPU: their first data gradient already
runs behind the down projection's weight-gradient GEMM, which hides its gather, and a layer ahead puts the next
layer's gathers beside the weight gradients' reduce-scatters on the copy engines, which pays only where the GEMMs
are shorter than the copies (per byte gathered or reduced, these GEMMs do as many FLOPs as there are tokens). In a
rotated backward loop the last two sites' gathers start after their own reduce-scatters finish instead of before the
next site's consumer (section 12, from the step's trace). By the loops rotated, interleaved, 3 repeats per arm:

| Tokens per GPU | none | forward | backward | both |
|---|---|---|---|---|
| 2,048 | 0.2839 s | 0.2662 s | 0.2596 s | 0.2423 s |
| 4,096 | 0.4232 s | 0.4108 s | | 0.4156 s |
| 8,192 | 0.7041 s | 0.6961 s | 0.7388 s | 0.7323 s |

While-loop unrolling (double buffering, as the target runs set it) is kept with the pass when its gathered GEMMs take fewer than
4,096 tokens per GPU (`..._unroll_below_tokens`), and always with `--xla_gpu_experimental_mori_fused_unroll_loops`.
An unrolled body keeps each region's calls in order, since the unroller orders the second copy's readers of the loop
state after the first copy's results, and every MORI call reads the loop state or follows one that does. Kept alone,
it took the 1B's step through the pass from 0.0413 to 0.0402 s at 2,048 tokens per GPU (−2.7%) and from 0.0940 to
0.0933 s at 8,192 (−0.8%), but the 13B's from 0.2370 to 0.2400 s at 2,048 (+1.3%; unchanged at 8,192), with the same
losses (two interleaved repeats each); natively, double buffering is worth 6.7% and 2.2% to the 1B, 4.9% and 0.8% to
the 13B.

Why the 13B slows: XLA's own remaining collectives, the norm weights' all-gathers and reduce-scatters, which the
collective pipeliner runs an iteration ahead. In the unrolled body the second copy's pipelined collectives wait,
through the unroller's control edges, for all of the first copy's results, and the scheduler then puts them over our
calls (one over a reduce-scatter's done, whose drain and barrier spin on the peers) or behind too little work to
hide them. Without that pipelining, unrolling costs the 13B 0.9% instead of 1.4% (pipelining off itself makes the
13B 0.5% faster and the 1B 1-1.5% slower). Telling the scheduler what our calls take (their `latency_metadata`: a
GEMM's flops at 1 PFLOP/s, a copy's bytes at 4 TB/s; a custom call counts as 10 µs without it) made it overlap XLA's
collectives with our GEMMs and dones, and the 13B's step 8% slower (0.2566 against 0.2370 s at 2,048 tokens per GPU,
the 1B's 1.7% faster): XLA's collectives beside our calls cost more than they hide, the overlap problem phase 0 measured. So,
before scheduling, in programs that keep the unrolling, `MoriFusedFsdpCollectives` starts each of XLA's collectives
of up to 1 MiB of results after every MORI call it is not ordered with (`..._small_collectives_off`, on by default);
larger ones, such as the activations SPMD gathers for two of the 70B's GEMMs, still overlap our calls. With the
defaults, against the pass with its unrolling off (two interleaved repeats each): the 1B at 2,048 tokens per GPU
0.0407 against 0.0412 s (−1.2%), the 13B 0.2358 against 0.2372 s (−0.6%), the 70B 1.3874 against 1.4358 s (−3.4%);
at 8,192 tokens (the 1B and the 13B) and 16,384 (the 13B with gate and up separate) the loops keep no unrolling,
where it costs the 13B 0.3% and the separate-gate 13B 7.2%. Unrolling alone does more for the 1B and the 70B (−3.5%
and −5.9%) but costs the 13B 1.4%; the small collectives kept off our calls without unrolling cost the 13B 5.9%.

In the steps with long GEMMs, XLA's remaining collectives cost little: their pipelining off changed the 1B and the
13B at 8,192 tokens per GPU and the separate-gate 13B at 16,384 by −0.1% to −0.2% (two interleaved repeats each).
By ablation (timing only: the norm weights replicated and their gradient stopped, so the loops have none of their
collectives), the norms' collectives and gradient take 3.7% of the 13B's step at 8,192 tokens through the pass
and 3.4% natively, 5.8% of the 1B's, and 1.6% of the separate-gate 13B's at 16,384; with only the gradient
stopped (the gathers kept), 3.0% of the 13B's and 5.4% of the 1B's. So the gathers take 0.4-0.7%, and most of
the rest is the gradient's computation rather than its reduce-scatter: sinking the gradients' reductions out of
the backward loop (the collective pipeliner's forward-sink mode on their all-reduces, one reduce-scatter after the
loop) left the 13B unchanged at 8,192 tokens and the separate-gate 13B at 16,384 (−0.1%), made the 1B 0.5% and
the 70B at 2,048 0.4% faster, and the 13B at 2,048 2.2% slower; not kept. (At 2,048 tokens, where the loops
unroll, the ablation itself made the 13B 5.8% slower: its schedule there leans on those collectives.) The norm
gradient is a column reduction XLA computes from a materialized product; alone it takes 7-12x the time its bytes
need at HBM speed (72.7 µs for the 13B's 8,192x5,120, 51.7 µs for the 1B's 8,192x2,048), about 1% of the 13B's
step and 2.6% of the 1B's (split since, below).

Larger, and in both paths, were copies: the backward loop copied each layer's slices of the saved activations, and
the weight shards, out of their stacked buffers, 2.2 GB a 13B layer at 8,192 tokens per GPU (857 µs alone), about
41 ms of the step. The rematerialization's optimization barrier made them: the backward passes each layer's slices
through it, and a slice entering a barrier has to exist as a buffer, which neither fusion nor XLA's dynamic-slice
fusion folds across. `OptimizationBarrierSliceSinker`, on our XLA branch
(`--xla_gpu_experimental_sink_slices_past_optimization_barriers`, on by default), makes the barrier pass the stacked
buffer whole and takes each slice at the barrier's users, when it slices a parameter of the loop body (also through
the tuple a rotated loop reads its state through) that nothing updates in place: XLA's fusions then read the slices
in place, and our `rs_start` and `gather_start` calls (natively
hipBLASLt's GEMMs) read them through dynamic-slice fusions. The latency-hiding scheduler costed a GEMM in a
dynamic-slice fusion as any custom fusion (10 µs) and hid too little behind it, which made the native 70B 3.6% slower
at 2,048 tokens per GPU; the SOL latency estimator now costs it as the GEMM. Both, against neither, interleaved, two
repeats each, the same losses, peak memory 0.2-3.5 GB lower:

| Geometry | Tokens per GPU | native | the pass |
|---|---|---|---|
| 13B | 8,192 | 0.7758 -> 0.7330 s (−5.5%) | 0.6704 -> 0.6308 s (−5.9%) |
| 1B | 8,192 | 0.0995 -> 0.0923 s (−7.2%) | 0.0940 -> 0.0849 s (−9.7%) |
| 13B, gate and up separate | 16,384 | 1.4019 -> 1.3209 s (−5.8%) | 1.2410 -> 1.1691 s (−5.8%) |
| 13B | 2,048 | 0.3179 -> 0.3016 s (−5.1%) | 0.2362 -> 0.2251 s (−4.7%) |
| 1B | 2,048 | 0.0462 -> 0.0431 s (−6.8%) | 0.0408 -> 0.0377 s (−7.8%) |
| 70B | 2,048 | 1.5762 -> 1.5471 s (−1.8%) | 1.2871 -> 1.2527 s (−2.7%) |

The pass against native stays about where it was: the 13B −25.4% at 2,048 tokens per GPU and −13.9% at 8,192, the
1B −12.5% and −8.0%, the separate-gate 13B −11.5% at 16,384, the 70B −19.0% at 2,048.

The norm gradients' column reduction ran on too few blocks: a column reduction whose rows fit one kernel (up to 128x
the warp size, 8,192 rows on 64-wide warps) gives each block every row of 32x4 columns, so the 13B's 8,192x5,120 ran on
40 blocks of 256 CUs. `TreeReductionRewriter` now splits such a reduction into row groups, a block row each, summed by
a second, small reduction, until the grid has two blocks per CU with at least 128 rows a group
(`--xla_gpu_experimental_split_column_reductions_for_parallelism`, on by default). Alone: 8,192x5,120 72.7 -> 21.2 µs,
8,192x2,048 51.7 -> 11.7 µs, 2,048x5,120 26.1 -> 11.9 µs, 2,048x8,192 32.8 -> 12.0 µs. In the steps, against the
option off, interleaved, two repeats each, the same losses: through the pass the 13B −0.9% and the 1B −1.9% at 8,192
tokens per GPU, the separate-gate 13B −0.1% at 16,384, the 13B −0.6%, the 1B −0.8% and the 70B 0.0% at 2,048;
natively −1.1%, −1.9%, 0.0%, −1.2%, −1.7% and +0.1%. With both changes the pass's steps take 0.6250 and 0.0830 s
(the 13B and the 1B at 8,192 tokens per GPU), 1.1671 s (the separate-gate 13B at 16,384), 0.2241, 0.0372 and
1.2526 s (the 13B, the 1B and the 70B at 2,048), against native's 0.7252, 0.0900, 1.3211, 0.2980, 0.0425 and
1.5477 s: −13.8%, −7.8%, −11.7%, −24.8%, −12.5% and −19.1%.

`mori.jax.plugin`, a `jax_plugins` entry point, imports `mori.jax` at JAX startup when `XLA_FLAGS` turns the pass
on, and the resolver sets up CCO on first use with the workspace the calls name. The pass's unit test,
`mori_fused_fsdp_test`, checks each rewrite on HLO text: the regions, the placement, a loop's rotation, the
threshold, that a double-buffered loop keeps every region's calls in order, the unrolling decision, and the small
collectives kept off MORI's calls; `optimization_barrier_slice_sinker_test` that a scan body's slice moves to the
barrier's users, also through a widened loop's tuple, and that a slice of a value updated in place, of a computed
value or with another user stays.

The replica, unmodified and run as is on our jaxlib with the pass on (the target runs' XLA flags, a 3 GiB
workspace), interleaved with native, 3 repeats:

| Tokens per GPU | native | the pass |
|---|---|---|
| 2,048 | 0.3182 s | 0.2422 s (−23.9%) |
| 4,096 | 0.4533 s | 0.4115 s (−9.2%) |
| 8,192 | 0.7756 s | 0.6962 s (−10.2%) |

The losses are the fused path's (11.4076 against 11.4077, 11.4107 against 11.4105, 11.4197 for both). Against
`fsdp.Block`'s hand placement (0.2413 s at 2,048 tokens, 0.7121 s at 8,192), the pass ties at 2,048 and is faster
at 8,192.

Phase 2's geometries through the pass, interleaved with native, 3 repeats: the 13B with gate and up separate on
the replica's script (`--mlp unfused`), the 1B and 70B as plain models of the replica's copy:

| Geometry | Tokens per GPU | native | the pass | `fsdp.Block` in phase 2 |
|---|---|---|---|---|
| 13B, gate and up separate | 2,048 | 0.3218 s | 0.2394 s (−25.6%) | −20.8% |
| 13B, gate and up separate | 16,384 | 1.4005 s | 1.3005 s (−7.1%) | +3.0% |
| 1B | 2,048 | 0.0462 s | 0.0446 s (−3.5%) | +1.7% |
| 70B, gate and up separate | 2,048 | 1.6154 s | 1.4320 s (−11.4%) | −37.5% |
| 70B, gate and up separate (single runs) | 4,096 | 2.1715 s | 1.5624 s (−28.0%) | |

The losses are the fused path's (equal to native's at 16,384 tokens and in the 70B at 4,096, within 0.0009
elsewhere). In the 70B at 2,048 tokens, SPMD partitions two of the fifteen GEMMs by gathering activations, and the
pass leaves them to XLA (section 11).

With one process per GPU (eight `jax.distributed` processes, the layout the target runs are profiled in), each
process sets CCO up through `jax.distributed`'s key-value store on first use: 0.2405 s against native's 0.3181 s at
2,048 tokens per GPU, 0.6947 s against 0.7745 s at 8,192 (single runs), the same losses.

**Environment** (one node, gfx950, no root needed):

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
    "rocm[libraries,devel]==10.1.0" rocm-sdk-device-gfx950==10.1.0 rocm-bootstrap
pip install --no-deps <torch 2.15.0+rocm10.1.0 and amd-torch-device-gfx950 wheels>  # then torch's own deps
pip install <jax, jaxlib and the ROCm plugin built for ROCm 10.1>
pip install flydsl==0.5.5 cmake ninja pybind11 wheel numpy pytest setuptools_scm cython
git clone --branch gfx950-tutorial-v3.0 https://github.com/ROCm/triton  # Triton 3.9.0, used from source
export PYTHONPATH=<triton>/python:$PYTHONPATH
R=$(rocm-sdk path --root)
export ROCM_PATH=$R HIP_PATH=$R LD_LIBRARY_PATH=$R/lib:$R/lib/rocm_sysdeps/lib:$LD_LIBRARY_PATH
export ROCPROFILER_REGISTER_ENABLED=0 MORI_JIT_CACHE_DIR=<a private cache directory>  # unset the first to profile
```

**Build** (editable; C++ changes need it again, Python changes do not):

```bash
MORI_GPU_ARCHS=gfx950 BUILD_CCO_SDMA=ON BUILD_XLA_FFI_OPS=ON \
XLA_FFI_INCLUDE_DIR=$(python -c 'import jax.ffi; print(jax.ffi.include_dir())') \
BUILD_EXAMPLES=OFF BUILD_BENCHMARK=OFF BUILD_TESTS=OFF MORI_SKIP_PRECOMPILE=1 \
pip install -v --no-deps --no-build-isolation -e .
```

With `MORI_GLUON_AOT_ARCHS=gfx950` the build also compiles the support matrix's code objects into the package
(section 4): a job on its shapes then needs neither Triton nor hipcc.

**Tests:**

```bash
python -m pytest -q tests/python/cco/test_gluon_bindings.py tests/python/cco/test_fusion_hooks.py \
    tests/python/ops/test_gluon_gemm.py tests/python/ops/test_gluon_ffi_jax.py \
    tests/python/ops/test_gluon_cco_jax.py tests/python/ops/test_gluon_gemm_rs_jax.py \
    tests/python/cco/test_gluon_gemm_rs.py tests/python/ops/test_gluon_ag_gemm_jax.py \
    tests/python/cco/test_gluon_ag_gemm.py tests/python/ops/test_gluon_fsdp_jax.py \
    tests/python/ops/test_gluon_fused_op_jax.py tests/python/ops/test_gluon_specs.py \
    tests/python/ops/test_gluon_store.py
# with jax-triton on PYTHONPATH for the launcher cross-check
```

**Benchmarks:** none yet; they will use `tools/harness/cco/run.sh` with the operators' benches.
