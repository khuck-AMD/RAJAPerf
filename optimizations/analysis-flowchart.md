# GPU/HPC Kernel Optimization — Analysis & Optimization Flowchart

A portable, human-usable methodology for diagnosing and optimizing compute
kernels on GPUs (and, where noted, CPUs). It distills a real optimization
engagement into a repeatable process: **profile → classify the bottleneck →
apply one targeted lever → measure → validate → keep or revert → document.**

The worked examples and speedups come from an MI300A (gfx942) study, but nothing
here is tied to any one framework, library, or vendor. Counter names are given
in ROCm terms with cross-vendor analogues in [Section 6](#6-profiling-toolkit-quick-reference).

> The single most important habit: **measure before you optimize, and change one
> variable at a time.** Every large win in the source engagement came from
> *changing what work runs or how it is mapped* — not from tuning a knob.

---

## 1. Core operating principles

1. **Measure before optimizing.** Never propose a change without a profile or a
   microbenchmark that motivates it, or a stated hypothesis you will then
   validate by measurement.
2. **One variable at a time.** Change one parameter, flag, or code path per
   measurement. Keep a running table of `(config, metric, delta)`.
3. **Validate correctness after every change.** Scientific/HPC codes have tight
   tolerances. Run a regression check (bitwise where possible, else tolerance)
   before declaring a win.
4. **Prefer portable patches.** Guard hardware-specific changes (`#ifdef`,
   runtime dispatch, build flags) so you do not break other backends.
5. **Document everything — including negatives.** A "we verified the default is
   optimal" result saves the next person the same dead end.
6. **Know your hardware.** Wavefront/warp width, register file, shared-memory
   (LDS) capacity, cache hierarchy, and unified-vs-discrete memory all change the
   optimal strategy. See the brief reference below.
7. **Re-rank after every change.** The top bottleneck shifts once you fix one;
   re-profile rather than assuming the next fix.

### Minimal hardware reference (fill in for your target)

| Property | Why it matters | Example: MI300A / MI355X |
|---|---|---|
| Wavefront / warp width | reduction step count, lane-fill math | 64 / 64 (NVIDIA: 32) |
| Registers per SIMD/lane | occupancy vs spill tradeoff | 512 VGPR/SIMD; full occ ~256 VGPR/wave |
| Shared memory (LDS) per CU/SM | tile sizing, dynamic-shmem occupancy | 64 KB / 160 KB |
| Cache hierarchy | what reuse is already captured | L1 32 KB/CU; L2 4 MB/XCD; 256 MB Infinity Cache |
| DRAM bandwidth (peak) | roofline ceiling, BW-bound headroom | ~5.3 TB/s / ~8 TB/s |
| Memory model | copy elimination, migration risk | unified APU / discrete HBM |

Anchor your roofline with a measured **STREAM triad** (expect ~80-85% of peak BW)
and a single-CU/SM peak-FLOPS microbench per dtype. These two numbers turn
"slow" into "X% of the ceiling, so headroom is Y times."

---

## 2. Master optimization loop

```mermaid
flowchart TD
    startNode(["Unfamiliar kernel: make it faster"]) --> builds{"Builds on target?"}
    builds -->|No| fixbuild["Fix build / port first. Get a baseline binary."]
    fixbuild --> correct
    builds -->|Yes| correct{"Runs correctly vs reference?"}
    correct -->|No| fixcorrect["Fix correctness FIRST. Never optimize a broken code."]
    fixcorrect --> baseline
    correct -->|Yes| baseline["Capture baseline: env, wallclock, domain metric. Save it."]
    baseline --> profile["Profile: top-N kernels by total time"]
    profile --> dominate{"One kernel over ~40% of time?"}
    dominate -->|Yes| classify["Classify its bottleneck (Section 3)"]
    dominate -->|"No, many small"| manysmall["Many small kernels: fusion or graphs usually win"]
    manysmall --> classify
    classify --> lever["Pick ONE lever (Section 4)"]
    lever --> apply["Apply ONE change"]
    apply --> remeasure["Rebuild and re-measure vs baseline"]
    remeasure --> validate{"Validate (Section 5)"}
    validate -->|"Correct and faster"| keep["Keep. Update baseline. Document."]
    validate -->|"Wrong or slower"| revert["Revert. Document why it did not work."]
    keep --> stop{"Within ~80% of roofline and no obvious fruit?"}
    revert --> stop
    stop -->|No| profile
    stop -->|Yes| doneNode(["Stop. Write final report."])
```

**Time budget heuristic:** ~20% reconnaissance/baseline, ~50% iterating on the
top 2-3 bottlenecks, ~20% validation, ~10% reporting. If you spend >60% on one
bottleneck with no win, step back — you may be at the wrong abstraction level
(try a standalone microbenchmark, or instruction-level tracing).

---

## 3. Diagnosing the bottleneck class

Before reaching for a fix, decide **which resource is binding.** Read a small set
of counters, match the signature, then run a cheap confirming experiment that
*rules the class in or out*. Do not skip the confirming experiment — "looks
memory-bound" is a hypothesis, not a diagnosis.

### Diagnosis recipe per class

**Memory / bandwidth-bound**
- *Read:* memory-unit busy/stalled %, achieved DRAM bandwidth, arithmetic
  intensity (FLOP/byte) on the roofline, VALU/ALU utilization.
- *Signature:* high mem-unit busy/stall; achieved BW near STREAM peak (compute
  `achieved_BW = bytes_moved / kernel_time`, compare to ~80% of peak); point sits
  **left of the roofline ridge**; ALU utilization low.
- *Confirm:* halving or doubling the data actually touched moves time roughly
  proportionally; adding a few extra FLOPs is nearly free.

**Compute-bound**
- *Read:* VALU/ALU and matrix-engine (MFMA/tensor) utilization; achieved FLOPS
  for the dtype; memory-unit stall %.
- *Signature:* high ALU/matrix utilization; point sits **right of the roofline
  ridge**, achieved FLOPS near dtype peak; memory units not stalled.
- *Confirm:* reducing arithmetic (or moving to a faster precision path, e.g.
  matrix cores / lower precision) moves time; cutting memory traffic does not.

**Latency-bound**
- *Read:* utilization of *both* ALU and memory units; occupancy / in-flight
  waves; dependent-load stall cycles.
- *Signature:* **low utilization on BOTH** ALU and memory units, not near any
  roofline ceiling; few in-flight waves; time dominated by waiting on dependent
  loads.
- *Confirm:* raising occupancy, adding instruction-level parallelism, or
  prefetching moves time. Two important sub-tests:
  - *"occupancy-limited ≠ occupancy-bound":* if you can raise occupancy
    **without introducing register spill** and the time does not change, the
    limiter is the number of concurrent memory streams or dependent-load latency,
    **not** wave count — stop chasing occupancy. (Worked example: MATVEC_3D
    stencil sat at occupancy 5; forcing it cleanly to 8 changed time by 0%.)
  - *"L1-load-bound vs DRAM-bound":* low achieved **DRAM** BW + low FLOPS + flat
    response to block size means the redundant loads are hitting **L1/cache**,
    not DRAM — the kernel is L1-load-throughput bound. The fix is to cut the
    *number of loads* (register reuse), not DRAM bytes. (FIR wins from this; the
    cache-served VOL3D does not — same code shape, opposite outcome.)

**Launch-bound**
- *Read:* per-kernel wall time; gaps between kernels in the timeline; dispatch
  count.
- *Signature:* per-kernel time in the **~5-10 microsecond** range; inter-kernel
  gaps comparable to kernel duration; many tiny dispatches; total time dominated
  by dispatch overhead, not the kernel body.
- *Confirm:* fusing kernels or wrapping the launch sequence in a graph cuts wall
  time while per-kernel body time is unchanged; a serialize-launch debug env var
  inflates total time disproportionately.

**Divergence-bound**
- *Read:* ALU **instructions issued** vs ALU **utilization**; inactive-lane /
  EXEC-mask-zero cycles in an instruction trace; control-flow structure.
- *Signature:* high ALU instruction issue but **low ALU utilization (< ~60%)**;
  significant EXEC-mask-zero cycles; branchy or data-dependent control flow.
- *Confirm:* predicating cheap branches, or sorting/binning work by branch class
  before launch, restores lane utilization and moves time.

### Diagnostic signature table

| Class | Primary signals | Tell-tale signature | Cheap confirming test | Lever (Sec. 4) |
|---|---|---|---|---|
| Memory/bandwidth | mem busy/stall, achieved BW, AI | BW near peak, left of ridge, low ALU | scale data touched -> time scales | fusion, coalesce, tile, cut traffic |
| Compute | ALU/matrix util, FLOPS | util high, right of ridge, FLOPS near peak | cut arithmetic -> time drops | matrix cores, lower precision, ILP |
| Latency | ALU+mem util, occupancy, stalls | both utils low, few waves, dep-load stall | add occ/ILP/prefetch -> time drops | occupancy, prefetch, register reuse |
| Launch | per-kernel us, timeline gaps | ~5-10 us kernels, big gaps, many dispatches | fuse/graph -> wall drops, body same | fusion, graphs |
| Divergence | ALU insts vs util, EXEC-zero | insts high but util < 60% | predicate/sort -> util rises | restructure control flow, bin work |

### Quick classification flow

```mermaid
flowchart TD
    A["Profiled hot kernel"] --> B{"Per-kernel time ~5-10 us with timeline gaps?"}
    B -->|Yes| LAUNCH["Launch-bound"]
    B -->|No| C{"ALU/matrix util high, FLOPS near peak?"}
    C -->|Yes| COMPUTE["Compute-bound"]
    C -->|No| D{"Achieved DRAM BW near STREAM peak?"}
    D -->|Yes| MEM["Memory/bandwidth-bound"]
    D -->|No| E{"ALU insts high but util under 60 pct, EXEC-mask-zero cycles?"}
    E -->|Yes| DIV["Divergence-bound"]
    E -->|No| F["Latency-bound"]
    F --> G{"Raising occupancy without spill changes time?"}
    G -->|No| H["Stream/latency-count limited: stop chasing occupancy. Check L1-load-bound and cut load count"]
    G -->|Yes| I["Occupancy / ILP / prefetch lever"]
```

### Two refinements that bite

- **Spill / scratch-bound is its own class.** Nonzero scratch (spill) bytes in
  the compile report means the kernel is paying register-spill traffic. The fix
  is the opposite of "raise occupancy": give it **more** registers (fewer
  resident blocks). The right register budget is the lowest min-blocks that still
  launches; sweep it in **both** directions and watch *scratch size*, not occupancy.
- **Static occupancy is wrong for dynamic-shared-memory kernels.** Compilers
  often report `occupancy 8 / LDS 0` for kernels using runtime/`extern` shared
  memory, because they cannot see the runtime allocation. Compute the
  shared-memory-limited occupancy by hand: `occupancy ≈ shared_per_CU / shared_per_block`.
- **Lane-fill is a latency sub-case.** If `threads_per_block` is not a multiple of
  the wavefront/warp width, every wave runs partly empty. Quantify fill
  (`threads_per_block mod width`) before blaming occupancy.

---

## 4. Lever catalog

Each lever lists: *when to apply*, *the transform*, *expected payoff*, a *worked
example with measured speedup*, and a *caveat*. Ordered roughly by typical payoff.
The headline lesson: the biggest wins **change the work or how it maps to the
hardware**; microarchitectural knobs were usually neutral.

### 4.1 Kernel fusion + drop the intermediate (memory/launch-bound)
- **When:** two kernels run back-to-back where kernel A writes a scratch array
  that kernel B reads at the same index (a producer→consumer chain).
- **Transform:** fuse into one kernel; hold the intermediate in a register so it
  never round-trips memory; one fewer launch. If only the *final* output is
  consumed downstream, **skip materializing the intermediate entirely**.
- **Payoff:** traffic drops by the intermediate's read+write; launch count halves.
- **Example:** PRESSURE (EOS) fused two elementwise kernels; `bvc` kept in a
  register and its store dropped (only `p_new` is checksummed): **1.78-1.91x**,
  bit-exact. A 6-kernel chain (ENERGY) fused to **2.68x**.
- **Caveat:** confirm which outputs are actually consumed before dropping a
  store; do not fuse across genuinely different access patterns (broadcast +
  reduction) without measuring.

### 4.2 Scatter → gather to eliminate atomics (atomic-contention-bound)
- **When:** each input element scatters contributions into several shared outputs
  via atomics, and neighbors collide on shared outputs.
- **Transform:** iterate over **outputs** instead of inputs; each thread owns one
  output and gathers the bounded set of inputs that touch it. No atomics, and the
  result becomes order-deterministic. Handle boundaries branch-free with a
  precomputed mask array.
- **Payoff:** removes serialized atomic RMWs; often also raises achieved BW.
- **Example:** NODAL accumulation (each zone atomic-adds to its 8 corner nodes)
  inverted to a per-node gather: **2.4-2.64x**, bit-exact (an exact power-of-two
  scale makes the gathered sum identical to the scattered one).
- **Caveat:** the parity-coloring alternative (one non-atomic kernel per color)
  usually *loses* — each launch runs at a fraction of occupancy and total traffic
  is unchanged. Prefer the gather.

### 4.3 Register-strip / window reuse — but only when L1-load-bound (latency-bound)
- **When:** a kernel re-loads overlapping data per thread (stencils, sliding
  windows) **and** you have confirmed it is L1-load-throughput bound (low DRAM
  BW, low FLOPS, flat block-size response).
- **Transform:** each thread produces `STRIP` consecutive outputs, loading the
  shared window once into registers; loads per output drop from `taps` to
  `(taps-1+STRIP)/STRIP`.
- **Payoff:** cuts redundant L1 loads, the binding resource.
- **Example:** FIR (16-tap 1-D conv, ~1.2 TB/s achieved DRAM vs ~5.3 peak ⇒
  L1-bound): `STRIP=2` gives **1.56-1.63x**, bit-exact.
- **Caveat:** **measure achieved BW first.** If the redundant loads already hit
  L2/DRAM (cache is capturing the reuse), the strip just adds register pressure
  and **loses** (VOL3D's contiguous reuse was already an L2 hit). `STRIP=2` is the
  usual sweet spot; `STRIP=4` over-reduces parallelism and regresses.

### 4.4 Register budget via launch bounds (spill/scratch-bound)
- **When:** a kernel spills (nonzero scratch) and runtime tracks the register
  budget; or a hand-written kernel hard-codes a min-blocks that starves its VGPRs.
- **Transform:** relax `__launch_bounds__` min-blocks (fewer resident blocks ⇒
  more registers ⇒ less spill). Match the budget the framework's own wrappers use.
- **Payoff:** removes spill traffic.
- **Example:** INTSC hex-hex Base kernel shipped `min-blocks=3` (VGPR capped,
  spill doubled); dropping to `min-blocks=1` recovered **~2x** (bit-identical —
  launch bounds touch only register allocation).
- **Caveat:** this is the *opposite* direction from forcing higher occupancy;
  sweep both ways and watch scratch size.

### 4.5 Multi-element-per-block for lane-starved kernels (lane-fill-bound)
- **When:** the block is smaller than the wavefront/warp width (or a poor
  multiple of it), so waves run partly empty.
- **Transform:** pack `G` independent elements per block (extra block dimension),
  each with a private shared-memory slice, to fill the wave and feed the scheduler
  more independent work.
- **Payoff:** brings active-lane fill toward 75-100%.
- **Example:** MASS3DPA (25 threads = 39% of a 64-lane wave) packed G=2/4:
  **~1.55x**, bit-identical. A sibling already near full fill saw only ~1.5%.
- **Caveat:** skip if lane fill is already ≥ ~75% or work-per-element already
  saturates the wave; sweep `G ∈ {2,4,8}`.

### 4.6 Block-size sweep at small AND large problem size (bandwidth/latency-bound)
- **When:** any bandwidth/latency/atomic-bound kernel where only one block size is
  compiled/tuned.
- **Transform:** compile a list (e.g. `{64,128,256,512,1024}`) and let the tuner
  pick per problem size.
- **Payoff:** usually modest at the top end (default is often within ~1-13% of
  best) — the **real** value is avoiding small-/wrong-block cliffs and capturing
  the **size-dependent optimum** (smaller blocks win small-N, larger win large-N).
- **Example:** ZONAL gather: `block_128` best small / `block_512` best large
  (1.04-1.18x), and avoids a 1.47x `block_64` cliff. Cliffs elsewhere ranged to
  ~1.8x (LTIMES) and ~335x (a reduction's `direct_64`).
- **Caveat:** report the **worst** tuning alongside the best; frame the win as
  robustness + cliff avoidance, not headline speed.

### 4.7 Grid mapping for atomic reductions (atomic-contention-bound)
- **When:** a reduction/histogram finishes with per-block global atomics.
- **Transform:** cap the grid to ~occupancy-resident blocks with a grid-stride
  loop (instead of `ceil(N/block)` blocks), so far fewer blocks fire the final
  atomics.
- **Payoff:** can be enormous (fewer contending atomics).
- **Example:** REDUCE_STRUCT `direct` mapping was **25-335x** slower than the
  occupancy-grid-stride mapping at large N.
- **Caveat:** the good mapping often already ships; make sure your sweep includes
  it and is not fooled by the catastrophic rows.

### 4.8 Attribute library-primitive phases before promising a win
- **When:** a multi-phase kernel includes a library primitive (scan, sort, GEMM).
- **Transform:** run a kernel-trace and attribute per-phase time first. The
  library picks its own launch config; your block-size knob only tunes the
  surrounding custom kernels.
- **Example:** INDEXLIST stream-compaction is map → library scan → scatter; the
  scan (~45%) is unreachable by the suite's block size, and the maps were already
  HBM-saturated — so the additive ceiling was small.
- **Caveat:** beating a tuned library usually needs a structural rewrite (e.g.
  single-pass decoupled look-back) — out of scope for a quick win unless it can
  match the library's throughput.

### 4.9 Recognize "already optimal" — sweep, document, ship nothing
- **When:** levers keep coming back neutral.
- **Transform:** run the sweep so the claim is evidence-backed, write down the
  spread, and leave the source clean.
- **Example:** a histogram's replication factors were swept exhaustively and the
  shipped defaults proved best (within ~2%); a sum-factorized PA kernel had no
  lever to fold — both documented as verified negatives, nothing shipped.
- **Caveat:** do not commit large tuning cross-products that add noise for <2%.

---

## 5. Correctness & validation

Run a regression check **after every change** — optimization that changes results
is not an optimization.

**Three tiers (use the strongest the kernel allows):**
1. **Bitwise** — for deterministic kernels with fixed inputs; flag any diff. Aim
   for this whenever the transform is FP-order-preserving.
2. **Tolerance** — per-output relative + absolute tolerance from the domain (e.g.
   MD energy `rtol=1e-6`; CFD residual `rtol=1e-5`; DFT energy `atol=1e-6`).
3. **Domain metric** — end-to-end physical/statistical observable (energy drift,
   converged coefficients, eval accuracy).

**The permutation license (what makes remapping safe):** when each unit of work
writes a **unique** output and is otherwise independent, *any permutation or
re-grouping of the work is bit-identical*. Establish this first, then remap
aggressively (this is what makes scatter→gather inversions and divergence-reducing
reorderings safe). FP **reassociation** (changing summation order) is only
bit-exact in special cases (e.g. an exact power-of-two scale); otherwise drop to
tolerance.

**Benchmark gotcha — match the accumulate-vs-overwrite contract.** Many harnesses
run a kernel N times without re-initializing outputs, so an *accumulating* kernel
grows to N× its single-pass value and the reference encodes that. If your rewrite
*overwrites* instead, the checksum fails by **exactly the factor N**. Debug
signature: *checksum wrong by an exact integer factor equal to the repetition
count.* Fix: match the original's reset/accumulate semantics exactly.

**Determinism controls when you need bitwise:** single stream, fixed launch order,
avoid atomics in reduction paths, pin matmul precision.

---

## 6. Profiling toolkit quick-reference

Use the lightest tool that answers the question; escalate only when needed.

| Need | ROCm | NVIDIA | CPU |
|---|---|---|---|
| Top kernels, timeline, gaps | `rocprofv3 --kernel-trace --hip-trace` | `nsys` (Nsight Systems) | `perf record`, VTune |
| Hierarchical counters / roofline | `rocprof-compute` (Omniperf) | `ncu` (Nsight Compute) | VTune, LIKWID, `toplev` |
| Registers/shared/scratch/occupancy at compile | `-Rpass-analysis=kernel-resource-usage`, `--save-temps` | `-Xptxas -v`, `--resource-usage` | n/a (compiler reports) |
| Achieved bandwidth | FETCH_SIZE / WRITE_SIZE counters | `dram__bytes` metrics | LIKWID `MEM` group |
| Instruction-level / stall reasons | `rocprofv3 --att` (thread trace) | `ncu` source/SASS view | `perf annotate` |
| System / multi-process / comm | `rocprof-sys` (Omnitrace) | `nsys` | `perf`, VTune |

**Three numbers to compute by hand every time:**
- *Achieved BW* = bytes moved / kernel time → compare to ~80% of STREAM peak.
- *Achieved FLOPS* = FLOPs / kernel time → compare to dtype peak.
- *Shared-memory-limited occupancy* = shared-per-CU / shared-per-block (when the
  compiler's static occupancy ignores dynamic shared memory).

**Practical notes:** counter collection often serializes kernels and can be very
slow on kernels with many repetitions/tunings — profile a **single short run**,
not the full benchmark. Thread-trace (ATT) data is huge (GB/s); capture one short
call of one kernel.

---

## 7. Meta-lessons

- **Change the work, not the knobs.** Every ≥1.3x win in the source engagement
  was an algorithm/data-movement change — fusion, scatter→gather, lane-fill
  remapping, or register reuse. Block size, launch bounds, and unroll hints were
  almost always neutral on their own.
- **Run the cheap confirming experiment that *rules a lever out*.** The fastest
  way to avoid wasted effort is the 5-minute test that proves occupancy (or
  replication, or block size) is *not* the limiter — e.g. raise occupancy without
  spill and watch the time not move.
- **"Occupancy-limited" is not "occupancy-bound."** Low occupancy is only worth
  fixing if fixing it changes the time. Often the real limiter is the number of
  concurrent memory streams or dependent-load latency.
- **Classify by achieved bandwidth before reaching for register/LDS reuse.** The
  same code shape (overlapping-window reuse) wins when loads hit L1 and loses when
  cache already serves them. Measure first.
- **Write the verified negative.** "We swept it and the default is optimal" is a
  real, reusable result. Knowing when to stop is as valuable as a speedup.
- **Re-rank after every win** — the bottleneck moves.

---

## 8. One-page field checklist (TL;DR)

1. **Build + verify correctness.** Get a reference result. Never optimize a broken
   or unbuilt code.
2. **Baseline.** Record env, wall time, and a domain metric. Save it.
3. **Profile.** Get the top-N kernels by total time. Focus on any kernel > ~40%;
   if it is many small kernels, suspect launch-bound (→ fuse / graphs).
4. **Classify** the hot kernel (Section 3): launch? compute? memory? divergence?
   else latency. Read the counters, match the signature, **run the confirming
   experiment.**
5. **Compute the three numbers:** achieved BW vs peak, achieved FLOPS vs peak,
   and (if dynamic shared mem) hand-computed occupancy.
6. **Pick ONE lever** (Section 4) matched to the class. Prefer structural levers
   (fusion, scatter→gather, remap) over knobs.
7. **Apply one change. Rebuild. Re-measure** vs baseline.
8. **Validate** (Section 5): bitwise if FP-order-preserving, else tolerance, else
   domain metric. Watch for the exact-integer-factor checksum gotcha.
9. **Keep or revert.** Either way, **document** the result (including negatives).
10. **Re-profile** — the bottleneck shifts. Stop when the hot kernel is within
    ~80% of its roofline ceiling and no obvious fruit remains.
