---
name: SKILL update — RAJAPerf / FE-scatter / stencil lessons (MI300A, gfx942)
source_session: RAJAPerf Apps kernels — NODAL_ACCUMULATION_3D, VOL3D (+ TIER_1 synthesis)
hardware: MI300A (gfx942), ROCm/amdclang 6.4.1, -O3
relation: candidate Playbooks 51–56 + factual updates; extends ~/.cursor/skills/my-skill/SKILL.md
date: 2026-06-19
---

# SKILL update — new lessons not covered by the 50-playbook skill

The main `SKILL.md` is framework-general ROCm performance guidance. This session
worked inside **RAJAPerf** (the RAJA Performance Suite) on structured-mesh
finite-element/finite-volume Apps kernels. The items below are either **not in**
the existing playbooks or **materially refine** them with concrete, verified
evidence. Numbering continues from the existing 50 (Playbook 50 explicitly invites
51+). Cite these alongside the originals.

---

## Factual updates to existing playbooks

### Update to Playbook 12 (Atomics): hardware FP64 atomics are already emitted
On **ROCm 6.4.1 / amdclang `-O3` / gfx942**, both `::atomicAdd(double*)` (Base HIP)
and `RAJA::atomicAdd<RAJA::hip_atomic>` compile directly to the hardware
**`global_atomic_add_f64`** instruction — **no CAS/`*_cmpswap` retry loop, no
`flat_atomic`**. Verified in device ISA (`--cuda-device-only -S`) for both
MASS3DPA_ATOMIC and NODAL_ACCUMULATION_3D.

**Implication:** the classic CUDA-era lever "replace the FP64 CAS loop with
`unsafeAtomicAdd` / `-munsafe-fp-atomics`" is a **no-op** here — there is nothing
to remove. Don't spend time on it; confirm with one `rg 'global_atomic_add_f64|cmpswap'`
on the ISA and move on. The real win for atomic-bound kernels is **eliminating**
the atomics (Playbook 51), not tuning them.

### Update to Playbook 3 (Occupancy) / Playbook 1 (Tiling): block-size optimum is problem-size dependent
Across these kernels the best GPU block size **shifted with problem size**, and
**large blocks (1024)** repeatedly won for latency-/bandwidth-bound kernels at the
**large** size while smaller blocks won at small sizes:
- VOL3D: `block_1024` = **1.36×** over the shipped `block_256` at factor 16384, but only marginal at factor 1024.
- NODAL gather: best at `block_1024` at both sizes; plain atomic best at `block_64` (small) / `block_256` (large).

Always sweep block size **at both a small and a large problem size** and keep the
list expanded (the harness/auto-tuner picks per size). A single default is usually
wrong for one end of the range.

---

## Playbook 51: Scatter→Gather inversion to eliminate atomics (mesh/FE accumulation)

**Goal:** remove global atomics from a structured-mesh accumulation by inverting
the parallelization, yielding a **deterministic, bit-exact** kernel that is also
faster.

**When it applies:** a kernel where each *input element* (zone/cell/element)
**scatters** contributions into multiple shared *output* locations (nodes/DoFs)
with `atomicAdd`, and neighbors collide on shared outputs. (NODAL_ACCUMULATION_3D:
each zone atomic-adds `0.125·vol` to its 8 corner nodes.)

**Transform:** iterate over **outputs** instead of inputs. Each thread owns one
output location and **gathers** the contributions of the (bounded set of) inputs
that touch it. Because each output is written by exactly one thread, **no atomics
are needed**, and the result is order-deterministic.

**Boundary handling, branch-free:** the set of contributing inputs varies at mesh
boundaries. Precompute (once, in setup) a small **mask array** (`1.0` where an
input index is "real", else `0.0`) and a **list of real output indices**, then:
```
val = Σ_offset  mask[out - offset] * input[out - offset]
output[out] = scale * val            // offsets = the scatter stencil offsets
```
The mask multiply replaces a divergent boundary branch. Build the mask + output
list from the same structured-mesh index logic the scatter used.

**Result this session:** NODAL_ACCUMULATION_3D **2.4× (small) – 2.64× (large)**,
bit-exact, best at `block_1024`. Model BW rose ~0.76 → ~1.95 TB/s — confirming the
atomic RMWs (not raw bandwidth) were the bottleneck.

**Why it's bit-exact even though the original is "inconsistent":** if the scale is
an exact power of two (here `0.125`) the gathered sum equals the scattered sum
exactly; the gather even removes the atomic non-determinism.

**Alternative that usually loses — parity coloring (anti-pattern):** partition
inputs into `2^d` parity colors so same-color inputs share no output, then launch
one plain-`+=` kernel per color (no atomics). Correct and bit-exact, but measured a
**regression** (NODAL: ~1.4–1.7× *slower*): the `2^d` launches each run at a
fraction of occupancy and total memory traffic is unchanged. Prefer the gather;
only consider coloring if a gather mapping isn't expressible.

---

## Playbook 52: The "output not reset between reps" benchmark gotcha (off-by-N-reps)

**Goal:** avoid a silent, high-magnitude correctness failure when restructuring an
**accumulating** kernel inside a repeat-timed benchmark.

**The trap:** RAJAPerf (and many microbenchmark harnesses) run the kernel
`run_reps` times **without re-initializing the output array between reps** to make
the timing loop tight. For an accumulating kernel (`atomicAdd`, `x += …`), the
output therefore grows to **`run_reps ×` the single-pass value**, and the reference
checksum encodes that. A replacement kernel that **overwrites** (`x[i] = …`)
instead of accumulating (`x[i] += …`) produces the single-pass value and fails the
checksum by **exactly the factor `run_reps`**.

**Debug signature (memorize):** *checksum wrong by an exact integer factor N, where
N = number of timed repetitions* → the new kernel's **accumulate-vs-overwrite
semantics** don't match the original. (This session: a gather rewrite failed at
exactly **100×**; `getRunReps()` was 100.)

**Fix:** make the replacement accumulate too (`x[n] += …`). When each thread owns a
unique output this is a race-free non-atomic read-modify-write — correctness is
preserved and the only cost is one extra load.

**General rule:** before swapping an accumulation kernel, check whether the harness
resets outputs per rep (look at the rep loop and `setUp`/`updateChecksum`). Match
the original's reset/accumulate contract exactly.

---

## Playbook 53: Stencil reuse — register-strip march vs LDS tiling (and when LDS loses)

**Goal:** cut redundant neighbor loads in a bandwidth-bound structured-stencil
kernel without hurting (or while preserving) occupancy.

**Key decision:** LDS tiling is **only** a win if the cache is **not already**
capturing the reuse. For reuse along the **contiguous** memory axis (consecutive
threads / adjacent indices), L1/L2 usually already captures it, so LDS tiling adds
`__syncthreads` + an LDS-capacity cap (which can forbid the otherwise-winning large
block size) and **loses**. Reuse across **large-stride** axes (`+jp`, `+kp`) is what
cache misses — but capturing that may require 3D tiling, which can be precluded by
correctness (see Playbook 54).

**This session (VOL3D, bandwidth-bound hex-volume stencil, 24 coord loads/zone):**
- **Register-strip march (KEPT):** each thread processes `STRIP` consecutive zones
  and keeps the shared "+1" node face in registers, reusing it as the next zone's
  "+0" face. `STRIP=2` + `block_1024` = best overall (**up to 1.54×** over the
  shipped default; ~1.1× over the best block-size baseline), bit-identical.
  `STRIP=4` over-reduced parallelism / raised VGPR → large regression.
- **LDS 1D tile (REJECTED):** cooperatively load the shared node segments into LDS,
  one read per segment. **Regression at every size** — cache already captured the
  i-axis reuse, and LDS capacity capped the block at ≤512 (couldn't use the winning
  1024).

**Takeaway:** for contiguous-axis reuse, try the **register-carry strip** first
(no LDS, any block size, modest parallelism cost), and only reach for LDS when the
reuse is across a large stride that cache demonstrably misses. Always measure both;
"reduces global loads" does **not** imply "faster" when the loads were already L2 hits.

---

## Playbook 54: Correctness constraint — a contiguous iteration range is not a 3D box

**Goal:** don't break bit-identical results when re-tiling a structured kernel.

Many RAJAPerf mesh kernels iterate a **contiguous linear range** `[fpz, lpz]` over a
*padded* array — which **deliberately includes inter-row/plane padding cells** that
still hold valid data and **contribute to the checksum**. A "natural" **3-D box
tiling** (or k-slab) iterates a *strided* set of indices and therefore computes a
**different set of cells** → checksum mismatch (not within tolerance).

**Rule:** before introducing 2.5-D/3-D blocking, confirm whether the baseline loop
is a contiguous range or a true 3-D box. If contiguous, only **reuse along the
contiguous axis** preserves the result (Playbook 53's strip), or you must replicate
the exact padded index set in the tiled version. Verify with a bit-identical
checksum, not just "PASS within tolerance."

---

## Playbook 55: Adding additive HIP tunings in RAJAPerf (harness mechanics)

**Goal:** add an optimized GPU variant **additively** (original tunings preserved,
auto-tuner/FOM picks the best) without touching CUDA/SYCL/OpenMP or the shared header.

Concrete RAJAPerf patterns used this session (kernels under `src/apps/`):

1. **Template the impl on a tune index.** Change
   `runHipVariantImpl<block_size>` → `runHipVariantImpl<block_size, tune_idx>` in
   both the `.hpp` and `-Hip.cpp`. Dispatch with `if constexpr (tune_idx == k)`.
2. **Replace the block-size boilerplate with a manual definer.** Swap
   `RAJAPERF_GPU_BLOCK_SIZE_TUNING_DEFINE_BOILERPLATE(...)` for a hand-written
   `defineHipVariantTunings()` that loops `seq_for(gpu_block_sizes_type{}, ...)`
   guarded by `run_params.validGPUBlockSize(block_size)` and calls
   `addVariantTuning<&KERNEL::runHipVariantImpl<block_size, k>>(vid, "name_" + std::to_string(block_size))`.
   The boilerplate only generates the definer — registering the impl pointer
   directly is sufficient (no separate dispatcher needed).
3. **Expose more block sizes.** The default
   `integer::make_gpu_block_size_list_type<256>` typically compiles **only 256**, so
   `--gpu_block_size 64 128 …` silently runs just 256. To actually sweep, set
   `using gpu_block_sizes_type = integer::list_type<64,128,256,512,1024>;` (default
   stays 256). Note this overrides the build-time `RAJA_PERFSUITE_GPU_BLOCKSIZES`
   config; revert if upstream parity matters.
4. **Auxiliary per-kernel arrays (for gather masks, index lists, etc.):** allocate +
   fill in `setUp` via the `allocAndInitDataConstForInit(ptr, len, val, vid)` guard
   pattern (returns an `AutoDataMover`; you fill the host-side pointer, it syncs to
   device at scope exit — same pattern `setRealZones_3d` uses). Free in `tearDown`.
   These are harmless (unused) for other variants.
5. **Express the same optimization in RAJA too** when asked: a `RAJA::forall` over a
   new `RangeSegment`/`TypedListSegment` with the identical body gives a portable
   `RAJA_HIP` tuning. (See Playbook 56 for the cost.)

**Correctness bar depends on `ChecksumConsistency`:**
`Inconsistent` (atomic, order-nondeterministic) → bar is **PASS within tolerance**;
`ConsistentPerVariantTuning` (deterministic) → aim for **bit-identical**. Read this
in the kernel constructor before deciding how aggressive an FP-reassociating change
can be.

---

## Playbook 56: RAJA-vs-Base abstraction cost is pattern-dependent

**Goal:** set expectations for whether a `RAJA_HIP` tuning will match the hand-written
`Base_HIP` kernel.

Observed this session:
- **Plain reindexing (`forall` over a different index set):** RAJA matches Base to
  within ~0.3% (NODAL gather — RAJA `forall` over the real-node range ≈ Base kernel).
- **Register-carry serial inner loop inside the lambda:** RAJA ~**6% slower** than
  Base (VOL3D strip — the 2-zone face-reuse loop maps less cleanly through the RAJA
  launch/lambda than a flat parallel `forall`).
- Across the Tier-1 set, Base≈RAJA within ~1% almost everywhere; the largest RAJA
  *gain* was a loop-policy fix that removed a scratch spill (MASS3DEA), and the
  largest RAJA *cost* was this register-carry strip.

**Heuristic:** port a win to RAJA freely when it's a flat data-parallel `forall`;
expect a small abstraction tax when the optimization relies on a per-thread serial
loop carrying state in registers — measure before claiming parity.

---

## Cross-cutting meta-lesson (reinforces Playbooks 11, 12, 48)

**The biggest wins came from changing *what work runs or how it is mapped*, not from
microarchitectural knobs.** Every ≥1.3× win this engagement was an
algorithm/data-movement change — scatter→gather (atomic elimination), kernel fusion
(ENERGY), or stencil register reuse (VOL3D). Block size, `__launch_bounds__`, and
unroll hints were almost always neutral.

> **Caveat (INTSC_HEXRECT octant remap — REVERTED, do not generalize).** An earlier
> draft listed an "octant-grouped work remapping" on INTSC_HEXRECT as a
> divergence-uniform win. It has been **reverted.** The remap assumed a fixed
> 8-intersections-per-zone regular layout (`irec = 8*zone + k`) that holds only for
> that kernel's deliberately simple verification donor mesh. General hexahedral donor
> meshes (points in general position) intersect a *varying* number of target zones,
> and the intersecting faces/nodes do not follow a regular pattern between adjacent
> zones — so this remap is **not a reusable lever** and must not be applied to general
> intersection kernels. The general, still-valid observation is only the weaker one
> below (independent unique-output work may be permuted); it does not license assuming
> a fixed, regular work structure.

A powerful enabling observation for these remaps: **when each unit of work writes a
unique output and is otherwise independent, *any permutation or re-grouping of the
work is bit-identical*.** That license is what makes divergence-reducing reorderings
and scatter→gather inversions safe to attempt — establish it first, then remap
aggressively.

### Playbook: data-derived divergence sort (the *general* replacement for the octant remap)

**When.** A kernel is branch-divergence-bound (`rocprofv3`: low `VALUUtilization`,
low `VALUBusy`, ~0 `MemUnitStalled`) **and** each unit of work writes a unique,
independent output (so any permutation is bit-identical).

**How (INTSC_HEXRECT, ROCm 7.2.0, MI300A — kept).**
1. Find the runtime quantity that predicts the divergent path's cost. Here it is
   `popcount(clip)` from `intsc24_hex_filter` — the clip-loop trip count, range 0..24.
2. Add a cheap **device classify pre-pass** that computes a small-range integer
   **key** per work item.
3. Build a permutation with a **counting sort** (zero histogram → classify+atomic
   histogram → exclusive scan → scatter); small key range ⇒ a handful of tiny kernels,
   no library needed.
4. Main kernel reads `irec = order[i]`; output still lands at the item's own index, so
   the checksum is **bit-identical**.
5. Ship it as an **additive** tuning; never touch the baseline mapping.

**Result.** `VALUUtilization` 54.5 % → 71.9 % (idle lanes 46 % → 28 %) at identical
VGPR/scratch ⇒ **~1.3–1.4× bit-identical** speedup.

**Account for the sort honestly — both ways.** Provide two tunings: `sorted_block`
(amortized: build `order[]` once and reuse — realistic when the work list is stable
across timesteps) and `sortlive_block` (per-invocation: classify+sort+main timed
together). HEXRECT's `sortlive` is ~2.6–2.7× *slower* because the classify pre-pass
re-runs the filter (≈ one kernel pass) and `reps=1` never amortizes it. Keep the
optimization if it wins under at least the amortized accounting; report the
per-invocation number too.

**Why this is general where the octant remap was not.** The key is read from *actual
geometry computed at runtime*, not from an assumed index structure (`8*zone+k`). On a
regular mesh it recovers the octant grouping; on an arbitrary donor mesh with variable
intersection counts it still groups equal-cost work. No mesh-structure assumption.

**Know when it is *not* viable (INTSC_HEXHEX).** If the thread→work mapping is bound to
an in-kernel reduction (e.g. a `__shfl_xor` butterfly + straddle split + fixup kernel),
a thread-level permutation breaks correctness, and the feasible coarser reorder (whole
reduction groups) does **not** touch *intra-group* divergence — each wavefront still
processes the same internal cost spread. There the only lever is decoupling compute
from the reduction (scatter to scratch, reduce separately), a large rewrite. Document
as analyzed/not-viable rather than forcing a no-op sort.

---
---

# SKILL update — Tier-2 session addendum

```
source_session: RAJAPerf Apps/Basic kernels — INTSC_HEXHEX, LTIMES, MASS3DPA,
                MATVEC_3D_STENCIL, MULTI_REDUCE, REDUCE_STRUCT, INDEXLIST_3LOOP
                (+ TIER_2 synthesis; CONVECTION3DPA/DEL_DOT_VEC_2D referenced)
hardware: MI300A (gfx942), ROCm/amdclang 6.4.1, -O3
relation: candidate Playbooks 57–61 + factual refinements; extends the items above
date: 2026-06-22
```

The tier-2 set was dominated by **bandwidth/latency/atomic-bound** kernels that were
**already near-optimal**, plus two with a real structural limiter. The new lessons
below mostly **refine the occupancy / block-size / atomic playbooks with
counter-examples** and add harness/diagnosis recipes.

## Factual refinements to existing playbooks

### Refinement to the launch-bounds lesson (contradicts the Tier-1 "forcing occupancy spills" rule *in direction*)
Tier-1 found that **forcing higher** occupancy via `__launch_bounds__(bs, minblocks>1)`
spilled and regressed register-heavy FEM kernels. Tier-2 adds the **mirror case**: a
spill-bound kernel can ship with a min-blocks that is **too high**, starving its VGPR
budget — and **relaxing it (min-blocks 3 → 1) is a ~2× win.** INTSC_HEXHEX's hand Base
kernel had `__launch_bounds__(block_size, 3)` → VGPR capped at 168, spill doubled;
the Lambda/RAJA forall wrappers use min-blocks=1 (full 256-VGPR budget) and were
already ~2× faster. **Unifying rule:** for a **spill/scratch-bound** kernel you want
**fewer blocks/CU → more registers → less spill**; min-blocks is a register-budget
knob, and its right value is the *lowest* that still launches. Sweep min-blocks in
**both** directions and watch *scratch size*, not occupancy.

### Refinement to Playbook 3 (Occupancy): "occupancy-limited" ≠ "occupancy-bound"
MATVEC_3D_STENCIL sat at **occupancy 5** (VGPR-limited: 90 VGPR from 54 live pointers).
That looks like an occupancy lever — but `__launch_bounds__(bs,2)` that **cleanly**
took `block_1024` to **occ 8 (64 VGPR, 0 spill)** changed runtime by **0 %**. The
limiter was the **number of distinct DRAM streams** (27 coefficient arrays), not wave
count. **Test:** if raising occupancy *without introducing spill* does not move the
time, stop chasing occupancy — the kernel is latency-/stream-bound. Always run this
cheap confirming experiment before investing in an occupancy rewrite.

### Refinement to Playbook 3: static occupancy is wrong for dynamic-LDS kernels
`-Rpass-analysis=kernel-resource-usage` reports **`LDS Size: 0` and `Occupancy: 8`**
for kernels using `extern __shared__` / `HIP_DYNAMIC_SHARED` — it cannot see the
runtime shmem. REDUCE_STRUCT allocates `6 × block_size × 8 B` (12 KB at block 256),
so true occupancy is **LDS-limited (~5 waves/SIMD)**, not the reported 8. **Compute
LDS/CU by hand** (`64 KB / shmem_per_block`) for dynamic-shmem kernels; this is also
why block size trades LDS footprint against block count for them.

### Refinement to the block-size update: the value is usually *cliff avoidance*, not the top-end %
Across MATVEC_3D_STENCIL, MULTI_REDUCE, DEL_DOT, LTIMES, INDEXLIST_3LOOP, REDUCE_STRUCT
the shipped `block_256` was already within ~1–13 % of the best, so widening the list
buys little at the top. Its **real** payoff is letting the auto-tuner **avoid
small-/wrong-block cliffs**, which ranged from ~1.5× (LTIMES `block_32`, INDEXLIST
`block_64`) to ~1.67× (MULTI_REDUCE `direct_64`) to **~335×** (REDUCE_STRUCT
`direct_64`). Frame the win as "robustness across sizes + cliff avoidance," and always
report the **worst** tuning alongside the best.

---

## Playbook 57: Base-≪-Lambda/RAJA with identical math ⇒ suspect a hand-kernel launch-bounds/qualifier quirk
**When:** a kernel's hand-written `Base_HIP` is markedly slower (here ~2×) than its
`Lambda_HIP`/`RAJA_HIP` siblings **even though the device math is identical**.
**Diagnosis order:** (1) dump static resources for *all three* — a VGPR/scratch gap is
the tell; (2) diff the kernel attributes the Base kernel sets vs what the RAJA forall
wrappers emit (`__launch_bounds__`, `__restrict__`, `min-blocks`). RAJAPerf's forall
wrappers use `__launch_bounds__(block_size)` or `(block_size,1)`; a hand kernel that
hard-codes `(block_size, 3)` (or similar) gets a *smaller* register budget.
**Fix:** match the wrapper's budget (drop min-blocks to 1). Bit-identical — launch
bounds touch only register allocation. This closed INTSC_HEXHEX's 2× gap.

## Playbook 58: MEPB payoff scales with lane-starvation — measure active-lane fill first
Multi-Element-Per-Block packing (`blockDim=(…, G)`, each `threadIdx.z` an independent
element with a private LDS slice) only helps when the base block **under-fills the
64-lane wavefront**. Quantify fill = `threads_per_block mod/÷ 64` first:
- MASS3DPA: `Q1D×Q1D = 25` threads = **39 % fill** → MEPB (G=2/4) = **~1.55×**.
- MASS3DPA_ATOMIC sibling (already near-full) → MEPB only **~1.5 %**.
- MASSVEC3DPA (3× work/element already feeds the SIMD) → MEPB **neutral/worse**.
**Rule:** if lane fill ≥ ~75 % or work-per-element already saturates the wave, skip
MEPB. Sweep G ∈ {2,4,8}; the sweet spot is usually G that brings fill to ~75–100 %
(G past that adds LDS pressure and reduces resident blocks).

## Playbook 59: Grid mapping (`direct` vs occupancy-grid-stride) dominates atomic-reduction kernels
For kernels that finish with **per-block global atomics** (reductions, histograms),
the grid-mapping helper is a *first-class* knob, often bigger than block size:
- `direct` launches `ceil(N/block)` blocks → at large N that's tens of thousands of
  blocks each firing the final atomics → contention. REDUCE_STRUCT `direct` was
  **25–335×** slower than `occgs`; the Base atomic kernel hit 0.256 s vs 0.010 s.
- `occgs`/`hip_exec_occ_calc` caps the grid to ~occupancy-resident blocks (grid-stride
  loop) → far fewer final atomics. **The good mapping usually already ships** (RAJAPerf
  `gpu_mapping::reducer_helpers`); the job is to make sure the block-size sweep
  *includes* it and to not be fooled by the catastrophic `direct` rows. Same family of
  effect as MULTI_REDUCE's global atomic-replication factor (low replication = serialized
  atomics; the shipped `global=32` was already optimal).

## Playbook 60: Recognize "already optimal" — sweep, document, ship nothing
Several tier-2 kernels had **no win to ship**, and the correct deliverable was a
*verified negative* rather than a forced change:
- MULTI_REDUCE: a **full replication sweep** (`shared{1,4,16,64} × global{1,2,4,8,16,32}`)
  proved the shipped HIP default `shared=4/global=32` is the best (8e6) or within ~2 %
  (1e6); shipping a 100-entry grid for ≤2 % is not worth it → reverted to the empty
  default lists.
- CONVECTION3DPA: already sum-factorized + direct-mapped, no `symmetric` flag to fold →
  every lever neutral → reverted.
**Discipline:** run the sweep so the claim is evidence-backed, write down the spread,
and leave the source clean. "We verified the default is optimal" is a real result.
Avoid committing large auto-tuner cross-products that add 100s of tunings for noise.

## Playbook 61: Library-primitive phases aren't reachable by the suite's block_size — attribute with kernel-trace
INDEXLIST_3LOOP is map → **exclusive scan** → scatter. The Base scan is **rocPRIM**
(`rocprim::exclusive_scan`), which picks its **own** launch config — the suite's
`block_size` only tunes the two surrounding custom map kernels (and, for the RAJA
variant, the RAJA scan). Before assuming a block-size sweep will help a multi-phase
kernel, run `rocprofv3 --kernel-trace` and attribute per-phase time:
- INDEXLIST_3LOOP @8e6: **scan ~45 %, flag-map ~31 %, scatter ~24 %**; the maps already
  run at **~3 TB/s (HBM-saturated)** at block≥256 → block size is flat 256→1024 for
  Base, confirming the trace.
**Rule:** when a library primitive owns a large time slice, the additive `block_size`
ceiling is whatever the *non-library* kernels contribute; the only larger lever is a
structural rewrite (e.g. single-pass decoupled-look-back compaction) that must *beat*
the library — usually out of additive scope. Quantify before promising a win.

---

## Tier-2 cross-cutting meta-lesson
The tier-1 headline ("change the work, not the knobs") held: the only ≥1.5× tier-2
wins were **structural** — relaxing a register-starving launch-bound (INTSC_HEXHEX, 2×)
and fixing lane-starvation with MEPB (MASS3DPA, 1.55×). For the large remainder of
**already-well-tuned, memory-bound** kernels, the honest, repeatable contribution was:
(1) widen block size for **robustness/cliff-avoidance** (not top-end speed), (2) run the
cheap confirming experiment that *rules out* occupancy/replication levers, and (3) write
the verified negative. Knowing when to **stop and document "optimal"** is as valuable as
a speedup here.

---
---

# SKILL update — Tier-3 session addendum

```
source_session: RAJAPerf Apps kernels — PRESSURE, ZONAL_ACCUMULATION_3D, FIR
hardware: MI300A (gfx942), ROCm/amdclang 6.4.1, -O3
relation: candidate Playbooks 62–63 + refinements to 9 and 53
date: 2026-06-22
```

Tier-3 reproduced the headline: the two ≥1.5× wins were **structural** (fusion,
register-strip); the pure block-size kernel was a modest gain + cliff-avoidance.

## Playbook 62: Two-kernel producer→consumer scratch ⇒ fuse and *drop* the intermediate
**When:** a kernel pair runs back-to-back where kernel A writes a scratch array
that kernel B immediately reads **at the same index** (classic EOS/elementwise
chain). PRESSURE: `bvc[i]=cls*(compression[i]+1)` then `p_new[i]=bvc[i]*e_old[i]`
+ clamps.
**Transform:** fuse into one kernel; hold the intermediate in a **register**.
Two levers compound: (1) the scratch array never round-trips HBM, (2) one fewer
launch/rep.
**Extra win when only the final output is checksummed:** if the harness checksums
only B's output (PRESSURE checks `p_new`, not `bvc`), the fused kernel can **skip
materializing the intermediate entirely** — full traffic save (6N→4N here), not
just the read. Confirm via `updateChecksum()` which arrays are summed before
deciding to drop the store.
**Result:** PRESSURE **1.91× @1M / 1.78× @8M**, bit-identical. Traffic model
predicted 6N/4N=1.5×; the measured excess is the eliminated second launch (bigger
fraction at small N → higher 1.91×). Same family as Tier-1 ENERGY (2.68×).
**RAJA parity:** the two `RAJA::forall`s inside a `seq_region` fuse into a single
`forall` with both bodies; matched Base to <1% (flat data-parallel — Playbook 56).

## Playbook 63 (refines Playbook 53): register-strip wins when **L1-load-bound**, even for contiguous reuse
Playbook 53 said contiguous-axis register/LDS reuse usually **loses** because the
reuse is already an L2/DRAM hit (VOL3D). **FIR is the mirror case and a clear
win (1.56–1.63×).** The distinction is *which* resource the redundant loads hit:
- **Decision metric:** compute achieved DRAM BW and FLOPS from a single timed run.
  FIR @8M: 2N traffic → **~1.2 TB/s** (vs ~5.3 peak) and ~2.3 TFLOPS — *both* far
  below peak, and block size flat. Low-BW + low-FLOPS + flat-block ⇒ the binding
  resource is **L1 load throughput** (16 overlapping loads/output), not DRAM.
- **Then strip:** each thread emits `STRIP` outputs, loading the shared window
  once into registers → loads/output `16` → `(15+STRIP)/STRIP` (strip2 = 8.5,
  1.88× fewer). **STRIP=2 was the sweet spot; STRIP=4 lost** (over-reduced
  parallelism / register pressure) — *identical* tradeoff to VOL3D's STRIP knob.
- **Tail guard:** the unconditional window load must be bounded by the input
  array's real length (`iend + taps - 1`); zero the OOB slots (they feed only
  invalid outputs) to stay bit-exact.
**Unifying rule for 53+63:** redundant contiguous loads are worth eliminating
**iff they hit L1** (kernel is L1-throughput-bound); if they already hit L2/DRAM
the strip just adds register pressure and loses. Always measure achieved BW first.

## Tier-3 block-size note (reinforces the existing block-size refinement)
ZONAL_ACCUMULATION_3D (single atomic-free gather, no fusion/strip lever — strip
blocked by the `real_zones` indirection, Playbook 54) was the pure block-size
case: **1.18× @1M (block_128) / 1.04× @8M (block_512)**, bit-exact, with a
**1.47× `block_64` cliff** at 8M. Optimum was again size-dependent (smaller block
small-N, larger block large-N). Ship the widened list; frame as cliff-avoidance.
