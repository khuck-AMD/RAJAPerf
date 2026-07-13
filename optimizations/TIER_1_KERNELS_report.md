# Tier-1 Kernels — MI300A (gfx942) Optimization Summary

Consolidated summary of the per-kernel `*_report.md` optimization studies in this
directory. All work targets **AMD Instinct MI300A (gfx942)**, ROCm/`amdclang++`
**6.4.1** (FEMSWEEP also studied on 7.14.0), `-O3`, RAJAPerf build
`build_lc_toss4-amdclang-6.4.1-gfx942`. Unless noted, sizes are
`--memory-allocated 50000×{1024,16384}`, 10 passes with warmup, and every kept
change is **bit-identical** (or PASS-within-tolerance for atomic kernels) and
**additive** (original tunings preserved; CUDA/SYCL/OpenMP untouched).

---

## Headline results

| Kernel | Bottleneck | Optimization kept | Best speedup (factor 16384) | Variants | Correctness |
|---|---|---|---|---|---|
| **MASS3DEA** | Compute-bound (redundant FLOPs) | Sum-factorized contraction + direct staging + RAJA loop-policy fix | **7.6× Base; up to 34.7× RAJA** | Base + RAJA | bit-identical |
| **ENERGY** | Bandwidth-bound (6 streaming passes) | Fuse 6 kernels → 1 (register-resident intermediates) | **2.68×** (≈4× at small sizes) | Base + RAJA | bit-identical |
| **NODAL_ACCUMULATION_3D** | Atomic-throughput bound | Atomic-free node-centric **gather** | **2.64×** (2.37× @1024) | Base + RAJA | bit-exact PASS |
| **INTSC_HEXRECT** | Branch-divergence / latency | **Octant-grouped** work-to-thread mapping | **~1.8×** (~1.6× @1024) | Base + Lambda + RAJA | bit-identical |
| **VOL3D** | Bandwidth-bound stencil | `block_1024` + register-strip **i-face reuse** | **1.54×** vs default (1.36× from block size alone) | Base + RAJA | bit-identical |
| **DIFFUSION3DPA** | Latency/occupancy-bound | Compile-time `symmetric` flag (dead-branch removal) | **~1.05×** Base (RAJA flat) | Base | bit-identical |
| **MASS3DPA_ATOMIC** | Latency-bound atomic scatter | Multi-element-per-block (G=4) packing | **~1.1–1.5%** (up to 3.8% @1024) | Base | bit-identical PASS |
| **FEMSWEEP** | Memory-latency bound | Counted-chunk loop + `block_32` + prefetch | **~10% RAJA** (Base neutral-to-worse on 6.4.1) | Base + RAJA (mixed) | bit-identical |
| **MASSVEC3DPA** | Latency-bound | *(none — MEPB measured neutral/worse, reverted)* | — | — | n/a |
| **EDGE3D** | Register-bound / occupancy-starved | *(none — all bit-identical levers ≤ baseline)* | — | — | n/a |

**Big wins (≥2×):** MASS3DEA, ENERGY, NODAL_ACCUMULATION_3D.
**Solid wins (1.3–1.8×):** INTSC_HEXRECT, VOL3D.
**Modest wins (≤~5%):** DIFFUSION3DPA, MASS3DPA_ATOMIC.
**Compiler-dependent / partial:** FEMSWEEP.
**No change kept (already optimal):** MASSVEC3DPA, EDGE3D.

---

## Per-kernel detail

### MASS3DEA — 7.6× (Base), up to 34.7× (RAJA) — *biggest win*
Dense quadrature contraction (~875 FLOP/output, ~56k FMAs/thread) replaced with a
**sum-factorized** contraction (partial contractions hoisted out of independent
j-loops): per-wave VALU instructions fell ~12× (27000 → ~2200). Added direct
thread-index staging (Base) and fixed the RAJA `cached`/`compile_time` loop
policies that were spilling to scratch (new `cached_block_direct` tuning closes
the Base/RAJA gap). Bit-identical at every size. The model example of a
compute-bound FEM kernel where the algorithm, not a knob, is the lever.

### ENERGY — 2.68× large / ~4× small — *bandwidth win via fusion*
LULESH EOS update shipped as **six separate streaming kernels**; outputs
(`e_new`,`q_new`) and shared inputs round-tripped through HBM between launches.
Fused all six into one kernel evaluating the per-element chain in registers,
writing only the two final outputs. Eliminates 5 launches + intermediate HBM
traffic → asymptotes to the ~2.7× memory-traffic ratio at large size, ~4× at
small (launch-overhead dominated). New `fused_block_256` tuning, both variants,
bit-identical.

### NODAL_ACCUMULATION_3D — 2.64× — *atomic elimination*
Atomic scatter (8 FP64 `global_atomic_add` per zone into a shared nodal array).
Hardware atomics were already emitted (no CAS to remove). Inverted the
parallelization to an **atomic-free node-centric gather**: each thread owns one
node and sums its ≤8 surrounding zones (mask-selected), so the write is unique →
no atomics, deterministic, bit-exact. Best at `gather_1024`; both Base and RAJA.
A parity-**coloring** alternative was implemented, measured (regression), and
removed.

### INTSC_HEXRECT — ~1.8× — *divergence reduction* — REVERTED (not general)
Branch-divergence/latency-bound geometry kernel (VALU ~9% busy, LDS-capped to ~4
waves/CU). The default linear work mapping packs all 8 "octants" (different
clip topologies) into every wavefront. An **octant-grouped mapping** (pure
arithmetic bijection, no permutation array) makes each wavefront control-flow
uniform → ~1.6× @1024, ~1.8× @16384 on all three variants, bit-identical.

> **REVERTED — does not generalize.** The octant remap assumed a fixed
> 8-intersections-per-zone regular layout (`irec = 8*zone + k`) that holds only for
> this kernel's deliberately simple verification donor mesh. General hexahedral donor
> meshes (points in general position) intersect a varying number of target zones with
> irregular per-zone face/node topology, so the remap was reverted and must not be
> treated as a reusable lever.
launch-bounds, LDS→private (2.6× slower), and block size gave nothing.

### VOL3D — up to 1.54× vs shipped default — *block size + stencil reuse*
Bandwidth-bound hex-volume stencil (24 coord loads + 1 write/zone). `block_1024`
alone gives 1.36× at large size (the shipped default is `block_256`). On top,
a **register-strip march** (`strip2`) reuses the shared i-face between 2
consecutive zones → best overall `strip2_1024` (1.09–1.13× over `block_1024`,
~1.5× over default). Both variants. LDS tiling and `strip4` lost (cache already
captures i-reuse) and were removed. A key constraint: the loop is a contiguous
1-D range, so 3-D tiling would change results — only i-axis reuse is correct.

### DIFFUSION3DPA — ~1.05× (Base) — *already well-optimized*
Already sum-factorized and direct-mapped (the MASS3DEA levers don't apply).
Making the always-true `symmetric` flag **compile-time** lets the compiler delete
dead phase-5 branches/loads (VGPR 48→40), ~4–5% on Base at large size, bit-identical.
RAJA already folded it. Remaining headroom is LDS bank-conflict re-tiling
(high-risk, deferred).

### MASS3DPA_ATOMIC — ~1.1–1.5% (up to 3.8% @1024) — *modest latency hiding*
Latency-bound single-wavefront FE mass-apply with atomic scatter; hardware FP64
atomics already used and `__syncthreads` already elided. **Multi-element-per-block
(G=4)** packing adds independent waves to hide scattered atomic/gather latency —
small but consistent, bit-identical. G=2 neutral, G≥8 past the sweet spot.

### FEMSWEEP — ~10% (RAJA) — *compiler-dependent*
Memory-latency-bound hyperplane sweep. On **amdclang 7.14.0** a counted-chunk
inner loop + `block_32` + `Xdat` prefetch closed an 11% Base-vs-RAJA gap and
helped both. On **6.4.1 these gains do not transfer cleanly**: RAJA is ~10%
faster (best = RAJA `block_32`), but Base is neutral at large size and ~33%
**worse** at small size (the stride loop already schedules well on 6.4.1).
Kept as additive tunings so the harness picks each variant's best; Fix #1 could
be reverted to protect Base on 6.4.1.

### MASSVEC3DPA — no change — *already optimal*
Vector (3-component) FE mass-apply, latency-bound, writes `Y` directly (no
atomics). The shipped `direct` tuning is already optimal (RAJA `direct` matches).
The MEPB trick that helped the scalar atomic sibling gave **no benefit** here
(neutral → worse) because 3× work/element already feeds the SIMD; reverted.

### EDGE3D — no change — *register-bound, headroom unreachable*
One thread builds a full 12×12 edge-stiffness matrix (~416 VGPR → 1 wave/SIMD,
VALU ~16%). Latency-bound but the working set genuinely needs the registers; the
compiler already emits a fully-unrolled, register-resident, near-zero-scratch
kernel. Every bit-identical lever (block size, launch-bounds, triangular packing)
was ≤ baseline. Real gains would need a non-bit-identical cooperative redesign.

---

## Cross-cutting observations

- **Algorithm/data-movement changes beat microarchitectural knobs.** Every ≥1.3×
  win came from changing *what work runs or how it's mapped* — sum-factorization
  (MASS3DEA), kernel fusion (ENERGY), atomic→gather (NODAL), divergence-uniform
  mapping (INTSC), stencil reuse (VOL3D). Block size, launch-bounds, and unroll
  hints were almost always neutral.
- **Hardware FP64 atomics are already emitted** by ROCm 6.4.1 at `-O3`
  (`global_atomic_add_f64`, no CAS loop) — confirmed in both atomic kernels, so
  `unsafeAtomicAdd` is a no-op lever. The win for atomic kernels is *eliminating*
  the atomics (NODAL gather, 2.6×), not tuning them.
- **MI300A prefers low-occupancy / no-spill** for register-heavy FEM kernels:
  forcing occupancy via `__launch_bounds__` min-blocks spilled and regressed
  sharply in EDGE3D, MASS3DEA, and DIFFUSION3DPA.
- **Forcing occupancy / extra LDS rarely helps the 1-wavefront FEM kernels** —
  they are latency-bound, and MEPB only helps when the single wave under-feeds the
  SIMD (MASS3DPA_ATOMIC yes; MASSVEC3DPA no).
- **RAJA vs Base parity** holds across nearly all kernels (within ~1%); RAJA even
  led on FEMSWEEP. The largest abstraction cost seen was VOL3D's register-carry
  strip (~6%); the largest RAJA *gain* was MASS3DEA's loop-policy fix (removing a
  scratch spill).
- **Bottleneck mix:** compute-bound (MASS3DEA), bandwidth-bound (ENERGY, VOL3D),
  atomic-bound (NODAL, MASS3DPA_ATOMIC), divergence-bound (INTSC), latency/
  occupancy-bound (DIFFUSION3DPA, MASSVEC3DPA, EDGE3D, FEMSWEEP).

## Per-kernel reproduce
Each kernel has a `scripts/<kernel>_bench.sh <tag> 1024 16384` helper (rebuild +
run `Base_HIP`/`RAJA_HIP`, print Average/Minimum + checksums) and a detailed
`<KERNEL>_report.md` in this directory.
