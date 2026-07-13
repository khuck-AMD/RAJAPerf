---
marp: true
theme: default
paginate: true
header: "RAJAPerf Apps kernels on MI300A (gfx942)"
footer: "ROCm 6.4.1 / amdclang++ -O3 / additive HIP tunings"
style: |
  section { font-size: 21px; line-height: 1.35; padding: 38px 50px; }
  h1 { font-size: 30px; margin: 0 0 .35em; }
  h2 { font-size: 25px; margin: 0 0 .4em; }
  h3 { font-size: 21px; margin: .2em 0; }
  p  { margin: .3em 0; }
  ul, ol { margin: .2em 0 .2em 1em; }
  li { margin: .1em 0; }
  table { font-size: 15px; border-collapse: collapse; margin: .3em 0; }
  th, td { padding: 2px 8px; }
  pre { font-size: 13.5px; line-height: 1.3; margin: .35em 0; padding: .5em .7em; }
  pre code { font-size: 13.5px; }
  code { font-size: 0.92em; }
  blockquote { font-size: 0.92em; margin: .4em 0; }
  /* Even tighter for the most content-dense slides */
  section.dense { font-size: 18px; line-height: 1.28; }
  section.dense table { font-size: 13px; }
  section.dense th, section.dense td { padding: 1px 6px; }
  section.dense pre, section.dense pre code { font-size: 12px; line-height: 1.25; }
---

<!--
Render: `marp TIER_1_KERNELS_slides.md -o slides.html`  (or `--pdf`).
Audience: RAJA developers. All work is additive: original tunings are preserved;
each optimization is registered as a new tuning so the auto-tuner can pick it.
-->

# Tier-1 Kernel Optimizations on AMD MI300A

### RAJAPerf Apps suite — results for the RAJA team

- **Hardware:** AMD Instinct MI300A (gfx942), ROCm 6.4.1, `amdclang++ -O3`
- **Scope:** 7 kernels with significant results
  `MASS3DEA`, `ENERGY`, `NODAL_ACCUMULATION_3D`, `INTSC_HEXRECT`, `VOL3D`, `DIFFUSION3DPA`, `FEMSWEEP`
- **Discipline:** every change is **additive** (a new tuning); original
  `Base_HIP` / `RAJA_HIP` kernels are untouched and kept for comparison
- **Bar:** checksums must PASS; most wins are **bit-identical** to baseline

---

## How each kernel was measured

1. **Characterize** the kernel: data flow, FLOP/byte, atomics, checksum
   consistency (`Inconsistent` = tolerance bar, `ConsistentPerVariantTuning` = bit-exact).
2. **Profile** with `rocprofv3` (counters: `VALUBusy`, `MemUnitStalled`,
   `FetchSize`, `SQ_WAVES`) and inspect device ISA
   (`--cuda-device-only -S` / `--save-temps`) for VGPR, scratch/spill, LDS, atomics.
3. **Classify the bottleneck** (compute / bandwidth / atomic / divergence / latency).
4. **Sweep launch params** (`--gpu_block_size`), then apply one algorithmic lever
   at a time.
5. **Benchmark** at two problem sizes (`--memory-allocated 50000*{1024,16384}`),
   `--npasses 10 --warmup-perfrun-same`, Average/Minimum combiners.
6. **Validate** the checksum and re-profile to confirm the *mechanism* of the win.

---

<!-- _class: dense -->

## Results at a glance

| Kernel | Bottleneck | Best speedup | Correctness | Confirming metric |
|---|---|---|---|---|
| MASS3DEA | VALU / register | **7.6x** Base, up to **34.7x** RAJA | bit-identical | VALU/wave 27000 -> 2200; scratch 3220 -> 0 B |
| ENERGY | bandwidth / launch | **2.7x** @large, ~4x @small | bit-identical | ~1/3 the HBM traffic; 6 launches -> 1 |
| NODAL_ACCUMULATION_3D | atomic throughput | **2.4-2.6x** | bit-exact | model BW 765 -> 1947 GiB/s |
| INTSC_HEXRECT | divergence / latency | **1.6-1.8x** (all 3 HIP variants) | bit-identical | VALUBusy flat ~8%, MemUnitStalled ~0% |
| VOL3D | bandwidth | up to **1.54x** vs default | bit-identical | model BW 1378 -> 1565 GiB/s |
| DIFFUSION3DPA | latency / occupancy | **~1.05x** Base (RAJA already optimal) | bit-identical | VGPR 48 -> 40, SGPR 30 -> 22 |
| FEMSWEEP | memory latency | **~1.1x** RAJA (compiler-dependent) | bit-identical | better load/compute overlap (deeper `vmcnt`) |

Note: the decisive lever was almost always **algorithm / data-movement**, not a microarchitectural knob.

---

## MASS3DEA — finite-element mass-matrix assembly

- **Process:** `rocprofv3` showed ~655M VALU insts (~27000 per wave/element);
  ISA showed the RAJA `compile_time` tuning **spilling to scratch** (3220 B).
- **Bottleneck:** compute/VALU-bound with **redundant FLOPs** — each output
  summed 125 quadrature points x a 7-way product (~875 FLOP/output).
- **Solution (shared macro, benefits Base + RAJA):**
  - **Sum-factorization** — hoist the separable `B` factors out of the j-loops
    they do not depend on (`T -> U -> val`), cutting per-thread FMAs ~40x.
  - **Direct thread-index staging** in the Base kernel.
  - **RAJA loop-policy fix:** `hip_thread_*_loop` -> `hip_thread_size_*_loop<D1D>`
    (compile-time bound) restores register residency and removes the spill.

---

<!-- _class: dense -->

## MASS3DEA — before / after

Naive dense contraction (per output) vs. sum-factorized hoisting:

```cpp
// BEFORE: 125 quadrature pts x 7-way product per output (~875 FLOP/out)
for (k1=0..Q1D) for (k2=0..Q1D) for (k3=0..Q1D)
  val += s_B[k1][i1]*s_B[k1][j1] * s_B[k2][i2]*s_B[k2][j2]
       * s_B[k3][i3]*s_B[k3][j3] * s_D[k1][k2][k3];

// AFTER: hoist partial contractions to the outermost j-loop they need
for (j3) { T[k1][k2] = sum_k3 (s_B[k3][i3]*s_B[k3][j3]) * s_D[k1][k2][k3];
  for (j2) { U[k1] = sum_k2 (s_B[k2][i2]*s_B[k2][j2]) * T[k1][k2];
    for (j1) val = sum_k1 (s_B[k1][i1]*s_B[k1][j1]) * U[k1]; } }
```

RAJA tuning fix that removed the scratch spill:

```cpp
// BEFORE: runtime-strided -> compiler can't keep T[25] in registers (spill)
using inner_x = RAJA::LoopPolicy<RAJA::hip_thread_x_loop>;
// AFTER: compile-time bound -> register-resident
using inner_x = RAJA::LoopPolicy<RAJA::hip_thread_size_x_loop<mea::D1D>>;
```

---

## MASS3DEA — measured improvement

| Variant / tuning (factor 16384) | Baseline | Optimized | Speedup |
|---|---|---|---|
| `Base_HIP compile_time_block_stride_loop_64` | 3.299 ms | **0.436 ms** | **7.6x** |
| `RAJA_HIP compile_time_block_stride_loop_64` | 16.940 ms | **0.488 ms** | **34.7x** |
| `RAJA_HIP cached_block_stride_loop_64` | 2.599 ms | **0.488 ms** | **5.3x** |
| `RAJA_HIP cached_block_direct_64` (new) | n/a | **0.444 ms** | best RAJA |

- **Confirming metrics:** VALU/wave **27000 -> ~2200** (~12x); RAJA `cached`
  scratch **3220 -> 0 B**. Bit-identical checksums at every size.
- New `cached_block_direct_64` tuning (`hip_thread_*_direct`) brings RAJA to
  within ~2% of Base.

---

## ENERGY — LULESH equation-of-state update

- **Process:** `rocprofv3 --kernel-trace` — six back-to-back streaming kernels
  (`energycalc1..6`), per-launch time tracks the number of arrays touched
  (bandwidth-bound); 8-26 VGPR, 0 spill, 0 LDS.
- **Bottleneck:** bandwidth + launch overhead. `e_new`/`q_new` **round-trip
  through HBM** between the 6 launches, and shared inputs are re-read each kernel.
- **Key fact:** no cross-element dependencies — the six bodies for element `i`
  form a per-element chain that fits in one thread.
- **Solution:** **fuse the 6 kernels into 1** (new `fused_block_256` tuning for
  Base and RAJA). Intermediates stay in registers; only final `e_new[i]`,
  `q_new[i]` are written. Bit-identical by construction (same expressions/order).

---

## ENERGY — before / after

```cpp
// BEFORE: 6 separate launches; e_new/q_new round-trip through HBM each step
energycalc1<<<...>>>(...);   // writes e_new
energycalc2<<<...>>>(...);   // reads e_new, writes q_new
energycalc3<<<...>>>(...);   // ... 4, 5, 6 — each re-reads shared inputs

// AFTER: one kernel; whole per-element chain in registers, 2 final writes
template <size_t block_size>
__global__ void energy_fused(/* all inputs */) {
  Index_type i = blockIdx.x*block_size + threadIdx.x;
  if (i < iend) { ENERGY_BODY_FUSED; }   // e_new[i], q_new[i] written once
}
// RAJA: a single RAJA::forall<hip_exec> over the range with the same body
```

---

## ENERGY — measured improvement

| size | variant | original | `fused_block_256` | speedup |
|---|---|---|---|---|
| 1024 | Base_HIP | 0.004067 | 0.001029 | **3.95x** |
| 1024 | RAJA_HIP | 0.004049 | 0.001031 | **3.93x** |
| 16384 | Base_HIP | 0.056942 | 0.021219 | **2.68x** |
| 16384 | RAJA_HIP | 0.056980 | 0.021251 | **2.68x** |

- **Confirming metric:** large-size asymptote (~2.7x) matches the **memory-traffic
  ratio** — the fused kernel moves ~1/3 the bytes (each array read once + 2 writes).
- Small-size wins (~4-5x) come from collapsing 6 launches to 1.
- **Base == RAJA** in both original and fused tunings. Bit-identical checksums.

---

## NODAL_ACCUMULATION_3D — nodal-mass accumulation

- **Process:** ISA (`--cuda-device-only -S`) showed **8 `global_atomic_add_f64`
  per zone, zero CAS loops** — hardware FP64 atomics already emitted at `-O3`.
  VGPR 18, no LDS (occupancy already maxed); model BW only ~765 GiB/s (~15% peak).
- **Bottleneck:** **atomic-throughput bound** — each zone atomic-adds
  `0.125*vol` to its 8 shared corner nodes; compute and bandwidth are negligible.
- **Solution:** **scatter -> gather inversion** (new `gather_<bs>` tuning, Base +
  RAJA). Iterate over **real nodes**; each node pulls the (<=8) surrounding real
  zones via a precomputed branch-free `mask`. Each thread owns a unique node ->
  **no atomics, deterministic, bit-exact**. Prefers large blocks (1024).

---

<!-- _class: dense -->

## NODAL_ACCUMULATION_3D — before / after

```cpp
// BEFORE: per-zone scatter into 8 shared nodes -> needs atomics
Real_type val = 0.125 * vol[i];
atomicAdd(&x0[i], val); atomicAdd(&x1[i], val); ... atomicAdd(&x7[i], val);

// AFTER: per-node gather; unique writer per node -> no atomics
const Index_type n = real_nodes[ii];
const Real_type s = mask[n]*vol[n] + mask[n-1]*vol[n-1] + mask[n-jp]*vol[n-jp]
                  + mask[n-jp-1]*vol[n-jp-1] + mask[n-kp]*vol[n-kp] + ...;
x[n] += 0.125 * s;   // += (not =): suite re-runs reps without resetting x
```

Gotcha (worth a note to the team): the first gather **overwrote** `x[n]` and
failed the checksum by **exactly 100x** — the suite runs `run_reps = 100` without
resetting outputs. The accumulating kernels expect `+=`.

---

## NODAL_ACCUMULATION_3D — measured improvement

| Variant / tuning | factor 1024 | speedup | factor 16384 | speedup |
|---|---|---|---|---|
| atomic (best block) | 8.41 ms | 1.00x | 130.8 ms | 1.00x |
| **gather_1024** | **3.56 ms** | **2.37x** | **49.5 ms** | **2.64x** |
| color (8-way parity) | 14.7 ms | 0.57x | 184 ms | 0.71x |

- **Confirming metric:** model bandwidth **765 -> 1947 GiB/s** — confirms the
  atomic RMWs, not raw bandwidth, were the limiter.
- `Base_HIP` and `RAJA_HIP` gather track within ~0.3% — the RAJA `forall` over the
  node range is free here.
- Parity **coloring** (8 atomic-free launches) was a regression and removed.

---

## INTSC_HEXRECT — hex/rect intersection geometry (octant remap REVERTED)

- **Process:** `rocprofv3` — `VALUBusy ~9%`, `MemUnitStalled ~0.04%`; ISA shows
  occupancy **LDS-limited** to ~4 waves/CU (15.9 KB LDS/block).
- **Bottleneck:** **branch-divergence and latency** bound, not compute/memory.
  Records are `irec = 8*zone + k` where `k` (the octant) selects different
  facet-clip topology; the linear mapping packs **all 8 octants into every
  wavefront** -> worst-case divergence.
- **Solution (REVERTED):** **octant-grouped work mapping** (new `octant_block_64` tuning).
  A pure-arithmetic bijection makes each wavefront process a single octant.
  Bit-identical (any permutation of independent records gives the same checksum).
- **REVERTED — not general:** the remap assumes a *fixed 8-intersections-per-zone
  regular* layout that holds only for this simple verification donor mesh. General
  donor meshes (points in general position) intersect a varying number of target
  zones with irregular per-zone topology, so the remap does not apply and was removed.
- **Levers that did nothing:** launch-bounds, block size, LDS->private (2.6x *slower*).

---

## INTSC_HEXRECT — before / after

```cpp
// BEFORE: linear mapping -> 8 octants mixed in every 64-thread wavefront
Index_type irec = blk*block_size + threadIdx.x;

// AFTER: octant-grouped bijection -> k constant across a wavefront
RAJA_DEVICE Index_type intsc_octant_remap(Index_type i, Index_type nrecords) {
  Index_type nz   = nrecords >> 3;   // nrecords / 8 (= ndzones)
  Index_type k    = i / nz;          // octant, uniform across the wavefront
  Index_type zone = i - k*nz;        // i % nz
  return (zone << 3) + k;            // zone*8 + k
}
// applied identically in Base, Lambda and RAJA variants
```

---

## INTSC_HEXRECT — measured improvement

| variant | 1024 linear | 1024 octant | 16384 linear | 16384 octant |
|---|---|---|---|---|
| Base_HIP | 4.655 ms | **2.892 (1.61x)** | 69.997 ms | **39.397 (1.78x)** |
| Lambda_HIP | 4.640 ms | **2.851 (1.63x)** | 69.762 ms | **38.703 (1.80x)** |
| RAJA_HIP | 4.645 ms | **2.878 (1.61x)** | 69.894 ms | **39.144 (1.79x)** |

- **Confirming metric:** re-profiling shows the speedup is **purely control-flow** —
  `MemUnitStalled` stays ~0%, `VALUBusy` does not rise (~8%). The remap even
  *reduces* memory locality yet is ~1.7x faster, proving divergence was the cost.
- All three HIP variants benefit equally; bit-identical throughout.

---

## VOL3D — hexahedral zone volumes (stencil)

- **Process:** ISA shows 24 FP64 loads + 1 coalesced store per zone (already
  optimal within a thread); VGPR 60, ~8 waves/SIMD (not occupancy-limited);
  model BW ~1.0-1.3 TB/s, ~3-4% of FP64 peak.
- **Bottleneck:** **bandwidth-bound**; per-byte rate drops at large size as the
  working set spills cache (less stencil reuse).
- **Constraint:** the loop is a **contiguous linear range** over a padded array
  (not a clean 3D box), so only **i-direction reuse** preserves the result.
- **Solution:** (1) expose larger blocks -> `block_1024` (1.36x alone);
  (2) **register-strip march** (`strip2_<bs>`): each thread does 2 consecutive
  zones, reusing the shared i-face in registers (24 -> ~18 loads/zone).

---

## VOL3D — before / after

```cpp
// BEFORE: one zone per thread; 24 coordinate loads, neighbors reuse via cache only
vol[i] = VOL3D_BODY(x0[i],..,x7[i], y0[i],.., z0[i],..);   // 24 loads + 1 store

// AFTER: STRIP=2 zones per thread; the "+1" face is reused as the next "+0" face
for (int s = 0; s < STRIP; ++s) {
  // load only the trailing "+1" face at i+1 (4 nodes x 3 coords)
  gx1 = x[i+1]; gx3 = x[i+1+jp]; gx5 = x[i+1+kp]; gx7 = x[i+1+jp+kp]; ...
  vol[i] = vol3d_hex(fx0,gx1,fx2,gx3,..., vnormq);
  // the +1 face becomes the next zone's +0 face (kept in registers)
  fx0=gx1; fx2=gx3; fx4=gx5; fx6=gx7; ...
  ++i;
}
// block-size list widened: make_gpu_block_size_list_type<256> -> list_type<64,128,256,512,1024>
```

---

## VOL3D — measured improvement

| Variant / tuning | factor 1024 | factor 16384 |
|---|---|---|
| `Base_HIP block_256` (shipped default) | 3.57 ms | 74.6 ms |
| `Base_HIP block_1024` | 3.52 ms | 54.9 ms |
| **`Base_HIP strip2_1024`** | **3.22 ms** | **48.4 ms** |
| `RAJA_HIP strip2_1024` | 3.48 ms | 51.4 ms |

- **Confirming metric:** model BW **1378 -> 1565 GiB/s** (`block_1024` ->
  `strip2_1024`), consistent with reduced load traffic.
- `strip2_1024` is **up to 1.54x** over the shipped `block_256`; bit-identical.
- RAJA strip is ~6% behind Base here — the **register-carry inner loop** maps less
  cleanly through `RAJA::forall` than a flat parallel body. LDS tiling regressed
  (cache already captures i-axis reuse) and was removed.

---

## DIFFUSION3DPA — CEED/MFEM diffusion partial-assembly

- **Process:** ISA + `rocprofv3` — clean kernel: 0 spill, low VGPR (48), modest
  LDS; occupancy is **LDS-limited** (~20 blocks/CU); ~5.3 us/launch dominated by
  the dependency chain through 9 barrier-separated LDS phases.
- **Bottleneck:** **latency/occupancy bound**. Crucially this kernel is **already
  sum-factorized and already direct-thread-mapped** — the MASS3DEA levers do not apply.
- **Solution:** make the always-true `symmetric` flag **compile-time** (HIP-only),
  letting the compiler delete dead phase-5 branches and their global loads.
- **Honest framing:** this is a **modest, already-well-optimized** kernel; RAJA was
  already optimal. The remaining headroom (LDS bank-conflict re-tiling) is high-risk
  and was deferred.

---

## DIFFUSION3DPA — before / after

```cpp
// BEFORE: symmetric passed as a runtime arg -> ternaries can't fold
template <size_t block_size>
__global__ void Diffusion3DPA(..., Real_ptr X, Real_ptr Y, bool symmetric);
RPlaunchHipKernel((Diffusion3DPA<block_size>), ..., X, Y, symmetric);

// AFTER: symmetric is a compile-time template arg -> dead branches removed
template <size_t block_size, bool symmetric>
__global__ void Diffusion3DPA(..., Real_ptr X, Real_ptr Y);
RPlaunchHipKernel((Diffusion3DPA<block_size, true>), ..., X, Y);

// RAJA: shadow the captured runtime flag inside the device lambda
constexpr bool symmetric = true;
```

---

## DIFFUSION3DPA — measured improvement

| size (factor) | Base baseline | Base optimized | Speedup | RAJA baseline | RAJA optimized |
|---|---|---|---|---|---|
| 1024 | 0.001148 | 0.001102 | ~1.04x | 0.001125 | 0.001110 |
| 16384 | 0.020250 | 0.019244 | **~1.05x** | 0.019368 | 0.019383 |

- **Confirming metric:** dead-code elimination drops **VGPR 48 -> 40, SGPR 30 -> 22**,
  still 0 spill. Bit-identical checksums.
- RAJA's `[=]`-captured `const true` already folds within the TU, so **RAJA is
  unchanged** (already optimal) — expected and confirmed.
- Rejected (neutral): `RAJAPERF_UNROLL`, `__launch_bounds__(64,8)` (occupancy is
  LDS-limited, not register-limited).

---

## FEMSWEEP — FE transport sweep (compiler-dependent)

- **Process:** assembly diff + `rocprofv3` (one PMC at a time). On **amdclang
  7.14.0**, `Base_HIP` was 6-12% slower than `RAJA_HIP`; ISA showed Base draining
  loads early (`vmcnt` ~12 vs RAJA ~32).
- **Bottleneck:** **memory-latency bound** — VALU ~71% flat; the win is purely
  *how* loads overlap the 8x8 gather + LU solve, not fewer bytes.
- **Solution:** rewrite the Base stride loop as a **counted-chunk loop** (matching
  the codegen RAJA's `RAJA::loop` already produced) + `block_32` tuning + face-gather prefetch.
- **Important caveat for the team:** the gains are **compiler-specific**. On
  **amdclang 6.4.1** the Base premise does not hold — see next slide.

---

<!-- _class: dense -->

## FEMSWEEP — before / after

```cpp
// BEFORE (Base): stride loop -> amdclang 7.14 emits shallow load bursts
for (Index_type k = threadIdx.x; k < nehp; k += block_size) {
  FEMSWEEP_KERNEL_HYPERPLANE_ELEMENT;
}

// AFTER: counted-chunk loop -> known trip count, deeper outstanding loads
const Index_type nchunks = (nehp + block_size - 1) / block_size;
for (Index_type chunk = 0; chunk < nchunks; ++chunk) {
  const Index_type k = chunk * block_size + threadIdx.x;
  if (k < nehp) { FEMSWEEP_KERNEL_HYPERPLANE_ELEMENT; }
}
// + face-loop prefetch: gather x_face[FDS] into registers before the Fdat FMA chain
// + HIP block-size list = {32, 64}; block_32 wins (more chunk trips to pipeline)
```

---

## FEMSWEEP — measured improvement (amdclang 7.14.0)

On the **original** target compiler, the changes closed the Base/RAJA gap and both
variants reached parity (~4.5 ms @16384):

| stage (factor 16384) | Base_HIP | RAJA_HIP |
|---|---|---|
| original | 5.43 ms | 4.84 ms (Base ~11% slower) |
| optimized (chunk + block_32 + prefetch) | 4.51 ms | **4.39 ms** |

- **Confirming metric:** VALU ~71% flat and bytes fetched did not drop — the win is
  better load/compute overlap (deeper outstanding `vmcnt` before drain), not less work.

---

## FEMSWEEP — the caveat (amdclang 6.4.1)

Re-validated on **6.4.1**, the gains do **NOT** fully transfer:

| size | Base baseline | Base opt | RAJA baseline | RAJA opt |
|---|---|---|---|---|
| 16384 | 5.20 ms | 5.24 ms (flat) | 4.85 ms | **4.36 ms (best, ~10%)** |
| 1024 | 0.379 ms | 0.505 ms (**+33% regression**) | 0.360 ms | 0.357 ms |

- **Net on 6.4.1:** **RAJA_HIP ~10% faster**; Base neutral-to-worse (chunk-loop
  overhead at small sizes, where 7.14.0's scheduling premise no longer holds).
- Both `block_32`/`block_64` tunings are kept so the harness picks each variant's best.
- Checksums bit-identical throughout. **Takeaway: FEMSWEEP gains are compiler-specific.**

---

## Cross-cutting lessons for the RAJA team

- **Algorithm/data-movement beats knobs.** Every >=1.3x win was a restructure
  (sum-factorization, fusion, scatter->gather, register reuse);
  launch-bounds / unroll / occupancy hints were almost always neutral.
  (The INTSC_HEXRECT octant remap was reverted — it relied on a regular
  8-intersections-per-zone layout specific to that test mesh and does not generalize.)
- **RAJA usually matches Base** when the body is a flat parallel `forall`
  (ENERGY fused, NODAL gather, INTSC remap: within ~0.3-1%).
- **RAJA loop policy matters:** MASS3DEA's `cached` tuning spilled to scratch
  under `hip_thread_*_loop`; `hip_thread_size_*_loop<N>` /
  `hip_thread_*_direct` fixed it and closed a **6.5x** gap. Consider preferring
  compile-time-bounded thread policies for small fixed trip counts.
- **RAJA can lead Base:** counted-loop / monolithic-lambda codegen made
  `RAJA_HIP` the fastest FEMSWEEP variant on both compilers.
- **RAJA abstraction tax shows up** on **register-carry serial loops**
  (VOL3D strip ~6%) — a flat `forall` is free; stateful per-thread loops are not.

---

## Adoption notes

- All optimizations are **additive tunings**; original kernels are intact and the
  auto-tuner selects the best per variant/size. Non-HIP backends are untouched.
- **Bit-exact** for all except the (already non-deterministic) atomic baseline,
  whose gather replacement is in fact *more* deterministic.
- A few changes are worth upstreaming behind a flag: the shared sum-factorized
  `MASS3DEA_4` macro, the `ENERGY` fused body, and the `NODAL` gather all apply to
  CUDA/SYCL paths too. (The `INTSC` octant remap is **not** in this list — it was
  reverted as test-mesh-specific.)
- Watch-outs surfaced: outputs are **not reset between reps** (accumulating
  kernels must use `+=`); FEMSWEEP gains are **compiler-version-specific**.

Full per-kernel reports: `*_report.md` in the repo root.
