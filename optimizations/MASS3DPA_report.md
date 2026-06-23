# MASS3DPA HIP Optimization Report (MI300A / gfx942)

**Target:** `Apps_MASS3DPA`, variants `Base_HIP`, `RAJA_HIP`
**Hardware:** AMD Instinct MI300A (gfx942), `amdclang++` 6.4.1, `HSA_XNACK=1`
**Run config:** `--npasses 10 --warmup-perfrun-same`, timing = Average/Minimum combiners, `--memory-allocated 50000×factor` at factor 1024 and 16384
**Source touched:** `src/apps/MASS3DPA-Hip.cpp` (new additive MEPB Base tunings + custom `defineHipVariantTunings`) and `src/apps/MASS3DPA.hpp` (`runHipVariantImpl` gains a `tune_idx` template param). HIP-only; baseline `block_25` and `RAJA_HIP` paths unchanged; helper `scripts/mass3dpa_bench.sh` added.

---

## TL;DR

`MASS3DPA` applies a 3D FE mass matrix by partial assembly + sum factorization (CEED/MFEM), one
thread-block per element, 8 tensor-contraction phases through aliased LDS scratch (`sm0`/`sm1`),
writing each element's own output (`MPA_Y(...,e)` — **no atomics, fully independent elements**).

The block is **`Q1D×Q1D = 25` threads** (the third dimension is carried in registers via the `u[]`
arrays), i.e. **a single wavefront with only `25/64 = 39 %` of its lanes active**. Profiling shows the
kernel is **latency- and lane-fill-bound**: 59 VGPR, 0 spill, occupancy 8 (max), `VALUBusy ≈ 20 %`,
`MemUnitStalled ≈ 0.04 %` (SIMDs idle ~80 %).

The validated, **bit-identical** win is **Multi-Element-Per-Block (MEPB)** packing: launch
`blockDim = (Q1D, Q1D, G)` so each `z`-plane `g = threadIdx.z` processes an independent element with a
private LDS slice. This **doubles the active-lane fill** (G=2 → `50/64 = 78 %`) and gives the scheduler
more independent work per wave:

| | baseline `block_25` | **`mepb4`** (G=4) | **`mepb2`** (G=2) | `mepb8` (G=8) |
|---|---|---|---|---|
| factor 1024 (Avg)  | 0.002527 | **0.001607 (1.57×)** | 0.001732 (1.46×) | 0.001678 (1.51×) |
| factor 16384 (Avg) | 0.040016 | 0.025910 (1.54×) | **0.025828 (1.55×)** | 0.027502 (1.46×) |

All MEPB tunings are **bit-identical** to baseline at every size (`647587861348.05…` @1024,
`10361405496523.26…` @16384, all `PASSED`). The win is far larger than the `MASS3DPA_ATOMIC` sibling's
MEPB (~1.5 %) because the non-atomic kernel was severely **lane-starved** (39 % fill), which MEPB
directly fixes. `Base` and `RAJA_HIP` are at parity; the baseline and RAJA paths are preserved unchanged.

---

## Kernel characterization

- **Iteration space:** one block per element (`NE` elements), 8 sum-factorization phases
  (`MASS3DPA_1..9`) separated by `__syncthreads()`, communicating through aliased LDS `sm0`/`sm1` and
  the basis scratch `sDQ`.
- **Thread block:** `(Q1D, Q1D, 1) = (5,5,1) = 25` threads. `D1D=4`, `Q1D=5`. The third spatial index
  (`dz`/`qz`) is **looped in registers** (`Real_type u[D1D|Q1D]`), not mapped to threads — so the block
  is a **single 25-lane wavefront** (39 % of a 64-wide CDNA wave).
- **Data:** `X` (`D1D³` per elem) gather, `D` (`Q1D³` per elem), small `B`/`Bt` bases; `Y` (`D1D³` per
  elem) modify-write. No cross-element sharing → elements are embarrassingly parallel.
- **Two HIP variants:** `Base_HIP` (hand kernel) and `RAJA_HIP` (`RAJA::launch`); both use
  `__launch_bounds__(25)` with no min-blocks. Only `block_25` shipped.

### Static resource usage (`-Rpass-analysis=kernel-resource-usage`, `-O3`, `gfx942`)

| Kernel | VGPR | SGPR | LDS/block | Scratch/spill | Occupancy |
|---|---|---|---|---|---|
| `Mass3DPA<25>` (baseline) | 59 | 24 | 2176 B | 0 | 8 waves/SIMD |
| `RAJA_HIP` (`RAJA::launch`) | 59 | 24 | 2176 B | 0 | 8 |
| `Mass3DPA_mepb<25,2>` | 69 | — | ~4.3 KB | 0 | 4 |
| `Mass3DPA_mepb<25,4>` | 69 | — | ~8.7 KB | 0 | 4 |
| `Mass3DPA_mepb<25,8>` | 69 | — | ~17.4 KB | 0 | 3 |

Note the occupancy accounting: baseline = 8 waves/SIMD × **25** active lanes; `mepb2` = 4 waves/SIMD ×
**50** active lanes (2 elements/wave). Both keep ~8 elements/SIMD resident, but MEPB does the same work
in **half the wave-issue slots** (78 % vs 39 % lane fill) — that is the speedup mechanism.

### Why it is latency- and lane-fill-bound

`rocprofv3` (factor 1024, `Mass3DPA` kernel, 150 dispatches):

| Signal | Value | Reading |
|---|---|---|
| `VALUBusy` | 19.9 % | SIMDs idle ~80 % → not compute-bound |
| `SALUBusy` | 3.3 % | modest address/index math |
| `MemUnitStalled` | 0.04 % | no memory-issue stall |
| Occupancy (static) | 8 | resource occupancy already maxed |
| Lane fill | **39 %** (25/64) | half-empty wavefronts → wasted issue slots |

With 0 spill, occupancy already 8, no memory stall, and the 8-phase serial LDS write→read dependency
chain on a single under-filled wave, the limiters are (1) exposed LDS latency and (2) the 39 % lane
fill. MEPB attacks both.

> Note: `LDSBankConflict`/`MemUnitBusy` counters were dropped by the multi-pass scheduler on this
> `rocprofv3` build (as on the other tier-2 kernels); the classification rests on VALUBusy/MemUnitStalled,
> the static profile, the 25/64 lane fill, and the measured ~1.5× response to wave-packing.

---

## What was tried

### ✅ Multi-Element-Per-Block (MEPB) packing — KEPT (the win)

New additive kernel `Mass3DPA_mepb<block_size, G>` launched with `blockDim = (Q1D, Q1D, G)`,
`gridDim = ceil(NE/G)`:

```cpp
const Index_type g  = threadIdx.z;                       // which element-plane
const bool active   = (blockIdx.x * G + g) < NE;
const Index_type e  = active ? (blockIdx.x * G + g) : 0;  // tail clamps to elem 0
__shared__ Real_type s_sDQ[G][Q1D*D1D], s_sm0[G][MDQ^3], s_sm1[G][MDQ^3];
Real_type *sDQ = s_sDQ[g], *sm0 = s_sm0[g], *sm1 = s_sm1[g];  // private per element
// ... identical 8 phases (MASS3DPA_1..8) ...
if (active) { MASS3DPA_9 }   // guard only the final global Y write
```

- Each element-plane is **fully independent** (private LDS slice), so the per-element math and
  accumulation order are unchanged → **bit-identical**.
- The 7 `__syncthreads()` are retained to order the aliased `sm0`/`sm1` reuse across phases for `G`
  that span >1 wave; tail planes still reach every barrier (they only skip the final store) → **no
  barrier divergence**.
- Registered as additive Base tunings `mepb2_25`, `mepb4_25`, `mepb8_25`; baseline `block_25` and the
  whole `RAJA_HIP` path are untouched.

**Result:** ~**1.5–1.6×** at both sizes. `mepb4` is best at factor 1024 (1.57×), `mepb2` best at factor
16384 (1.55×); `mepb8` regresses slightly (LDS-limited, occupancy 3). The auto-tuner picks the best per
size.

### ◻︎ Levers evaluated / not pursued
- **Block-size sweep:** N/A — block extent is fixed at `Q1D×Q1D=25` by the `(qx,qy)` thread mapping
  (z is in registers). MEPB is the way to add threads.
- **`__launch_bounds__` min-blocks (the INTSC_HEXHEX win):** N/A — baseline has no min-blocks, no spill,
  occupancy already 8.
- **`USE_RAJAPERF_UNROLL`:** the `RAJAPERF_UNROLL` hints already wrap every inner loop; the trip counts
  (4/5) are tiny and compiler-unrolled at `-O3`. Toggling the suite's macro is global, not a HIP-only
  additive tuning; not pursued.
- **`G≥8`:** past the sweet spot (LDS pressure drops occupancy to 3).

---

## Size sweep (Average / Minimum seconds; best per size in bold, all bit-identical)

| factor | block_25 (Avg/Min) | mepb2 (Avg/Min) | mepb4 (Avg/Min) | mepb8 (Avg/Min) | best |
|---|---|---|---|---|---|
| 1024  | 0.002527 / 0.002497 | 0.001732 / 0.001715 | **0.001607 / 0.001593** | 0.001678 / 0.001662 | mepb4 (1.57×) |
| 16384 | 0.040016 / 0.039909 | **0.025828 / 0.025727** | 0.025910 / 0.025782 | 0.027502 / 0.027445 | mepb2 (1.55×) |

Checksums identical across all tunings: `647587861348.05120730` @1024,
`10361405496523.257859` @16384 (all `PASSED`).

---

## Recommendation

Ship the MEPB tunings (`mepb2`/`mepb4` as the sweet spot). This is a clean, **additive, HIP-only,
bit-identical ~1.5–1.6× speedup** that fixes the kernel's core inefficiency — `Q1D×Q1D=25`-thread
blocks running at 39 % wavefront lane fill — by packing independent elements to 78 % fill while keeping
each element's math and accumulation order intact. The baseline and RAJA paths are preserved for
reference. This is the largest tier-2 win after INTSC_HEXHEX, and unlike the `MASS3DPA_ATOMIC` sibling
(latency-only, ~1.5 %) the gain here is large because the non-atomic kernel was lane-starved.

### Reproduce
```
# build
cmake --build build_lc_toss4-amdclang-6.4.1-gfx942 --parallel 48
# measure (helper) — Base (block_25 + mepb2/4/8) and RAJA_HIP
myjob=<jobid> bash scripts/mass3dpa_bench.sh final 1024 16384
# static resources
#   recompile MASS3DPA-Hip.cpp with -Rpass-analysis=kernel-resource-usage
# profile
#   rocprofv3 -i 'pmc: VALUBusy MemUnitStalled SALUBusy' ...
```
