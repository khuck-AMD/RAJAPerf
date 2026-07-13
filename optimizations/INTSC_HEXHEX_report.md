# INTSC_HEXHEX HIP Optimization Report (MI300A / gfx942)

**Target:** `Apps_INTSC_HEXHEX`, variants `Base_HIP`, `Lambda_HIP`, `RAJA_HIP`
**Hardware:** AMD Instinct MI300A (gfx942), `amdclang++` 6.4.1, `HSA_XNACK=1`
**Run config:** `--npasses 10 --warmup-perfrun-same`, timing = Average combiner, sized by `--size` (number of standard intersections, default `25^3 = 15625`)
**Source touched:** `src/apps/INTSC_HEXHEX-Hip.cpp` (Base-kernel `__launch_bounds__` min-blocks only; HIP-only, no body/numerics change); helper `scripts/hexhex_bench.sh` added

---

## TL;DR

`INTSC_HEXHEX` computes the **volume and moments of the intersection of two 24-faceted
hexahedra**. Each GPU thread evaluates one (donor-triangle, target-tet) contribution
(`cuda_intsc_tri_tet`: half-space polygon clipping over a linked list + polygon volume/moment
integration), 72 per subzone pair (`12 donor facets × 6 target tets`). Partial sums are reduced with
a `__shfl_xor` wave butterfly + shared-memory cross-warp reduction into per-block intermediates, then
a tiny second kernel (`fixup_vv_64to72`) recombines the `64`-thread blocks back to the `72`-per-pair
layout. The kernel-trace split shows the **main kernel is ~99.95 % of runtime**; the fixup kernel is
negligible.

The per-thread intersection is extremely **register-heavy** (large dynamically-indexed local arrays
`xa/ya/za/ha[9]`, `h2[10]`, plus the `next`/`next1` linked lists and the tet/triangle coordinate
arrays) and **always spills to scratch**. The kernel is therefore **scratch/spill-bound (register-
pressure-bound)**, *not* occupancy-bound: low VALU utilization (~1.4 %), and runtime responds ~2× to
the VGPR budget.

The one robust, validated, **bit-identical** win: the hand-written Base kernel shipped with
`__launch_bounds__(block_size, 3)`. Forcing **min-3-blocks/CU caps VGPRs at 168** and roughly
**doubles spill traffic** (5760 → 3051 B/lane). The `Lambda_HIP`/`RAJA_HIP` paths use the generic
forall wrappers (`__launch_bounds__(block_size)` / `(block_size, 1)`), get the full 256-VGPR budget,
and were already **~2× faster than Base**. Setting the Base kernel to **min-blocks = 1** closes the
gap:

| size (std intsc) | Base before `(.,3)` | Base after `(.,1)` | speedup | Lambda (ref) |
|---|---|---|---|---|
| 15625  | 0.146166 ms | **0.072783 ms** | **2.01×** | 0.066971 ms |
| 125000 | 1.157638 ms | **0.564948 ms** | **2.05×** | 0.526314 ms |

Checksums are **unchanged** (`186.347…` @15625, `1490.800…` @125000) — `__launch_bounds__` affects
only register allocation, not numerics. Base now matches Lambda within ~9 % (residual is forall-
wrapper/codegen difference, not a tuning lever).

---

## Kernel characterization

- **Iteration space:** `tri_per_std_intsc × n_std_intsc = 576 × n_std_intsc` threads, one per
  (donor-triangle, target-tet) contribution. Thread `ith` → `ipair = ith/72`,
  `dfacet = (ith/6)%12`, `ttet = ith%6`.
- **Per-thread compute (`cuda_intsc_tri_tet`):** build the affine tet frame (determinant, three cross
  products), transform the donor triangle, then **5× `clip_polygon_ge_0`** (data-dependent `while`
  loops walking a linked list, inserting crossover vertices) and **2× `cuda_hex_volpolyh_1poly`**
  (volume/moment integration). Heavy FP64, branchy, and dominated by **dynamically-indexed local
  arrays** that cannot live in registers.
- **Reduction:** `__syncthreads` → `__shfl_xor` butterfly (WAVE=64 → 6 steps × 8 accumulators) →
  per-warp slot in `__shared__ vv_reduce[16]` → cross-warp sum → write 8 doubles per block to
  `vv_int`.
- **`block_size` is structurally fixed at 64:** the lo/hi pair-straddle split
  (`pair_base_thr > blk_base`, because `tri_per_pair = 72 > 64`), the reduction layout
  (`len_vv_reduce`, `max_warps_per_block`), and the `fixup_vv_64to72` kernel all assume 64. A VOL3D/
  DEL_DOT-style **block-size sweep is therefore not applicable** here.
- **Three HIP variants:** `Base_HIP` (hand kernel + hand fixup), `Lambda_HIP` (`lambda_hip_forall`),
  `RAJA_HIP` (`RAJA::forall` with `hip_exec`). The body is identical; only the launch wrapper (and
  thus `__launch_bounds__`) differs.

### Static resource usage (`-Rpass-analysis=kernel-resource-usage`, `-O3`, `gfx942`)

Main kernel `intsc_hexhex_hip<64>` as a function of `__launch_bounds__` min-blocks:

| min-blocks | VGPR | Scratch (B/lane) | VGPR spill (B/lane) | Occupancy |
|---|---|---|---|---|
| 3 (shipped) | **168** (capped) | 4816 | **5760** | 3 |
| 2 | 256 | 4272 | — | — |
| **1 (chosen)** | **256** | **2672** | 3051 | 1 |
| 0 (compiler) | 256 | 2672 | 3051 | 1 |

For reference, the wrapper variants: `lambda_hip_forall<64>` (`__launch_bounds__(64)`) = 256 VGPR /
2704 scratch / 3051 spill / occ 1; `forallp_hip_kernel` (`(64,1)`) = 256 VGPR / 2912 / 3652 / occ 1.
The fixup kernel is trivial: 10 VGPR, 0 scratch, occ 8.

**Reading:** even at the best budget the kernel spills ~2672 B/lane — the spill is intrinsic to the
linked-list clipping (indexed local arrays). `min-blocks ≥ 2` only makes it worse; `min-blocks = 1`
(or 0) gives the full 256-VGPR budget and the lowest scratch.

### Why it is scratch/spill-bound (not compute / occupancy bound)

- **Runtime responds ~2× to the VGPR budget** (`(.,3)` → `(.,1)`), with *lower* occupancy (3 → 1) but
  *less* spill. This is the signature of a spill/scratch-latency-bound kernel: the limiter is the
  scratch (private/local-memory) load/store traffic, not how many waves are resident.
- **`rocprofv3` counters** (size 125000, main kernel): `VALUBusy ≈ 1.4 %` (SIMDs idle ~98 % — not
  compute-bound), `MemUnitStalled ≈ 0.20 %`, `SALUBusy ≈ 0.16 %`. Low VALU with no issue-stall is
  consistent with stalling on scratch-spill memory latency.
- **Kernel-trace split:** `intsc_hexhex_hip` is ~99.95 % of device time; `fixup_vv_64to72` is ~0.05 %.

> Note: `MemUnitBusy` (and `FetchSize`/`L2CacheHit`) were dropped by the multi-pass scheduler / flaky
> on this `rocprofv3` build, as on the other tier-2 kernels, so an exact achieved-bandwidth figure is
> not reported. The classification rests on the 2× runtime response to the register budget, the static
> spill profile, and VALUBusy/MemUnitStalled.

---

## What was tried

### ✅ Base-kernel `__launch_bounds__` min-blocks 3 → 1 — KEPT (the win)

```cpp
// before
template < Size_type block_size >
__launch_bounds__(block_size, 3)        // forces ≥3 blocks/CU → VGPR cap 168 → 2× spill
__global__ void intsc_hexhex_hip(...)

// after  (HIP-only; macro-overridable for sweeps)
#ifndef RAJAPERF_HEXHEX_MIN_BLOCKS
#define RAJAPERF_HEXHEX_MIN_BLOCKS 1     // full 256-VGPR budget, lowest scratch
#endif
template < Size_type block_size >
__launch_bounds__(block_size, RAJAPERF_HEXHEX_MIN_BLOCKS)
__global__ void intsc_hexhex_hip(...)
```

Effect: Base_HIP **2.01×/2.05×** faster (15625/125000), **bit-identical** checksums, now at parity
with the Lambda/RAJA wrapper variants. `min-blocks = 2` was rejected (256 VGPR but scratch rises to
4272 B/lane). This is purely an allocation hint — no body or numerics change.

### ◻︎ Reduce per-thread scratch spill in `cuda_intsc_tri_tet` — ANALYZED, NOT VIABLE (additively)

The ~2672 B/lane scratch is intrinsic: `clip_polygon_ge_0` walks a **linked list** (`next[j]`) over
**dynamically-indexed** local arrays (`xa/ya/za/ha[9]`, `h2[10]` aliased to the `int` `next`/`next1`
lists). Dynamic indexing forces these into scratch/local memory regardless of register budget.
Removing the spill would require replacing the linked-list clipping with a fixed-form (e.g.
Sutherland–Hodgman with statically-unrolled vertex slots) formulation — a substantial algorithmic
rewrite of the geometry core with real numerical risk against the bit-exact checksum bar. Not an
additive HIP-only tuning; deferred.

### ◻︎ GPU block-size sweep — NOT APPLICABLE

Unlike VOL3D/DEL_DOT_VEC_2D, `block_size` is hard-wired to 64 by the pair-straddle reduction and the
`fixup_vv_64to72` recombination. Changing it would break the reduction/fixup contract. No sweep.

### ◻︎ Divergence remap (INTSC_HEXRECT-style) — NOT APPLICABLE

The HEXRECT win was regrouping divergent work into uniform wavefronts. Here the per-thread
`(dfacet, ttet)` topology does diverge within a wave, but the wave/block reduction and the lo/hi pair-
straddle are tied to the **linear** thread→contribution mapping; remapping would break the reduction
and fixup. Not pursued (and the kernel is spill-bound, not branch-divergence-bound, so the expected
payoff is low).

---

## Size sweep (Average ms; bit-identical across variants/tunings)

| size (std intsc) | Base before | Base after | Lambda | RAJA | Base speedup |
|---|---|---|---|---|---|
| 15625  | 0.146166 | **0.072783** | 0.066971 | 0.083824 | **2.01×** |
| 125000 | 1.157638 | **0.564948** | 0.526314 | 0.655417 | **2.05×** |

Checksums identical pre/post and across all variants: `186.34716956074407304` @15625,
`1490.8004628234354800` @125000 (all `PASSED`).

---

## Recommendation

Keep the Base-kernel `min-blocks = 1` change. It is **clean, additive, HIP-only, and bit-identical**,
and recovers a genuine **~2× regression** the shipped `__launch_bounds__(block_size, 3)` hint was
causing on a register-heavy, spill-bound kernel — the largest single win among the tier-2 kernels so
far. The remaining headroom (the intrinsic ~2.7 KB/lane scratch spill) is gated behind an invasive
rewrite of the linked-list polygon-clipping core and is left as documented future work given the
bit-exact bar.

### Reproduce
```
# build
cmake --build build_lc_toss4-amdclang-6.4.1-gfx942 --parallel 48
# measure (helper) — runs Base/Lambda/RAJA at given sizes
myjob=<jobid> bash scripts/hexhex_bench.sh final 15625 125000
# static resources (sweep min-blocks)
#   recompile INTSC_HEXHEX-Hip.cpp with -Rpass-analysis=kernel-resource-usage
#   -DRAJAPERF_HEXHEX_MIN_BLOCKS={0,1,2,3}
# profile
#   rocprofv3 --kernel-trace ...                       (main vs fixup split)
#   rocprofv3 -i 'pmc: VALUBusy MemUnitStalled SALUBusy' ...
```

---

## ROCm 7.2.0 reanalysis (6.4.x VGPR-spill compiler bug fixed)

**Context.** The original analysis above was done with `amdclang++` 6.4.1, whose
code generator had a defect that produced thousands of bytes/lane of VGPR spill on
this register-heavy kernel. That defect is fixed in the ROCm 7.2.x compiler. This
section reanalyzes `INTSC_HEXHEX` with `amdclang++` 7.2.0
(`build_lc_toss4-amdclang-7.2.0-gfx942`, gfx942); `--npasses 10
--warmup-perfrun-same`.

### Static resource usage (`-Rpass-analysis=kernel-resource-usage`, 7.2.0)

`intsc_hexhex_hip<64>` is **identical for `__launch_bounds__` min-blocks = 3, 2, and 1**:

| compiler / min-blocks | VGPR | Scratch (B/lane) | VGPR spill (B/lane) | Occupancy |
|---|---|---|---|---|
| 6.4.1, min-blocks 3 (upstream) | 168 (capped) | 4816 | **5760** | 3 |
| 6.4.1, min-blocks 1 (the 6.4.x win) | 256 | 2672 | 3051 | 1 |
| **7.2.0, min-blocks 3 / 2 / 1 (all identical)** | **150** | **112** | **0** | **3** |

Under 7.2.0 the kernel spills **nothing** (0 B/lane, down from 5760 at the upstream
`(.,3)` under 6.4.1), uses only 150 VGPR, and reaches occupancy 3 — and the
min-blocks hint no longer changes the allocation at all. The `lambda_hip_forall<64>`
wrapper is the same shape: 152 VGPR / 112 scratch / occ 3 / 0 spill.

### Runtime (Average ms; bit-identical checksums throughout)

Checksums `186.34716956074407304` @15625 and `1490.8004628234354800` @125000 — all
`PASSED`, matching the 6.4.1 values.

| size (std intsc) | Base mb=1 | Base mb=3 | Lambda mb=1 | RAJA mb=1 | (ref) 6.4.1 Base mb=1 |
|---|---|---|---|---|---|
| 15625  | 0.002565 | 0.002568 | 0.002554 | 0.002565 | 0.072783 |
| 125000 | 0.021249 | 0.021268 | 0.021180 | 0.021210 | 0.564948 |

### Findings

- **The 6.4.x spill bug is confirmed fixed in 7.2.0:** 0 VGPR spill and 112 B/lane
  scratch, versus 5760 B/lane spill under the upstream `(.,3)` on 6.4.1. Overall the
  kernel is ~**28× faster** on 7.2.0 than on 6.4.1 (0.0728 → 0.00257 ms @15625;
  0.565 → 0.0212 ms @125000).
- **`__launch_bounds__` min-blocks is now a no-op:** min-blocks 3, 2, and 1 give
  identical codegen (VGPR/scratch/spill/occupancy) and identical runtime (within
  run-to-run noise). The ~2× Base-vs-Lambda regression that the min-blocks = 1
  change cured under 6.4.1 **no longer exists** — Base, Lambda, and RAJA are all
  within ~0.5 % of each other on 7.2.0.

### Decision: keep `RAJAPERF_HEXHEX_MIN_BLOCKS = 1` (no source change)

The min-blocks = 1 setting is **neutral** under 7.2.0 (provably identical codegen and
runtime to upstream `(.,3)`) and **still guards** the ~2× / large regression on ROCm
6.4.x, which remains installed/usable on this system. Keeping it costs nothing on the
fixed compiler and protects the older one, so the change is retained as-is. No further
HIP-only tuning is available; the previously documented intrinsic scratch from the
linked-list clipping is no longer a limiter on 7.2.0 (the spill was a compiler defect,
not an algorithmic floor).

### Divergence re-analysis (7.2.0): is a work sort viable?

With the spill bug gone, `rocprofv3` on the timed `intsc_hexhex_hip<64>` dispatch
(grid 72 M, size 125000) shows the kernel is now **compute-active but heavily
divergent**:

| VALUUtilization | VALUBusy | MemUnitStalled |
|---|---|---|
| **40.7 %** | **64.2 %** | ~0.35 % |

`VALUBusy` ≈ 64 % (real vector work, no longer spill-stalled) but only ~41 % of
lanes are active per wave ⇒ ~59 % of vector throughput is lost to **branch
divergence** in the linked-list polygon clipping (`cuda_intsc_tri_tet`'s
`while` loops, whose trip counts vary per `(dfacet, ttet)`).

**Why an additive work sort is *not viable* here** (unlike HEXRECT):

- The thread→work mapping is **hard-bound to the reduction**. From
  `INTSC_HEXHEX_BODY.hpp`: `ith → ipair = ith/72`, `dfacet = (ith/6)%12`,
  `ttet = ith%6`; the 72 `(dfacet,ttet)` contributions of a pair are summed by a
  `__shfl_xor` butterfly, a lo/hi split for pairs that straddle a block boundary
  (`pair_base_thr > blk_base`), and the `fixup_vv_64to72` kernel. Any
  **thread-level permutation breaks the reduction.**
- The divergence is **intra-pair, not inter-pair**. A 64-thread wavefront covers
  ~one pair's 72 contributions; the cost spread comes from the different
  facet/tet geometry *within that pair*. Sorting whole **pairs** only reorders
  which pair lands in which wavefront — each wavefront still processes the same
  intra-pair spread, so per-wave `VALUUtilization` is unchanged. (The test mesh
  is also highly regular, so inter-pair cost variation — the only thing a pair
  sort could touch — is minimal.)
- The only general lever would be to **decouple** the per-`(facet,tet)` clip
  compute from the per-pair reduction: compute all 72 M contributions in a
  cost-sorted order, scatter each to scratch keyed by original
  `(pair,facet,tet)`, then reduce per pair in a second kernel. That is a large
  rewrite with a multi-GB scratch footprint at default size — **recorded as
  future work, not implemented.**

**Decision:** no work-sort tuning is added to HEXHEX. It is documented as
**analyzed / not-viable** for an additive divergence sort; the reduction contract
makes the feasible (whole-pair) reorder a no-op for intra-wave divergence.
