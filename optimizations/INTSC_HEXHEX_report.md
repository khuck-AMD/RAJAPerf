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
