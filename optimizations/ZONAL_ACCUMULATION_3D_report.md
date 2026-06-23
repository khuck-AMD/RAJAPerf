---
date: 2026-06-22
hardware: MI300A (gfx942), ROCm/amdclang 6.4.1, -O3
codebase: RAJAPerf
kernel: Apps_ZONAL_ACCUMULATION_3D
domain: CFD / structured-mesh hydro (zone volume from 8 corner nodes)
bottleneck_class: [bandwidth_bound, latency_bound]
playbooks_applied: [3, 55, 60]
result: win (modest) + cliff-avoidance
speedup: 1.18 (1M) / 1.04 (8M)
checksum: bit-exact (ConsistentPerVariantTuning)
upstream_status: not_submitted
tags: [block_size, gather, structured_mesh]
---

# ZONAL_ACCUMULATION_3D — block-size widening

## TL;DR
ZONAL_ACCUMULATION_3D computes `vol[i] = 0.125*(x0..x7[i])` for each real zone —
an indirection-listed **gather** of 8 corner-node values (8 offset views of one
`x` array via `NDPTRSET`) into a unique `vol[i]` write. It is a single,
already-atomic-free, bandwidth/latency-bound kernel; the only additive HIP lever
is block size. Widening the compiled list `{64,128,256,512,1024}` (default stays
256) gives **1.18× @ 1M** (`block_128`) and **1.04× @ 8M** (`block_512`),
**bit-exact**, and lets the auto-tuner avoid the **`block_64` cliff** (1.47×
slower than 256 at 8M). No structural lever applies (see §6). Verified
near-optimal default; ship the widened list.

## 1. Hypothesis
- Single element-wise gather over a `real_zones` indirection: 8 reads of `x`
  (heavy cache reuse — consecutive zones share 4 of 8 nodes) + 1 `vol` write.
  Expected bandwidth/latency-bound at max occupancy, like MATVEC_3D_STENCIL /
  DEL_DOT / VOL3D.
- No producer→consumer scratch (no fusion target) and no atomics (each zone owns
  its `vol[i]` — already the gather form of NODAL_ACCUMULATION_3D). So the
  additive ceiling is block-size tuning + cliff avoidance (Playbook 60).

## 2. Baseline
Shipped compiles only `block_256` (`make_gpu_block_size_list_type<256>`). It is
the `block_256` column below. Default size 100³ = 1e6 real zones, 100 reps.
ChecksumConsistency = ConsistentPerVariantTuning → bar is **bit-identical**.

## 3. Change
**File**: `src/apps/ZONAL_ACCUMULATION_3D.hpp` (HIP only) — widened
`gpu_block_sizes_type` to `integer::list_type<64,128,256,512,1024>` (default
stays 256). No kernel/body change; the existing boilerplate sweeps the list.
Revert the one `using` line for upstream parity. CUDA/SYCL/OpenMP untouched.

## 4. Result (Minimum of 10 passes, sec)
| size | block_64 | block_128 | block_256 (shipped) | block_512 | block_1024 | best | speedup |
|---|---|---|---|---|---|---|---|
| 1,000,000 | 0.001229 | **0.001007** | 0.001192 | 0.001103 | 0.001107 | block_128 | **1.18×** |
| 8,000,000 | 0.010460 | 0.008424 | 0.007131 | **0.006859** | 0.007373 | block_512 | **1.04×** |

- Best block size is **problem-size dependent** (128 small, 512 large) — the
  shipped 256 is good but optimal at neither end. Matches the cross-kernel
  block-size lesson.
- **Cliff**: `block_64` = 0.010460 @ 8M = **1.47×** slower than `block_256`; the
  widened list lets the tuner avoid it. (At 1M the spread is mild, ~1.2× worst/
  best.)
- Base_HIP and RAJA_HIP are identical to <1% at every block size (flat
  `forall`/TypedListSegment — no abstraction tax, Playbook 56).

## 5. Validation
- **Bit-exact**: `vol` checksum identical across all 10 tunings at both sizes
  (`999992.06485793787670` @1M, `7999975.0455941845030` @8M; diff 0.0). Bar met.

## 6. Levers ruled out (why this is the ceiling)
- **Fusion (Playbook 9):** N/A — single kernel, no producer→consumer scratch.
- **Scatter→gather / atomic elimination (Playbook 51):** N/A — already a gather;
  each zone writes a unique `vol[i]`, no atomics in the baseline.
- **Register-strip neighbor reuse (Playbook 53):** blocked by the `real_zones`
  indirection — consecutive `ii` do not map to contiguous zone indices, so the
  "+1 face carried in registers" trick of VOL3D is not expressible here
  (Playbook 54). The contiguous-axis reuse that does exist is already captured by
  L1/L2 (8 reads/zone, 4 shared with the neighbor).
- **Occupancy (Playbook 3):** the size-dependent optimum (more, smaller blocks
  win at 1M; fewer, larger blocks win at 8M) is the signature of a latency/
  grid-overhead trade, not a register/occupancy ceiling — no occupancy rewrite
  warranted.

## 7. Artifacts
- Bench helper: `scripts/zonal3d_bench.sh`
- Run: `amdclang-6.4.1-gfx942/zonal3d-blocksweep/`
