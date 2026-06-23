---
date: 2026-06-22
hardware: MI300A (gfx942), ROCm/amdclang 6.4.1, -O3
codebase: RAJAPerf
kernel: Apps_PRESSURE
domain: CFD / hydro EOS (LULESH-derived)
bottleneck_class: [bandwidth_bound, launch_bound, kernel_fusion]
playbooks_applied: [9, 55, 56]
result: win
speedup: 1.78-1.91
checksum: bit-exact (ConsistentPerVariantTuning)
upstream_status: not_submitted
tags: [kernel_fusion, intermediate_elimination, block_size]
---

# PRESSURE — kernel fusion (BODY1+BODY2)

## TL;DR
PRESSURE runs two streaming kernels per rep: `pressurecalc1` writes the EOS
scratch array `bvc[i] = cls*(compression[i]+1)`, then `pressurecalc2` reads it
back to form `p_new[i] = bvc[i]*e_old[i]` plus three clamps. `bvc` is produced
and consumed at the *same index*, so it never needs to leave the chip. Fusing the
two kernels into one — holding `bvc[i]` in a register and dropping its HBM
write+read — cuts memory traffic from **6N → 4N** and halves the launch count.
Measured **1.91× @ 1M** (best `fused_512`) and **1.78× @ 8M** (best `fused_256`),
**bit-identical** `p_new` checksum for both Base_HIP and RAJA_HIP. Added
additively; original two-kernel tunings preserved. CUDA/SYCL/OpenMP untouched.

## 1. Hypothesis
- Two back-to-back element-wise streaming kernels with a producer→consumer
  scratch array (`bvc`) is the canonical fusion candidate (Playbook 9; same shape
  as the Tier-1 ENERGY fusion that gave 2.68×).
- `bvc[i]` depends only on `compression[i]`; `p_new[i]` depends only on
  `bvc[i]`, `e_old[i]`, `vnewc[i]` — all at the **same i**. Fusion is therefore a
  trivial register hand-off, bit-identical, and removes both the `bvc` round-trip
  and one kernel launch per rep.
- The checksum validates **only `p_new`**, so the fused kernel does not need to
  materialize `bvc` at all.

## 2. Baseline (block_256, shipped)
| size | Base_HIP (Avg / Min) | RAJA_HIP (Avg / Min) |
|---|---|---|
| 1,000,000 | 0.012051 / 0.012036 | 0.012425 / 0.012392 |
| 8,000,000 | 0.081256 / 0.080732 | 0.081675 / 0.080857 |

`--gpu_block_size` was silently ignored at baseline (only `block_256` compiles
from `make_gpu_block_size_list_type<256>` — Playbook 55).

Traffic model (from `PRESSURE::setSize`, doubles):
- calc1: read `compression` (N) + write `bvc` (N) = 2N
- calc2: read `bvc`,`e_old`,`vnewc` (3N) + write `p_new` (N) = 4N
- **baseline total = 6N**, two launches/rep.

## 3. Change
**Files**: `src/apps/PRESSURE.hpp`, `src/apps/PRESSURE-Hip.cpp` (HIP only).
- `runHipVariantImpl<block_size>` → `runHipVariantImpl<block_size, tune_idx>`.
- New `__global__ pressure_fused<block_size>` (Base) and a fused single
  `RAJA::forall` (RAJA) computing `bvc_i` in a register.
- Replaced `RAJAPERF_GPU_BLOCK_SIZE_TUNING_DEFINE_BOILERPLATE` with a manual
  `defineHipVariantTunings()` registering `block_*` (tune 0) and `fused_*`
  (tune 1) for every block size.
- Widened `gpu_block_sizes_type` to `integer::list_type<64,128,256,512,1024>`
  (default stays 256; revert one line for upstream parity).

Fused traffic = read `compression`,`e_old`,`vnewc` (3N) + write `p_new` (N) =
**4N**, one launch/rep. Ideal traffic ratio 6N/4N = **1.5×**; the measured
1.78–1.91× exceeds it because the second launch (700/rep) and the `bvc` cache
footprint are also eliminated (launch overhead is a larger fraction at 1M, hence
the higher 1.91×).

## 4. Result (Minimum of 10 passes, sec)
| size | shipped block_256 | best fused | speedup | best fused tuning |
|---|---|---|---|---|
| 1,000,000 | 0.012045 | 0.006295 | **1.91×** | `fused_512` |
| 8,000,000 | 0.080512 | 0.045265 | **1.78×** | `fused_256` |

Fused block-size sensitivity is mild (1M: 512≈1024≈256 within ~2%; 8M: 256 best,
512 within ~1%). Base_HIP and RAJA_HIP fused variants match to <1% (flat
data-parallel forall — Playbook 56, no abstraction tax).

Worst tuning (cliff): `block_64` two-kernel = 0.0142 (1M) / 0.109 (8M), ~1.18×/
1.35× slower than `block_256` — widened list lets the auto-tuner avoid it.

## 5. Validation
- **Bit-exact**: `p_new` checksum identical to baseline for all 20 tunings at both
  sizes (`97909.139016534247133` @1M, `783298.77889888279719` @8M; reported diff
  0.0). Bar = bit-identical (ConsistentPerVariantTuning) — met.
- No other variant touched; CUDA/SYCL/OpenMP/Seq paths unchanged.

## 6. Risks & caveats
- The fused kernel does **not** write `bvc`. Correct here because `bvc` is a
  per-rep scratch intermediate and only `p_new` is checksummed; if a future
  consumer needs `bvc` materialized, add a `bvc[i]=bvc_i` store (re-adds the 1N
  write, still saves the 1N read + one launch).
- HIP-only, additive. Block-size list widening overrides build-time
  `RAJA_PERFSUITE_GPU_BLOCKSIZES`; revert the one `using` line if upstream parity
  matters.

## 7. Artifacts
- Bench helper: `scripts/pressure_bench.sh`
- Baseline run: `amdclang-6.4.1-gfx942/pressure-baseline/`
- Fused run: `amdclang-6.4.1-gfx942/pressure-fused/`
