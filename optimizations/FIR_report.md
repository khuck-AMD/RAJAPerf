---
date: 2026-06-22
hardware: MI300A (gfx942), ROCm/amdclang 6.4.1, -O3
codebase: RAJAPerf
kernel: Apps_FIR
domain: signal processing (16-tap FIR / 1-D convolution)
bottleneck_class: [l1_load_throughput_bound, register_reuse]
playbooks_applied: [53, 55, 7]
result: win
speedup: 1.56-1.63
checksum: bit-exact (ConsistentPerVariantTuning)
upstream_status: not_submitted
tags: [register_strip, window_reuse, 1d_convolution, l1_bound]
---

# FIR — register-strip window reuse

## TL;DR
FIR is a 16-tap 1-D convolution: `out[i] = Σ_{j=0..15} coeff[j]*in[i+j]`, with
`coeff` already in `__constant__` memory. Each thread issues **16 overlapping
loads of `in`** per output; adjacent threads' windows overlap 15/16. The window
is tiny and L1-resident, so DRAM traffic is only ~2N (measured ~1.2 TB/s, far
below the ~5.3 TB/s peak) — the kernel is **L1-load-throughput bound**, not
DRAM-bound. A **register-strip** kernel where each thread produces `STRIP`
consecutive outputs and loads the shared window once into registers cuts global
loads from `16·STRIP` to `STRIP+15`. **STRIP=2** gives **1.56× @ 1M** and
**1.63× @ 8M**, **bit-identical**. STRIP=4 over-reduces parallelism and loses to
STRIP=2 (same shape as the VOL3D strip). Added additively (Base_HIP, constant-
memory path); block_* and RAJA tunings preserved; CUDA/SYCL/OpenMP untouched.

## 1. Hypothesis
- Plain block-size widening was flat (best `block_128`, only ~1.05× over the
  shipped `block_256` at both sizes) → not a launch/occupancy problem.
- Roofline check: traffic/rep ≈ read `in` (≈N) + write `out` (N) = 2N doubles =
  16 B/elem (window is L1-cached). At 8M, `block_256` min 0.017463 s / 160 reps =
  109 µs/rep → 8e6·16 B / 109 µs ≈ **1.2 TB/s** effective DRAM; FP rate
  32 FLOP·8e6 / 109 µs ≈ 2.3 TFLOPS. Both far below peak → the binding resource
  is **L1 load throughput** (16 loads/output ≈ 16× the DRAM bytes).
- Lever (Playbook 53, applied in the *L1-bound* direction): carry the shared
  input window in registers across `STRIP` outputs to cut redundant L1 loads.

## 2. Baseline (block sweep, Minimum of 10 passes, sec)
| size | block_64 | block_128 | block_256 (shipped) | block_512 | block_1024 |
|---|---|---|---|---|---|
| 1,000,000 | 0.002337 | 0.002281 | 0.002369 | 0.002471 | 0.002393 |
| 8,000,000 | 0.016988 | 0.016710 | 0.017627 | 0.017577 | 0.017691 |

Block size is flat (~1.05× spread); `block_128` marginally best. Shipped compiles
only `block_256`. ChecksumConsistency = ConsistentPerVariantTuning → bit-exact.

## 3. Change
**Files**: `src/apps/FIR.hpp`, `src/apps/FIR-Hip.cpp` (HIP only).
- `runHipVariantImpl<block_size>` → `runHipVariantImpl<block_size, tune_idx>`.
- New `__global__ fir_strip<block_size, STRIP>`: loads `STRIP+15` window values
  into registers (with a tail guard against `in`'s `iend+15` length), then
  computes `STRIP` outputs reusing the window; `coeff` from `__constant__`.
- Manual `defineHipVariantTunings()` registers `block_*` (all sizes, Base+RAJA),
  plus `strip2_*`/`strip4_*` (Base, constant-memory path only).
- Widened `gpu_block_sizes_type` to `integer::list_type<64,128,256,512,1024>`
  (default stays 256; revert one line for upstream parity).

Loads per output: baseline 16; strip2 = 17/2 = **8.5** (1.88× fewer); strip4 =
19/4 = **4.75** (3.4× fewer) — but strip4's larger register window and 4× fewer
threads cut parallelism below the latency-hiding threshold.

## 4. Result (Minimum of 10 passes, sec)
| size | shipped block_256 | best block_* | best strip | speedup vs shipped | best tuning |
|---|---|---|---|---|---|
| 1,000,000 | 0.002362 | 0.002270 (b128) | 0.001513 | **1.56×** | `strip2_64` |
| 8,000,000 | 0.017463 | 0.016737 (b128) | 0.010702 | **1.63×** | `strip2_256` |

- **STRIP=2 is the sweet spot** at both sizes; STRIP=4 is worse than STRIP=2
  everywhere (1M: ~0.0019–0.0023; 8M: ~0.0158–0.0163) — over-reduced parallelism
  / higher register pressure, mirroring the VOL3D STRIP=4 regression.
- Best strip block size is size-dependent (small block at 1M, 256 at 8M), so the
  widened list matters for the strip too.

## 5. Validation
- **Bit-exact**: all 20 tunings PASSED at both sizes with a single distinct
  checksum value (`1606185.9025064281462` @1M, `12860393.740156136575` @8M).
  The strip preserves the exact per-output term order; the tail guard only zeroes
  window slots that feed no valid output. Bar (bit-identical) met.

## 6. Notes / caveats
- HIP-only, additive. Strip tunings live under `USE_HIP_CONSTANT_MEMORY` (the
  shipped default); the global-memory coeff path keeps only `block_*`.
- This is the **counterpoint to Playbook 53's VOL3D finding**: there, LDS/register
  reuse of contiguous-axis data *lost* because the reuse was already an L2/DRAM
  hit. Here the reuse is an *L1* hit and the kernel is *L1-load-bound*, so cutting
  load *count* (not DRAM bytes) is the win. Decide by measuring achieved DRAM BW
  vs peak: low BW + low FLOPS + flat block size ⇒ suspect L1-load-bound ⇒ strip.

## 7. Artifacts
- Bench helper: `scripts/fir_bench.sh`
- Block sweep: `amdclang-6.4.1-gfx942/fir-blocksweep/`
- Strip run: `amdclang-6.4.1-gfx942/fir-strip/`
