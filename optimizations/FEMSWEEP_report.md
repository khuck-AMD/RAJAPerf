# FEMSWEEP HIP Performance Investigation Report

**Platform:** AMD MI300A (gfx942), amdclang 7.14.0  
**Build:** `build_lc_toss4-amdclang-7.14.0-gfx942`  
**Benchmark:** `Apps_FEMSWEEP`, factor 16384, **recommended tuning `block_32`**, npasses=3  
**Source:** `src/apps/FEMSWEEP-Hip.cpp`, `src/apps/FEMSWEEP.hpp`

> **Note (cross-compiler):** Sections 1–7 describe the original investigation on
> **amdclang 7.14.0**. The optimizations were later re-applied and re-benchmarked
> on **amdclang 6.4.1** (`build_lc_toss4-amdclang-6.4.1-gfx942`); the results do
> **not** transfer cleanly to that toolchain. See **§8 — amdclang 6.4.1
> cross-compiler validation** for the full data and revised guidance.

---

## 1. Problem Statement

On gfx942 with amdclang 7.14.0, the raw HIP kernel (`Base_HIP`) was consistently **6–12% slower** than the RAJA-wrapped variant (`RAJA_HIP`) across a problem-size sweep. At factor 16384 the gap was ~11%:

| Variant   | Time/rep | Bandwidth | GFLOPS |
|-----------|----------|-----------|--------|
| Base_HIP  | 5.43 ms  | 179 GiB/s | 916    |
| RAJA_HIP  | 4.84 ms  | 201 GiB/s | 1028   |

Both variants passed checksum validation. The goal was to understand the gap and improve `Base_HIP` without changing numerical results.

---

## 2. Analysis Performed

### 2.1 Assembly comparison

Full-device assembly for `FEMSweep3D<64>` (Base) vs the RAJA launch wrapper kernel showed the same algorithm but **different instruction scheduling** in the per-element hot path (8×8 `Adat`/`Bdat` gather + face updates + 8×8 LU solve):

| Metric                         | Base_HIP | RAJA_HIP |
|--------------------------------|----------|----------|
| Static code size               | ~9.4 KB  | ~18.9 KB |
| VGPRs (compiler report)        | 216      | 256      |
| Max `vmcnt` at `s_waitcnt`     | **12**   | **32**   |
| Avg `vmcnt` at `s_waitcnt`     | **2.7**  | **5.5**  |
| `global_load` ops (hot region)   | ~90      | ~190     |

**Base_HIP** used a conservative load–wait–compute pattern (drain after ~2 outstanding loads). **RAJA_HIP** issued long bursts of `global_load` before draining (`vmcnt` up to ~32), overlapping memory latency with VALU work.

The structural difference in source was the inner element loop:

- **Base (original):** stride loop `for (k = threadIdx.x; k < nehp; k += block_size)`
- **RAJA:** counted loop via `RAJA::loop<inner_x>(ctx, RangeSegment(0, nehp), …)`

RAJA’s nested launch/lambda structure gave the compiler a **predictable trip-count loop** with cleaner live ranges, enabling deeper memory software pipelining on this memory-bound kernel.

### 2.2 rocprofv3 profiling (post fix #1, Base kernel)

Hardware counters on gfx942 (one PMC at a time; multi-PMC + kernel-trace together failed on this system):

| Metric              | Pre-fix Base | Post-fix Base |
|---------------------|--------------|---------------|
| Kernel duration     | ~5.41 ms     | ~4.70 ms (−15%) |
| FetchSize           | ~8.10 M      | ~8.82 M (+8.9%) |
| VALUUtilization     | ~70.94%      | ~70.98% (flat) |
| WriteSize           | ~359 K       | ~359 K (unchanged) |

**Interpretation:** The win did **not** come from fewer bytes fetched, higher VALU utilization, or different launch geometry. Effective fetch rate (FetchSize / duration) rose ~25%. The kernel became **more efficient at hiding memory latency**—better overlap of global loads with compute—not from doing less work.

Kernel trace (`rocprofv3`) confirmed the same ordering pre-fix: RAJA launch kernel ~4.82 ms vs Base ~5.35 ms.

### 2.3 Experiments that did not help

The following were implemented, measured, and **reverted** (no meaningful wall-time gain):

| Experiment | Description | Result |
|------------|-------------|--------|
| Fix #2 | Split macro into gather / compute phases | ~0% vs fix #1 alone |
| Fix #3 | `#pragma clang loop` hints on gather and chunk loops | No gain; several hints invalid on HIP device in amdclang 7.14 |
| Fix #5 | `-mllvm -amdgpu-schedule-metric-bias=0` on `FEMSWEEP-Hip.cpp` | No gain; `-amdgpu-schedule-region=linear` not supported |

---

## 3. Changes Implemented (kept in tree)

### Fix #1 — Counted-chunk inner loop (Base_HIP and RAJA_HIP)

File: `src/apps/FEMSWEEP-Hip.cpp`

Replaced the stride loop with an explicit chunk loop (same pattern RAJA’s compiler saw):

```cpp
const Index_type nchunks = (nehp + block_size - 1) / block_size;
for (Index_type chunk = 0; chunk < nchunks; ++chunk) {
  const Index_type k = chunk * block_size + threadIdx.x;
  if (k < nehp) {
    FEMSWEEP_KERNEL_HYPERPLANE_ELEMENT;
  }
}
```

Replaced `RAJA::loop<inner_x>(ctx, RangeSegment(0, nehp), …)` with the identical chunk/`threadIdx.x` pattern inside the RAJA launch lambda, keeping outer `(a, g)` loops and `ctx.teamSync()` per hyperplane.

### Opt A — Prefer `block_32` tuning (HIP)

File: `src/apps/FEMSWEEP.hpp`

```cpp
using gpu_block_sizes_type = camp::list<camp::num<32>, camp::num<64>>;
```

Block size is a template parameter on `FEMSweep3D<block_size>` and the RAJA launch policy. It does not change the static hot-loop assembly, but changes launch geometry (workgroup size 32 vs 64) and the runtime chunk trip count `⌈nehp / block_size⌉`. See §5.2.

### Opt C — Prefetch indirect `Xdat` in face loops

File: `src/apps/FEMSWEEP.hpp` (face contribution macro)

Gather four indirect `Xdat` values into a stack array before the `Fdat` inner product:

```cpp
Real_type x_face[FDS];
for (Index_type i = 0; i < FDS; ++i) {
  const Index_type ffi = f * FDS + i;
  const Index_type dis = s == 0 ? idx2[ffi] : idx1[ffi];
  x_face[i] = Xdat[dis + g * ND * ne + a * ng * ND * ne];
}
Real_type F = 0.0;
for (Index_type i = 0; i < FDS; i++) {
  F += Ffactor * Fdat[...] * x_face[i];
}
```

See §5.3. No changes from the reverted experiments (fix #2, fix #3, fix #5) remain in the tree.

---

## 4. Performance Results

Benchmark: factor 16384, npasses=3, checksums **PASSED** throughout.

### 4.1 Counted-chunk loop (fix #1 + exp 1, `block_64`)

| Stage | Base_HIP | RAJA_HIP | Notes |
|-------|----------|----------|-------|
| **Original** | 5.43 ms (179 GiB/s) | 4.84 ms (201 GiB/s) | Base ~11% slower |
| **After fix #1** | **4.70 ms** (207 GiB/s) | 4.94 ms (197 GiB/s) | Base ~13.5% faster vs original; now ~5% ahead of RAJA |
| **After exp 1** | 4.72 ms (206 GiB/s) | **4.76 ms** (204 GiB/s) | Variants within run noise (~1%) |

- **Base_HIP:** 5.43 ms → 4.70 ms → **~13.5% faster** (fix #1)
- **RAJA_HIP:** 4.94 ms → 4.76 ms → **~3.7% faster** (exp 1)
- **Gap closed:** from Base ~11% slower than RAJA to **rough parity**

### 4.2 Block-size sweep (Opt A, after fix #1 + exp 1, no prefetch yet)

| Variant | block_32 | block_64 | block_128 |
|---------|----------|----------|-----------|
| Base_HIP | **4.509 ms** | 4.728 ms (+4.9%) | 5.737 ms (+27%) |
| RAJA_HIP | **4.481 ms** | 4.716 ms (+5.2%) | 6.085 ms (+36%) |

Artifact: `Apps_FEMSWEEP_factor_16384_optA-block-sweep-*`

### 4.3 Final combined state (fix #1 + exp 1 + Opt A + Opt C)

| Variant | block_32 | block_64 |
|---------|----------|----------|
| Base_HIP | **4.514 ms** (215 GiB/s) | 4.711 ms (206 GiB/s) |
| RAJA_HIP | **4.387 ms** (222 GiB/s) | 4.688 ms (207 GiB/s) |

vs exp 1 @ block_64: Base **~4.4% faster**, RAJA **~7.8% faster**. RAJA is slightly ahead of Base at block_32.

Artifact: `Apps_FEMSWEEP_factor_16384_opt-final-*`

### 4.4 Follow-up experiments (rejected)

| Opt | Description | Result |
|-----|-------------|--------|
| B | Host precompute of `Ffactor` per angle | RAJA regressed ~27%; reverted |
| D | Hand-specialized `SolveLinearSystemNxN<8>` | Slower combined with Opt C; reverted |

### 4.5 Profiling artifacts

Under `amdclang-7.14.0-gfx942/`:

- `Apps_FEMSWEEP_factor_16384_*` — baseline through opt-final benchmarks
- `femsweep_rocprof_*`, `femsweep_pmc_*` — fix #1 profiling
- `optAC-analysis/` — Opt A/C rocprofv3 and assembly analysis (`OPT_AC_EVIDENCE.md`)

---

## 5. Reason for the Performance Improvement

### 5.1 Fix #1 — counted-chunk inner loop

FEMSWEEP on MI300A at this problem size is **memory-latency bound**, not VALU- or bandwidth-limited to peak HBM:

- VALU utilization stays ~71% before and after optimization.
- Bytes fetched per rep **increase** slightly after fix #1, while kernel time **decreases**.
- Assembly shows the decisive change is **how** loads are scheduled relative to the 8×8 gather and LU factorization, not a reduction in work.

The original Base_HIP stride loop (`k = threadIdx.x; k += block_size`) inside a plain `__global__` kernel led amdclang to emit **short load bursts and early `s_waitcnt vmcnt(N)` drains** (max N≈12). That left the memory pipeline underfilled while threads waited on data before the dense LU math.

Restructuring to a **counted chunk loop** with a fixed per-chunk thread mapping:

```cpp
k = chunk * block_size + threadIdx.x
```

gives the compiler a loop with known trip count and clearer phase boundaries. That matches what RAJA’s nested `RAJA::loop` lambdas already provided for `RAJA_HIP`, and allows **deeper outstanding global loads** (higher effective `vmcnt` before drain) and better overlap of the `Adat`/`Bdat` tile gather with subsequent face contributions and `SolveLinearSystemNxN<8>`.

Applying the same pattern to RAJA_HIP (exp 1) removed most of the remaining ~3–5% RAJA advantage that came from codegen differences in the inner loop, without changing the algorithm or launch geometry.

### 5.2 Opt A — why `block_32` beats `block_64`

rocprofv3 on gfx942 (one PMC per pass; factor 16384, final build):

| Variant | Block | Kernel ms | Fetch (GiB) | Eff. BW | VALUUtil | SQ_WAVES |
|---------|-------|-----------|-------------|---------|----------|----------|
| Base | 32 | 4.491 | **5.39** | 1200 GiB/s | **41.9%** | 1152 |
| Base | 64 | 4.655 | **8.19** | 1758 GiB/s | **71.0%** | 1152 |
| RAJA | 32 | 4.380 | **5.09** | 1162 GiB/s | **41.9%** | 1152 |
| RAJA | 64 | 4.698 | **7.29** | 1551 GiB/s | **71.0%** | 1152 |

Sources: `optAC-analysis/rocprof_optA_FetchSize_*`, `rocprof_optA_VALUUtilization_*`, `rocprof_optA_SQ_WAVES_*`

**Observations:**

1. **Same SQ_WAVES (1152)** for block_32 and block_64 — identical wavefront work; the win is not from launching fewer waves.
2. **block_64 fetches ~50% more bytes** for the same kernel completion (Base 8.19 vs 5.39 GiB) — redundant global traffic from worse scheduling, not more useful I/O.
3. **block_32 has lower VALUUtil (~42% vs ~71%) but finishes faster** — memory-latency-bound behavior: block_64 keeps VALU busy on dependent ops while loads stall; block_32’s extra chunk iterations enable better load/compute overlap (same mechanism as fix #1).
4. **Chunk trip count scales as ⌈nehp / block_size⌉** — block_32 runs ~2× more inner chunk loops than block_64, giving the compiler more counted-loop bodies to software-pipeline `global_load` bursts.
5. **block_128 regresses sharply** (+27–36%): typically only 1–2 chunk trips per hyperplane, collapsing latency hiding.

Assembly (`optAC-analysis/asm/with_prefetch.s`) shows **identical hot-loop codegen** for `FEMSweep3D<32>` and `<64>` (280 `global_load`, max `vmcnt` 32, burst ~37). Block size only affects launch geometry (WG 32 vs 64) and runtime chunk count.

### 5.3 Opt C — why `x_face` prefetch helps RAJA

Wall-clock (RAJA block_32):

| Configuration | Time | vs no prefetch |
|---------------|------|----------------|
| Opt A (no prefetch) | 4.481 ms | baseline |
| Opt C (+ prefetch) | 4.425 ms | **−1.2%** |
| Final combined | 4.387 ms | **−2.1%** |

Base block_32: 4.509 → 4.511 ms (flat, within noise).

rocprofv3 A/B (RAJA block_32, rebuilt with/without prefetch) is within run noise (~0.05 ms); the **1–2% win is reproducible across full benchmark passes** but below 3-pass rocprof resolution.

**Why RAJA benefits more than Base:**

1. Prefetch **decouples indirect `Xdat` gathers from the `Fdat` FMA chain** — gather four values, then compute the inner product from registers.
2. The RAJA kernel is a **large monolithic lambda** (~222 VGPRs vs Base 256); explicit gather-then-compute gives the scheduler a clear load burst followed by compute — the same pattern that made counted-chunk loops win over stride loops.
3. Base already pipelined well after fix #1; prefetch does not materially change Base scheduling (matches flat Base benchmark).

---

## 6. Follow-Up Opportunities (not implemented)

Further gains may require **algorithm-level** work, for example:

- Hand-specialized in-place 8×8 LU (`SolveLinearSystemNxN<8>`) — tried (Opt D); slower with Opt C
- Host precompute of `Ffactor` per angle — tried (Opt B); large RAJA regression
- ATT / detailed stall analysis on the face-gather vs LU regions
- Fix Opt B for RAJA (possible device-pointer / lambda capture issue)

Completed from the original follow-up list: block-size sweep (Opt A, keep `block_32`) and face-loop `Xdat` prefetch (Opt C). Loop hints and AMDGPU scheduler LLVM flags tested on amdclang 7.14 did not improve wall time.

---

## 7. Reproduce

```bash
module load rocm/7.14.0a20260528-gfx94X   # or site-equivalent
cmake --build build_lc_toss4-amdclang-7.14.0-gfx942 --parallel 48

srun -n 1 --jobid=$myjob build_lc_toss4-amdclang-7.14.0-gfx942/bin/raja-perf.exe \
  -k Apps_FEMSWEEP -v Base_HIP RAJA_HIP -t block_32 --npasses 3 \
  --warmup-perfrun-same --npasses-combiners Average \
  --outdir amdclang-7.14.0-gfx942 --outfile Apps_FEMSWEEP_factor_16384 \
  --memory-allocated 819200000
```

Opt A/C profiling (rocprofv3, one PMC at a time on gfx942):

```bash
srun -n 1 --jobid=$myjob rocprofv3 --kernel-trace --stats --pmc FetchSize \
  --output-format csv --output-file amdclang-7.14.0-gfx942/optAC-analysis/rocprof_run \
  -- build_lc_toss4-amdclang-7.14.0-gfx942/bin/raja-perf.exe \
  -k Apps_FEMSWEEP -v Base_HIP RAJA_HIP -t block_32 block_64 --npasses 3 \
  --warmup-perfrun-same --npasses-combiners Average \
  --outdir amdclang-7.14.0-gfx942 --outfile x --memory-allocated 819200000
```

---

## 8. amdclang 6.4.1 cross-compiler validation

**Platform:** AMD MI300A (gfx942), **amdclang 6.4.1**
**Build:** `build_lc_toss4-amdclang-6.4.1-gfx942`
**Benchmark:** `Apps_FEMSWEEP`, factors 1024 and 16384, npasses=10, `--warmup-perfrun-same`
**Method:** benchmarked the pre-optimization baseline, then re-applied all three
kept changes (Fix #1, Opt A, Opt C) and re-benchmarked. Times below use the
**Minimum** combiner (run-to-run spread was ~3%; Average/Max agree).

### 8.1 What was re-applied

The §3 changes were *not present* in the working tree on the
`artv3/compiler-sweep` branch (the optimized header survived only as
`src/apps/FEMSWEEP.hpp.prefetch-bak`; Fix #1 was absent entirely). All three
were re-applied:

- **Opt A** — `FEMSWEEP.hpp`: `using gpu_block_sizes_type = camp::list<camp::num<32>, camp::num<64>>` (HIP), adding the `block_32` tuning.
- **Opt C** — `FEMSWEEP.hpp`: `x_face[FDS]` prefetch in the face-contribution macro.
- **Fix #1** — `FEMSWEEP-Hip.cpp`: counted-chunk inner loop for both `Base_HIP` and `RAJA_HIP` (the now-unused `inner_x` RAJA loop policy was removed).

### 8.2 Correctness

All tunings produced **bit-identical** checksums, matching the baseline exactly:

- factor 1024:  `21372490.331127741372`
- factor 16384: `404353452.28598143463`

All `Base_HIP`/`RAJA_HIP` × `block_32`/`block_64` combinations report `PASSED`
with diff `0.0`.

### 8.3 Results (ms, Minimum combiner)

Apples-to-apples at `block_64` (baseline only compiled `block_64`):

| size  | variant  | baseline | optimized | Δ |
|-------|----------|----------|-----------|---|
| 16384 | Base_HIP | 5.201 | 5.241 | +0.8% (flat) |
| 16384 | RAJA_HIP | 4.850 | 4.598 | **−5.2%** |
| 1024  | Base_HIP | 0.379 | 0.505 | **+33% (regression)** |
| 1024  | RAJA_HIP | 0.360 | 0.357 | flat |

Best tuning per variant (optimized build adds `block_32`):

| size  | Base b32 | Base b64 | RAJA b32 | RAJA b64 |
|-------|----------|----------|----------|----------|
| 16384 | 5.765 | 5.241 | **4.364** | 4.598 |
| 1024  | 0.592 | 0.505 | 0.393 | **0.357** |

### 8.4 Interpretation — gains do not transfer to 6.4.1

- **Base_HIP does not benefit from Fix #1 on 6.4.1.** It is flat at factor 16384
  and a **~33% regression at factor 1024**. The §5.1 premise — that the stride
  loop schedules poorly (shallow `vmcnt`, early drains) — was specific to
  amdclang **7.14.0** codegen. On **6.4.1** the original stride loop already
  schedules well, so the counted-chunk loop's extra branch/index arithmetic only
  adds overhead, most visibly at small problem sizes.
- **RAJA_HIP benefits**, consistent with the report's direction: ~5% at
  `block_64` (16384), and the best overall point is **RAJA `block_32` ≈ 4.364 ms,
  ~10% faster than the best baseline** (RAJA `block_64` 4.850 ms).
- **Opt A (`block_32`)** helps RAJA at large size but hurts Base; because it is an
  additive tuning, the harness still selects each variant's best (`block_32` for
  RAJA, `block_64` for Base).
- Net on 6.4.1: **RAJA_HIP ~10% faster; Base_HIP neutral-to-worse** (notably
  worse at small sizes due to Fix #1).

### 8.5 Decision

Per request, **all three optimizations were kept applied** on 6.4.1 despite the
Base_HIP regression. Both `block_32` and `block_64` tunings remain available so
the harness can pick the best per variant. (Fix #1 could be reverted to protect
`Base_HIP` on this toolchain while retaining Opt A's RAJA win, if Base small-size
performance becomes a priority.)

### 8.6 Reproduce (6.4.1)

```bash
cmake --build build_lc_toss4-amdclang-6.4.1-gfx942 --parallel 48

# both tunings (block_32, block_64) are compiled in for HIP
srun -n 1 --jobid=$myjob build_lc_toss4-amdclang-6.4.1-gfx942/bin/raja-perf.exe \
  -k Apps_FEMSWEEP -v Base_HIP RAJA_HIP \
  --npasses 10 --warmup-perfrun-same \
  --npasses-combiners Average Minimum Maximum \
  --outdir amdclang-6.4.1-gfx942 --outfile Apps_FEMSWEEP_factor_16384 \
  --memory-allocated $((50000*16384))

# helper: scripts/femsweep_bench.sh <tag> [factors...]   (rebuild + run + print)
```
