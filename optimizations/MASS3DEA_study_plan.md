# MASS3DEA HIP Optimization Study — Investigation Plan

**Goal:** Minimize **kernel runtime** (time/rep) for **both** `Base_HIP` and `RAJA_HIP` on MI300A (gfx942). Neither variant is “done” when one beats the other — both should be pushed as far as evidence allows.

**Scope:** Wall-clock kernel execution only. Build time, compile time, and tuning *names* are irrelevant except as labels in CSV output.

**Primary sources:** `src/apps/MASS3DEA-Hip.cpp`, `src/apps/MASS3DEA.hpp`, `src/apps/FEM_MACROS.hpp`

**Reference workflow:** `FEMSWEEP_report.md`

---

## 0. Starting point (runtime only)

Existing amdclang **7.2.0** kernel runtimes at factor 16384:

| Variant | Tuning (suite label) | Time/rep |
|---------|----------------------|----------|
| Base_HIP | `compile_time_block_stride_loop_64` | 3.19 ms |
| RAJA_HIP | `compile_time_block_stride_loop_64` | 18.15 ms |
| RAJA_HIP | `cached_block_stride_loop_64` | **2.54 ms** |

At factor 1024, cached RAJA (**0.33 ms**) is slower than Base (**0.26 ms**). Optimizations must be validated across **multiple problem sizes**, not only large N.

**Note:** `compile_time_block_stride_loop_64` is a RAJAPerf tuning *name* (loop-policy variant), not a measure of how long the compiler takes. This study ignores that distinction and treats all rows as runtime data.

No amdclang **7.14.0** MASS3DEA benchmarks exist yet — establish baseline on the current build first.

---

## 1. Objectives and success criteria

### Objectives

1. **Optimize Base_HIP** — improve `Mass3DEA<64>` device code and launch path.
2. **Optimize RAJA_HIP** — improve the RAJA launch lambda/device code; bring the slow tuning up to the fast one or remove it from the default set once superseded.
3. **Shared algorithm body** — changes in `MASS3DEA.hpp` macros (`MASS3DEA_0`–`MASS3DEA_4`) apply to both variants; prefer edits there when they help both paths.
4. **Explain wins with evidence** — assembly + rocprof for each kept change (same bar as FEMSWEEP).

### Success criteria

| Criterion | Target |
|-----------|--------|
| Checksum | PASSED for every kept change |
| Base_HIP | Measurable runtime reduction vs 7.14 baseline at factors **1024 and 16384** |
| RAJA_HIP | Best tuning ≤ Base runtime at both sizes, or documented size-dependent recommendation |
| Parity | After optimization, Base and best RAJA within ~5% at production size (factor 16384) unless structurally impossible |
| Deliverable | `MASS3DEA_report.md` with before/after tables and mechanism notes |

### Non-goals

- Compiler/build-time tuning
- Changing `D1D` / `Q1D` (fixed at 4 and 5)
- CUDA/SYCL unless a HIP fix obviously ports

---

## 2. Kernel structure (what both variants share)

One **HIP block per element** (`NE` blocks), **64 threads** (4×4×4). Per element:

| Phase | Macro | Work |
|-------|-------|------|
| A | `MASS3DEA_0/1` | Global `B` → shared `s_B[5×4]` |
| B | `MASS3DEA_2/3` | Global `D(e)` → shared `s_D[5×5×5]` |
| — | barrier | `__syncthreads` / `ctx.teamSync()` |
| C | `MASS3DEA_4` | 4³ DOF × 4³ DOF output; 5³ quadrature loop over shared data |

**Base_HIP:** plain `__global__` kernel + `GPU_FOREACH_THREAD*` loops.  
**RAJA_HIP:** same macros inside a RAJA launch lambda; two runtime tunings differ only in **loop policies** (cached indices vs not).

**Optimization strategy:** fix the **shared hot path** (`MASS3DEA_4` + staging) in the header, then fix **variant-specific loop lowering** in `MASS3DEA-Hip.cpp`.

---

## 3. Environment

```bash
module load rocm/7.14.0a20260528-gfx94X
cmake --build build_lc_toss4-amdclang-7.14.0-gfx942 --parallel 48

srun -n 1 --jobid=$myjob build_lc_toss4-amdclang-7.14.0-gfx942/bin/raja-perf.exe \
  -k Apps_MASS3DEA -v Base_HIP RAJA_HIP --npasses 3 --warmup-perfrun-same \
  --npasses-combiners Average \
  --outdir amdclang-7.14.0-gfx942 --outfile Apps_MASS3DEA_factor_16384 \
  --memory-allocated 102400000
```

**Note:** Do not combine `--memory-allocated` with `--sizefact`; the suite multiplies them in `getTargetSize()` and can OOM (e.g. 102400000 × 16384 ≈ 1.6 TB host alloc).

Artifacts: `amdclang-7.14.0-gfx942/Apps_MASS3DEA_*`, `amdclang-7.14.0-gfx942/mass3dea-analysis/`

rocprofv3: **one PMC per pass** on gfx942 (FEMSWEEP protocol).

---

## 4. Investigation phases

### Phase 1 — Runtime baseline (both variants)

**1.1 Size sweep** — factors `{256, 1024, 4096, 16384}` minimum; full suite `{1…16384}` if time allows.

For **Base_HIP** and **each RAJA_HIP tuning**, record time/rep, bandwidth, GFLOPS, checksum.

**1.2 rocprof kernel trace** @ factors 1024 and 16384 — kernel duration, grid (= `NE`), WG (= 64), VGPR/SGPR/LDS.

**1.3 Pick starting points**

- **Base:** current `Mass3DEA<64>` as-is.
- **RAJA:** start from **`cached_block_stride_loop_64`** (fastest known); treat the other tuning as a **buggy baseline to fix or retire**, not as a study target in its own right.

---

### Phase 2 — Profile both paths (runtime bottlenecks)

Run per variant at 1024 and 16384:

| PMC | Use |
|-----|-----|
| Kernel trace | Wall time |
| `FetchSize` / `WriteSize` | Global memory |
| `VALUUtilization` | Compute vs stall |
| `SQ_WAVES` | Same work verification |
| LDS counters (if available) | Shared-memory efficiency |

**Questions to answer:**

- Is **`MASS3DEA_4`** VALU-bound or waiting on LDS/global?
- Does Base staging (phases A–B) underlap loads?
- What makes the slow RAJA tuning 5× worse in **runtime** (instruction count, occupancy, barriers)?

---

### Phase 3 — Assembly (both device kernels)

Generate `.s` for:

- `Mass3DEA<64>` (Base)
- RAJA launch kernel — **cached** tuning (primary)
- RAJA launch kernel — slow tuning (one diff to learn what to avoid)

Compare: code size, VGPR/SGPR, LDS bytes, occupancy, `global_load` / `ds_*` counts, `MASS3DEA_4` unrolling, barrier placement.

Script: extend `scripts/femsweep_analyze_asm.py` → `mass3dea_analyze_asm.py`.

---

### Phase 4 — Optimization experiments (dual track)

**Rule:** One change at a time; benchmark **Base_HIP + RAJA_HIP (cached)** at factors **1024 and 16384**; revert if either regresses or checksum fails.

#### Track S — Shared (`MASS3DEA.hpp`, both variants)

| ID | Change | Rationale |
|----|--------|-----------|
| S1 | Unroll / `RAJAPERF_UNROLL` on 5³ and 4³ loops in `MASS3DEA_4` | Small constant trip counts |
| S2 | Hoist partial products in quadrature loop (sum-factorization lite) | Fewer redundant `s_B` multiplies |
| S3 | Pad or reorder `s_B` / `s_D` for LDS bank behavior | If Phase 2 shows LDS stalls |
| S4 | Prefetch next `D` tile or batch global loads in staging | If FetchSize/latency bound |

#### Track B — Base_HIP only (`MASS3DEA-Hip.cpp`)

| ID | Change | Rationale |
|----|--------|-----------|
| B1 | Replace stride `GPU_FOREACH_THREAD` in phases A–B with **direct threadIdx mapping** (sizes ≤ 5) | FEMSWEEP-style codegen win |
| B2 | Counted loops with known trip counts for staging | Better software pipelining |
| B3 | Tune barrier: ensure single sync before `MASS3DEA_4` | Remove redundant syncs if any |

#### Track R — RAJA_HIP only (`MASS3DEA-Hip.cpp`)

| ID | Change | Rationale |
|----|--------|-----------|
| R1 | Make **cached** loop policies the only RAJA tuning (or default) | Eliminate 18 ms path from user-facing options |
| R2 | Align slow tuning’s inner policies with cached (`hip_thread_*_loop` + `HipIndicesAndDims` cache) | Bring slow tuning up to fast runtime |
| R3 | Flatten nested `RAJA::loop` where trip counts are compile-time constants | Less index overhead in lambda |
| R4 | Match Base thread mapping inside RAJA loops (direct indices, not stride) | Parity with optimized Base |

**After Track S wins:** re-run Track B/R — shared macro improvements may shift the variant-specific balance.

#### Reject quickly (FEMSWEEP lessons)

- `-mllvm -amdgpu-schedule-*` CMake flags
- `#pragma clang loop` on device loops (amdclang 7.14)
- Block-size sweep (fixed at 64 = D1D³)

**Experiment log:**

```
ID | Change | Base ms @1024/@16384 | RAJA-cached ms @1024/@16384 | Checksum | Keep?
```

---

### Phase 5 — Combine winners and report

1. Merge all **Keep** experiments into one tree state.
2. Final benchmark: full size sweep, Base + best RAJA tuning.
3. Write `MASS3DEA_report.md`:
   - Runtime before/after for **both** variants
   - Mechanism per kept change (assembly/PMC)
   - Recommended `-t` for RAJA if multiple tunings remain
   - Reproduce commands

---

## 5. Timeline

| Phase | Focus | Days |
|-------|-------|------|
| 1 | Runtime baseline (7.14), both variants | 1 |
| 2 | rocprof bottlenecks | 1 |
| 3 | Assembly diff | 1–2 |
| 4 | Dual-track experiments | 3–5 |
| 5 | Combine + report | 1 |

**Total:** ~7–10 days.

---

## 6. Immediate next steps

1. Run **Phase 1** on amdclang 7.14 / MI300A for Base_HIP and both RAJA tunings.
2. Profile **Base + RAJA cached** @ 1024 and 16384 (Phase 2).
3. Start **Track S1** (unroll in `MASS3DEA_4`) — lowest risk, both variants benefit.
4. In parallel, **Track B1** (direct staging loops) and **Track R2** (fix slow RAJA tuning or drop it).

---

## 7. Files

| File | Role |
|------|------|
| `src/apps/MASS3DEA.hpp` | Shared macros — primary lever for both variants |
| `src/apps/MASS3DEA-Hip.cpp` | Base kernel + RAJA launch / loop policies |
| `src/apps/FEM_MACROS.hpp` | `GPU_FOREACH_THREAD*` (Base staging) |
| `FEMSWEEP_report.md` | Report template |
