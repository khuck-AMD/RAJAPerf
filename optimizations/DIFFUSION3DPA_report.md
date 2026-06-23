# DIFFUSION3DPA HIP Optimization Report (MI300A / gfx942)

**Target:** `Apps_DIFFUSION3DPA`, variants `Base_HIP` and `RAJA_HIP`
**Hardware:** AMD Instinct MI300A (gfx942), `amdclang++` 6.4.1, `HSA_XNACK=1`
**Run config:** `--npasses 10 --warmup-perfrun-same`, timing = Average combiner, memory target `50000 × factor`
**Source touched:** `src/apps/DIFFUSION3DPA-Hip.cpp` only (HIP-scoped; no shared header / non-HIP variant changes)

---

## TL;DR

Unlike MASS3DEA, DIFFUSION3DPA arrives **already well-optimized**: it is the CEED/MFEM
partial-assembly diffusion operator that is **already sum-factorized** (full
`DDQ → DQQ → QQQ → QQD → QDD` contraction chain) and **already uses direct thread
mapping** (`GPU_FOREACH_THREAD_DIRECT` for Base, `hip_thread_size_*_direct<Q1D>` for RAJA).
The two dominant levers used on MASS3DEA therefore **do not apply** here — there is no
redundant compute to remove and no strided-loop policy to fix.

Profiling showed the kernel is **clean**: zero scratch spill, low register use, modest LDS,
and it is **latency/occupancy-bound** rather than compute- or register-bound.

The one robust, validated win is making the always-true `symmetric` flag **compile-time**,
which lets the compiler delete the dead phase-5 branches and the corresponding global loads:

| Size (factor) | Base baseline | Base optimized | Speedup | RAJA baseline | RAJA optimized |
|---|---|---|---|---|---|
| 1024  | 0.001148 | 0.001102 | **~1.04×** | 0.001125 | 0.001110 |
| 16384 | 0.020250 | 0.019244 | **~1.05×** | 0.019368 | 0.019383 |

All checksums remain **bit-identical** to baseline (e.g. `306761837527.65373382` @1024,
`4908439539670.0358086` @16384). RAJA was already optimal and is essentially flat.

---

## Kernel characterization

- **Geometry:** `D1D = 3`, `Q1D = 4` → thread block = `Q1D³ = 64` threads = **1 wavefront**, one block per element, grid = `NE`.
- **Structure:** 9 phases (`DIFFUSION3DPA_1..9`) separated by **8 `__syncthreads`**, with all intermediates living in LDS (`sBG`, `sm0[3][MDQ³]`, `sm1[3][MDQ³]`, aliased/reused across phases).
- **Already sum-factorized:** tensor contractions are applied one dimension at a time; there is no dense redundant product to collapse (the MASS3DEA win).
- **Already direct-mapped:** both variants map the loop indices straight onto `threadIdx` (no stride loops to convert).

### Static resource usage (from device ISA metadata, `--save-temps`)

| Variant | VGPR | SGPR | LDS | Scratch (spill) | Max flat WG |
|---|---|---|---|---|---|
| Base `Diffusion3DPA<64>` (baseline) | 48 | 30 | 3168 B | **0** | 64 |
| Base `Diffusion3DPA<64,true>` (optimized) | **40** | **22** | 3168 B | **0** | 64 |
| RAJA `launch_new_reduce...` | 41 | 22 | 3168 B | **0** | 64 |

### Why it is latency/occupancy-bound (not register/compute-bound)

- **No spilling** in any variant (`private_segment_fixed_size = 0`).
- **Low VGPR** (40–48) and small block (1 wave) → registers are not the limiter.
- **Occupancy is LDS-limited:** 64 KB LDS/CU ÷ 3168 B ≈ **20 blocks/CU** (≈ 5 waves/SIMD).
- Per-launch kernel duration ≈ **5.3 µs** (kernel trace, factor 64), dominated by the dependency chain through LDS across 9 barrier-separated phases. With one wave per block, the `__syncthreads` themselves are cheap; the cost is the serialized LDS round-trips and limited latency hiding.

---

## What was tried

### ✅ Compile-time `symmetric` — KEPT (the win)
`symmetric` is hard-coded `true` in `DIFFUSION3DPA_DATA_SETUP`, but was passed as a **runtime**
kernel argument, so the compiler could not fold the `symmetric ? ... : ...` ternaries in
`DIFFUSION3DPA_5` (the `O11..O33` operator assembly). Made it compile-time, **HIP-only**:

- **Base:** templated the kernel on `bool symmetric` and launch with `Diffusion3DPA<block_size, true>` (dropped the runtime arg).
- **RAJA:** shadowed the captured runtime flag with `constexpr bool symmetric = true;` inside the device lambda.

Effect: dead false-branch loads/selects removed → **Base VGPR 48 → 40, SGPR 30 → 22**, no spill,
**~4–5 % faster** at large sizes, bit-identical results. RAJA's `[=]`-captured `const true`
already folded within the TU (already 41 VGPR), so RAJA is unchanged — expected and confirmed.

### ◻︎ `RAJAPERF_UNROLL` (loop unrolling) — TESTED, NEUTRAL, REVERTED
Enabled `USE_RAJAPERF_UNROLL`. Result was within run-to-run noise (≤1 %): 1024 Base
0.001148→0.001160, 16384 Base 0.020250→0.020170. The contraction loops have trip counts of
only 3–4 and are **already unrolled by `-O3`**, so the pragma is redundant. Reverted to match upstream.

### ◻︎ Occupancy hint `__launch_bounds__(64, 8)` — TESTED, NEUTRAL/WORSE, REVERTED
Neutral-to-slightly-worse (16384 Base 0.019130 → 0.019266). As predicted: occupancy is
LDS-limited (~20 blocks/CU), not register-limited, so a min-blocks hint cannot raise occupancy
and only perturbs scheduling. (Mirrors the MASS3DEA finding that forcing occupancy does not help
this kernel family.)

### ◻︎ LDS bank conflicts — ANALYZED, DEFERRED (primary future lever)
The `sm0`/`sm1` intermediates are tiled `[MQ1][MQ1]` with a `qz`-layer stride of
`MQ1·MQ1 = 16` doubles = 32 banks, so successive `qz` layers **alias the same LDS banks**.
For the `QQQ`/`DQQ`/`QQD`/`QDD` accesses the byte offset equals `tid·8`, giving an effective
**~2-way bank conflict per 32-lane half-wave** (4-way across the full 64-lane wave) in the
contraction-heavy phases (4, 5, 7, 8).

Removing it would require padding the `MQ1·MQ1` layer stride (e.g. 16 → 17/18) — but the layout
is built from **hard-coded `(Real_type(*)[MQ1][MQ1])` pointer casts over an aliased `sm0`/`sm1`
buffer** that is reused across phases at fixed `+0/+1/+2` offsets. Re-tiling this safely is
invasive and carries real correctness risk, for an uncertain payoff on a latency-bound 1-wave
kernel. Left as the recommended next experiment rather than implemented now.

### ◻︎ RAJA vs Base parity — NO ACTION NEEDED
RAJA already uses the optimal `hip_thread_size_{x,y,z}_direct<Q1D>` policies and was already on
par with Base before this work (and folds `symmetric` on its own). No policy fix or extra tuning
is warranted (contrast with MASS3DEA, where the RAJA cached tuning needed a runtime→compile-time
loop-policy fix).

### Not applicable (vs MASS3DEA)
- **Sum-factorization:** already present.
- **Direct thread mapping:** already present in both variants.
- **Multi-element-per-block:** doubling elements/block doubles LDS, keeping occupancy flat (~20 waves/CU) while adding sync cost — no benefit.

---

## Size sweep (optimized build, factor → Average ms)

| factor | Base (ms) | RAJA (ms) | checksum |
|---|---|---|---|
| 1     | 0.000179 | 0.000182 | PASS |
| 16    | 0.000187 | 0.000192 | PASS |
| 256   | 0.000436 | 0.000441 | PASS |
| 1024  | 0.001102 | 0.001110 | PASS |
| 4096  | 0.003956 | 0.003977 | PASS |
| 16384 | 0.019244 | 0.019383 | PASS |

Small sizes are launch/overhead-dominated (Base ≈ RAJA). The `symmetric` win is realized at the
larger, compute-resident sizes (~4–5 % on Base); RAJA tracks Base within ~1 %.

---

## Recommendation

Keep the compile-time `symmetric` change (clean, safe, bit-identical, ~5 % on Base, lowers
register pressure). The remaining headroom is the **LDS bank-conflict re-tiling**, which is the
single highest-value but highest-risk follow-up; everything else (unroll, occupancy hints,
RAJA policy, sum-factorization, direct mapping) is either already in place or measured neutral.

### Reproduce
```
# build
cmake --build build_lc_toss4-amdclang-6.4.1-gfx942 --parallel 48
# measure (helper)
myjob=<jobid> bash scripts/diff3dpa_bench.sh final 1024 16384
```
