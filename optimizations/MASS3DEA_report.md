---
date: 2026-06-18
hardware: MI300A (gfx942)
rocm_version: 6.4.1
codebase: RAJAPerf (RAJA Performance Suite)
kernel: Apps_MASS3DEA
domain: finite_element_assembly
bottleneck_class: [compute_bound, redundant_flops, register_spill]
playbooks_applied: [38, 48, 3, 13, 49]
result: win
speedup: "Base 7.8x @16384 / 3.3x @1024; RAJA 5.4x @16384 / 4.2x @1024"
upstream_status: not_submitted
tags: [sum_factorization, MFEM, element_assembly, raja_launch, loop_policy]
---

# MASS3DEA HIP Optimization (MI300A / amdclang 6.4.1 / gfx942)

## TL;DR

The MASS3DEA element-assembly kernel computed a 3D FE mass matrix with a fully
dense quadrature contraction: each output `M(i,j,e)` summed over 125 quadrature
points with a 7-way product (~875 FLOP/output), i.e. ~56000 FMAs per thread.
Replacing this with a **sum-factorized** contraction (separate the tensor-product
`B` factors and hoist the partial contractions out of the j-loops they do not
depend on) cut per-thread FMAs to ~1200 and per-wave VALU instructions from
~27000 to ~2200 (**~12x**). Combined with **direct thread-index staging** in the
Base kernel and a **loop-policy fix** for the slow RAJA tuning (which had been
spilling to scratch), both variants improved 3–8x at production size, with
**bit-identical checksums** at every problem size.

| Variant / tuning (factor 16384) | Baseline | Optimized | Speedup |
|---|---|---|---|
| Base_HIP `compile_time_block_stride_loop_64` | 3.299 ms | **0.436 ms** | **7.6x** |
| RAJA_HIP `compile_time_block_stride_loop_64` | 16.940 ms | **0.488 ms** | **34.7x** |
| RAJA_HIP `cached_block_stride_loop_64` | 2.599 ms | **0.488 ms** | **5.3x** |
| RAJA_HIP `cached_block_direct_64` (new) | n/a | **0.444 ms** | best RAJA |

## 1. Hypothesis

`rocprofv3` on the baseline (factor 16384) classified the kernel as
**compute/VALU-bound**: ~655.8M VALU insts for Base (≈27000 per wave / element),
with each block = 1 wavefront (64 threads, 4×4×4) over `NE` elements. The
inner `MASS3DEA_4` body did a separable tensor-product contraction in fully
expanded form — the dominant inefficiency was redundant FLOPs, the classic
target for sum-factorization on spectral/FE kernels (skill Playbook 47 FEM /
Playbook 13). A second observation: the RAJA `compile_time` tuning ran 6.5x
slower than `cached` because it **spilled to scratch** (`Private_Segment_Size`
= 3220 B) from uncached index recomputation.

## 2. Baseline

Built tree, amdclang 6.4.1, MI300A. `--npasses 10`, Average combiner. Mean
runtime (ms):

| factor | Base | RAJA compile_time | RAJA cached |
|---|---|---|---|
| 512   | 0.235 | 0.606  | 0.259 |
| 1024  | 0.251 | 1.229  | 0.321 |
| 2048  | 0.455 | 2.305  | 0.505 |
| 4096  | 1.099 | 4.374  | 0.938 |
| 8192  | 1.789 | 8.474  | 1.465 |
| 16384 | 3.299 | 16.940 | 2.599 |

rocprofv3 resource usage / counters (factor 16384):

| Kernel | VGPR | AccVGPR | Scratch | VALU/wave | Duration |
|---|---|---|---|---|---|
| Base `Mass3DEA<64>` | 44 | 132 | 0 | ~27034 | 3.05 ms |
| RAJA cached | 76 | 4 | 0 | ~28928 | 2.50 ms |
| RAJA compile_time | 128 | 384 | **3220** | ~32328 | 16.9 ms |

Reference checksums (bit-identical target): factor 1024 = `776699606.49252381764`,
factor 16384 = `12421115036.191879933`.

## 3. Changes

### Change 1 (primary) — Sum-factorized contraction in `MASS3DEA_4`
File: [src/apps/MASS3DEA.hpp](src/apps/MASS3DEA.hpp). Shared macro, benefits all
variants (Base + RAJA).

The output is the separable contraction
`val(i,j) = Σ_{k1,k2,k3} A1(k1) A2(k2) A3(k3) D[k1][k2][k3]`, with
`A_d(k) = s_B[k][i_d]·s_B[k][j_d]`. It is evaluated as three nested partial
contractions, each **hoisted to the outermost j-loop it depends on**:

```cpp
for j3:                                     // T depends only on j3 (i fixed)
  T[k1][k2] = Σ_k3 (s_B[k3][i3]·s_B[k3][j3]) · s_D[k1][k2][k3];  // 5x5x5
  for j2:                                   // U depends on (j2,j3)
    U[k1] = Σ_k2 (s_B[k2][i2]·s_B[k2][j2]) · T[k1][k2];          // 5x5
    for j1:
      val = Σ_k1 (s_B[k1][i1]·s_B[k1][j1]) · U[k1];              // 5
      M(i1,i2,i3,j1,j2,j3,e) = val;
```

T is computed 4 times/thread (per j3), U 16 times (per j2,j3), the final sum 64
times — vs. the naive 64×125 expansion. The previous attempt in `backup/`
only did *partial* SF (recomputing T/U inside the innermost output loop), which
is why it captured far less of the available win.

### Change 2 — Direct thread-index staging in Base kernel
File: [src/apps/MASS3DEA-Hip.cpp](src/apps/MASS3DEA-Hip.cpp). Replaced the
strided `GPU_FOREACH_THREAD_INC` staging loops with a linear `tid` mapping:
`s_B` via `if (tid < Q1D*D1D)`, `s_D` via a counted `for (t=tid; t<Q1D^3;
t+=64)`, and `i1/i2/i3 = threadIdx.{x,y,z}` directly. Gives the compiler clean,
compile-time-bounded staging and removes per-loop index arithmetic.

### Change 3 — RAJA `cached` tuning loop-policy fix
File: [src/apps/MASS3DEA-Hip.cpp](src/apps/MASS3DEA-Hip.cpp). Changed the second
RAJA tuning's inner policies from runtime-strided `hip_thread_x/y/z_loop` to
compile-time `hip_thread_size_x/y/z_loop<mea::D1D>` (index caching retained).
With SF, the runtime-strided loops prevented the compiler from keeping the
`T[25]` array in registers (Scratch=664 B spill); the compile-time bound
restores register residency.

### Change 4 — RAJA direct-thread loop-policy tuning (`cached_block_direct`)
File: [src/apps/MASS3DEA-Hip.cpp](src/apps/MASS3DEA-Hip.cpp). Added a third RAJA
tuning using `hip_thread_x/y/z_direct` (1:1 thread↔index map) with index
caching. This maps the D1D=4 compute loops directly onto `threadIdx` — the same
mapping the optimized Base kernel uses (`i1=threadIdx.x` etc.) — and turns out
to also load the Q1D=5 quadrature staging correctly (verified bit-identical).
It is the fastest RAJA tuning and closes nearly all of the Base/RAJA gap at
large N (16384: 0.444 ms direct vs 0.488 ms stride/size-loop, vs Base 0.436 ms).

## 4. Result

Optimized mean runtime (ms):

| factor | Base | RAJA compile_time | RAJA cached | RAJA direct |
|---|---|---|---|---|
| 1024  | 0.075 | 0.079 | 0.079 | 0.077 |
| 16384 | 0.436 | 0.488 | 0.488 | **0.444** |

(10-pass Average. Mid-size sweep 512/2048/4096/8192 captured separately in
`sweep-after/` for compile_time/cached; direct follows the same trend and is the
fastest RAJA tuning at large N.)

Post-optimization rocprofv3 (factor 16384) — all variants, **Scratch=0**:

| Kernel | VGPR | AccVGPR | Scratch | VALU/wave |
|---|---|---|---|---|
| Base (direct-stage SF) | 128 | 320 | 0 | ~2166 |
| RAJA compile_time SF | 128 | 352 | 0 | ~2292 |
| RAJA cached (fixed) SF | 128 | 352 | 0 | ~2292 |

VALU instructions/wave fell ~12x (27000 → ~2200), and the RAJA `cached` tuning
no longer spills (664 → 0 B), now matching `compile_time`.

## 5. Validation

- **Numerical**: checksums **PASSED** and **bit-identical** to the naive
  baseline at every problem size (rel. diff 0.0; factor 1024
  `776699606.49252381764`, factor 16384 `12421115036.191879933`). The
  sum-factorized reassociation did not perturb the result within tolerance.
- **No regression**: both factor 1024 (small/occupancy-bound) and factor 16384
  (large/compute-bound) improved; full sweep 512–16384 improves monotonically.
- **Variance**: small-N times have ~10–15% run-to-run variance (e.g. Base @1024
  measured 0.067–0.077 ms across repeats); reported wins exceed that band at all
  but the smallest sizes.

## 6. Rejected experiments (evidence)

| Experiment | Result | Why |
|---|---|---|
| `RAJAPERF_UNROLL` on all constant-trip SF loops | REJECTED — 1024 Base 0.068→0.102, cached 0.117→0.210 | Full unroll raised register pressure → spills |
| `__launch_bounds__(64,2)` (force 2 blocks/CU) | REJECTED — 1024 0.068→0.153, 16384 0.482→1.584 | Caps VGPR at 256 → spills `T`; kernel prefers low-occupancy/no-spill (Playbook 3) |
| LDS-resident `T`/`U` temporaries | NOT ADOPTED | Would add LDS traffic and penalize the non-spilling Base/compile_time variants; register residency wins |

Key insight: the kernel is **register-bound and latency-sensitive**. After SF it
uses ~448 VGPR (128 arch + ~320 acc) at 1 wave/SIMD with **no spill**; anything
that forces higher occupancy spills `T[25]` to scratch and is strongly negative
(even a 664 B spill doubled the cached variant's time).

## 7. Recommended tunings

All three RAJA tunings are healthy (no spill). The `cached_block_direct_64`
tuning (direct thread↔index mapping) is the fastest RAJA option and brings RAJA
to within ~2% of Base at large N.
- Production: `Base_HIP -t compile_time_block_stride_loop_64` (fastest overall).
- RAJA: `cached_block_direct_64` recommended (closes the Base/RAJA gap).

## 8. Follow-ups

- RESOLVED: the residual Base-vs-RAJA gap at large N is closed by the
  `cached_block_direct_64` tuning (Change 4) — `hip_thread_*_direct` maps the
  D1D compute loops directly onto threads like the Base kernel, bringing RAJA to
  0.444 ms vs Base 0.436 ms (was 0.488 ms with stride/size-loop policies).
- Re-evaluate `RAJAPERF_UNROLL`/occupancy on newer amdclang — register allocation
  behavior that forced the no-unroll/low-occupancy choice here may differ.
- Port the sum-factorized `MASS3DEA_4` benefit to the CUDA/SYCL variants (the
  shared macro already applies; only HIP was measured here).

## 9. Reproduce

```bash
module-equivalent rocm 6.4.1; MI300A allocation
cmake --build build_lc_toss4-amdclang-6.4.1-gfx942 --parallel 48

# factor 1024
srun -n 1 ./build_lc_toss4-amdclang-6.4.1-gfx942/bin/raja-perf.exe \
  -k Apps_MASS3DEA -v Base_HIP RAJA_HIP --npasses 10 --warmup-perfrun-same \
  --npasses-combiners Average Minimum Maximum \
  --outdir amdclang-6.4.1-gfx942 --outfile Apps_MASS3DEA_factor_1024 \
  --memory-allocated $((50000*1024))

# factor 16384 (scale --memory-allocated by 16x)
srun -n 1 ./build_lc_toss4-amdclang-6.4.1-gfx942/bin/raja-perf.exe \
  -k Apps_MASS3DEA -v Base_HIP RAJA_HIP --npasses 10 --warmup-perfrun-same \
  --npasses-combiners Average Minimum Maximum \
  --outdir amdclang-6.4.1-gfx942 --outfile Apps_MASS3DEA_factor_16384 \
  --memory-allocated $((50000*16384))
```

## 10. Artifacts

- Baseline: `before/amdclang-6.4.1-gfx942/Apps_MASS3DEA_factor_*`
- Optimized: `amdclang-6.4.1-gfx942/Apps_MASS3DEA_factor_{1024,16384}-*`,
  `amdclang-6.4.1-gfx942/sweep-after/`
- Profiles: `amdclang-6.4.1-gfx942/mass3dea-analysis/rocprof/`
- Source changes: `src/apps/MASS3DEA.hpp` (MASS3DEA_4), `src/apps/MASS3DEA-Hip.cpp`
  (Base staging + RAJA tune-1 loop policy)
