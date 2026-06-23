# MATVEC_3D_STENCIL HIP Optimization Report (MI300A / gfx942)

**Target:** `Apps_MATVEC_3D_STENCIL`, variants `Base_HIP`, `RAJA_HIP`
**Hardware:** AMD Instinct MI300A (gfx942), `amdclang++` 6.4.1, `HSA_XNACK=1`
**Run config:** `--npasses 10 --warmup-perfrun-same`, timing = Average/Minimum combiners, `--size {1000000, 8000000}`
**Source touched:** `src/apps/MATVEC_3D_STENCIL.hpp` (GPU block-size tuning list only; HIP/CUDA-shared, no body changes); helper `scripts/matvec3d_bench.sh` added

---

## TL;DR

`MATVEC_3D_STENCIL` is a **27-point 3D stencil matrix-vector product over an indirection list**:
for each interior zone `i = real_zones[ii]` it computes
`b[i] = Σ_k coeff_k[i] · x[i + offset_k]` over the 27 neighbours of a 3³ cube. Per zone that is
**27 coefficient-array loads** (27 distinct `dxx/cxx/uxx` arrays, streamed, no reuse) +
**27 stencil reads of `x`** (the same array at `±kp, ±jp, ±1` offsets, heavy cache reuse) +
**1 store** + **27 FMAs**. It is a **latency-bound** kernel dominated by the 27 distinct
coefficient-array DRAM streams.

Unlike the 2D `DEL_DOT_VEC_2D` stencil (which sits at the occupancy ceiling), this kernel needs
54 live pointers and lands at **90 VGPR → occupancy 5 waves/SIMD** (VGPR-limited, 0 spill, 0 LDS).
That looked like a possible occupancy lever, but profiling and a direct experiment show it is
**not occupancy-bound**.

The one robust, validated, bit-identical win is **exposing more GPU block-size tunings** (the kernel
shipped with only `block_256`). `block_512` is the consistent winner at compute-resident sizes:

| Size | baseline (`block_256`) | best after | speedup vs 256 |
|---|---|---|---|
| 1,000,000 | 0.006815 | **0.006564** (`block_512`) | **~1.04×** |
| 8,000,000 | 0.053822 | **0.051045** (`block_512`) | **~1.05×** |

All tunings are **bit-identical** to baseline at every size; `Base_HIP` and `RAJA_HIP` are at parity
throughout. Versus the worst small block (`block_64`) the win is up to **~1.25×**.

---

## Kernel characterization

- **Iteration space:** `n_real_zones` interior zones via an **indirection list** `real_zones[ii]`
  (`i = real_zones[ii]`), 1D grid-stride over a single block dimension.
- **Per-zone data:** 27 coefficient loads (`dbl…ufr[i]`, one per neighbour, distinct streamed
  arrays) + 27 reads of `x` at neighbour offsets `{±kp, ±jp, ±1}` (the `xdbl…xufr` pointers are all
  pre-offset views of the *same* `x`, so the 3D stencil reuse is captured by cache) + 1 store to
  `b[i]`.
- **Compute:** 27 multiplies + 26 adds (FMAs) per zone — low arithmetic intensity relative to the
  ~54 loads.
- **Two HIP variants:** `Base_HIP` (hand kernel `matvec_3d<block_size>`) and `RAJA_HIP`
  (`RAJA::forall` over a `TypedListSegment` of `real_zones`). They compile to the same resources.

### Static resource usage (`-Rpass-analysis=kernel-resource-usage`, `-O3`, `gfx942`)

| Variant | VGPR | SGPR | AGPR | LDS | Scratch (spill) | Occupancy |
|---|---|---|---|---|---|---|
| Base `matvec_3d<256>` | 90 | 90 | 0 | 0 | **0** | **5 waves/SIMD** (VGPR-limited) |
| RAJA `forall…<256>` | 90 | 90 | 0 | 0 | **0** | **5** |

The 54 live pointers push VGPR to 90, capping occupancy at 5/SIMD (not the 8 of the lighter 2D
stencils). No spill, no LDS.

### Why it is latency-bound (and **not** occupancy-bound)

Measured with `rocprofv3` (`--size 1000000`, mean over 300 dispatches):

| Signal | Base | Reading |
|---|---|---|
| `VALUBusy` | 4.0 % | very low → SIMDs ~96 % idle, not compute-bound |
| `MemUnitStalled` | 0.34 % | low issue-stall; not throttled at the memory unit |
| `SALUBusy` | 0.13 % | negligible scalar work |
| Occupancy (static) | 5 | VGPR-limited |

Very low VALU + very low memory-issue stall + achieved bandwidth far below peak ⇒ the wavefronts
spend their time waiting on memory **latency** while servicing 27 independent coefficient streams.

---

## What was tried

### ✅ Wider GPU block-size tunings — KEPT (the win)
The kernel shipped with a single `block_256` tuning. Following the VOL3D / DEL_DOT approach, the
block-size list was widened (HIP/CUDA-shared, default still 256):

```cpp
// before
using gpu_block_sizes_type = integer::make_gpu_block_size_list_type<default_gpu_block_size>; // {256}
// after
using gpu_block_sizes_type = integer::list_type<64, 128, 256, 512, 1024>;
```

Effect: the auto-tuner can now pick the best block size per problem size. `block_512` wins at both
compute-resident sizes (~4–5 % over the shipped `block_256`), and the change avoids the ~25 % cliff
of `block_64`. **Bit-identical** at every size and variant.

### ◻︎ Occupancy lever via `__launch_bounds__(block_size, 2)` — ANALYZED, NO BENEFIT, REVERTED
Because occupancy was VGPR-limited to 5 (not 8), I tested forcing a higher min-blocks hint. It is a
no-op for blocks ≤ 512 (still 90 VGPR / occ 5), but at **`block_1024` the compiler cleanly drops to
64 VGPR / occupancy 8 with no spill**. Despite the occupancy doubling, runtime was unchanged:

| Tuning | occ | runtime @8e6 (no hint) | runtime @8e6 (`,2`) |
|---|---|---|---|
| `block_1024` | 5 → 8 | 0.054645 | 0.054521 (noise) |
| `block_512` (best) | 5 | 0.051045 | 0.050855 (noise) |

This **confirms the kernel is not occupancy-bound** — more resident waves do not help because the
limiter is memory latency across the 27 distinct coefficient streams, consistent with the low
`MemUnitStalled`. Reverted to plain `__launch_bounds__(block_size)`.

### ◻︎ Register-strip / neighbour reuse — NOT VIABLE HERE
A VOL3D-style register march that reuses shared stencil faces between consecutive zones relies on a
**contiguous** linear index range. This loop runs over the `real_zones` indirection (consecutive
`ii` map to consecutive `i` only within a mesh row), so a correct strip would need row metadata
threaded into the kernel for uncertain payoff. The 27 coefficient arrays are streamed once each with
no reuse regardless. Not pursued.

### Not applicable
- **Sum-factorization / redundant-compute removal:** N/A (not a tensor-contraction kernel).
- **LDS re-tiling:** kernel uses no LDS; the only reused operand (`x`) is already served by cache.
- **RAJA loop-policy fix:** `RAJA_HIP` already matches `Base_HIP` at every size.

---

## Size sweep (Average, seconds; **best tuning per size in bold**, all bit-identical)

| size | block_64 | block_128 | block_256 | block_512 | block_1024 |
|---|---|---|---|---|---|
| 1,000,000 (Base) | 0.008272 | 0.006670 | 0.006815 | **0.006564** | 0.006615 |
| 1,000,000 (RAJA) | 0.008376 | 0.006844 | 0.006860 | 0.006555 | **0.006538** |
| 8,000,000 (Base) | 0.064022 | 0.059199 | 0.053822 | **0.051045** | 0.054645 |
| 8,000,000 (RAJA) | 0.064375 | 0.059558 | 0.054179 | **0.051277** | 0.054585 |

Pattern: `block_512` is the best (or tied-best) at both compute-resident sizes; `block_64` is
~25 % slower and `block_128` is also poor at the large size. The shipped `block_256` is never the
best. Checksums: `409996.677…` @1e6, `3279989.683…` @8e6 — identical across all tunings and variants.

---

## Recommendation

Keep the widened block-size list (clean, additive, bit-identical; lets the auto-tuner pick
`block_512` at compute-resident sizes for ~4–5 % over the shipped `block_256` and avoid the slow
`block_64`). This is a **modest** win appropriate for a latency-bound streaming kernel. The occupancy
angle suggested by the VGPR-limited occ-5 profile was tested directly (`block_1024` cleanly reaching
occ 8) and provided **no** speedup, confirming memory latency over the 27 coefficient streams — not
wave count — is the limiter. The structural reuse lever (register-strip) is blocked by the
`real_zones` indirection.

### Reproduce
```
# build
cmake --build build_lc_toss4-amdclang-6.4.1-gfx942 --parallel 48
# measure (helper) — runs Base/RAJA across all block tunings at two sizes
myjob=<jobid> bash scripts/matvec3d_bench.sh final 1000000 8000000
# static resources
#   recompile MATVEC_3D_STENCIL-Hip.cpp with -Rpass-analysis=kernel-resource-usage
# profile
#   rocprofv3 -i 'pmc: VALUBusy MemUnitStalled MemUnitBusy SALUBusy' ...
```
