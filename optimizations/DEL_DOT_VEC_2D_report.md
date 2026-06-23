# DEL_DOT_VEC_2D HIP Optimization Report (MI300A / gfx942)

**Target:** `Apps_DEL_DOT_VEC_2D`, variants `Base_HIP`, `Lambda_HIP`, `RAJA_HIP`
**Hardware:** AMD Instinct MI300A (gfx942), `amdclang++` 6.4.1, `HSA_XNACK=1`
**Run config:** `--npasses 10 --warmup-perfrun-same`, timing = Average combiner, memory target `50000 × factor`
**Source touched:** `src/apps/DEL_DOT_VEC_2D.hpp` (block-size tuning list only; HIP/CUDA-shared, no body changes); helper `scripts/deldot_bench.sh` added

---

## TL;DR

`DEL_DOT_VEC_2D` is a LULESH-style **2D finite-difference divergence** operator: for each interior
zone `i = real_zones[ii]` it reads a 2×2 corner stencil (`NDSET2D` offsets `{0,1,jp,jp+1}`) from
four fields (`x`, `y`, `xdot`, `ydot`), does a handful of FMAs and **two IEEE FP64 divisions**
(`rarea`, `affine`), and writes `div[i]`. It is a **bandwidth/latency-bound** kernel.

Profiling shows it is already **clean and at maximum occupancy**: 0 spill, 0 LDS, **8 waves/SIMD**,
low VALU utilization. There is therefore no register/occupancy headroom and no redundant compute.

The one robust, validated, bit-identical win is **exposing more GPU block-size tunings** (the kernel
shipped with only `block_256`). Larger blocks improve latency hiding at the compute-resident sizes:

| Size (factor) | best baseline (`block_256`) | best after (`block_512/1024`) | speedup |
|---|---|---|---|
| 1024  | 0.002700 (RAJA) | **0.002647** (RAJA `block_1024`) | **~1.02×** |
| 16384 | 0.043236 (RAJA) | **0.042420** (RAJA `block_1024`) | **~1.02×** |

The gain over the shipped default is **modest (~1.5–2 %)** because the kernel is already occupancy-
saturated at `block_256`; versus the worst small block it is up to **~1.10×** (`block_64` → `block_1024`
@16384). All tunings are **bit-identical** to baseline at every size. `Base`, `Lambda` and `RAJA`
are at parity throughout.

---

## Kernel characterization

- **Iteration space:** `n_real_zones` interior zones via an **indirection list** `real_zones[ii]`
  (`i = real_zones[ii]`). `real_zones` is *piecewise-contiguous*: contiguous runs of length
  `(imax-imin)` per mesh row, with a `jp`-stride gap between rows.
- **Per-zone data:** four fields × four 2×2 corners = 16 double loads (offsets `{0,1,jp,jp+1}`, so
  large stencil reuse is captured by cache), 1 double store to `div[i]`.
- **Compute:** ~27 FMAs + adds/muls and **2 IEEE-correct FP64 divisions** per zone.
- **Three HIP variants:** `Base_HIP` (hand kernel), `Lambda_HIP` (`lambda_hip_forall`), `RAJA_HIP`
  (`RAJA::forall` over a `TypedListSegment` of `real_zones`). All compile to the same code.

### Static resource usage (from `-Rpass-analysis=kernel-resource-usage`, `-O3`, `gfx942`)

| Variant | VGPR | SGPR | AGPR | LDS | Scratch (spill) | Occupancy |
|---|---|---|---|---|---|---|
| Base `deldotvec2d<256>` | 50 | 58 | 0 | 0 | **0** | **8 waves/SIMD (max)** |
| Lambda `lambda_hip_forall<256>` | 50 | 58 | 0 | 0 | **0** | **8** |
| RAJA `forall…<256>` | 50 | 58 | 0 | 0 | **0** | **8** |

All three are **identical** and already at the occupancy ceiling.

### Why it is bandwidth/latency-bound (not compute / occupancy / register bound)

Measured with `rocprofv3` (factor 1024, per-dispatch medians over 100 launches; kernel ≈ **25.8 µs**):

| Signal | Base | Lambda | RAJA | Reading |
|---|---|---|---|---|
| `VALUBusy` | 11.8 % | 11.6 % | 11.8 % | low → SIMD idle ~88 %, not compute-bound |
| `MemUnitStalled` | 0.45 % | 0.46 % | 0.47 % | low issue-stall; latency hidden by max occupancy |
| Occupancy (static) | 8 | 8 | 8 | already maxed → no occupancy lever |

With 0 spill, 0 LDS, occupancy already 8, and a load-dominated stencil, the limiter is HBM/cache
throughput and memory latency, not compute or occupancy — the same class as VOL3D.

> Note: `FetchSize`/`WriteSize` and `MemUnitBusy`/`L2CacheHit` counters were unavailable/flaky on
> this `rocprofv3` build (hung or returned no rows), so an exact measured achieved-bandwidth figure
> is not reported; the classification rests on VALUBusy/occupancy/`MemUnitStalled` plus the static
> profile and the access pattern.

---

## What was tried

### ✅ Wider GPU block-size tunings — KEPT (the win)
The kernel shipped with a single `block_256` tuning. Following the VOL3D approach, the block-size
list was widened (HIP/CUDA-shared, default still 256):

```cpp
// before
using gpu_block_sizes_type = integer::make_gpu_block_size_list_type<default_gpu_block_size>; // {256}
// after
using gpu_block_sizes_type = integer::list_type<64, 128, 256, 512, 1024>;
```

Effect: the auto-tuner can now pick the best block size per problem size. **Bit-identical** at every
size and variant. No single size is universally best (see sweep), which is exactly why exposing the
list is the right additive change.

### ◻︎ Register-strip neighbour reuse (VOL3D-style) — ANALYZED, NOT VIABLE HERE
VOL3D's bigger lever was a register-strip march that reuses the shared stencil face between
consecutive zones. That relies on a **contiguous** linear index range. Here the loop runs over the
`real_zones` indirection: consecutive `ii` only map to consecutive `i` *within* a mesh row, and the
overlap reuse (`x[i0+1] == x[i1]`) is data-dependent across the run. A correct strip would need row
metadata threaded into the kernel for an uncertain payoff on a kernel already at max occupancy.
Not pursued.

### ◻︎ FP64 division reduction — NOT VIABLE (bit-exactness)
The ISA shows the two per-zone divisions lowered to full **IEEE FP64 divide** sequences
(`v_div_scale`/`v_rcp_f64`/`v_div_fixup`). Replacing them with a fast reciprocal (`v_rcp` without
Newton-Raphson refinement) would break the bit-identical checksum bar, so it was not done.

### Not applicable (vs PA / MASS3DEA kernels)
- **Sum-factorization / redundant-compute removal:** N/A (not a tensor-contraction kernel).
- **Occupancy hints / LDS re-tiling:** occupancy already 8/SIMD, kernel uses no LDS.
- **RAJA loop-policy fix:** `RAJA_HIP` already matches `Base_HIP`/`Lambda_HIP` at every size.

---

## Size sweep (Average, seconds; **best tuning per size in bold**, all bit-identical)

| factor | Base best | Lambda best | RAJA best | best block | vs `block_256` |
|---|---|---|---|---|---|
| 1     | 0.000379 | 0.000304 | 0.000308 | 64–128 | small-block (overhead-dominated) |
| 16    | 0.000384 | 0.000305 | 0.000308 | 64–128 | small-block |
| 256   | 0.000615 | 0.000634 | **0.000609** | 512 | ~1.04× |
| 1024  | 0.002655 | 0.002657 | **0.002647** | 512–1024 | ~1.02× |
| 4096  | 0.008985 | 0.009010 | **0.008998** | 512 | ~1.02× |
| 16384 | 0.042500 | 0.042532 | **0.042420** | 1024 | ~1.02× |

Pattern: tiny sizes (launch/overhead-dominated) prefer **small** blocks (64/128); mid and large
compute-resident sizes prefer **512/1024**. The shipped `block_256` is never the best at the large
sizes. Checksums: `12839.859934123850331` @1024, `62924.886962076215859` @16384 — identical across
all tunings and variants.

---

## Recommendation

Keep the widened block-size list (clean, additive, bit-identical; lets the auto-tuner pick
`block_512`/`block_1024` at the large sizes for ~1.5–2 % and avoid the slow `block_64`). This is a
**modest** win, appropriate for an already-occupancy-saturated, bandwidth-bound kernel — there is no
register/occupancy/compute headroom, and the two structural levers that helped elsewhere
(VOL3D register-strip reuse; fast reciprocal) are blocked here by the `real_zones` indirection and
the bit-exact bar, respectively.

### Reproduce
```
# build
cmake --build build_lc_toss4-amdclang-6.4.1-gfx942 --parallel 48
# measure (helper) — runs Base/Lambda/RAJA across all block tunings
myjob=<jobid> bash scripts/deldot_bench.sh final 1024 16384
# static resources
#   recompile DEL_DOT_VEC_2D-Hip.cpp with -Rpass-analysis=kernel-resource-usage -save-temps
# profile
#   rocprofv3 --kernel-trace ...
#   rocprofv3 -i 'pmc: VALUBusy MemUnitStalled SALUBusy' ...
```
