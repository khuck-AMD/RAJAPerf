# LTIMES HIP Optimization Report (MI300A / gfx942)

**Target:** `Apps_LTIMES`, variants `Base_HIP`, `Lambda_HIP`, `RAJA_HIP` (RAJA has `kernel_`/`launch_` tunings)
**Hardware:** AMD Instinct MI300A (gfx942), `amdclang++` 6.4.1, `HSA_XNACK=1`
**Run config:** `--npasses 10 --warmup-perfrun-same`, timing = Average combiner, sized by `--size` (scales `num_z`); default `num_d/num_g/num_m = 6/32/25`
**Source touched:** `src/apps/LTIMES.hpp` (GPU block-size/shape tuning list only; HIP/CUDA-shared, no body/numerics change); helper `scripts/ltimes_bench.sh` added

---

## TL;DR

`LTIMES` is the discrete-ordinates "L times psi" contraction
`phi(z,g,m) += ell(m,d) * psi(z,g,d)` summed over `d`. The HIP variants map one thread to each
`(m,g,z)` and loop the inner `d` sequentially, accumulating `phi(z,g,m)` in a register and writing it
once. With the default sizes (`num_d=6`, `num_g=32`, `num_m=25`) the inner loop is only **6 trips** and
arithmetic intensity is tiny.

Profiling shows the kernel is **latency-bound at maximum occupancy**, not bandwidth/compute/register
bound: **12 VGPR, 0 scratch, 0 LDS, occupancy 8 waves/SIMD**, `VALUBusy ≈ 13.5 %`,
`MemUnitStalled ≈ 0.68 %`, and only ~0.4 % of peak HBM bandwidth / ~13 GFLOP/s. There is no
register/occupancy headroom and no spill to remove.

The one robust, validated, **bit-identical** lever is **exposing more GPU block shapes** (the kernel
shipped with only `block_256` → thread block `(m,g,z) = (32,4,2)`). `block_size` fixes the m-extent at
32 and splits `block_size/32` across `(g,z)` via the squarest factor pair, so each size is a different
shape with different psi/ell cache reuse and latency hiding:

| size (`num_z`) | best baseline (`block_256`) | best after (`block_1024`) | speedup | worst (`block_32`) |
|---|---|---|---|---|
| 1 000 000  | 0.003876 (Base) | **0.003818** (Base `block_1024`) | **~1.02×** | 0.006787 (~1.78× slower) |
| 8 000 000  | 0.029409 (Base) | **0.029255** (Base `block_1024`) | **~1.01×** | 0.052047 (~1.77× slower) |

The gain over the shipped `block_256` is **modest (~0.5–1.5 %)** because the kernel is already
occupancy-saturated and latency-bound; the real value is letting the auto-tuner pick `block_1024`
(best at every size) and **avoid the ~1.8× `block_32` cliff**. All shapes are **bit-identical** at every
size and variant. `Base` and `Lambda` are at parity; `RAJA_HIP kernel_` carries ~20 % `RAJA::kernel`
abstraction overhead (the `launch_` tuning is within ~3 % of Base).

---

## Kernel characterization

- **Iteration space:** 3D, one thread per `(m,g,z)` (`= num_m·num_g·num_z`), inner `d` loop sequential.
  Default sizes give `num_m·num_g·num_z ≈ 4.17 M` threads, each doing **6 FMAs**.
- **Data / reuse:**
  - `ell(m,d)` — tiny (`num_d·num_m = 150` doubles), fully cached; reused across all `(g,z)`.
  - `psi(z,g,d)` — `8 MB`; **broadcast across the 32 m-threads** (no `m` dependence) → heavy L1 reuse.
  - `phi(z,g,m)` — `33 MB`; accumulated in register over `d`, **one coalesced modify-write** (`m`
    fastest in the layout).
- **Block shape:** `m_block_sz = 32` (fixed, warp-aligned for the `m` index), `(g,z) =`
  squarest-factor-pair of `block_size/32`. `num_m = 25 < 32` → ~22 % of the x-lanes are masked off.
- **Three HIP variants:** `Base_HIP` (hand kernel), `Lambda_HIP` (`ltimes_lam`), `RAJA_HIP`
  (`RAJA::kernel` `kernel_` and `RAJA::launch` `launch_`). All use `__launch_bounds__(block_size)` with
  **no min-blocks**, so there is no HEXHEX-style register-cap regression.

### Static resource usage (`-Rpass-analysis=kernel-resource-usage`, `-O3`, `gfx942`)

| Variant | VGPR | SGPR | Scratch | LDS | Occupancy |
|---|---|---|---|---|---|
| Base `ltimes<32,4,2>` | 12 | 24 | 0 | 0 | **8 waves/SIMD (max)** |
| Lambda `ltimes_lam<32,4,2>` | 12 | 24 | 0 | 0 | **8** |
| RAJA `kernel_` | 14 | 36 | 0 | 0 | **8** |
| RAJA `launch_` | 34 | 54 | 0 | 0 | **8** |

All variants are already at the occupancy ceiling with no spill.

### Why it is latency-bound (not bandwidth / compute / occupancy / register bound)

`rocprofv3` (size 1 000 000, `ltimes` kernel, 150 dispatches):

| Signal | Value | Reading |
|---|---|---|
| `VALUBusy` | 13.5 % | SIMDs idle ~86 % → not compute-bound |
| `SALUBusy` | 6.6 % | notable scalar/address math (RAJA `TypedView` index calc) |
| `MemUnitStalled` | 0.68 % | low issue-stall; not throughput-saturated |
| Occupancy (static) | 8 | already maxed |
| Achieved BW / FLOPs | ~0.4 % peak / ~13 GFLOP/s | far below any roofline → latency/overhead-bound |

With 0 spill, 0 LDS, occupancy 8, a 6-trip inner loop and broadcast psi reuse, the limiter is memory
**latency** and per-thread overhead with too little work to saturate any resource — the same "already
clean, low-intensity" class as VOL3D / DEL_DOT_VEC_2D.

> Note: `MemUnitBusy`/`WriteUnitStalled`/`FetchSize` counters were dropped by the multi-pass scheduler
> on this `rocprofv3` build (as on the other tier-2 kernels), so an exact achieved-bandwidth figure is
> not reported; the classification rests on VALUBusy/MemUnitStalled/occupancy plus the static profile
> and the analytic byte/FLOP counts.

---

## What was tried

### ✅ Wider GPU block-shape tunings — KEPT (the win)

```cpp
// before
using gpu_block_sizes_type =
    integer::make_gpu_block_size_list_type<256, integer::MultipleOf<32>>; // ships {256} only
// after
using gpu_block_sizes_type = integer::list_type<32, 64, 128, 256, 512, 1024>;
```

`block_size` → `(32, g, z)` shapes: 32→(32,1,1), 64→(32,2,1), 128→(32,2,2), 256→(32,4,2),
512→(32,4,4), 1024→(32,8,4). The auto-tuner now picks `block_1024` (best at both sizes) and avoids the
half-empty `block_32` wave. **Bit-identical** at every size/variant.

### ◻︎ `#pragma unroll` on the 6-trip `d`-loop — TESTED, NO EFFECT
Forcing unroll of the inner loop changed Base `block_1024` by < 0.3 % (within run-to-run noise) at both
sizes. The compiler already schedules the short loop well, and the kernel is memory-latency-bound, not
instruction-issue/ILP-bound. Reverted (kept the change minimal).

### ◻︎ LDS staging of `psi` / thread coarsening — ANALYZED, NOT VIABLE (additively)
`psi(z,g,d)` is broadcast across the 32 m-threads, so staging it (or `ell`) in LDS, or coarsening
threads to handle multiple `m`/`g` per thread, would raise arithmetic intensity. But the kernel is
already at **max occupancy with 0 LDS and only 0.68 % memory-issue stall** — the bottleneck is latency,
which LDS staging does not directly remove, and the redundant psi loads are already absorbed by L1.
These are invasive rewrites of the kernel body with low expected payoff here; deferred.

### ◻︎ `m_block_sz` vs `num_m = 25` lane waste — NOT VIABLE
The ~22 % masked x-lanes come from warp-aligning the `m` index at 32. Shrinking `m_block_sz` below 32
would de-align the coalesced `phi` write and split warps awkwardly; it is dictated by `num_m` (a
runtime input), not a safe static tuning.

### Not applicable
- **Register/occupancy/spill levers:** none — 12 VGPR, 0 spill, occupancy already 8.
- **`__launch_bounds__` min-blocks (the INTSC_HEXHEX win):** N/A — already no min-blocks, occupancy maxed.
- **RAJA loop-policy fix:** `RAJA_HIP launch_` already tracks Base; `kernel_`'s overhead is intrinsic to
  `RAJA::kernel`.

---

## Size sweep (Average, seconds; best tuning per size in bold, all bit-identical)

| size | Base block_256 | Base block_1024 | Lambda block_1024 | RAJA launch_1024 | best | vs block_256 |
|---|---|---|---|---|---|---|
| 1 000 000 | 0.003876 | **0.003818** | 0.003808 | 0.003937 | Lambda `block_1024` | ~1.02× |
| 8 000 000 | 0.029409 | **0.029255** | 0.029423 | 0.029946 | Base `block_1024` | ~1.01× |

`block_32` is ~1.78× slower than `block_1024` at both sizes (half-empty 32-lane wave, poor latency
hiding). Mid shapes (64/128/256/512) are within ~1–2 % of each other. Checksums:
`24977239.764896481345` @1e6, `199832446.94850507753` @8e6 — identical across all tunings/variants.

---

## Recommendation

Keep the widened block-shape list (clean, additive, bit-identical; lets the auto-tuner choose
`block_1024` for ~0.5–1.5 % over the shipped `block_256` and avoid the ~1.8× `block_32` cliff). This is
a **modest** win, appropriate for a latency-bound kernel that is already at maximum occupancy with no
spill and very low arithmetic intensity. The structural levers that could raise arithmetic intensity
(LDS staging of the broadcast `psi`, thread coarsening) are invasive body rewrites with low expected
payoff given the max-occupancy / low-issue-stall profile, and are left as documented future work.

### Reproduce
```
# build
cmake --build build_lc_toss4-amdclang-6.4.1-gfx942 --parallel 48
# measure (helper) — runs Base/Lambda/RAJA across all block shapes
myjob=<jobid> bash scripts/ltimes_bench.sh final 1000000 8000000
# static resources
#   recompile LTIMES-Hip.cpp with -Rpass-analysis=kernel-resource-usage
# profile
#   rocprofv3 -i 'pmc: VALUBusy MemUnitStalled SALUBusy' ...
```
