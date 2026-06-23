# REDUCE_STRUCT HIP Optimization Report (MI300A / gfx942)

**Target:** `Basic_REDUCE_STRUCT`, variants `Base_HIP`, `RAJA_HIP`
**Hardware:** AMD Instinct MI300A (gfx942), `amdclang++` 6.4.1, `HSA_XNACK=1`
**Run config:** `--npasses 10 --warmup-perfrun-same`, timing = Average/Minimum combiners, `--size {1000000, 8000000}`
**Source touched:** `src/basic/REDUCE_STRUCT.hpp` (GPU block-size tuning list only; HIP/CUDA-shared, no body changes); helper `scripts/reducestruct_bench.sh` added

---

## TL;DR

`REDUCE_STRUCT` is a **6-way reduction** over two arrays: `xsum/ysum` (sum), `xmin/ymin` (min),
`xmax/ymax` (max), i.e. a fused DOT + min + max that streams `x[i]`, `y[i]` (16 B/iterate) and emits
6 scalars. It is a **bandwidth/atomic-bound reduction**.

The kernel already ships a rich tuning matrix — Base hand kernel (`blkatm`) and three RAJA reducers
(`blkatm`, `blkdev`, `blkdev…new` = `RAJA::expt::Reduce`), each × two grid mappings
(`direct`, `occgs`) — but only at a single **`block_256`**. Baseline timings span **>25×** across
those tunings; the `direct` mapping is **catastrophic** because it launches `N/block_size` blocks,
each firing 6 global atomics into the same 6 addresses.

The one clean additive win is **widening the GPU block-size list** (the kernel shipped with only
`block_256`). Larger blocks mean fewer blocks ⇒ fewer final global atomics, which is the dominant
cost of this reduction:

| Size | best baseline (`*_256`) | best after | speedup |
|---|---|---|---|
| 1,000,000 | 0.001765 (`blkatm_occgs_256`) | **0.001568** (`blkatm_occgs_1024`) | **~1.13×** |
| 8,000,000 | 0.003313 (`blkatm_occgs_256`) | **0.003069** (`blkatm_occgs_1024`) | **~1.07×** |

All 40 tunings pass the checksum at every size; `Base_HIP`/`RAJA_HIP` parity holds within the
best (occgs) family. Versus the worst tuning the gap is enormous (`blkdev_direct_new_64` ≈ **1.03 s**
@8e6, ~335× the best) — exposing more block sizes also lets the auto-tuner avoid those corners.

---

## Kernel characterization

- **Operation:** `for i: xsum+=x[i]; xmin=min(..,x[i]); xmax=max(..,x[i]); ` (and same for `y`),
  then `center = sum/N`. Streams 2 arrays, low arithmetic intensity.
- **Base HIP kernel:** per-thread partials in **dynamic LDS** (6 × `block_size` doubles), block-level
  binary-tree reduction, then thread 0 does 6 global atomics (`add`/`min`/`max`). Grid is capped by
  the mapping helper.
- **Variants/tunings shipped:** `Base_HIP` = `blkatm` × {`direct`,`occgs`}; `RAJA_HIP` = `blkatm`,
  `blkdev`, `blkdev…new` (`RAJA::expt::Reduce`) × {`direct`,`occgs`}. All previously at `block_256`.

### Static resource usage (`-Rpass-analysis=kernel-resource-usage`, `-O3`, `gfx942`)

| Variant | VGPR | SGPR | AGPR | LDS | Scratch (spill) | Occupancy |
|---|---|---|---|---|---|---|
| Base `reduce_struct<256>` | 18 | 43 | 0 | dynamic (≈12 KB/block) | **0** | 8 *static* |

VGPR/SGPR are tiny, 0 spill. The static "8" ignores **dynamic LDS**: the kernel allocates
`6 × block_size × 8 B` (12 KB at `block_256`), so true occupancy is **LDS-limited** (~5 waves/SIMD at
256). This is exactly why block size matters — it sets both the LDS footprint and the block count.

### Why it is bandwidth/atomic-bound (and the `direct` mapping is fatal)

- The best tuning at 8e6 reaches only ~39 GB/s of `x`+`y` traffic — well under HBM peak — so the
  limiter is reduction/atomic overhead and memory latency, not raw bandwidth saturation.
- **Grid mapping dominates:** `direct` launches `N/block_size` blocks. At 8e6 / `block_256` that is
  31 250 blocks each doing 6 atomics on 6 shared addresses ⇒ **0.256 s** (Base) — ~78× slower than
  `occgs`, which caps the grid to roughly the occupancy-resident block count (few hundred) and does
  far fewer atomics. `occgs` is the right mapping; it already ships.

---

## What was tried

### ✅ Wider GPU block-size tunings — KEPT (the win)
Shipped with a single `block_256`. Widened to `integer::list_type<64,128,256,512,1024>` (HIP/CUDA-
shared, default still 256). For the best (`occgs`) family, **larger blocks are faster** — fewer
blocks ⇒ fewer final global atomics and better tree-reduction amortization — for ~1.07–1.13× over
the shipped `block_256`. It also lets the auto-tuner avoid the catastrophic small-block + `direct`
corners.

```cpp
// before
using gpu_block_sizes_type = integer::make_gpu_block_size_list_type<default_gpu_block_size>; // {256}
// after
using gpu_block_sizes_type = integer::list_type<64,128,256,512,1024>;
```

### ◻︎ Default grid mapping — already correct, no change
The `direct` mapping is pathological for this atomic reduction, but `occgs` (occupancy grid-stride)
already ships and the auto-tuner selects it as best at every size. No source change needed; the
report documents the ~25–335× spread so the slow tunings are understood, not accidentally selected.

### Not applicable / not pursued
- **Occupancy/register levers:** 18 VGPR, 0 spill; occupancy is LDS- (not VGPR-) limited and already
  handled by block-size choice.
- **LDS reduction in the body:** the 6× `block_size` LDS layout is intrinsic to the shipped Base
  kernel; reducing it (e.g. warp-shuffle partials) would be a kernel rewrite, and the RAJA `blkdev`
  reducers already provide a shuffle-based alternative that the auto-tuner compares against.
- **RAJA vs Base:** RAJA `blkatm_occgs` is the fastest variant; Base `blkatm_occgs` is close. Both
  preserved.

---

## Block-size sweep (Average, seconds; best per size in bold; all PASS)

| size | best (variant/tuning) | `blkatm_occgs_256` (shipped best) | worst |
|---|---|---|---|
| 1,000,000 | **0.001568** (RAJA `blkatm_occgs_1024`) | 0.001765 | 0.128606 (`blkdev_direct_new_64`) |
| 8,000,000 | **0.003069** (RAJA `blkatm_occgs_1024`) | 0.003313 | 1.027726 (`blkdev_direct_new_64`) |

Pattern: within the good (`occgs`) family, `block_1024` > `512` > `256` > `128`; `direct` and tiny
blocks are disastrous (more blocks ⇒ more contending atomics). Checksums: 40/40 PASS at each size
(this kernel is `ChecksumConsistency::Inconsistent` — atomic reduction order is non-deterministic —
so variants agree within tolerance rather than bit-exactly).

---

## Recommendation

Keep the widened block-size list (clean, additive, within-tolerance). It gives ~1.07–1.13× over the
shipped `block_256` for the best (`occgs`) reducer by cutting the number of final global atomics, and
lets the auto-tuner avoid the `direct`/small-block tunings that are up to ~335× slower. This is a
**solid, modest** win — the largest of the bandwidth-bound family looked at — appropriate for a
reduction whose cost is dominated by atomics + memory latency rather than raw streaming bandwidth.
No body change is needed: the correct grid mapping (`occgs`) and the alternative RAJA reducers
already ship and are compared by the tuner.

### Reproduce
```
# build
cmake --build build_lc_toss4-amdclang-6.4.1-gfx942 --parallel 48
# sweep — runs Base/RAJA × {blkatm,blkdev,new} × {direct,occgs} × {64..1024}
myjob=<jobid> bash scripts/reducestruct_bench.sh blocksweep 1000000 8000000
# static resources
#   recompile REDUCE_STRUCT-Hip.cpp with -Rpass-analysis=kernel-resource-usage
```
