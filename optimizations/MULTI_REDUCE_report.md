# MULTI_REDUCE HIP Optimization Report (MI300A / gfx942)

**Target:** `Basic_MULTI_REDUCE`, variants `Base_HIP`, `RAJA_HIP`
**Hardware:** AMD Instinct MI300A (gfx942), `amdclang++` 6.4.1, `HSA_XNACK=1`
**Run config:** `--npasses 10 --warmup-perfrun-same`, timing = Average/Minimum combiners, `--size {1000000, 8000000}`, default `num_bins=10`, bin algorithm `RunsRandomSizes`
**Source touched:** `src/basic/MULTI_REDUCE.hpp` (GPU block-size tuning list only; HIP/CUDA-shared, no body changes); helper `scripts/multireduce_bench.sh` added

---

## TL;DR

`MULTI_REDUCE` is an **atomic histogram / multi-reduce**: `values[bins[i]] += data[i]`. The HIP
kernel is already a **heavily engineered, tunable atomic-replication kernel** — it pre-reduces into
**shared-memory replicas** (`shared_replication` slots per bin, lane picks `threadIdx % rep`), then
flushes one atomic per non-zero bin into **global replicas** (`global_replication`, warp picks
`warp % rep`). It ships with two grid mappings (`direct`, `occgs`).

I evaluated the two real GPU knobs:

1. **Atomic replication (`shared`/`global`)** — swept the full grid (`shared ∈ {1,4,16,64}` ×
   `global ∈ {1,2,4,8,16,32}`). **The shipped HIP default (`shared=4`, `global=32`) is already
   near-optimal**: the best alternative is only ~2 % faster at 1e6 and the default *is* the best at
   8e6. Low `global` is catastrophic (`global=1` → **5–6× slower**). ⇒ No win to ship here; the
   default is well-chosen.
2. **GPU block size** — shipped with only `block_256`. Widening the list is the one clean additive
   win and, importantly, lets the auto-tuner avoid a sharp small-block cliff:

| Size | shipped default | best after | speedup vs default | worst small-block |
|---|---|---|---|---|
| 1,000,000 | 0.001346 (`direct_256`) | **0.001309** (`direct_1024`) | **~1.03×** | 0.001464 (`direct_64`) |
| 8,000,000 | 0.002387 (`occgs_256`) | **0.002368** (`occgs_512`) | **~1.01×** | **0.003996 (`direct_64`, ~1.67×)** |

All tunings pass the checksum at every size; `Base_HIP` and `RAJA_HIP` are at parity throughout.

---

## Kernel characterization

- **Operation:** `values[bins[i]] += data[i]` over `N` iterates into `num_bins` bins (default 10).
- **Default workload:** `num_bins=10`, `RunsRandomSizes` — iterates are assigned to bins in
  **contiguous runs**, so adjacent lanes/iterates mostly target the **same bin** ⇒ high intra-wave
  atomic correlation (this is exactly what the replication machinery mitigates).
- **Algorithm:** per block, zero `num_bins × shared_replication` LDS slots → grid-stride loop doing
  **LDS atomic adds** into a lane-spread replica → block reduces its replicas → one **global atomic**
  per non-zero bin into a warp-spread global replica → host sums the global replicas.
- **Two HIP variants:** `Base_HIP` (hand kernel `multi_reduce_atomic_runtime<block_size>`) and
  `RAJA_HIP` (`RAJA::MultiReduceSum` + `forall`), each with two grid mappings (`global_direct`,
  `global_loop_occupancy_grid_stride` = `occgs`).

### Static resource usage (`-Rpass-analysis=kernel-resource-usage`, `-O3`, `gfx942`)

| Variant | VGPR | SGPR | AGPR | LDS | Scratch (spill) | Occupancy |
|---|---|---|---|---|---|---|
| Base `multi_reduce_atomic_runtime<256>` | 22 | 34 | 0 | dynamic (extern) | **0** | **8 waves/SIMD (max)** |

Tiny register footprint, **occupancy already at the ceiling (8)** — so this is **not**
register/occupancy bound. LDS is dynamic (`extern __shared__`, sized `num_bins × shared_replication`,
e.g. 320 B at the default).

### Why it is atomic-contention / overhead bound (not bandwidth, occupancy, or register)

- At 8e6 the runtime (~0.00224 s) implies only **~57 GB/s** of `data`+`bins` traffic — ~1 % of HBM
  peak — so it is **not** bandwidth bound.
- Time grows **sublinearly** with size (1e6→8e6 is only ~1.6×, not 8×): the per-block LDS
  pre-reduction amortizes, leaving LDS-atomic throughput / launch & finalize overhead as the limiter.
- Occupancy is already 8/SIMD with 0 spill ⇒ no occupancy/register lever.

The limiter is **serialization of same-bin atomics** (LDS, then global), which is precisely what the
replication knobs trade against init/finalize overhead.

---

## What was tried

### ◻︎ Atomic-replication sweep — ANALYZED, DEFAULT ALREADY OPTIMAL (not shipped)
Temporarily populated the replication lists and swept `shared ∈ {1,4,16,64} × global ∈ {1,2,4,8,16,32}`
(× both mappings, × both variants):

| Size | best combo | best | shipped default `shared(4)/global(32)` | worst (`global=1`) |
|---|---|---|---|---|
| 1,000,000 | `shared(4)/global(16)` | 0.001286 | 0.001314 (occgs) | 0.002442 |
| 8,000,000 | `shared(4)/global(32)` (occgs) | **0.002234** = default | 0.002234 | 0.013080 |

Findings: (a) the default `shared=4/global=32` is the best (8e6) or within ~2 % of best (1e6);
(b) **global replication dominates** — dropping it to 1 is 5–6× slower; (c) raising `shared` to 64
*hurts* (more LDS slots to init/reduce outweighs reduced contention, since runs already serialize
cheaply in LDS). ⇒ Shipping a large replication grid would add 100s of tunings for ≤2 % — not worth
it; the existing HIP default is well chosen. **Reverted to the empty default lists.**

### ✅ Wider GPU block-size tunings — KEPT (the win)
Shipped with a single `block_256`. Widened to `integer::list_type<64,128,256,512,1024>` (HIP/CUDA-
shared, default still 256). Lets the auto-tuner pick `block_512`/`block_1024` (~1–3 %) **and** avoid
the `direct_64` corner that is **~1.67× slower at 8e6**. The `occgs` mapping is robust across all
block sizes; `direct` degrades badly at small blocks.

### Not applicable / not pursued
- **Warp-aggregated atomics** (reduce same-bin lanes via `shfl`, one atomic per warp): would help the
  high-correlation `RunsRandomSizes` case, but it is a data-distribution-specific **kernel rewrite**
  (new variant), not an additive HIP-only tuning, and would not generalize to the `Random` algorithm.
  Out of scope for this pass.
- **Occupancy / register levers:** none — occupancy is already 8/SIMD, 22 VGPR, 0 spill.
- **RAJA loop-policy fix:** `RAJA_HIP` already matches `Base_HIP` across sizes and mappings.

---

## Block-size sweep (Average, seconds; default replication; best in bold)

| size | direct_64 | occgs_64 | direct_256 | occgs_256 | occgs_512 | direct_1024 | occgs_1024 |
|---|---|---|---|---|---|---|---|
| 1,000,000 (Base) | 0.001396 | 0.001363 | 0.001346 | 0.001348 | 0.001327 | **0.001309** | 0.001320 |
| 8,000,000 (Base) | **0.003996** | 0.002601 | 0.002417 | 0.002387 | **0.002368** | 0.002627 | 0.002384 |

Pattern: `occgs` is robust everywhere; `direct` collapses at small blocks (esp. `direct_64` @8e6).
Large blocks (`512`/`1024`) are best at both sizes. The shipped `block_256` is never the best.
Checksums PASS at every size/tuning (this kernel is `ChecksumConsistency::Inconsistent` — atomic add
order is non-deterministic — so variants agree to ~1e-15 within tolerance rather than bit-exactly).

---

## Recommendation

Keep the widened block-size list (clean, additive, within-tolerance; lets the auto-tuner pick
`block_512`/`block_1024` for ~1–3 % and, more importantly, steer away from the `direct_64` cliff that
is ~1.67× slower at 8e6). This is a **modest** win because the kernel is a well-engineered,
occupancy-saturated atomic histogram whose dominant knob (replication) **already ships at a
near-optimal HIP default** (`shared=4`, `global=32`) — verified by a full replication sweep. The only
larger lever (warp-aggregated atomics) is a distribution-specific kernel rewrite outside the additive
HIP-only scope.

### Reproduce
```
# build
cmake --build build_lc_toss4-amdclang-6.4.1-gfx942 --parallel 48
# block-size sweep (default replication) — runs Base/RAJA × {direct,occgs} × {64..1024}
myjob=<jobid> bash scripts/multireduce_bench.sh blocksweep 1000000 8000000
# replication sweep (temporary): set hip_atomic_{global,shared}_replications_type to
#   integer::list_type<...> in MULTI_REDUCE.hpp, rebuild, then bench
# static resources
#   recompile MULTI_REDUCE-Hip.cpp with -Rpass-analysis=kernel-resource-usage
```
