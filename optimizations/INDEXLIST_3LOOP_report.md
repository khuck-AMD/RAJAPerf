# INDEXLIST_3LOOP HIP Optimization Report (MI300A / gfx942)

**Target:** `Basic_INDEXLIST_3LOOP`, variants `Base_HIP`, `RAJA_HIP`
**Hardware:** AMD Instinct MI300A (gfx942), `amdclang++` 6.4.1, `HSA_XNACK=1`
**Run config:** `--npasses 10 --warmup-perfrun-same`, timing = Average/Minimum combiners, `--size {1000000, 8000000}`
**Source touched:** `src/basic/INDEXLIST_3LOOP.hpp` (GPU block-size tuning list only; HIP/CUDA-shared, no body changes); helper `scripts/indexlist3_bench.sh` added

---

## TL;DR

`INDEXLIST_3LOOP` is a **stream compaction** (gather indices of negative `x`) done in three phases
per rep: (1) a **flag map** `counts[i] = (x[i] < 0) ? 1 : 0`, (2) an **exclusive scan** over `counts`,
(3) a **scatter** `list[counts[i]] = i` for flagged entries, then a host read-back of the output
length. The Base scan is **rocPRIM `exclusive_scan`**; the RAJA scan is `RAJA::exclusive_scan_inplace`.

A kernel trace (8e6, Base) shows the GPU time is split three ways — **scan ~45 %, flag map ~31 %,
scatter ~24 %** — and the two maps already run at ~3 TB/s (HBM-saturated). So the work is split
between a library scan we cannot tune via the suite's `block_size` and two bandwidth-bound maps that
are already saturated at `block_256`.

The one clean additive change is **widening the GPU block-size list** (shipped with only `block_256`).
The gain is small (the default is already near-optimal); its real value is letting the auto-tuner take
`block_512` and **avoid the small-block cliff**:

| Size | shipped (`block_256`) | best after | speedup | worst small block |
|---|---|---|---|---|
| 1,000,000 | 0.004403 (Base) / 0.004368 (RAJA) | **0.004337** (RAJA `block_1024`) | ~1.01× | 0.005049 (`block_64`) |
| 8,000,000 | 0.013174 (Base) / 0.012995 (RAJA) | **0.012887** (RAJA `block_512`) | ~1.01× | **0.019936 (`block_64`, ~1.51×)** |

All tunings are **bit-exact** to baseline at every size (this kernel is `ChecksumConsistency::Consistent`,
zero tolerance — and every tuning produced the identical checksum). `Base_HIP`/`RAJA_HIP` are at parity.

---

## Kernel characterization

- **Phases (per rep):**
  1. `indexlist_conditional<block_size>`: `counts[i] = (x[i] < 0) ? 1 : 0` — trivial bandwidth-bound map.
  2. **Exclusive scan** over `counts[0..N]` — rocPRIM (`Base_HIP`) or `RAJA::exclusive_scan_inplace`
     (`RAJA_HIP`).
  3. `indexlist_make_list<block_size>`: if `counts[i] != counts[i+1]` then `list[counts[i]] = i`;
     thread `iend-1` writes the length — trivial bandwidth-bound scatter.
  - A per-rep `hipStreamSynchronize` / `res.wait()` is required to read the output length to the host.
- **`block_size` reach:** tunes the two map kernels for both variants, **and** the RAJA scan; it does
  **not** reach the rocPRIM scan in `Base_HIP` (rocPRIM picks its own launch config).
- **Two variants:** `Base_HIP` (hand maps + rocPRIM scan) and `RAJA_HIP` (RAJA forall maps + RAJA scan).

### Static / trace profile (`-O3`, `gfx942`)

- Map kernels: tiny (≈8–10 VGPR, 0 spill, occupancy 8) — pure streaming.
- GPU-time breakdown (rocprofv3 `--kernel-trace`, 8e6, Base): **scan 45.2 %, conditional 31.2 %,
  make_list 23.5 %.** The maps achieve ~3 TB/s, i.e. they are HBM-bandwidth saturated.

### Why block size barely moves the needle

For `Base_HIP`, runtime is essentially flat across `block_128…1024` (e.g. 8e6: 0.01317 / 0.01305 /
0.01307): the rocPRIM scan is fixed and the maps are already bandwidth-saturated at ≥256. Only
`block_64` is clearly worse (it under-utilizes memory throughput). For `RAJA_HIP`, larger blocks help
its scan slightly (`block_512` best). Net: the kernel is **scan + bandwidth bound**, with no
register/occupancy headroom and no compute headroom to exploit.

---

## What was tried

### ✅ Wider GPU block-size tunings — KEPT (modest/defensive win)
Shipped with a single `block_256`. Widened to `integer::list_type<64,128,256,512,1024>` (HIP/CUDA-
shared, default still 256). Lets the auto-tuner pick `block_512`/`block_1024` (~1 %) and, more
importantly, **avoid `block_64`/`block_128`**, which are up to ~1.5× slower at 8e6. Bit-exact at every
size.

```cpp
// before
using gpu_block_sizes_type = integer::list_type<default_gpu_block_size>; // {256}
// after
using gpu_block_sizes_type = integer::list_type<64,128,256,512,1024>;
```

### ◻︎ Reducing per-rep sync / fusing phases — NOT VIABLE additively
The host read-back of the compacted length forces a per-rep sync, and the scan must sit between the
flag and scatter phases, so the three-phase structure can't be fused without a kernel rewrite (e.g. a
single-pass decoupled-look-back compaction). That is a structural rewrite, not an additive HIP-only
tuning, and would have to re-derive rocPRIM-grade scan performance to beat the current path. Out of
scope.

### ◻︎ Tuning the scan — NOT REACHABLE (Base) / already covered (RAJA)
`Base_HIP` delegates the scan to rocPRIM, which is already a well-tuned library primitive and is not
parameterized by the suite's `block_size`. `RAJA_HIP`'s scan *is* parameterized, and the widened list
now exercises it.

### Not applicable
- **Occupancy/register/LDS levers:** map kernels are tiny (occ 8, 0 spill, no LDS); nothing to tune.
- **RAJA loop-policy fix:** `RAJA_HIP` already matches `Base_HIP` at every size.

---

## Block-size sweep (Average, seconds; best per size in bold; all bit-exact)

| size | block_64 | block_128 | block_256 | block_512 | block_1024 |
|---|---|---|---|---|---|
| 1,000,000 (Base) | 0.005049 | 0.004454 | 0.004403 | 0.004399 | 0.004401 |
| 1,000,000 (RAJA) | 0.004947 | 0.004431 | 0.004368 | 0.004341 | **0.004337** |
| 8,000,000 (Base) | 0.019936 | 0.014416 | 0.013174 | **0.013049** | 0.013065 |
| 8,000,000 (RAJA) | 0.019775 | 0.014336 | 0.012995 | **0.012887** | 0.012937 |

Pattern: `block_256` is already near-optimal; `block_512` is marginally best; `block_64`/`block_128`
are progressively worse (under-utilized bandwidth on the two map kernels). Checksums are identical
across all tunings (`250296156747.42…` @1e6, `16001643149306.17…` @8e6).

---

## Recommendation

Keep the widened block-size list (clean, additive, bit-exact). It is a **modest** win — the kernel is
scan- and bandwidth-bound, the two map kernels are already HBM-saturated at `block_256`, and the Base
scan is a fixed rocPRIM primitive — so the main benefit is letting the auto-tuner take `block_512`
(~1 %) and steer away from the `block_64` cliff (~1.5× slower at 8e6). The only larger lever, a
single-pass fused compaction that removes the separate scan and per-rep sync, is a structural kernel
rewrite outside the additive HIP-only scope and would have to match rocPRIM scan throughput to win.

### Reproduce
```
# build
cmake --build build_lc_toss4-amdclang-6.4.1-gfx942 --parallel 48
# sweep — runs Base/RAJA across {64..1024}
myjob=<jobid> bash scripts/indexlist3_bench.sh blocksweep 1000000 8000000
# GPU-time breakdown
myjob=<jobid> rocprofv3 --kernel-trace -- ./build_.../bin/raja-perf.exe \
    -k Basic_INDEXLIST_3LOOP -v Base_HIP --size 8000000 --npasses 1
```
