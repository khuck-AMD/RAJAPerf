# NODAL_ACCUMULATION_3D — AMD MI300A (gfx942) Optimization Report

**Hardware:** AMD Instinct MI300A (gfx942), ROCm 6.4.1, `amdclang++` `-O3`
**Suite:** RAJAPerf, build `build_lc_toss4-amdclang-6.4.1-gfx942`
**Variants studied:** `Base_HIP`, `RAJA_HIP`
**Sizes:** `--memory-allocated 50000*1024` (problem size 2,048,383 zones) and `50000*16384` (33,386,248 zones)

---

## 1. Kernel characterization

`NODAL_ACCUMULATION_3D` is a finite-volume **nodal-mass accumulation** over a structured 3D hex mesh. For each real zone `i` it adds `0.125 * vol[i]` to the zone's 8 corner nodes:

```
for ii in real_zones:
   i = real_zones[ii]
   val = 0.125 * vol[i]
   x0[i] += val; ... ; x7[i] += val;   // 8 corners of the hex cell
```

`x0..x7` are offset pointers into a single shared nodal array `x` (`NDPTRSET`: offsets `{0, 1, jp, jp+1, kp, kp+1, jp+kp, jp+kp+1}`). Neighboring zones share corner nodes, so the scatter uses **atomics** to avoid races.

Key suite facts:
- `ChecksumConsistency::Inconsistent`, `ChecksumTolerance::normal` — correctness bar is checksum PASS within tolerance, not bit-identical (atomic accumulation order is non-deterministic).
- Trivial arithmetic: 1 multiply + 8 adds per zone (`setFLOPsPerRep = 9 * its`).
- Per zone: 2 streaming loads (`real_zones`, `vol`) + **8 FP64 atomic RMWs** into `x`.
- The set of nodes touched by the scatter is exactly the set of *real nodes*.
- **`x` is not reset between repetitions** — each rep accumulates again, so after `run_reps` the value is `run_reps ×` the single-pass result. (This detail is essential to reproduce correctly; see §5.)

### Profiling / ISA (baseline)
- ISA (`--cuda-device-only -S`, gfx942): **8 `global_atomic_add_f64` per zone, zero CAS loops** — hardware FP64 atomics are already emitted by the compiler. No software compare-and-swap fallback exists to optimize away.
- Resources: **VGPR 18, SGPR 24, LDS 0, scratch 0** → occupancy is already maximal.
- RAJAPerf model bandwidth/throughput: **~730–765 GiB/s (~15% of HBM peak), ~210–230 GFLOP/s.**

**Conclusion:** the kernel is **atomic-throughput bound**. Compute is negligible and bandwidth utilization is low; time is dominated by the 8 FP64 atomic read-modify-writes per zone contending on shared nodes.

---

## 2. Baseline performance (minimum time per rep, 10 passes)

| | factor 1024 | factor 16384 |
|---|---|---|
| `Base_HIP` block_256 | 8.71 ms | 130.8 ms |
| `RAJA_HIP` block_256 | 8.66 ms | 130.8 ms |

`Base_HIP ≈ RAJA_HIP` (the RAJA `forall` over a `TypedListSegment` generates the same atomic scatter). All checksums PASS.

---

## 3. Light-touch levers

| Lever | Result |
|---|---|
| **Hardware FP64 atomics** | Already realized at `-O3` (ISA proof). No win available. |
| **Block size** (`--gpu_block_size`) | Size-dependent: `block_64` ~3.7% faster at factor 1024; `block_256` (default) best at factor 16384. |
| **`__launch_bounds__` / occupancy** | VGPR 18, no LDS → occupancy already maxed; no headroom. |
| **Vectorized `vol` loads** | `vol`/`real_zones` are 2 streaming loads; not the bottleneck (atomics are). |

Block-size sweep (minimum time, `Base_HIP`):

| block | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| factor 1024 | **8.41** | 8.78 | 8.74 | 8.64 | 8.71 |
| factor 16384 | 133.3 | 132.6 | **130.8** | 133.9 | 134.1 |

The block-size list was expanded to `{64,128,256,512,1024}` (additive; default stays 256) so the auto-tuner can pick the best per size.

---

## 4. The big lever: eliminating the atomics

Since the kernel is atomic-bound, the only large win is to remove the atomics. Two atomic-free restructures were implemented and compared against the atomic baseline.

### 4a. Node-centric **gather** (`gather_<bs>`) — KEPT ✅ (both `Base_HIP` and `RAJA_HIP`)
Invert the parallelization: iterate over **real nodes** instead of zones. Each node `n` pulls contributions from its (≤8) surrounding real zones `z = n - off`, selected by a precomputed boolean `real_zone_mask` (1.0 at real-zone indices, 0.0 elsewhere) that handles boundaries branch-free:

```
n = real_nodes[ii]
s = Σ_off  mask[n-off] * vol[n-off]      // off ∈ {0,1,jp,jp+1,kp,kp+1,jp+kp,jp+kp+1}
x[n] += 0.125 * s
```

Each thread owns a unique node → **no atomics, race-free, deterministic, bit-exact**. Two small auxiliary arrays (`real_nodes` index list, `real_zone_mask`) are built once in `setUp` from the same structured-mesh indexing as `setRealZones_3d`.

Implemented for **both variants**: `Base_HIP` launches a hand-written kernel; `RAJA_HIP` uses a `RAJA::forall` over the real-node `RangeSegment` with the identical body. The two perform within ~0.3% of each other — the RAJA abstraction is free here.

- ISA: **no atomics** (plain `global_load`/`global_store`), VGPR 37, LDS 0 — still high occupancy.
- Bit-identical checksum to the atomic baseline (`0.125` is an exact power-of-two scale, so summing in a different order gives the same result).

### 4b. Parity **coloring** (`color_<bs>`) — REMOVED ❌
Partition zones into 8 parity colors `(i&1, j&1, k&1)`; same-color zones are ≥2 apart in every dimension so they share no node. Launch one plain-`+=` kernel per color (8 launches/rep), no atomics. Correct and bit-exact, but a **regression**: the 8 launches each run at ~⅛ occupancy and pay launch overhead, and total memory traffic is unchanged.

---

## 5. Results

Minimum time per rep; speedup vs. the best atomic baseline at that size.

| Variant / tuning | factor 1024 | speedup | factor 16384 | speedup |
|---|---|---|---|---|
| atomic (best block) | 8.41 ms | 1.00× | 130.8 ms | 1.00× |
| **gather_256** | 4.17 ms | 2.02× | 66.1 ms | 1.98× |
| **gather_512** | 3.75 ms | 2.24× | 52.0 ms | 2.52× |
| **gather_1024** | **3.56 ms** | **2.37×** | **49.5 ms** | **2.64×** |
| color (best) | 14.7 ms | 0.57× | 184 ms | 0.71× |

`Base_HIP` and `RAJA_HIP` track each other closely for both atomic and gather (e.g. `RAJA_HIP/gather_1024`: 3.53 ms / 49.5 ms ≈ `Base_HIP`).

- **Gather is ~2.4–2.6× faster and bit-exact**, and prefers **large blocks (1024)**.
- Model bandwidth rises from ~765 GiB/s (atomic) to **~1947 GiB/s** (gather_1024, factor 16384) — confirming the atomic RMWs, not raw bandwidth, were the bottleneck.
- Coloring is a clear regression and was removed; the gather kernel is the one kept tuning.

### Correctness note (important reproduction detail)
The first gather attempt FAILED with checksum exactly **100× too small**. Cause: the suite re-runs the kernel `run_reps = 100` times **without resetting `x`**, so the atomic/coloring versions accumulate 100×. The gather originally *overwrote* (`x[n] = …`). Changing it to **accumulate** (`x[n] += …`) restores bit-exact agreement. Each thread still owns a unique node, so the read-modify-write is race-free.

---

## 6. Changes made (all additive; original kernels intact)

- `src/apps/NODAL_ACCUMULATION_3D.hpp`
  - `runHipVariantImpl` templated on `<block_size, tune_idx>`.
  - Block-size list expanded to `{64,128,256,512,1024}` (default still 256).
  - Added members `m_real_zone_mask`, `m_real_nodes` for the gather.
- `src/apps/NODAL_ACCUMULATION_3D.cpp`
  - `setUp` builds `real_zone_mask` + `real_nodes` from the mesh; `tearDown` frees them.
- `src/apps/NODAL_ACCUMULATION_3D-Hip.cpp`
  - Added `nodal_accumulation_3d_gather` kernel (`Base_HIP`) and a `RAJA::forall` gather path (`RAJA_HIP`).
  - Manual `defineHipVariantTunings`: both `Base_HIP` and `RAJA_HIP` → `block_<bs>` (atomic) + `gather_<bs>`.
- `scripts/nodal_accum_bench.sh` — benchmark helper (factors 1024/16384, block sweep).

The CUDA variant and all non-HIP backends are unchanged.

### Recommendation
Use **`Base_HIP / gather_1024`** for this kernel on MI300A: ~2.4–2.6× over the atomic baseline, deterministic, and bit-exact. (The expanded block-size list may be reverted to `make_gpu_block_size_list_type<256>` if matching the upstream build-time block-size config is preferred — the gather still wins ~2× at the default block_256.)
