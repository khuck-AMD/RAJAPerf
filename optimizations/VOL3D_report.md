# VOL3D — AMD MI300A (gfx942) Optimization Report

**Hardware:** AMD Instinct MI300A (gfx942), ROCm 6.4.1, `amdclang++` `-O3`
**Suite:** RAJAPerf, build `build_lc_toss4-amdclang-6.4.1-gfx942`
**Variants studied:** `Base_HIP`, `RAJA_HIP`
**Sizes:** `--memory-allocated 50000*1024` (1,442,897 zones) and `50000*16384` (24,642,171 zones)

---

## 1. Kernel characterization

`VOL3D` computes the volume of every hexahedral zone in a structured 3D mesh. For each zone `i` it reads the `(x,y,z)` coordinates of its 8 corner nodes and evaluates a triple-product volume formula (~72 FLOPs), writing one `vol[i]`:

```
for i in [fpz, lpz]:
   <read 8 corner nodes' x,y,z>           // 24 doubles, via NDPTRSET offsets
   vol[i] = (1/12) * hexahedral_volume(...)
```

`x0..x7`, `y0..y7`, `z0..z7` are offset pointers into three shared coordinate arrays `x,y,z` (`NDPTRSET` offsets `{0,1,jp,jp+1,kp,kp+1,jp+kp,jp+kp+1}`). Neighboring zones share corner nodes.

Key suite facts:
- `ChecksumConsistency::ConsistentPerVariantTuning`, tolerance `normal` — deterministic; tunings should reproduce the result (bit-identical is achievable since each zone is independent).
- **No atomics** — pure stencil gather + single write per zone.
- The loop iterates a **contiguous linear range `[fpz, lpz]`** (over the padded zone array — including inter-row/plane padding zones, which have real coordinates and contribute to the checksum). This is important: it is *not* a clean 3D box, so any true 3D-box tiling would compute a different index set and break correctness. Only **i-direction (contiguous) reuse** preserves the exact result.
- `setFLOPsPerRep = 72 * its`.

### Profiling / ISA (baseline)
- ISA (`--cuda-device-only -S`, gfx942): **48 `global_load_dword` (= 24 FP64 loads) + 1 coalesced FP64 store** per zone — already optimal within a thread (no redundant loads).
- Resources: **VGPR 60, SGPR 68, LDS 0, scratch 0** → ~8 waves/SIMD (near the CDNA max); the kernel is **not occupancy-limited**.
- RAJAPerf model bandwidth/throughput: **~1.3 TB/s (factor 1024) → ~1.0 TB/s (factor 16384)**, ~2.4–3.2 TFLOP/s (~3–4% of FP64 peak).

**Conclusion:** the kernel is **bandwidth-bound**. The per-byte rate drops at the larger size (working set exceeds cache → less stencil reuse), so reducing redundant coordinate traffic is the lever.

---

## 2. Baseline performance (minimum time per rep, 10 passes)

| | factor 1024 | factor 16384 |
|---|---|---|
| `Base_HIP` block_256 | 3.57 ms | 74.6 ms |
| `RAJA_HIP` block_256 | 3.53 ms | 74.4 ms |

`Base_HIP ≈ RAJA_HIP`. All checksums PASS.

---

## 3. Light-touch levers

| Lever | Result |
|---|---|
| **Block size** | **Clear win:** `block_1024` gives **1.36×** at factor 16384 (54.9 ms vs 74.6 ms) and is marginally best at factor 1024; **bit-identical** checksums. Larger blocks hide the scattered-stencil load latency. |
| **`__restrict__`** | Not viable: `x0..x7` (and y/z) all alias the same array, so restrict-qualifying them is UB. Only `vol` is non-aliasing, but the within-thread code is already optimal (24 loads, 1 coalesced store) → no benefit. |
| **`__launch_bounds__` / occupancy** | VGPR 60 → ~8 waves/SIMD, already near max; no headroom. |

Block-size sweep (minimum time, `Base_HIP`):

| block | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| factor 1024 | 4.76 | 4.12 | 3.54 | 3.70 | **3.53** |
| factor 16384 | 81.5 | 77.3 | 74.6 | 65.3 | **54.9** |

The block-size list was expanded to `{64,128,256,512,1024}` (additive; default stays 256) so the auto-tuner can select `block_1024`.

---

## 4. Restructures to cut redundant stencil loads

Each zone issues 24 coordinate loads; neighbors share corner nodes, but the 1D mapping reuses them only through cache. Two reuse schemes were implemented and compared, both restricted to the contiguous **i-direction** (the only correctness-preserving axis, see §1). A shared `__device__` helper `vol3d_hex(...)` evaluates the volume from 8 scalar corner coordinates so all paths produce identical results.

### 4a. Register-strip march (`strip2_<bs>`) — KEPT ✅ (both `Base_HIP` and `RAJA_HIP`)
Each thread computes `STRIP` consecutive linear zones, keeping the zone's "+1" node face in registers and reusing it as the next zone's "+0" face (the shared i-face). For `STRIP=2` this cuts loads from 24 to ~18 per zone with only a 2× reduction in thread count.

- `STRIP=2` is the sweet spot. `STRIP=4` over-reduces parallelism and raises register pressure → large regression (removed).
- VGPR 92 (vs 60), no LDS; ~5 waves/SIMD — lower occupancy, but wins because it pairs with `block_1024` and issues fewer loads.
- Implemented for **both variants**: `Base_HIP` launches the hand-written `vol3d_strip` kernel; `RAJA_HIP` uses a `RAJA::forall` over the strip count with the 2-zone reuse loop in the lambda. Here the RAJA path is ~6% slower than `Base_HIP` (the register-carry loop maps less cleanly through RAJA than a plain `forall`), but it still beats the RAJA `block_1024` baseline.

### 4b. LDS 1D tile (`lds_<bs>`) — REMOVED ❌
A block cooperatively loads the 4 contiguous node segments (offsets `{0,jp,kp,jp+kp}`, length `block_size+1`) into LDS once, then every thread reads its 8 corners from LDS (~12 loads/zone, the most reuse achievable on the i-axis).

- **Regression at every size** (e.g. factor 16384: `lds_512` 86.3 ms vs baseline `block_1024` 54.9 ms). Two reasons: the i-direction reuse is **already captured by cache**, so the `__syncthreads`/LDS traffic is pure overhead; and LDS capacity caps the tile at `block_size ≤ 512`, forbidding the winning `block_1024`. Removed.

---

## 5. Results

Minimum time per rep; speedup vs. the best baseline block at that size and vs. the original default (`block_256`).

| Variant / tuning | factor 1024 | factor 16384 |
|---|---|---|
| `Base_HIP` `block_256` (default) | 3.57 ms | 74.6 ms |
| `Base_HIP` `block_1024` | 3.52 ms | 54.9 ms |
| **`Base_HIP` `strip2_1024`** | **3.22 ms** | **48.4 ms** |
| `Base_HIP` `strip2_256` | 4.31 ms | 80.5 ms |
| `Base_HIP` `lds_512` | 4.64 ms | 86.3 ms |
| `RAJA_HIP` `block_1024` | 3.54 ms | 55.0 ms |
| `RAJA_HIP` `strip2_1024` | 3.48 ms | 51.4 ms |

- **`Base_HIP / strip2_1024` is the best:** **1.09–1.13×** over the best baseline (`block_1024`), and up to **1.54×** over the original default (`block_256`) at factor 16384. Bit-identical checksum.
- Model bandwidth rises from ~1378 GiB/s (`block_1024`) to **~1565 GiB/s** (`strip2_1024`, factor 16384), consistent with the reduced load traffic.
- `RAJA_HIP` tracks `Base_HIP` on the baseline; its `strip2_1024` also wins over the RAJA baseline (1.07× at factor 16384) but trails `Base_HIP/strip2_1024` by ~6%.
- LDS tiling and `STRIP=4` were measured, lost, and removed (kept the codebase to additive wins only).

### Correctness note
The contiguous iteration range `[fpz, lpz]` (not a 3D box) is the binding constraint: a 3D-box LDS tiling or k-direction slab would compute a different set of zones (the loop deliberately includes inter-row padding zones) and fail the checksum. All kept/tested tunings reuse only along the contiguous i-axis and reproduce the baseline checksum bit-for-bit.

---

## 6. Changes made (all additive; original kernels intact)

- `src/apps/VOL3D.hpp`
  - `runHipVariantImpl` templated on `<block_size, tune_idx>`.
  - Block-size list expanded to `{64,128,256,512,1024}` (default still 256).
- `src/apps/VOL3D-Hip.cpp`
  - Added `vol3d_hex` device helper, the `vol3d_strip` kernel (`Base_HIP`), and a `RAJA::forall` strip path (`RAJA_HIP`).
  - Manual `defineHipVariantTunings`: both `Base_HIP` and `RAJA_HIP` → `block_<bs>` + `strip2_<bs>`.
- `scripts/vol3d_bench.sh` — benchmark helper (factors 1024/16384, block sweep).

The CUDA, SYCL, and other backends are unchanged.

### Recommendation
Use **`Base_HIP / strip2_1024`** on MI300A: ~1.1× over the best block-size baseline and up to ~1.5× over the shipped `block_256` default, deterministic and bit-exact. If only a one-line change is desired, simply selecting **`block_1024`** already recovers the 1.36× large-size win. (The expanded block-size list can be reverted to `make_gpu_block_size_list_type<256>` if matching the upstream build-time block-size config is preferred.)
