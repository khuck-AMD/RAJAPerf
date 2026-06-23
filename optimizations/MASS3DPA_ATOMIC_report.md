# MASS3DPA_ATOMIC — AMD MI300A (gfx942) Optimization Analysis

Platform: AMD Instinct **MI300A** (gfx942), ROCm/amdclang **6.4.1**, `-O3`.
Variants studied: `Base_HIP`, `RAJA_HIP`.
Sizes: `--memory-allocated 50000*factor` at **factor 1024** and **factor 16384**.
Correctness standard: this kernel sets `ChecksumConsistency::Inconsistent` with
`ChecksumTolerance::normal` — the global atomic scatter is order-non-deterministic,
so the bar is **checksum PASS within tolerance**, not bit reproducibility. (In
practice every variant below produced a *bit-identical* checksum.)

---

## 1. Kernel characterization

MASS3DPA_ATOMIC applies a 3D FE mass matrix by partial assembly + sum
factorization, then **scatters element contributions into a shared global
vector `Y` with atomic adds** (the `ElemToDoF` map shares DoFs across elements,
so face/edge/corner DoFs collide between elements). With `D1D=3`, `Q1D=4`:

- **One thread-block per element**, block = `Q1D³ = 64` threads = **exactly one
  64-lane wavefront** on CDNA.
- 8 tensor-contraction phases through aliased LDS scratch (`sm0`/`sm1`),
  originally separated by 7 `__syncthreads()`.
- Final phase performs **27 `atomicAdd(double)` per element** to scattered
  global `Y` addresses.

### Resources (from device ISA, `--cuda-device-only -S`, gfx942)
| Kernel | VGPR | SGPR | LDS/block | Scratch |
|---|---|---|---|---|
| `Base_HIP` (`Mass3DPA_Atomic`) | 22 | 18 | 1440 B | 0 |
| `RAJA_HIP` (`RAJA::launch`)    | 24 | 16 | 1440 B | 0 |

Resources are tiny → occupancy is **not** the limiter.

---

## 2. Baseline measurements (10 passes, warmup)

| Variant / tuning | factor 1024 avg (s) | min (s) | factor 16384 avg (s) | min (s) |
|---|---|---|---|---|
| `Base_HIP block_64` | 0.002367 | 0.002292 | 0.038914 | 0.038594 |
| `RAJA_HIP block_64` | 0.002401 | 0.002341 | 0.039288 | 0.038939 |

RAJAPerf-reported per-rep figures (Base):
- factor 1024: **47.3 µs/rep, 1167 GiB/s, 2524 GFLOP/s**
- factor 16384: **778 µs/rep, 1072 GiB/s, 2328 GFLOP/s**

Base and RAJA are within ~1% of each other.

---

## 3. Why it is not atomic-bound the "obvious" way — the FP64 atomic is already hardware

The usual MI300A win is replacing the `::atomicAdd(double)` **CAS retry loop**
with the hardware `global_atomic_add_f64` (via `unsafeAtomicAdd` /
`-munsafe-fp-atomics`). **That win is already realized by the compiler at `-O3`
on ROCm 6.4.1.** Device ISA for both kernels:

```
global_atomic_add_f64 v[0:1], v[4:5], off      ; no-return hardware FP64 atomic
```

- `Base_HIP` (`RAJAPERF_ATOMIC_ADD_HIP` → `::atomicAdd`) → `global_atomic_add_f64`.
- `RAJA_HIP` (`RAJA::atomicAdd<hip_atomic>`) → `global_atomic_add_f64`.
- **No `*_cmpswap` / CAS loop and no `flat_atomic` anywhere.**

So an explicit `unsafeAtomicAdd` tuning would be a no-op — there is no CAS
fallback to remove.

---

## 4. Roofline / bottleneck: latency-bound, not BW- or compute-bound

| | achieved | MI300A peak | utilization |
|---|---|---|---|
| Bandwidth | ~1.1–1.25 TB/s | ~5.3 TB/s | **~22%** |
| FP64      | ~2.3–2.5 TFLOP/s | ~80 TFLOP/s | **~3%** |

The kernel saturates neither memory nor compute → it is **latency-bound**.
Two reinforcing causes:

1. **Single-wavefront blocks with a long serial dependency chain.** Because
   `block == 1 wavefront`, the compiler **elides all 7 `__syncthreads()`** —
   the Base kernel ISA contains **zero `s_barrier`** but **20 `s_waitcnt
   lgkmcnt(0)`** (LDS round-trip waits) feeding 34 `ds_read/ds_write`. Each
   phase's LDS write→read latency is exposed on the wave's critical path.
2. **Scattered global traffic.** The `X` gather (`X[ElemToDoF[...]]`) and the 27
   atomic adds to `Y` hit scattered addresses → measured **L2 hit rate ≈ 27%**
   (TCC_HIT vs TCC_MISS), so each access pays HBM latency.

Implication: there is headroom, and the right lever is **more independent work
in flight to hide latency**, not the atomic itself.

---

## 5. Optimization implemented — Multi-Element-Per-Block (MEPB)

Pack `G` independent elements (= `G` wavefronts) into one block,
`blockDim = (Q1D, Q1D, Q1D*G)`, so the SIMD scheduler overlaps one element's
LDS/global latency with another element's compute.

Design (additive; originals untouched):
- Wavefront `g = threadIdx.z / Q1D` owns element `blockIdx.x*G + g`; with HIP's
  lane linearization each element maps to **exactly one wavefront**, so elements
  are fully independent.
- Each `g` gets a **private LDS slice** (`s_sm0[g]/s_sm1[g]/s_thread_dofs[g]`)
  and a **private basis copy** (`s_sm_B[g]`) → no cross-wave data sharing.
- `__syncthreads()` retained only to provide the intra-wave ordering across the
  aliased `sm0/sm1` buffers that the single-wave baseline gets implicitly.
- Tail waves (`e ≥ NE`) clamp `e=0` and skip **only** the final atomic, so all
  waves reach every barrier (no barrier divergence).

Registered as additive Base tunings: `mepb4_64` (G=4), `mepb8_64` (G=8).
(G=2 measured neutral and was dropped.)

### Results (minimum time, most reproducible) — all checksums bit-identical PASS

Run A (sweep, incl. dropped G=2):

| Tuning | factor 1024 min (s) | vs base | factor 16384 min (s) | vs base |
|---|---|---|---|---|
| `block_64` (baseline) | 0.002338 | — | 0.038692 | — |
| `mepb2_64` (dropped)  | 0.002339 | +0.0% | 0.038996 | −0.8% |
| **`mepb4_64`**        | **0.002310** | **+1.2%** | **0.038285** | **+1.1%** |
| `mepb8_64`            | 0.002365 | −1.2% | 0.038334 | +0.9% |

Run B (confirmation, trimmed set):

| Tuning | factor 1024 min (s) | vs base | factor 16384 min (s) | vs base |
|---|---|---|---|---|
| `block_64` (baseline) | 0.002365 | — | 0.038694 | — |
| **`mepb4_64`**        | **0.002275** | **+3.8%** | **0.038102** | **+1.5%** |
| `mepb8_64`            | 0.002361 | +0.2% | 0.038316 | +1.0% |

MEPB G=4 is a small but **consistent** bit-identical win across both runs
(~1.2–3.8% at factor 1024, ~1.1–1.5% at factor 16384). The diminishing return
past G=4 confirms the residual cost is the **scattered atomic/gather HBM
latency**, which wave-packing can only partially hide.

---

## 6. Levers evaluated and rejected

- **Hardware/`unsafeAtomicAdd` FP64 atomics** — already emitted by the compiler
  (`global_atomic_add_f64`); nothing to gain.
- **Block-size sweep** — N/A: block is fixed at `Q1D³=64` by the direct
  thread→(qx,qy,qz) mapping.
- **`__syncthreads()` removal / occupancy via `__launch_bounds__` min-blocks** —
  barriers are already elided and occupancy is already high (22 VGPR, 1440 B
  LDS); no headroom.
- **MEPB G=2** — neutral; **G≥8** — past the sweet spot.
- **Reducing atomic count** — would require changing the assembly algorithm
  (e.g. coloring), altering the benchmark's intent and atomic semantics.

---

## 7. Conclusion

MASS3DPA_ATOMIC on MI300A is **latency-bound at ~22% of HBM bandwidth**, already
uses **hardware FP64 atomics**, and has **already had its barriers elided**. It
is close to optimal for its algorithm. The one safe, additive, bit-identical
improvement found is **multi-element-per-block packing (G=4)**, giving a modest
but consistent speedup (~1.5% at the large size, up to ~3.8% at the small size)
by improving latency hiding. Originals (`block_64`) and the `RAJA_HIP` path are
preserved unchanged.

Reproduce: `myjob=<jobid> bash scripts/mass3dpa_atomic_bench.sh <tag> 1024 16384`
(runs `Base_HIP` + `RAJA_HIP`, all tunings, prints Average/Minimum + checksums).
