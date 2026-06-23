# MASSVEC3DPA — AMD MI300A (gfx942) Optimization Analysis

Platform: AMD Instinct **MI300A** (gfx942), ROCm/amdclang **6.4.1**, `-O3`.
Variants studied: `Base_HIP`, `RAJA_HIP` (all shipped tunings).
Sizes: `--memory-allocated 50000*factor` at **factor 1024** and **factor 16384**.
Correctness standard: `ChecksumConsistency::ConsistentPerVariantTuning` — the
kernel writes `Y` **directly** (no atomics), so it is deterministic and the bar
is **bit-identical** checksums. Every variant below matched bit-for-bit.

> Outcome: **no additional optimization kept.** The shipped `direct` tuning is
> already the optimal configuration; the multi-element-per-block (MEPB) lever
> that helped the atomic sibling `MASS3DPA_ATOMIC` was implemented and measured
> here but gave **no speedup** (neutral → worse), so it was reverted. This
> documents the characterization and the negative result.

---

## 1. Kernel characterization

MASSVEC3DPA applies a 3D FE mass matrix by partial assembly + sum factorization
to a **3-component (vector) field**. With `D1D=3`, `Q1D=4`, `DIM=3`:

- **One thread-block per element**, block = `Q1D³ = 64` threads = **exactly one
  64-lane wavefront** on CDNA.
- A `c = 0..2` component loop runs the full 6-phase sum factorization three
  times, reusing aliased LDS scratch (`sm0`/`sm1`) with a `__syncthreads()`
  between phases.
- Output `Y` is written **directly** with a coalesced per-element layout
  (`MVPA_Y(dx,dy,dz,c,e)`) — no `ElemToDoF` indirection, **no atomics, no
  scatter** (this is the key difference from `MASS3DPA_ATOMIC`).

Shipped tunings:
- `Base_HIP`: `runtime_block_stride_loop` (strided loops), `direct` (one thread
  per index via `GPU_SHARED_DIRECT`).
- `RAJA_HIP`: `runtime_block_stride_loop`, `direct`, `cached_block_stride_loop`.

---

## 2. Baseline (10 passes, warmup) — all bit-identical PASS

Minimum time per measured run (most reproducible):

| Variant / tuning | factor 1024 min (s) | factor 16384 min (s) |
|---|---|---|
| `Base_HIP direct_64` | **0.002240** | **0.037191** |
| `Base_HIP runtime_block_stride_loop_64` | 0.003070 | 0.047525 |
| `RAJA_HIP direct_64` | 0.002273 | 0.037457 |
| `RAJA_HIP cached_block_stride_loop_64` | 0.002921 | 0.045766 |
| `RAJA_HIP runtime_block_stride_loop_64` | 0.004326 | 0.075462 |

**`direct` is the fast path** for both Base and RAJA; the strided-`loop`
mappings are 28–100% slower (loop/index overhead on a kernel that has exactly
one thread per index). RAJA `direct` matches Base `direct` to within ~1%.

RAJAPerf-reported figures for `Base direct`:
- factor 1024: 45.2 µs/rep, **1054 GiB/s, 3457 GFLOP/s**
- factor 16384: 747 µs/rep, **1021 GiB/s, 3346 GFLOP/s**

---

## 3. Bottleneck: latency-bound

| | achieved (`direct`) | MI300A peak | utilization |
|---|---|---|---|
| Bandwidth | ~1.1 TB/s | ~5.3 TB/s | **~21%** |
| FP64      | ~3.4 TFLOP/s | ~80 TFLOP/s | **~4%** |

Neither memory nor compute is saturated → **latency-bound**, even though the
vector kernel does 3× the work of the scalar `MASS3DPA`. Device ISA of the
`direct` kernel confirms the mechanism:

- **Zero `s_barrier`** — the compiler elides every `__syncthreads()` because
  `__launch_bounds__(64)` proves the block is a single wavefront.
- **119 `s_waitcnt lgkmcnt(0)`** feeding **184 `ds_read/ds_write`** — a long
  serial chain of LDS round-trips, repeated across the 3 components, exposed on
  the wave's critical path.
- Resources: **VGPR 42, SGPR 19, LDS 1216 B, scratch 0** → occupancy is *not*
  the limiter (42 VGPR already permits the max 8 waves/SIMD).

---

## 4. Optimization evaluated — Multi-Element-Per-Block (MEPB)

The same lever that won on `MASS3DPA_ATOMIC`: pack `G` independent elements
(= `G` wavefronts) into one block (`blockDim = (Q1D, Q1D, Q1D*G)`), each with a
private LDS slice and basis copy, so the scheduler can overlap one element's LDS
latency with another's compute. Built on the fast `direct` mapping; final `Y`
store guarded so tail waves (`e ≥ NE`) clamp `e=0` and skip only the store
(no barrier divergence, no element-0 corruption). Added as additive Base
tunings `direct_mepb{2,4,8}`.

### Result — no speedup (all bit-identical PASS)

| Tuning | factor 1024 min (s) | vs direct | factor 16384 min (s) | vs direct |
|---|---|---|---|---|
| `direct_64` (baseline) | 0.002262 | — | 0.037305 | — |
| `direct_mepb2_64` | 0.002265 | −0.1% | 0.037468 | −0.4% |
| `direct_mepb4_64` | 0.002282 | −0.9% | 0.037598 | −0.8% |
| `direct_mepb8_64` | 0.002373 | −4.9% | 0.039402 | −5.6% |

MEPB is **neutral at G=2 and progressively worse for larger G**.

**Why it helps the atomic sibling but not here:** `MASS3DPA_ATOMIC` is a scalar
kernel (VGPR 22, 1 sum-factorization pass) whose single wavefront leaves the
SIMD under-fed, so extra resident waves hide its scattered-atomic latency
(~1.5% gain at G=4). MASSVEC3DPA already does **3× the work per element**
(VGPR 42, three sum-factorization passes) — the SIMD is sufficiently fed by one
element, so adding waves only increases per-block LDS (`G × 1216 B`) and couples
the previously-independent waves through real `s_barrier`s, which costs more
than it saves. The changes were therefore **reverted**; no source is modified.

---

## 5. Levers evaluated and rejected

- **MEPB (G=2/4/8)** — neutral → worse (above); reverted.
- **Block-size sweep** — N/A: block is fixed at `Q1D³=64` by the direct
  thread→(qx,qy,qz) mapping.
- **`loop`/`cached` mappings** — already shipped and already slower than
  `direct`; `direct` is the right default.
- **`__launch_bounds__` min-blocks / occupancy** — barriers already elided and
  VGPR 42 already permits max waves/SIMD; no occupancy headroom.

---

## 6. Conclusion

MASSVEC3DPA on MI300A is **latency-bound at ~21% of HBM bandwidth** with the
shipped **`direct`** tuning already optimal (and RAJA `direct` matching it).
Because the 3-component vector kernel already supplies enough independent work
per element to feed the SIMD, the multi-element-per-block latency-hiding trick
that helps the scalar atomic sibling provides **no benefit** here. **No code
change is kept** — the kernel is already at its practical optimum for this
algorithm on this platform.

Reproduce: `myjob=<jobid> bash scripts/massvec3dpa_bench.sh <tag> 1024 16384`
(runs `Base_HIP` + `RAJA_HIP`, all tunings, prints Average/Minimum + checksums).
