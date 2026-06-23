# CONVECTION3DPA HIP Optimization Report (MI300A / gfx942)

**Target:** `Apps_CONVECTION3DPA`, variants `Base_HIP` and `RAJA_HIP`
**Hardware:** AMD Instinct MI300A (gfx942), `amdclang++` 6.4.1, `HSA_XNACK=1`
**Run config:** `--npasses 10 --warmup-perfrun-same`, timing = Average combiner, memory target `50000 × factor`
**Source touched:** none kept (all experiments reverted); only `scripts/conv3dpa_bench.sh` added (additive helper)

---

## TL;DR

`CONVECTION3DPA` is the structural sibling of `DIFFUSION3DPA`: the CEED/MFEM partial-assembly
convection operator. Like DIFFUSION3DPA it is **already sum-factorized** (full
`u → Bu/Gu → BBu/GBu/BGu → GBBu/BGBu/BBGu → DGu → BDGu → BBDGu → Y` contraction chain) and
**already thread-mapped** one index per `threadIdx`. So the two dominant MASS3DEA levers
(remove redundant compute, fix a strided loop policy) **do not apply**.

Profiling shows the kernel is **clean and latency/occupancy-bound**: zero scratch spill, low
register use, modest LDS, very low VALU utilization, and near-zero memory or LDS-conflict stalls.

**There is no validated win.** Unlike DIFFUSION3DPA there is **no `symmetric` flag** (the operator
phase is the branch-free `O1·gradX + O2·gradY + O3·gradZ`), so the one DIFFUSION3DPA win has no
analogue here. Every additive lever tried was measured **neutral** (within run-to-run noise) and
left reverted. `Base_HIP` and `RAJA_HIP` are at **parity** at every size; RAJA was already optimal.

| Size (factor) | Base_HIP | RAJA_HIP | checksum |
|---|---|---|---|
| 1024  | 0.001960 | 0.001961 | `182069754781.75184326` |
| 16384 | 0.034086 | 0.034170 | `2913155783413.9822819` |

All checksums remain bit-identical to baseline at every size.

---

## Kernel characterization

- **Geometry:** `D1D = 3`, `Q1D = 4` → thread block = `Q1D³ = 64` threads = **1 wavefront**, one block per element, grid = `NE`.
- **Structure:** 8 compute phases (`CONVECTION3DPA_1..8`) separated by **7 `__syncthreads`**, with all intermediates living in LDS via six aliased buffers `sm0..sm5` (each `max_DQ³ = 4³ = 64` doubles = 512 B → **3072 B/block**).
- **Already sum-factorized:** tensor contractions are applied one dimension at a time; there is no dense redundant product to collapse (the MASS3DEA win).
- **Already direct-mapped:** Base uses `GPU_FOREACH_THREAD_INC` (the bound `D1D=3`/`Q1D=4` ≤ `blockDim`, so each body runs ≤ once); RAJA uses `hip_thread_size_{x,y,z}_loop<Q1D>` (compile-time bound).
- **No `symmetric` flag** (the DIFFUSION3DPA dead-code-elimination win is not available): `CONVECTION3DPA_5` is `DGu = O1·gradX + O2·gradY + O3·gradZ`, unconditional.

### Static resource usage (from `-Rpass-analysis=kernel-resource-usage`, `-O3`, `--offload-arch=gfx942`)

| Variant | VGPR | SGPR | AGPR | LDS | Scratch (spill) | Occupancy |
|---|---|---|---|---|---|---|
| Base `Convection3DPA<64>` | 36 | 26 | 0 | 3072 B | **0** | 6 waves/SIMD |
| RAJA `launch_new_reduce...` | 36 | 26 | 0 | 3072 B | **0** | 6 waves/SIMD |

Base and RAJA compile to **identical** resource footprints.

### Why it is latency/occupancy-bound (not compute / memory / register / bank-conflict bound)

Measured with `rocprofv3` (factor 1024, per-dispatch medians over 50 launches; kernel ≈ **37.8 µs**):

| Signal | Base | RAJA | Reading |
|---|---|---|---|
| `VALUBusy` | 16.7 % | 17.3 % | low → not compute-bound |
| `SALUBusy` | 6.1 % | 5.2 % | low |
| `MemUnitStalled` | 0.12 % | 0.12 % | ~0 → not global-memory-stall bound |
| `SQ_LDS_BANK_CONFLICT` / `SQ_LDS_IDX_ACTIVE` | **1.1 %** | 1.1 % | negligible → **not bank-conflict bound** |
| `SQ_LDS_ADDR_CONFLICT` | 0 | 0 | none |

- **No spilling** in any variant (`ScratchSize = 0`).
- **Low VGPR** (36) → registers are not the limiter; occupancy is **LDS-limited** (64 KB / 3072 B ≈ 21 blocks/CU ≈ 6 waves/SIMD).
- The cost is the serialized dependency chain through the 8 barrier-separated LDS phases with limited latency hiding at 6 waves/SIMD — the classic PA-kernel latency/occupancy signature, identical to DIFFUSION3DPA.

---

## What was tried

### ◻︎ `_INC → _DIRECT` thread map — TESTED, NEUTRAL, REVERTED
CONVECTION3DPA's Base kernel uses `GPU_FOREACH_THREAD_INC` whereas DIFFUSION3DPA uses the
guarded-if `GPU_FOREACH_THREAD_DIRECT`. Since `INC == blockDim` and every bound ≤ `blockDim`,
the two are equivalent; switched Base to the direct form (HIP-only, via a local macro override).
Result was within noise (1024 Base 0.001976 → 0.001955, 16384 Base 0.034139 → 0.034274) and
**bit-identical**. `-O3` already lowers the trip-count-1 loop to the same code. Reverted.

### ◻︎ Occupancy hint `__launch_bounds__(64, 8)` — TESTED, NEUTRAL, REVERTED
Flat (1024 Base 0.001976 → 0.001970, 16384 0.034139 → 0.034168), bit-identical. As predicted:
occupancy is **LDS-limited** (~21 blocks/CU), not register-limited, so a min-blocks hint cannot
raise it and only perturbs scheduling. (Mirrors the DIFFUSION3DPA / MASS3DEA finding.)

### ◻︎ `RAJAPERF_UNROLL` — NOT APPLICABLE / REDUNDANT
The contraction inner loops have trip counts of only 3–4 and the `CONVECTION3DPA_*` bodies do not
wrap them in `RAJAPERF_UNROLL(N)`. The device ISA shows **22 straight-line `v_fma_f64`** with no
contraction loop back-edges → the loops are **already fully unrolled by `-O3`**, so the pragma is
redundant. No measurable lever.

### ◻︎ LDS bank-conflict re-tiling — ANALYZED, DROPPED (measured not worthwhile)
This was the prime hypothesized lever carried over from DIFFUSION3DPA (where it was *deferred*
without measurement). Here it was **measured**: the bank-conflict stall ratio is only **1.1 %**
(`SQ_LDS_BANK_CONFLICT` 52 034 / `SQ_LDS_IDX_ACTIVE` 4 735 094 cycles) with `SQ_LDS_ADDR_CONFLICT = 0`.
Padding the `sm*` layer stride would be invasive (hard-coded `(Real_type(*)[MQ][MQ])` casts over
buffers aliased/reused across phases) for an uncertain <1 % ceiling. **Not motivated by data — dropped.**
(This corrects the DIFFUSION3DPA report's untested bank-conflict hypothesis for this kernel family.)

### ◻︎ Higher occupancy via fewer LDS buffers — ANALYZED, DEFERRED
Reaching 8 waves/SIMD needs ≤ 2048 B LDS (64 KB / 32 blocks). At **phase 4** all six `sm` buffers
are simultaneously live (3 read `BBu/GBu/BGu` + 3 write `GBBu/BGBu/BBGu`); even tightly sizing each
buffer to its max occupant gives ~2816 B (still 6 waves/SIMD). Dropping below 6 buffers requires
serializing/recomputing the three gradient chains — an invasive restructure with uncertain payoff
on a latency-bound kernel. Deferred (the only remaining theoretical headroom).

### Not applicable (vs MASS3DEA / DIFFUSION3DPA)
- **Sum-factorization:** already present.
- **Direct thread mapping:** already present in both variants.
- **Compile-time `symmetric` dead-code elimination:** **no `symmetric` flag exists** in this kernel.
- **RAJA loop-policy fix:** RAJA already uses `hip_thread_size_*_loop<Q1D>` and is already at parity with Base.

---

## Size sweep (factor → Average, seconds)

| factor | Base_HIP | RAJA_HIP | checksum |
|---|---|---|---|
| 1     | 0.000183 | 0.000190 | PASS |
| 16    | 0.000189 | 0.000197 | PASS |
| 256   | 0.000626 | 0.000643 | PASS |
| 1024  | 0.001960 | 0.001961 | PASS |
| 4096  | 0.007955 | 0.008005 | PASS |
| 16384 | 0.034086 | 0.034170 | PASS |

Small sizes are launch/overhead-dominated; `Base_HIP` and `RAJA_HIP` track within ~1 % at all sizes.

---

## Recommendation

**No change to ship.** CONVECTION3DPA is an already-well-optimized, latency/occupancy-bound PA
kernel with no spill, negligible memory/bank stalls, and no `symmetric`-style dead code to remove.
Every additive lever (direct map, occupancy hint, unroll) measured neutral and was reverted; RAJA
is already on par with Base. The only remaining theoretical headroom is a higher-occupancy
**LDS-buffer-reduction restructure** (6 → ≤4 buffers to reach 8 waves/SIMD), which is invasive,
high-risk, and of uncertain benefit on a latency-bound kernel — recommended only as a deliberate
future experiment, not a quick win.

This is a clean **null result**, consistent with DIFFUSION3DPA minus the one win that kernel had.

### Reproduce
```
# build
cmake --build build_lc_toss4-amdclang-6.4.1-gfx942 --parallel 48
# measure (helper)
myjob=<jobid> bash scripts/conv3dpa_bench.sh final 1024 16384
# static resources
#   recompile CONVECTION3DPA-Hip.cpp with -Rpass-analysis=kernel-resource-usage -save-temps
# profile (latency/occupancy + LDS bank conflicts)
#   rocprofv3 --kernel-trace ...
#   rocprofv3 -i 'pmc: VALUBusy SALUBusy MemUnitStalled' ...
#   rocprofv3 -i 'pmc: SQ_LDS_BANK_CONFLICT SQ_LDS_IDX_ACTIVE SQ_LDS_ADDR_CONFLICT' ...
```
