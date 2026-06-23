# EDGE3D HIP Optimization Report (MI300A / gfx942)

**Target:** `Apps_EDGE3D`, variants `Base_HIP`, `Lambda_HIP`, `RAJA_HIP`
**Hardware:** AMD Instinct MI300A (gfx942), `amdclang++` 6.4.1, `HSA_XNACK=1`
**Run config:** `--npasses 10 --warmup-perfrun-same`, timing = Average combiner, memory target `50000 × factor`
**Scope:** HIP files only, results must stay bit-identical (no FP-reassociating math).

---

## TL;DR

EDGE3D is a **flat 1D `forall`, one thread per zone**, with an extremely heavy
per-thread body (build a full `EB×EB = 12×12` edge stiffness matrix over 8 quadrature
points, then sum it). There is **no shared memory, no team launch, and no sum-factorization**
— so none of the levers from MASS3DEA / DIFFUSION3DPA apply.

Profiling shows the kernel is **register-bound and occupancy-starved, but latency-bound**:
it uses **~416 VGPR** (near the 512 hard cap) which permits only **1 wave/SIMD (~10–12% occupancy)**,
and at that occupancy **VALU is only ~16% busy** — the fp64 dependency chains are not being hidden.

The catch: the 144-double matrix and basis temporaries genuinely need those registers, and
the compiler already produces an essentially **fully-unrolled, register-resident, near-zero-scratch**
kernel. **Every safe lever was tested and none beat the baseline:**

| Experiment | Result |
|---|---|
| Block-size sweep 64/128/192/256/512 | **256 already optimal** (128 tied; 192 worse; 512 ~4× worse) |
| `__launch_bounds__(256, 2)` (force occupancy) | **~4× slower** (forces matrix to spill) |
| Template/fold `quad_order` | **no-op** (already fully unrolled + const-folded) |
| Triangular-packed matrix (78 vs 144) to cut VGPR | **~4% slower**, VGPR 416→448, spill 14→238, not bit-identical |

**Conclusion: the baseline is already near-optimal for this GPU; no bit-identical change improves it.**
The kernel’s only real headroom (occupancy) is unreachable because reducing the register
footprint enough to fit a 2nd wave/SIMD (≤256 VGPR) cannot be done without spilling, which is worse.

---

## Baseline (unchanged)

| Size (factor) | Base_HIP | Lambda_HIP | RAJA_HIP | checksum |
|---|---|---|---|---|
| 1024  | 0.007695 | 0.007635 | 0.007615 | PASS (bit-identical) |
| 16384 | 0.117566 | 0.117025 | 0.116443 | PASS (bit-identical) |

All three variants are within ~1% of each other (RAJA marginally fastest); checksums are
bit-identical across variants. No variant gap to close.

---

## Kernel characterization

- **Structure:** `i = ibegin + blockIdx.x*block_size + threadIdx.x`; if `i < iend` run `EDGE3D_BODY`. One thread = one zone, default block **256**.
- **Per-thread body:** loads 24 doubles (8 hex corners × x/y/z), builds `edge_matrix[12][12]` via `edge_MpSmatrix` (cell Jacobian, then `NQ_1D=2` → 2×2×2 = 8 quadrature points; at each: Jacobian + inverse, edge/curl edge bases `[EB]`, two basis transforms, two **dense 12×12 inner products** accumulating into the matrix), then sums all 144 entries into `sum[i]`.

### Static resource usage (device ISA, `--save-temps`)

| Variant | VGPR | SGPR | Scratch | LDS | `vgpr_spill_count` | scratch_store/load in ISA |
|---|---|---|---|---|---|---|
| Base `edge3d<256>` | **416** | 74 | 0 | 0 | 14 | **0** |
| Lambda | 414 | 58 | 0 | 0 | 12 | 0 |
| RAJA | 414 | 58 | 0 | 0 | 14 | 0 |

- **Fully unrolled**: only 12 `s_cbranch` across all three kernels → the 8-qpt and inner-product loops are fully unrolled and `quad_order=2` / the quadrature tables are constant-folded.
- **Register-resident**: 0 `scratch_store`/`scratch_load` in the ISA — despite the nonzero `vgpr_spill_count` metadata, there is essentially no scratch traffic. The whole working set (incl. the 144-entry matrix) lives in VGPRs, which is why VGPR is so high.
- **~1557 fp64 FMA/mul/add** per Base kernel → very compute-dense body.

### Why occupancy is the (unreachable) bottleneck

- VGPR allocation on gfx942: waves/SIMD = `floor(512 / vgpr)`. At **416 VGPR → 1 wave/SIMD** (≈10–12% occupancy).
- To fit **2 waves/SIMD requires ≤256 VGPR**; 3 waves ≤170; 4 waves ≤128.
- **VALUBusy ≈ 16.6%** (rocprofv3 PMC) at 1 wave/SIMD ⇒ the kernel is **latency-bound** (long fp64 dependency chains in the Jacobian-inverse/transform/inner-product, not enough resident waves to hide them) rather than VALU-saturated. So *if* occupancy could rise without spilling, there is real headroom.
- But the working set genuinely needs ~416 VGPR. Crossing the 256 threshold without spilling is not achievable (see rejected experiments).

---

## What was tried (all reverted)

### ◻︎ Block-size sweep — 256 already optimal
| block | 64 | 128 | 192 | 256 | 512 |
|---|---|---|---|---|---|
| RAJA @16384 (s) | 0.1172 | 0.1166 | 0.1428 | **0.1164** | 0.4779 |

Occupancy is VGPR-limited regardless of block size; 256 (and 128) are best, 192 is an awkward
fit, and 512 (8 waves/block, but only ~4 waves fit per CU) is ~4× worse. The default is correct.

### ◻︎ `__launch_bounds__(256, 2)` — catastrophic
Forcing ≥2 blocks/CU caps VGPR ≤256, which spills the 144-double matrix to scratch:
16384 Base **0.118 → 0.464 s (~4× slower)**. Confirms the kernel strongly prefers the
max-VGPR / low-occupancy / no-spill regime (same lesson as MASS3DEA).

### ◻︎ Template / constant-fold `quad_order` — no-op
The ISA shows the quadrature loops are already fully unrolled and `NQ_1D=2` is already
constant-folded (the helper is `RAJA_INLINE` and called with a literal). Nothing to gain.

### ◻︎ Triangular-packed matrix (78 instead of 144 doubles) — backfired
Hypothesis: storing only the symmetric upper triangle cuts the register footprint toward the
256 threshold, while reading back via `(min,max)` indexing in the same order stays bit-identical.
Implemented HIP-locally (shared header untouched). Result:
- **VGPR 416 → 448, `vgpr_spill_count` 14 → 238**, ~4% **slower**.
- The computed triangular index `tri[idx(p,m)]` defeats the compiler’s full-unroll/register-residency
  (dynamic-style indexing pushes `tri[]` to **scratch**), whereas the fully-unrolled `matrix[12][12]`
  keeps constant indices in registers.
- Also **not bit-identical** (checksum `…237953 → …216679`, ~1e-15 relative) due to differing FMA contraction.
- Even an *ideal* register-resident triangle (~284 VGPR) would still exceed 256 → no occupancy gain.

### Not applicable (vs prior kernels)
Sum-factorization, LDS bank conflicts, direct thread mapping, team/launch policies — none exist
here (no shared memory, one thread per zone, trivial flat forall).

---

## Recommendation

**Leave EDGE3D as-is.** It is already compiled to a fully-unrolled, register-resident,
near-zero-scratch kernel at the optimal block size, and it prefers low occupancy with no spill.
The only theoretical headroom (raising occupancy to hide fp64 latency) is blocked by an
unavoidable ~416-VGPR working set; every attempt to shrink it either spills (worse) or fails to
cross the 2-waves/SIMD register threshold.

Genuinely improving EDGE3D would require an **algorithmic / data-layout redesign that is not
bit-identical** and is out of the requested scope, e.g.:
- A **shared-memory / cooperative scheme** (multiple threads per zone splitting the 12×12 assembly and the quadrature points) to shrink per-thread state and raise occupancy — a substantial rewrite.
- Accepting FP-reassociation to **fuse the matrix into the scalar sum** (compute `sum[i]` without materializing the 144-entry matrix), which would slash the register footprint but change results.

### Reproduce
```
cmake --build build_lc_toss4-amdclang-6.4.1-gfx942 --parallel 48
myjob=<jobid> bash scripts/edge3d_bench.sh baseline 1024 16384
```
