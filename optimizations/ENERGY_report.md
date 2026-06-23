# ENERGY (Apps) — AMD MI300A (gfx942) HIP Optimization Report

Compiler: `amdclang++` (ROCm 6.4.1), arch `gfx942`
Variants studied: `Base_HIP`, `RAJA_HIP`
Build: `build_lc_toss4-amdclang-6.4.1-gfx942`

## 1. Kernel characterization

`ENERGY` is the LULESH equation-of-state energy update. It is implemented as
**six separate flat 1-D element-wise kernels** (`energycalc1..6`), each launched
back-to-back over the full problem size, one thread per element:

| body | reads (global) | writes | notes |
|------|----------------|--------|-------|
| 1 | e_old, delvc, p_old, q_old, work | e_new | |
| 2 | delvc, compHalfStep, pbvc, e_new, bvc, pHalfStep, ql_old, qq_old | q_new | branch + `sqrt` |
| 3 | e_new, delvc, p_old, q_old, pHalfStep, q_new | e_new | |
| 4 | e_new, work | e_new | cutoffs |
| 5 | e_new, delvc, p_old, q_old, pHalfStep, q_new, pbvc, vnewc, bvc, p_new, ql_old, qq_old | e_new | branch + `sqrt` |
| 6 | delvc, pbvc, e_new, vnewc, bvc, p_new, ql_old, qq_old | q_new | branch + `sqrt` |

Key facts that drive the optimization:

- **No cross-element dependencies.** Every body operates on the same index `i`;
  the only data flow is *within* an element (`e_new`: 1→2→3→4→5; `q_new`:
  2→3→5→6). So all six bodies for element `i` form a per-element sequential
  chain that can be evaluated in a single thread.
- **Pure streaming, bandwidth-bound.** Loads are coalesced; arithmetic is light
  (a few FLOPs + occasional `sqrt`). The checksum reads only the two outputs
  `e_new` and `q_new`.
- **Intermediate global traffic.** Because the six kernels are separate launches,
  `e_new` and `q_new` round-trip through HBM between kernels, and shared inputs
  (`delvc`, `p_old`, `q_old`, `pHalfStep`, …) are re-read in kernel after kernel.

### Baseline profile (factor 1024, `rocprofv3 --kernel-trace`)

Per-launch durations: calc1 5.34 µs, calc2 4.76 µs, calc3 8.06 µs, calc4 6.48 µs,
calc5 8.86 µs, calc6 2.76 µs (≈ 36 µs/rep total). Durations track the number of
arrays each kernel touches — confirming bandwidth-bound behavior. No scratch.

Register usage (`--save-temps`, gfx942): the six kernels use 8–26 VGPR each,
0 spill, 0 LDS — none are register-limited.

## 2. Optimization: kernel fusion (new tuning)

The dominant lever for this pattern is **fusing the six kernels into one**. A
single thread evaluates `BODY1..6` for element `i` entirely in registers
(`e_new_l`, `q_new_l`, temporaries) and writes only the final `e_new[i]` and
`q_new[i]`. This eliminates:

- 5 of the 6 kernel launches, and
- all intermediate `e_new`/`q_new` global stores/loads, plus the repeated
  re-reads of shared inputs (each input array is now read exactly once).

**Bit-identical by construction.** Every FP expression and its evaluation order
is copied verbatim from the original bodies; only the *storage location* of the
intermediates changes (register vs global). The final `e_new[i]`/`q_new[i]` are
the same values, so the checksums match exactly (verified below).

This was added as a **new tuning** (`fused_block_256`) for both `Base_HIP` and
`RAJA_HIP`, leaving the original six-kernel tuning (`block_256`) intact for
comparison. The CUDA, OpenMP, SYCL, and sequential paths are untouched.

Implementation:
- `ENERGY-Hip.cpp`: new `energy_fused<block_size>` kernel + `ENERGY_BODY_FUSED`
  macro; `runHipVariantImpl` now templated on `<block_size, tune_idx>` with
  `tune_idx==0` (original) / `tune_idx==1` (fused) for both Base and RAJA; the
  RAJA fused path is a single `RAJA::forall` (no `seq_region`); custom
  `defineHipVariantTunings()` registers both tunings.
- `ENERGY.hpp`: HIP impl declaration carries the extra `tune_idx` template arg.

Fused kernel resources (gfx942): **35 VGPR, 0 spill, 0 LDS** — minimal pressure,
so occupancy is maxed and the kernel stays bandwidth-bound. Because it is
BW-bound at full occupancy, block size is not a meaningful lever (the
multi-block rebuild was skipped for this reason); the default 256 is used.

## 3. Results

All runs: `--npasses 10 --warmup-perfrun-same`, `--memory-allocated 50000*factor`.
Times are the `Average` combiner (seconds), lower is better.

### Fused vs. original, both sizes

| size | variant | `block_256` (orig) | `fused_block_256` | speedup |
|------|---------|--------------------|-------------------|---------|
| 1024  | Base_HIP | 0.004067 | 0.001029 | **3.95×** |
| 1024  | RAJA_HIP | 0.004049 | 0.001031 | **3.93×** |
| 16384 | Base_HIP | 0.056942 | 0.021219 | **2.68×** |
| 16384 | RAJA_HIP | 0.056980 | 0.021251 | **2.68×** |

### Size sweep (Base_HIP)

| factor | original | fused | speedup |
|--------|----------|-------|---------|
| 64    | 0.002196 | 0.000472 | 4.65× |
| 256   | 0.001833 | 0.000424 | 4.32× |
| 1024  | 0.004067 | 0.001029 | 3.95× |
| 4096  | 0.014067 | 0.004419 | 3.18× |
| 16384 | 0.056942 | 0.021219 | 2.68× |

Interpretation:
- **Small sizes** are dominated by per-launch overhead; collapsing 6 launches to
  1 yields the largest relative wins (~4–5×).
- **Large sizes** asymptote to the **memory-traffic ratio** (~2.7×): the fused
  kernel moves roughly one-third of the bytes the six-kernel version moves
  (each array read once + 2 writes, vs. repeated re-reads and intermediate
  round-trips of `e_new`/`q_new`).
- `Base_HIP` and `RAJA_HIP` are at parity in both the original and fused tunings.

### Correctness

Checksums are **bit-identical** across baseline and all tunings, both sizes:
- factor 1024:  `41774.755214506530280`
- factor 16384: `668413.58446329608631`

All four `block_256` / `fused_block_256` × `Base_HIP` / `RAJA_HIP` combinations
report `PASSED` with diff `0.0`.

## 4. Things tried / rejected

- **Block-size tuning of the fused kernel** — not pursued: the fused kernel is
  35 VGPR / 0 spill / 0 LDS and bandwidth-bound, so it is already at maximum
  occupancy; block size cannot change the achieved HBM bandwidth.
- **Replacing the original implementation in-place** — declined per scope; the
  six-kernel structure is the deliberate benchmark, so fusion is offered as an
  additive tuning rather than a replacement.

## 5. Summary

ENERGY is a bandwidth-bound, six-pass streaming EOS update with a purely
per-element data-flow chain. Fusing the six kernels into one (new
`fused_block_256` tuning for `Base_HIP` and `RAJA_HIP`) is **bit-identical** and
delivers **2.7× at large size and ~4× at small size**, by eliminating five
kernel launches and the repeated HBM traffic in `e_new`/`q_new` and shared
inputs. The original `block_256` tuning is preserved unchanged for comparison.
