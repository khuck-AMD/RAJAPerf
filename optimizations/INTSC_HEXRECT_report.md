# INTSC_HEXRECT (Apps) — AMD MI300A (gfx942) HIP Optimization Report

Compiler: `amdclang++` (ROCm 6.4.1), arch `gfx942`
Build: `build_lc_toss4-amdclang-6.4.1-gfx942`
Variants: `Base_HIP`, `Lambda_HIP`, `RAJA_HIP`
Sizes: `--memory-allocated 50000*factor`, factors 1024 and 16384, `--npasses 10 --warmup-perfrun-same`

> **Headline result:** the kernel is **branch-divergence bound**. An
> **octant-grouped work-to-thread mapping** (new `octant_block_64` tuning,
> bit-identical) gives **~1.6× (factor 1024) to ~1.8× (factor 16384)** on all
> three HIP variants. See §2.4. The original linear mapping (`block_64`) is
> retained for comparison. Other levers (launch bounds, block size, LDS
> placement) gave nothing — see §2.1–2.3.

## 1. Kernel characterization

`INTSC_HEXRECT` computes the geometric intersection of hexahedral "donor" zones
with rectangular "target" zones (volume + 3 moments), **one thread per
intersection record**. Each thread:

1. Gathers 8 donor nodes through two-level indirection (`znlist[8*dzone+j]` →
   `xdnode/ydnode/zdnode[node]`) into a local `xd[24]`.
2. Computes target-zone bounds from the packed `Plane` struct.
3. Runs `intsc24_hex`: classifies 24 triangular facets (`intsc24_hex_filter`),
   compactifies masks to lists (`intsc24_hex_mask_to_list`), **clips polygons**
   against the 6 target planes (`clip_polygon_ge/_lt`) using a per-thread
   workspace `my_qx`, and accumulates moments (`intsc24_shxf1`).
4. Writes 4 doubles to `records`.

This is a **heavily branch-divergent, latency-bound compute kernel** — very
different from the streaming (ENERGY), bandwidth (FEMSWEEP), or
sum-factorization (MASS3DEA) kernels.

### Data layout / variants
- `Base_HIP`: raw `__global__ intsc_hexrect_hip<block_size>` with
  `__launch_bounds__(block_size, 3)`; `my_qx` is a per-thread slice of a
  block-wide `__shared__` (LDS) buffer.
- `Lambda_HIP` / `RAJA_HIP`: identical body via `lambda_hip_forall` / RAJA
  `forall`, with the same `__shared__` workspace declared inside the lambda.
  These use the **default** launch bounds (no min-blocks hint).

### Baseline performance (Minimum combiner)

| factor | Base_HIP | Lambda_HIP | RAJA_HIP |
|--------|----------|------------|----------|
| 1024  | 4.653 ms | 4.639 ms | 4.650 ms |
| 16384 | 69.994 ms | 69.756 ms | 69.904 ms |

All three variants are **within ~0.3% of each other** and produce **identical,
bit-identical checksums** (`1076.371459597…` / `41403.097137833…`,
`PASSED`, diff 0). There is no Base-vs-RAJA gap to close.

### Resource usage (`--save-temps`, gfx942)

| kernel | VGPR | VGPR spill | scratch (priv) | LDS/block |
|--------|------|------------|----------------|-----------|
| `intsc_hexrect_hip<64>` (Base) | 125 | 0 | 448 B | 15 872 B |
| `lambda_hip_forall<64>` (Lambda) | 125 | 0 | 448 B | 15 872 B |
| RAJA `forallp_hip_kernel<64>` | 124 | 0 | 448 B | 15 872 B |

- The 448 B scratch is **algorithmic**, not occupancy-forced spilling (0 spill
  count): the local arrays `xd[24]`, `sx[24]`, `facet_list[24]` are indexed with
  dynamic indices and cannot be register-resident.
- LDS = `(3·max_polygon_pts+1)·block_size·8` = `31·64·8` = 15 872 B/block.

### Bottleneck (rocprofv3, factor 1024, Base)

| counter | value |
|---------|-------|
| VALUBusy | **~9.1%** |
| SALUBusy | ~4.9% |
| MemUnitStalled | **~0.04%** |

VALU is idle ~91% of the time and the memory unit is essentially never stalled
→ the kernel is **latency-/occupancy-starved and branch-divergent**, not
compute- or bandwidth-bound. Occupancy is **LDS-limited**: 64 KB LDS/CU ÷
15.87 KB/block ≈ **4 blocks (≈4 waves) per CU**, too few to hide the dependent
geometry/clip instruction latencies, compounded by per-lane divergence in the
clip paths.

## 2. Experiments

All experiments preserved **bit-identical** checksums.

### 2.1 `__launch_bounds__` min-blocks — neutral (no change kept)

The Base kernel requests `__launch_bounds__(block_size, 3)`, but the compiler
**cannot meet it**:

```
warning: failed to meet occupancy target given by 'amdgpu-waves-per-eu' in
'intsc_hexrect_hip<64>': desired occupancy was 3, final occupancy is 1
```

Crucially, **`Lambda_HIP` already uses the default launch bounds (no min-blocks)
and performs identically to Base** (tables above). This is direct empirical
proof that the min-blocks hint — whether honored, failed, or removed — does not
affect performance. No `launch_bounds` change is worthwhile.

### 2.2 LDS workspace → private memory — large regression (reverted)

Hypothesis: move `my_qx` out of LDS into a private stack array to remove the
LDS occupancy cap. Result (Base, bit-identical, but much slower):

| factor | baseline (LDS) | private workspace |
|--------|----------------|-------------------|
| 1024  | 4.65 ms | **12.75 ms (2.7× slower)** |
| 16384 | 70.0 ms | **181.0 ms (2.6× slower)** |

The clip routines hammer `my_qx[j]`/`my_qx[jr]` with dynamic indices in tight
loops; moving it to scratch (L1/global-backed) makes every access far slower,
dwarfing any occupancy gain. **The LDS placement is essential and correct.**

### 2.3 Block-size sweep — `block_64` already optimal (no change kept)

Compiled 32/64/128/256 (512 would exceed 64 KB LDS at this footprint). Minimum
combiner:

| factor 16384 | block_32 | block_64 | block_128 | block_256 |
|--------------|----------|----------|-----------|-----------|
| Base_HIP | 73.08 | **70.00** | 71.09 | 71.48 |
| Lambda_HIP | 72.84 | **69.78** | 70.61 | 71.26 |
| RAJA_HIP | 72.97 | **69.91** | 70.59 | 71.39 |

| factor 1024 | block_32 | block_64 | block_128 | block_256 |
|-------------|----------|----------|-----------|-----------|
| Base_HIP | 5.107 | **4.653** | 4.716 | 4.849 |

`block_64` wins for every variant at both sizes. `block_32` wastes half the
wavefront (wave64) and adds overhead; `block_128`/`block_256` reduce blocks/CU
and coarsen scheduling. Total waves/CU is roughly constant (~4, LDS-bound), so
larger blocks gain nothing and lose scheduling flexibility. The default
`block_64` is kept.

### 2.4 Octant-grouped work mapping — large bit-identical win (KEPT)

This directly targets the branch divergence identified in §1.

**Why it is bit-identical.** Each record is computed independently and thread
`t` writes only to `records[4*irec]`. Therefore *any permutation* of the
work-to-thread mapping yields identical output — the checksum sums the same
per-record values. We are free to reorder which thread handles which record.

**Source of divergence.** Records are laid out as `irec = 8*zone + k`, where
`k ∈ [0,8)` is the *octant* — which of the 8 surrounding target zones a donor
zone overlaps. The 8 octants have different facet-clip topology (different
`clip`/`inside`/`abovez` masks, different clip-loop trip counts). Because
consecutive records cycle `k = 0,1,…,7`, the default linear mapping
(`irec = i`) packs **all 8 octants into every 64-thread wavefront** — essentially
worst-case divergence.

**The remap.** Make each wavefront process a single octant. With
`nz = nrecords/8`, thread `i` handles record `zone*8 + k` where `k = i/nz` and
`zone = i % nz`. `k` is then constant across each wavefront (since
`nz = ndzones ≫ 64`). This is a bijection over `[0, nrecords)` (`nrecords` is a
multiple of 8), needs no host-side permutation array (pure arithmetic), and is
applied to all three variants. Implemented as a new tuning:

- `intsc_hexrect_hip<block_size, octant_order>` (Base) templated on a `bool`;
- `intsc_octant_remap(i, nrecords)` device helper used in the Lambda/RAJA bodies;
- `runHipVariantImpl<block_size, tune_idx>` with `tune_idx==0` (linear,
  `block_64`) / `tune_idx==1` (octant, `octant_block_64`); custom
  `defineHipVariantTunings()`.

**Results (Minimum combiner, bit-identical checksums throughout):**

| | factor 1024 linear | factor 1024 octant | factor 16384 linear | factor 16384 octant |
|--------|------|------|------|------|
| Base_HIP   | 4.655 ms | **2.892 ms (1.61×)** | 69.997 ms | **39.397 ms (1.78×)** |
| Lambda_HIP | 4.640 ms | **2.851 ms (1.63×)** | 69.762 ms | **38.703 ms (1.80×)** |
| RAJA_HIP   | 4.645 ms | **2.878 ms (1.61×)** | 69.894 ms | **39.144 ms (1.79×)** |

**Mechanism confirmation.** Re-profiling shows the speedup is purely
control-flow: `MemUnitStalled` stays ~0% and `VALUBusy` does not rise (≈8%).
The remap in fact *reduces* memory locality — in the original layout 8
consecutive threads share a donor zone (same gathered nodes), whereas grouped
threads touch different zones — yet it is ~1.7× faster. Since the kernel is
divergence/latency-bound and not memory-bound, removing the serialized execution
of divergent clip paths within each wavefront dominates. (Larger problems show a
bigger win because the 8 octant-boundary wavefronts, which still mix octants, are
a smaller fraction of the total.)

## 3. Outcome

`INTSC_HEXRECT` is a **branch-divergence- and latency-bound** geometry kernel
(VALUBusy ~9%, MemUnitStalled ~0%), occupancy-capped by LDS (~4 waves/CU).

**Kept optimization:** the **octant-grouped work mapping** (`octant_block_64`
tuning) — bit-identical, **~1.6× (1024) to ~1.8× (16384)** on all three HIP
variants. The original linear mapping (`block_64`) is preserved as a separate
tuning.

**Levers that did *not* help** (all bit-identical, none kept):
- launch-bounds min-blocks — neutral (Lambda == Base; the `,3` hint even fails
  to compile to occupancy 3);
- LDS workspace → private memory — 2.6× *slower* (LDS is essential);
- block size — `block_64` already optimal.

The decisive lever was not a microarchitectural knob but **reorganizing the work
so wavefronts are control-flow-uniform** — the answer to "can we sort/organize
the work to reduce divergence?" is yes, and it is the single biggest win found.

### Possible further (algorithm-level, NOT bit-identical) directions
- Reduce LDS footprint by lowering `max_polygon_pts` (currently 10; clipped
  polygons are typically far smaller) to lift the occupancy cap.
- A second-order key: within an octant, sub-sort by mesh position (drift class)
  or by `nclip` (requires a cheap pre-pass) for further divergence reduction.
- Split the filter and clip phases into separate kernels with a compacted work
  list (trades extra global traffic for less divergence).

## 4. Reproduce

```bash
cmake --build build_lc_toss4-amdclang-6.4.1-gfx942 --parallel 48

srun -n 1 --jobid=$myjob build_lc_toss4-amdclang-6.4.1-gfx942/bin/raja-perf.exe \
  -k Apps_INTSC_HEXRECT -v Base_HIP Lambda_HIP RAJA_HIP \
  --npasses 10 --warmup-perfrun-same \
  --npasses-combiners Average Minimum Maximum \
  --outdir amdclang-6.4.1-gfx942 --outfile Apps_INTSC_factor_16384 \
  --memory-allocated $((50000*16384))

# helper: scripts/intsc_bench.sh <tag> [factors...]   (rebuild + run + print)
```

## 5. Addendum — ROCm 7.2.0 re-analysis (supersedes §2.4 and §3)

> **What changed.** The octant-grouped work mapping documented above
> (`octant_block_64`) has been **reverted and removed**. It assumed the test
> mesh's exact `irec = 8*zone + k` structure (precisely 8 intersections per
> donor zone, regular adjacency) and does **not** generalize to arbitrary
> hexahedral donor meshes with variable intersection counts and irregular
> adjacency. In its place we add a **general, data-derived divergence sort**
> that recovers most of the same benefit without any mesh-structure assumption.

### 5.1 Unit clarification and "no compiler effect" for this kernel

The §2–§3 tables are labeled `ms` but the magnitudes are microsecond-scale
(this is a tiny, fast kernel). Re-measuring the **same** sizes on the **same
node** confirms there is **no meaningful 6.4.1 → 7.2.0 change** for HEXRECT
(it has **0 VGPR spill**, so it never suffered the HEXHEX spill bug):

| size | 6.4.1 `block_64` | 7.2.0 `block_64` |
|---|---|---|
| factor 1024  | 0.004653 ms | 0.004796 ms |
| factor 16384 | 0.069986 ms | 0.071944 ms |

Static resources under 7.2.0 (`-Rpass-analysis=kernel-resource-usage`):
168 VGPR / 416 B-lane scratch / **0 spill**, LDS-capped occupancy (~4 waves/CU).

### 5.2 7.2.0 divergence profile (`rocprofv3`)

`intsc_hexrect_hip<64>` baseline, timed dispatch:

| VALUUtilization | VALUBusy | MemUnitStalled |
|---|---|---|
| **54.5 %** | ~18 % | ~0.06 % |

Low active-lane fraction (≈46 % of lanes idle per wave) with negligible memory
stalling ⇒ **branch-divergence-bound**, exactly the regime a work reorder can help.

### 5.3 General data-derived divergence sort (kept)

The dominant per-record cost is the number of facets that must be clipped (the
trip count of the clip loop in `intsc24_hex`). That count is produced at runtime
by `intsc24_hex_filter` as `popcount(clip)`. The implementation
(`INTSC_HEXRECT-Hip.cpp`):

1. **classify pre-pass** (`intsc_hexrect_classify`): per record, gather donor
   nodes + target bounds, run `intsc24_hex_filter`, emit `key = popcount(clip)`
   (range 0..24) and build a histogram via atomics.
2. **counting sort** (`intsc_hexrect_zero` → `_classify` → `_scan` → `_scatter`)
   produces a permutation `order[]` that groups equal-key records together.
3. main kernel reads `irec = order[i]`. Output still lands in `record[4*irec]`,
   so the result is **bit-for-bit identical** to the baseline.

Because the key is read from actual geometry (not from an index pattern), it
**generalizes to arbitrary donor meshes** and naturally recovers the octant
grouping on the regular test mesh.

Two additive tunings are added for **both accountings**; `block_<bs>` (baseline)
is untouched:

- `sorted_block_<bs>` — **amortized**: `order[]` built once and reused (the
  realistic case: donor/target intersection lists are stable across timesteps).
- `sortlive_block_<bs>` — **per-invocation**: classify + sort + main kernel timed
  together on every call.

### 5.4 Results (7.2.0, `Base_HIP`, Average ms; bit-identical checksums)

| size | `block_64` (baseline) | `sorted_block_64` (amortized) | `sortlive_block_64` (per-invocation) |
|---|---|---|---|
| factor 1024  | 0.004796 | **0.003630 (1.32×)** | 0.012670 (0.38×) |
| factor 16384 | 0.071944 | **0.051332 (1.40×)** | 0.193615 (0.37×) |

**Mechanism confirmed (`rocprofv3`).** The sort raises the main kernel's
`VALUUtilization` from **54.5 % → 71.9 %** (idle lanes 46 % → 28 %) at *identical*
VGPR/scratch, while `VALUBusy` (~18 %) and `MemUnitStalled` (~0 %) are unchanged
— the gain is purely reduced control-flow divergence. The per-invocation loss is
explained directly: the `classify` pre-pass re-runs `intsc24_hex_filter`, so it
alone costs ≈ one main-kernel pass (~4.5 µs), and with `reps = 1` the sort is
never amortized.

### 5.5 Decision

- **Keep** `sorted_block_<bs>` — a **general, bit-identical ~1.3–1.4× win** under
  amortized accounting (the realistic reuse scenario).
- **Keep** `sortlive_block_<bs>` — documents the honest per-invocation cost
  (~2.6–2.7× slower; sort overhead ≈ 2× the kernel and not amortized).
- **Removed** the `octant_block_<bs>` tuning (non-general; see header note).
- Baseline `block_<bs>` unchanged. `checkMoments`/`checkScaledVolumes` (indexed by
  record id) still pass; checksums match `Base_Seq` for every tuning.

### 5.6 When is it worth sorting first? (break-even bound)

Let `T_k` = baseline kernel time, `T_s` = sorted kernel time, and `T_build` =
cost of one classify + counting sort. Building the order once and reusing it over
`N` kernel launches beats the baseline when

```
T_build + N·T_s  <  N·T_k      ⇒      N  >  T_build / (T_k − T_s)
```

Measured on MI300A / 7.2.0 (`T_build = sortlive − sorted`,
per-launch saving `= block − sorted`):

| size | T_build | saving/launch (T_k−T_s) | **break-even N** |
|---|---|---|---|
| factor 1024  | 0.00904 ms | 0.001166 ms | **≈ 8 launches** |
| factor 16384 | 0.14228 ms | 0.020612 ms | **≈ 7 launches** |

**Rule of thumb: sort once and reuse if the same intersection-pair list will be
processed more than ~7–8 times; otherwise leave it as `block_<bs>`.** A single
isolated call should *not* sort (`sortlive` is ~2.6–2.7× slower — `N = 1`).

**Why reuse is the common case, and a key robustness point.** The permutation
depends only on the per-record `popcount(clip)` classification. In a host
application the donor→target intersection list is typically built once and reused
across many solver iterations/timesteps, so the sort amortizes far beyond
break-even. Crucially, **the kernel output is bit-identical for *any* order**, so a
*stale* permutation never affects correctness — only the size of the divergence
speedup decays as geometry drifts. This means the order can be reused across many
steps and **rebuilt only periodically** (e.g. every K steps, or when mesh motion
exceeds a threshold), and the rebuild cadence is itself a free tuning knob: the
worst case is simply reverting to baseline-like timing, never a wrong answer.
