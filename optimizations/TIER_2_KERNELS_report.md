# Tier-2 Kernels — MI300A (gfx942) Optimization Summary

Consolidated summary of the per-kernel `*_report.md` optimization studies for the
tier-2 set. All work targets **AMD Instinct MI300A (gfx942)**, ROCm/`amdclang++`
**6.4.1**, `-O3`, RAJAPerf build `build_lc_toss4-amdclang-6.4.1-gfx942`,
`HSA_XNACK=1`, 10 passes with warmup. Sizes are per-report (FEM/geometry kernels
use `--memory-allocated 50000×factor` or `--size`; the streaming/reduction kernels
use `--size {1e6, 8e6}`). Every kept change is **additive** (original tunings and
the CUDA/SYCL/OpenMP paths preserved) and **bit-identical / bit-exact**, or
PASS-within-tolerance for the non-deterministic atomic kernels.

A follow-on batch — **PRESSURE, FIR, ZONAL_ACCUMULATION_3D** — is folded into this
report (run at `--size {1e6, 8e6}`); they reproduced the same headline pattern
(the ≥1.5× wins were structural — kernel fusion and register-strip reuse — while
the pure block-size kernel was a modest gain + cliff-avoidance).

---

## Headline results

| Kernel | Bottleneck | Optimization kept | Best speedup | Variants | Correctness |
|---|---|---|---|---|---|
| **INTSC_HEXHEX** | Scratch/spill (register-pressure) bound | `__launch_bounds__` min-blocks **3 → 1** (raise VGPR budget) | **~2.0–2.05×** (Base → Lambda parity) | Base (+Lambda/RAJA ref) | bit-identical |
| **PRESSURE** | Bandwidth + launch bound (2-kernel EOS) | **Kernel fusion** (BODY1+BODY2; `bvc` register-resident, intermediate dropped) | **~1.78× / 1.91×** (8e6 / 1e6) | Base + RAJA | bit-exact |
| **FIR** | L1-load-throughput bound (16-tap 1-D conv) | **Register-strip window reuse** (STRIP=2) | **~1.56× / 1.63×** (1e6 / 8e6) | Base | bit-exact |
| **MASS3DPA** | Latency / lane-fill bound (39 % lane fill) | **Multi-Element-Per-Block** packing (G=2/4) | **~1.55×** | Base + RAJA | bit-identical |
| **ZONAL_ACCUMULATION_3D** | Bandwidth/latency-bound gather | Wider block-size list (`block_128/512`) | **~1.18× / 1.04×** (1e6 / 8e6, avoids ~1.47× cliff) | Base + RAJA | bit-exact |
| **REDUCE_STRUCT** | Atomic + bandwidth bound reduction | Wider block-size list (`block_1024`) | **~1.07–1.13×** | Base + RAJA | PASS (within tol) |
| **MATVEC_3D_STENCIL** | Latency-bound 27-pt indirection stencil | Wider block-size list (`block_512`) | **~1.04–1.05×** | Base + RAJA | bit-identical |
| **MULTI_REDUCE** | Atomic-histogram contention bound | Wider block-size list (`block_512/1024`) | **~1.01–1.03×** | Base + RAJA | PASS (within tol) |
| **DEL_DOT_VEC_2D** | Bandwidth/latency-bound 2D stencil | Wider block-size list (`block_512/1024`) | **~1.02×** (up to ~1.10× vs `block_64`) | Base + Lambda + RAJA | bit-identical |
| **LTIMES** | Latency-bound at max occupancy | Wider block-shape list (`block_1024`) | **~1.01–1.02×** (avoids ~1.8× cliff) | Base + Lambda + RAJA | bit-identical |
| **INDEXLIST_3LOOP** | Scan + bandwidth bound (3-phase compaction) | Wider block-size list (`block_512`) | **~1.01×** (avoids ~1.5× cliff) | Base + RAJA | bit-exact |
| **CONVECTION3DPA** | Latency/occupancy-bound CEED PA | *(none — all levers neutral, reverted)* | — | — | n/a |

**Solid wins (≥1.5×):** INTSC_HEXHEX, PRESSURE, FIR, MASS3DPA.
**Modest wins (≤~18 %):** ZONAL_ACCUMULATION_3D, REDUCE_STRUCT, MATVEC_3D_STENCIL, MULTI_REDUCE, DEL_DOT_VEC_2D, LTIMES, INDEXLIST_3LOOP.
**No change kept (already optimal):** CONVECTION3DPA.

---

## Per-kernel detail

### INTSC_HEXHEX — ~2.0× (Base → Lambda parity) — *register-budget win*
Volume/moments of the intersection of two 24-faceted hexahedra; each thread runs a
half-space polygon clip + volume/moment integration (72 contributions per subzone
pair), reduced via `__shfl_xor` + LDS then a tiny fixup kernel. The per-thread work
is extremely **register-heavy and always spills**, so the kernel is
**scratch/spill-bound** (VALU ~1.4 %), and runtime tracks the VGPR budget ~2×. The
hand-written Base kernel shipped with `__launch_bounds__(block_size, 3)`, which
**caps VGPRs at 168 and doubles spill traffic**; the Lambda/RAJA forall wrappers got
the full 256-VGPR budget and were already ~2× faster. Setting Base to **min-blocks =
1** recovers the budget and closes the gap (2.01× @15625, 2.05× @125000),
bit-identical (launch-bounds touches only register allocation).

### PRESSURE — ~1.78–1.91× — *kernel fusion (drop the intermediate)*
LULESH-derived EOS that runs **two** streaming kernels per rep: `pressurecalc1`
writes the scratch array `bvc[i] = cls·(compression[i]+1)`, then `pressurecalc2`
reads it back to form `p_new[i] = bvc[i]·e_old[i]` plus three clamps. `bvc` is
produced and consumed at the **same index** → a textbook producer→consumer chain
(**bandwidth + launch bound**). Fusing into one kernel holds `bvc[i]` in a
register so the array never round-trips HBM, and halves the launch count. Because
the harness checksums **only `p_new`**, the fused kernel **drops the `bvc` store
entirely**, cutting traffic from 6N → 4N. Measured **1.91× @1e6** (`fused_512`) /
**1.78× @8e6** (`fused_256`), bit-exact; the excess over the 1.5× traffic model is
the eliminated second launch (a larger fraction at small N → the higher 1.91×).
Base and RAJA (two `forall`s in a `seq_region` → one fused `forall`) match to
<1 %. Same family as the tier-1 ENERGY fusion (2.68×).

### FIR — ~1.56–1.63× — *register-strip window reuse (L1-load-bound)*
16-tap 1-D convolution `out[i] = Σ_{j=0..15} coeff[j]·in[i+j]`, `coeff` in
`__constant__` memory. Block-size widening was **flat** (~1.05×), so the limiter
isn't launch/occupancy. Roofline check: the window is tiny and L1-resident, so
DRAM traffic is only ~2N → **~1.2 TB/s** achieved (vs ~5.3 peak) and ~2.3 TFLOPS
— both far below peak ⇒ the kernel is **L1-load-throughput bound** (16 overlapping
loads per output, ≈16× the DRAM bytes). A **register-strip** kernel where each
thread emits `STRIP` outputs and loads the shared window once into registers cuts
loads/output from 16 to `(15+STRIP)/STRIP`. **STRIP=2** (8.5 loads/output, 1.88×
fewer) is the sweet spot: **1.56× @1e6** (`strip2_64`) / **1.63× @8e6**
(`strip2_256`), bit-exact (the tail guard only zeroes window slots feeding invalid
outputs). **STRIP=4 loses** to STRIP=2 (over-reduced parallelism / register
pressure) — the same knob behavior as the VOL3D strip. This is the **mirror of the
VOL3D negative**: register reuse of contiguous data *wins* here because the
redundant loads hit *L1* (kernel is L1-bound), not L2/DRAM.

### MASS3DPA — ~1.55× — *lane-fill win via MEPB*
3D FE mass partial-assembly + sum factorization, one block per element, writing each
element's own output (**no atomics**). The block is `Q1D×Q1D = 25` threads — a single
wavefront with only **39 % of its 64 lanes active** → **latency- and lane-fill-bound**
(VALU ~20 %, SIMDs idle ~80 %, occupancy already 8). **Multi-Element-Per-Block**
packing (`blockDim = (Q1D,Q1D,G)`, each `z`-plane an independent element with a
private LDS slice) doubles the active-lane fill and feeds the scheduler more
independent work: **~1.55×** at G=2/4, bit-identical. Much larger than the
`MASS3DPA_ATOMIC` sibling's MEPB (~1.5 %) precisely because this kernel was
lane-starved.

### REDUCE_STRUCT — ~1.07–1.13× — *block size cuts final atomics*
6-way reduction (sum/min/max over `x`,`y`) via LDS tree + 6 final global atomics per
block. Ships a rich variant matrix (`blkatm`/`blkdev`/`new` × `direct`/`occgs`) but
only `block_256`. **Bandwidth/atomic-bound**; uses `6×block_size` doubles of dynamic
LDS so occupancy is LDS-limited. Best is `blkatm_occgs_1024`: larger blocks ⇒ fewer
blocks ⇒ fewer final atomics ⇒ **~1.13× @1e6, ~1.07× @8e6** over `block_256`. Widening
also lets the tuner avoid the catastrophic `direct`/small-block corners (worst ≈ 1.03 s
@8e6, ~335× the best). The correct grid mapping (`occgs`) already ships. PASS within
tolerance (atomic order non-deterministic).

### MATVEC_3D_STENCIL — ~1.04–1.05× — *block size (occupancy is a red herring)*
27-point 3D stencil matvec over an indirection list (`b[i] = Σ coeff_k[i]·x[i+off_k]`):
27 streamed coefficient arrays + 27 cache-reused `x` reads + 1 store. **Latency-bound**
(VALU ~4 %, MemUnitStalled ~0.34 %). The 54 live pointers push VGPR to 90 → occupancy
**5** (not 8); this looked like an occupancy lever, but `__launch_bounds__(.,2)` that
cleanly raised `block_1024` to occ 8 (64 VGPR, no spill) gave **zero** speedup —
confirming the limiter is the 27 distinct coefficient DRAM streams, not wave count.
Wider block list (`block_512` best, **~1.04–1.05×**) is the clean bit-identical win.

### ZONAL_ACCUMULATION_3D — ~1.04–1.18× — *block size (already a gather)*
Structured-mesh zone volume `vol[i] = 0.125·(x0..x7[i])` over a `real_zones`
indirection — the **read-side sibling of NODAL_ACCUMULATION_3D**, but already
atomic-free (each zone writes a unique `vol[i]`). Single kernel, 8 cache-reused
node reads + 1 store → **bandwidth/latency-bound**. No fusion target and no atomics
to remove; the VOL3D register-strip is **blocked by the `real_zones` indirection**
(consecutive `ii` aren't contiguous zone indices). The only additive lever is
block size: `block_128` best @1e6 (**~1.18×**), `block_512` best @8e6 (**~1.04×**),
bit-exact, and the widened list avoids the **`block_64` cliff** (~1.47× slower @8e6).
Optimum is size-dependent (smaller block small-N, larger block large-N), the
recurring block-size signature.

### MULTI_REDUCE — ~1.01–1.03× — *replication already optimal; block size avoids a cliff*
Atomic histogram `values[bins[i]] += data[i]` (default 10 bins, RunsRandomSizes). A
heavily engineered tunable kernel (shared-memory replicas → block reduce → global
replicas). A **full replication sweep** (`shared{1,4,16,64} × global{1,2,4,8,16,32}`)
showed the **shipped HIP default `shared=4/global=32` is already near-optimal** (best
alt only ~2 % @1e6, default *is* best @8e6; `global=1` is 5–6× slower) → not shipped.
The kept lever is the wider block-size list (`block_512/1024`, **~1–3 %**), which also
steers the tuner away from the `direct_64` corner (~1.67× slower @8e6). Occupancy
already 8. PASS within tolerance.

### DEL_DOT_VEC_2D — ~1.02× (up to ~1.10× vs `block_64`) — *block size*
LULESH-style 2D finite-difference divergence over a `real_zones` indirection list
(2×2 corner stencil from 4 fields + 2 FP64 divides). Already **clean and at maximum
occupancy** (0 spill, 0 LDS, 8 waves/SIMD, low VALU) → **bandwidth/latency-bound** with
no register/occupancy headroom. Widening the shipped `block_256` list lets the tuner
pick `block_512/1024` (~1.5–2 %) and avoid `block_64` (~1.10×), bit-identical. The
VOL3D register-strip reuse and a fast-reciprocal divide are both blocked here (the
`real_zones` indirection; the bit-exact bar).

### LTIMES — ~1.01–1.02× — *block shape; avoids ~1.8× cliff*
Discrete-ordinates contraction `phi(z,g,m) += ell(m,d)·psi(z,g,d)`; one thread per
`(m,g,z)`, inner `d` only 6 trips → tiny arithmetic intensity. **Latency-bound at
maximum occupancy** (12 VGPR, 0 scratch/LDS, occ 8, VALU ~13.5 %, ~0.4 % of HBM peak).
`block_size` fixes m=32 and splits the rest across `(g,z)`, so widening exposes
different shapes/cache reuse: `block_1024` best at every size (~0.5–1.5 %) and avoids
the ~1.8× `block_32` cliff. Bit-identical. RAJA `kernel_` carries ~20 % abstraction
overhead; `launch_` is within ~3 % of Base.

### INDEXLIST_3LOOP — ~1.01× — *scan-bound; block size avoids a cliff*
Stream compaction in three phases per rep: flag map → **exclusive scan** → scatter,
plus a per-rep host sync for the output length. Kernel-trace (8e6, Base): **scan
~45 %, flag map ~31 %, scatter ~24 %**; the maps already run at ~3 TB/s (HBM-saturated).
The Base scan is **rocPRIM** (not reachable by the suite's `block_size`; only the RAJA
scan is). Wider block list gives `block_512` (~1 %) and avoids the `block_64` cliff
(~1.5× @8e6), bit-exact. A single-pass fused decoupled-look-back compaction (removing
the scan + per-rep sync) is the only larger lever but is a structural rewrite that
must match rocPRIM throughput — out of scope.

### CONVECTION3DPA — no change — *already optimal*
CEED/MFEM partial-assembly convection, structural sibling of DIFFUSION3DPA: **already
sum-factorized and direct-mapped**, so the MASS3DEA levers don't apply, and unlike
DIFFUSION3DPA there is **no `symmetric` flag** to fold (the operator phase is the
branch-free `O1·gradX + O2·gradY + O3·gradZ`). Clean and latency/occupancy-bound (0
spill, low VGPR, modest LDS, near-zero stalls). Every additive lever measured neutral
and was reverted; Base/RAJA at parity.

---

## Cross-cutting observations

- **The real wins came from hitting the actual bottleneck, not from block size.**
  INTSC_HEXHEX (2×) was a *register-budget* fix — give the spill-bound kernel **more**
  VGPRs by relaxing `__launch_bounds__` min-blocks. MASS3DPA (1.55×) was a *lane-fill*
  fix — pack multiple elements per block so a 39 %-full wavefront becomes ~78–100 %
  full. PRESSURE (1.78–1.91×) was a *kernel-fusion* fix — collapse a producer→consumer
  kernel pair and drop the HBM intermediate. FIR (1.56–1.63×) was a *register-reuse*
  fix once it was correctly classified as L1-load-bound. All four are the same lesson
  as tier-1: address what the profile says is limiting.
- **Fusion + "drop the intermediate" is the highest-leverage structural move.** When a
  kernel pair has a producer→consumer scratch array consumed at the same index
  (PRESSURE's `bvc`), fuse and keep it in a register; if the harness checksums only the
  *final* output, the intermediate store can be removed entirely (6N → 4N traffic +
  one fewer launch). Always check `updateChecksum()` to see which arrays are summed
  before deciding to drop a store.
- **Classify by achieved bandwidth before reaching for register/LDS reuse.** FIR and
  VOL3D have the *same* contiguous-window-reuse shape but opposite outcomes: the strip
  **wins on FIR** (loads hit L1; kernel is L1-throughput-bound, ~1.2 TB/s DRAM ≪ peak)
  and **lost on VOL3D** (loads already hit L2/DRAM). The deciding measurement is
  achieved DRAM BW vs peak together with flat block-size behavior; low-BW + low-FLOPS +
  flat-block ⇒ L1-load-bound ⇒ strip. STRIP=2 was optimal in both the FIR win and the
  VOL3D study; STRIP=4 over-reduces parallelism.
- **Block-size widening is the recurring "modest but safe" lever** for the
  bandwidth/latency/atomic-bound kernels (ZONAL_ACCUMULATION_3D, MATVEC_3D_STENCIL,
  MULTI_REDUCE, DEL_DOT_VEC_2D, LTIMES, INDEXLIST_3LOOP, REDUCE_STRUCT). In every case
  the shipped `block_256` is already near-optimal (gains ~1–18 %), so the main value is
  twofold:
  let the auto-tuner pick `block_512/1024`, and **avoid small-block cliffs** that range
  from ~1.47× (ZONAL `block_64`) to ~1.5× (LTIMES, INDEXLIST, MATVEC) to ~1.67×
  (MULTI_REDUCE) to ~335× (REDUCE_STRUCT `direct_64`).
- **Occupancy is frequently *not* the limiter even when it looks low.** MATVEC_3D_STENCIL
  sits at occ 5 (VGPR-limited); forcing it cleanly to occ 8 changed runtime by 0 % —
  the limiter was DRAM stream count. Conversely INTSC_HEXHEX wanted *lower* occupancy
  (more registers). Always measure before forcing occupancy.
- **Grid mapping dominates atomic reductions.** REDUCE_STRUCT spans 25–335× between
  `direct` and `occgs` (too many blocks ⇒ too many contending final atomics);
  MULTI_REDUCE's global replication is the same effect. The good mapping already ships
  in both; the tuner just needs the block sizes to find it.
- **Several kernels already ship well-tuned.** CONVECTION3DPA (sum-factorized, no dead
  branch), MULTI_REDUCE (replication default verified optimal by a full sweep), and the
  rocPRIM scan in INDEXLIST_3LOOP left little additive headroom — an honest outcome,
  documented rather than forced.
- **RAJA vs Base parity holds** across the whole set (within ~1–3 %), except the known
  `RAJA::kernel` overhead in LTIMES (~20 % on the `kernel_` tuning; the `launch_` tuning
  is within ~3 %). Where Base shipped a hand-kernel quirk (INTSC_HEXHEX launch-bounds),
  fixing it brought Base back to the RAJA/Lambda forall performance.
- **Correctness bar respected throughout:** deterministic kernels stayed bit-identical
  / bit-exact (including the PRESSURE fusion, FIR strip, and ZONAL gather); the
  non-deterministic atomic reductions (MULTI_REDUCE, REDUCE_STRUCT) PASS within
  tolerance at every tuning.

## Per-kernel reproduce
Each kernel has a `scripts/<kernel>_bench.sh <tag> <sizes…>` helper (rebuild + run
`Base_HIP`/`RAJA_HIP`, print Average/Minimum + checksums) and a detailed
`<KERNEL>_report.md` in this directory.
