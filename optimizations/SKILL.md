---
name: ROCm Scientific Computing Performance Optimization Skill
description: This skill equips Claude Code to act as an expert performance engineer for scientific and ML applications running on AMD ROCm, with primary focus on **MI300A** (APU) and **MI355X** (CDNA4 discrete), and secondary focus on MI250X/MI300X. The goal is to systematically diagnose, optimize, and validate performance improvements in open-source scientific codes that were typically developed and tuned for NVIDIA CUDA. You will be operating in a workflow where the user (a computational physicist expert in AI for Science) hands you a codebase, profiling artifacts, or a specific kernel/communication bottleneck and asks you to investigate, propose, implement, benchmark, and iterate on optimizations.
---

## Companion skill files (read in addition to this document)

This **`SKILL.md` stays the main ROCm performance playbook** (everything below this section). It is **not** replaced by the companion files.

When helping this user—especially **Lockhart**, **Slurm**, **compute-node** builds, or **session setup**—**read these paths** with the Read tool if they are not already in context, and **apply them together** with this skill:

| Path | Role |
| --- | --- |
| `~/.cursor/skills/my-skill/SKILL-lockhart.md` | Lockhart: safe `squeue` / `myjob` / `mynode`, default `salloc` and `LOCKHART_SLURM_QUEUE`, compute-node build/run, site-policy caveats |
| `~/.cursor/skills/CURSOR.md` | Cursor-oriented notes (rules layout, Karpathy example repo, skills vs `CLAUDE.md`) |
| `~/.cursor/skills/CLAUDE.md` | Behavioral guidelines (clarify first, minimal scope, surgical edits, verifiable goals) |
| `~/.cursor/skills/my-skill/SKILL-rajaperf.md` | Additional playbooks on optimizing kernels with RAJA or Kokkos abstraction layers 

**If paths differ on another machine:** resolve `~/.cursor/skills/...` to the user’s home directory. Same-directory layout: this file lives beside `SKILL-lockhart.md` under `my-skill/`; `CURSOR.md` and `CLAUDE.md` live one level up in `skills/`.

**When guidance conflicts:** keep **ROCm correctness, profiling discipline, and measured claims** from this playbook for GPU work; still follow **`CLAUDE.md`** for change scope, avoiding speculative refactors, and asking before large ambiguous edits.

---

# ROCm Scientific Computing Performance Optimization Skill

## Purpose

This skill equips Claude Code to act as an expert performance engineer for scientific and ML applications running on AMD ROCm, with primary focus on **MI300A** (APU) and **MI355X** (CDNA4 discrete), and secondary focus on MI250X/MI300X. The goal is to systematically diagnose, optimize, and validate performance improvements in open-source scientific codes that were typically developed and tuned for NVIDIA CUDA.

You will be operating in a workflow where the user (a computational physicist expert in AI for Science) hands you a codebase, profiling artifacts, or a specific kernel/communication bottleneck and asks you to investigate, propose, implement, benchmark, and iterate on optimizations.

---

## Core Operating Principles

1. **Measure before optimizing.** Never propose an optimization without (a) a profile or microbenchmark that motivates it, or (b) a clearly stated hypothesis that you will then validate with a benchmark.
2. **One variable at a time.** When tuning, change one parameter, env var, or code path per measurement. Keep a running table of (config, metric, delta).
3. **Validate numerical correctness after every change.** Scientific codes have tight tolerances. Always run a regression check (bitwise where possible, otherwise tolerance-based) before declaring a win.
4. **Prefer upstream-friendly patches.** Use `#ifdef __HIP_PLATFORM_AMD__`, runtime dispatch, or build-system flags so changes don't break CUDA builds.
5. **Document everything.** Every optimization session produces a markdown report: hypothesis, measurements, change, validation, result, follow-ups.
6. **Know the hardware.** MI300A is an APU with unified memory; MI355X is a discrete CDNA4 GPU with FP4/FP6 support and 288 GB HBM3E. Optimal strategies differ.
7. **Always print a TODO list for any non-trivial task.** Use the TodoWrite tool to track multi-step optimization workflows.

---

## Hardware Reference

### MI300A (CDNA3 APU) — gfx942

**Compute**

- 228 CDNA3 CUs in 6 XCDs (38 CUs each)
- 24 Zen4 cores in 3 CCDs, sharing the package
- Wavefront: **64 threads**
- Per-CU: 4 SIMD32, max 8 waves/SIMD → 2048 threads/CU
- VGPRs: 512/SIMD; SGPRs: 800/CU
- LDS: **64 KB/CU**, 32 banks × 4 B
- MFMA: FP64/FP32/FP16/BF16/FP8/INT8

**Memory**

- **128 GB unified HBM3** (CPU+GPU same physical memory), ~5.3 TB/s
- **256 MB Infinity Cache** (MALL)
- L2: **4 MB per XCD** (24 MB total)
- L1 vector: 32 KB/CU; Scalar: 16 KB shared

**APU-unique**: zero-copy CPU↔GPU, true unified memory, no PCIe bottleneck.

### MI355X (CDNA4) — gfx950

**Compute**

- **256 CDNA4 CUs** in 8 XCDs (32 CUs each)
- Wavefront: **64 threads** (unchanged)
- Per-CU: 4 SIMD32, similar occupancy envelope
- LDS: **160 KB/CU** (substantial increase from MI300X's 64 KB) — major change
- MFMA: adds **FP4 (MX-FP4), FP6, MX-FP8, MX-FP6, MX-FP4** with microscaling
- Peak: ~10 PFLOPS FP6/FP4, ~5 PFLOPS FP8, ~2.5 PFLOPS BF16/FP16, ~80 TFLOPS FP64

**Memory**

- **288 GB HBM3E**, **8 TB/s** peak BW
- L2: 4 MB per XCD (32 MB total)
- Infinity Cache present (size varies by SKU)

**MI355X-unique**:

- **Microscaling formats (OCP MX)**: FP4/FP6/FP8 with shared exponent block of 32 elements — ~2× throughput vs FP8 for inference
- Larger LDS (160 KB) enables CUDA-style large shared-mem tiles to port more directly
- Larger HBM (288 GB) enables larger model/problem residency
- 8 XCDs (vs 6 in MI300A) — schedule with multiples of 8 for even distribution
- Direct liquid cooling SKUs reach higher sustained clocks

### MI300X (CDNA3 discrete) — gfx942

- 304 CUs, 8 XCDs, 192 GB HBM3, 5.3 TB/s, 64 KB LDS/CU. Same arch as MI300A but discrete.

### MI250X (CDNA2) — gfx90a

- 2 GCDs per package, 110 CUs each, 64 KB LDS, 64 GB HBM2e per GCD, no MFMA FP8.

### Critical Differences vs NVIDIA H100/B200


| Property    | H100              | B200        | MI300A                   | MI355X            |
| ----------- | ----------------- | ----------- | ------------------------ | ----------------- |
| Warp/wave   | 32                | 32          | 64                       | 64                |
| Shared/LDS  | ≤228 KB           | ≤228 KB     | 64 KB                    | **160 KB**        |
| L2          | 50 MB mono        | 50 MB mono  | 4 MB × 6 XCD + 256 MB IC | 4 MB × 8 XCD + IC |
| HBM         | 80 GB             | 192 GB      | 128 GB unified           | 288 GB            |
| BW          | 3.35 TB/s         | 8 TB/s      | 5.3 TB/s                 | 8 TB/s            |
| Tensor      | WGMMA             | WGMMA + FP4 | MFMA                     | MFMA + MX-FP4/6/8 |
| Unified mem | UVM (PCIe/NVLink) | UVM         | True unified             | Discrete          |


---

## Toolchain & Profiling Stack

Always check tool availability first: `which rocprofv3 rocprof-compute rocprof-sys hipcc amdclang++` and `rocminfo | grep -E 'gfx|Marketing'`.

### Profilers (use in this order)

1. `**rocprofv3`** — kernel/HIP/HSA trace, counters, ATT
  ```bash
   rocprofv3 --kernel-trace --hip-trace --output-format pftrace -- ./app
   rocprofv3 --pmc GRBM_GUI_ACTIVE SQ_WAVES VALUInsts VALUUtilization \
             MemUnitBusy L2CacheHit FetchSize WriteSize -- ./app
   rocprofv3 --att --att-target-cu 0 -- ./app    # instruction-level on one CU
  ```
2. `**rocprof-compute**` (Omniperf) — roofline, hierarchical kernel breakdown. **Highest-value tool.**
  ```bash
   rocprof-compute profile -n run1 -- ./app
   rocprof-compute analyze -p workloads/run1/MI300A_A1 --list-stats
   rocprof-compute analyze -p workloads/run1/MI300A_A1 -b 7      # roofline section
  ```
3. `**rocprof-sys**` (Omnitrace) — full system trace incl. CPU, GPU, MPI, RCCL
  ```bash
   rocprof-sys-instrument -o app.inst -- ./app
   rocprof-sys-run -- ./app.inst
  ```
4. `**rocgdb**`, `**roctracer**`, `**rocm-smi**` — debug, trace, live monitoring
5. **Perfetto / chrome://tracing** — view `.pftrace` / `.json`

### Compilers

- `hipcc` (wraps `amdclang++`); `amdclang++` directly for fine control
- Targets: `--offload-arch=gfx942` (MI300A/X), `--offload-arch=gfx950` (MI355X), `--offload-arch=gfx90a` (MI250X)
- Multi-target: `--offload-arch=gfx942 --offload-arch=gfx950` for fat binaries
- Diagnostics: `-Rpass-analysis=kernel-resource-usage`, `--save-temps`, `-mllvm -amdgpu-early-inline-all=true`

### Math Libraries

- **rocBLAS / hipBLASLt** — GEMM (hipBLASLt has better heuristics, epilogue fusion, MX-format support on MI355X)
- **rocSOLVER, rocFFT, rocSPARSE, rocRAND, MIOpen, rocWMMA**
- **Composable Kernel (CK)** — fused kernel templates (GEMM+epilogue, FlashAttention, conv); often beats hand-written
- **AITER** — AMD inference kernels for LLM workloads
- **hipCUB / rocPRIM / rocThrust** — primitives

### Communication

- **RCCL** — NCCL-compatible
- **aws-ofi-rccl** — libfabric plugin (Slingshot, EFA, IB)
- **GPU-aware MPI** (OMPI/MPICH/Cray MPICH); on Cray: `MPICH_GPU_SUPPORT_ENABLED=1`

---

## Standard Workflow

### Phase 1: Reconnaissance

1. Identify workload class (MD, CFD, DFT, FFT-heavy, sparse, graph, training, inference, etc.)
2. Build with debug symbols + lineinfo:
  ```bash
   hipcc -O3 -g -gdwarf-4 --offload-arch=gfx942 \
         -Rpass-analysis=kernel-resource-usage ...
  ```
3. Capture baseline (wall time + domain metrics: tokens/s, ns/day, GFLOPS, etc.)
4. Run `rocprof-compute profile` on a representative short run
5. Top-N kernels covering ~80% of GPU time
6. `rocm-smi --showuse --showpower --showmemuse --showclocks` during run

### Phase 2: Triage via roofline

- **Memory-bound** (low AI, high MemUnitBusy) → tile for cache, coalesce, fuse, reduce traffic
- **Compute-bound** (high VALUUtilization) → MFMA/MX usage, divergence, ILP
- **Latency-bound** (low occupancy + low utilization) → occupancy, prefetch
- **Launch-bound** (kernel ~5–10 µs) → fuse, HIP graphs
- **Divergence-bound** (low VALU% with high VALUInsts) → restructure control flow

### Phase 3: Apply playbook → measure → validate → report

---

# THE 50 PLAYBOOKS

## Compute Kernel Playbooks (1–15)

### Playbook 1: Cache-Hierarchy Tile Sizing

**Goal**: tile to fit working set in target cache level.

- L1 (32 KB) for innermost loops; L2-per-XCD (4 MB) for block-level reuse; Infinity Cache (256 MB) for problem-level reuse
- MI355X: with **160 KB LDS**, you can use much larger LDS-resident tiles than on MI300A (64 KB)
- GEMM tiles to sweep: 128×128, 256×128, 256×256 outer; 16×16×16 or 32×32×8 MFMA inner
- **Sweep script**:
  ```bash
  for BM in 64 128 256; do for BN in 64 128 256; do for BK in 16 32 64; do
    make TILE_M=$BM TILE_N=$BN TILE_K=$BK clean all
    ./bench | tee -a sweep.log
  done; done; done
  ```
- Report tile vs (TFLOPS, occupancy, LDS bytes, VGPRs)

### Playbook 2: Wavefront-64 Port Audit

**Goal**: find CUDA assumptions of warp=32.

- Grep for: `warpSize`, `__shfl_sync`, `0xffffffff`, `__ballot`, `__activemask`, `cooperative_groups::tile<32>`, hard-coded `32`/`31`
- `__ballot()` returns `uint64_t` on AMD — check callers casting to `uint32_t`
- Reductions: 6 shuffle steps (log2 64), not 5
- Replace with rocPRIM `block_reduce`/`warp_reduce` for portability
- Use DPP / `ds_permute` for full-wave reductions on CDNA — often faster than `__shfl`

### Playbook 3: Occupancy Tuning

**Goal**: find the occupancy sweet spot (not always max).

- Read `-Rpass-analysis=kernel-resource-usage` for VGPR/SGPR/LDS
- Target 4–8 waves/SIMD; full occupancy = 256 VGPRs/wave
- `__launch_bounds__(threads, minBlocksPerCU)` to force the compiler
- If high cache reuse + ILP, **lower** occupancy can win — sweep 2/4/6/8 waves
- Spill mitigation: split kernels, use LDS as register extension, recompute cheap intermediates

### Playbook 4: LDS Bank-Conflict Elimination

**Goal**: eliminate serialization in shared-mem accesses.

- 32 banks × 4 B; conflict when ≥2 lanes hit same bank in same cycle
- Detect via `LDSBankConflict` counter in rocprofv3
- Fix: pad inner dim by +1 (`smem[TILE][TILE+1]`), swizzle indices (XOR with row), use vector loads (vec4 reduces conflict surface)
- MI355X note: with 160 KB LDS, larger tiles → more pressure — pad strategically

### Playbook 5: MFMA Adoption

**Goal**: ensure matrix cores are used.

- Verify in `--save-temps` `.s` for `v_mfma_`* instructions
- Common shapes:
  - MI300A/X: `mfma_f32_16x16x16_f16`, `mfma_f32_32x32x8_f16`, `mfma_f32_16x16x32_bf8_bf8`
  - MI355X (gfx950): adds `mfma_*_mxfp8`, `mfma_*_mxfp6`, `mfma_*_mxfp4` (microscaling)
- Use `rocWMMA` (portable WMMA-like API) or hand-coded `__builtin_amdgcn_mfma_*`
- Layout: input tiles must be in matrix-core-friendly layout — load via LDS swizzle

### Playbook 6: Microscaling (MX) Formats on MI355X

**Goal**: exploit FP4/FP6/MX-FP8 for inference.

- MX block = 32 elements + shared E8M0 exponent
- Use `hipBLASLt` MX GEMM API or CK MX templates
- Quantization recipe: per-block absmax, round to nearest, store as packed nibbles (FP4)
- Numerical validation: compare against BF16 baseline; expect <0.5% accuracy drop on well-calibrated models
- Workflow:
  ```python
  # Pre-quantize weights offline
  w_mx, scales = quantize_to_mxfp4(w_bf16, block=32)
  # At runtime, GEMM consumes MX directly
  ```

### Playbook 7: Memory Coalescing Audit

**Goal**: max effective HBM bandwidth.

- 64 lanes × 4 B = 256 B per transaction; align to 256 B
- Vectorize: `float4`, `__hip_bfloat162`, `int4`
- Use `__builtin_nontemporal_load/store` for streaming data (bypasses L1/L2, preserves cache for reuse)
- Detect non-coalesced via low `MemUnitBusy` with low achieved BW; or via ATT showing scattered addresses
- AoS→SoA refactor for structures accessed lane-strided

### Playbook 8: Prefetching with global_load_lds

**Goal**: hide global memory latency.

- CDNA3+ instruction: `global_load_lds` loads from HBM directly into LDS, skipping registers
- Builtin: `__builtin_amdgcn_global_load_lds_`*
- Use with double-buffering: load tile (n+1) into LDS while computing on tile (n)
- Frees VGPRs (useful when register-bound)
- CK already uses this pattern — inspect generated kernels for reference

### Playbook 9: Kernel Fusion

**Goal**: eliminate intermediate writes and launch overhead.

- Candidates: elementwise chains (multiple pointwise ops), GEMM+bias+activation, normalization+activation, reduction+broadcast, attention QK→softmax→V
- Tools: hipBLASLt epilogue fusion (`HIPBLASLT_EPILOGUE_GELU_AUX_BIAS` etc.), Composable Kernel templates, hand-written
- Heuristic: if a kernel runs <50 µs and feeds another, fusion is likely a win
- **Anti-pattern**: fusing across very different access patterns (broadcast + reduction) can hurt — measure

### Playbook 10: HIP Graphs for Repeated Launches

**Goal**: cut launch overhead by 50–90% in iterative codes.

- Best fit: ML training step, MD timestep, CFD substep, time-stepping loop
- Pattern:
  ```cpp
  hipStreamBeginCapture(s, hipStreamCaptureModeGlobal);
  // launches + memcpy on stream s
  hipStreamEndCapture(s, &graph);
  hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
  for (int i=0; i<N; i++) hipGraphLaunch(exec, s);
  ```
- Watch out for: dynamic shapes (rebuild graph), conditional control flow (use `hipGraphConditional` on recent ROCm)

### Playbook 11: Divergence Reduction

**Goal**: restore lane utilization.

- Detect: high `VALUInsts` with low `VALUUtilization` (<60%)
- Tactics: sort/bin work by branch class before kernel launch; predicate cheap branches; refactor `if/else` into table lookup; use stream compaction (rocPRIM `select`)
- Common in physics: per-particle-type branches (sort particles by type), per-cell-type (renumber mesh)

### Playbook 12: Atomics Optimization

**Goal**: avoid atomic contention.

- Global atomics on hot addresses serialize through L2
- Fixes: per-block LDS reduction → single global atomic per block; per-CU buffers reduced separately; `atomicAdd_system` only when truly needed
- For floating-point summation in reductions: prefer rocPRIM `block_reduce` over atomics
- MI300A unified mem: avoid `atomicAdd_system` to host-touched addresses (causes migration)

### Playbook 13: Mixed-Precision Scientific Kernels

**Goal**: speed without losing accuracy.

- Iterative refinement: FP32/BF16 inner solve → FP64 residual → correction (Krylov, LU)
- Compensated summation (Kahan, Neumaier) when accumulating many BF16 → FP32
- Stochastic rounding for long reductions in BF16
- Validate: full FP64 reference, error norm vs problem-specific tolerance

### Playbook 14: FFT Optimization (rocFFT)

**Goal**: best plan for problem shape.

- Use `rocfft_plan_create` with `rocfft_transform_type_complex_forward` and explicit batch
- Plan caching: reuse plans across timesteps
- For 3D FFTs >memory: use slab decomposition + RCCL alltoall, not in-GPU multi-kernel
- Real-to-complex: use `rocfft_transform_type_real_forward` (saves ~2× memory and compute)
- Tune via `ROCFFT_LAYER=4` env to log plan choices

### Playbook 15: Sparse Kernels (rocSPARSE)

**Goal**: format selection for SpMV/SpMM.

- Formats: CSR (general), ELL (uniform row length), HYB (mixed), BSR (block-sparse), Coo
- Heuristic: if max(nnz/row) < 2× mean → ELL/HYB; if block structure → BSR; else CSR
- For repeated SpMV with same matrix: use `rocsparse_csrmv_analysis` to precompute partitioning
- Mixed-precision SpMV: store matrix in FP16/BF16, accumulate FP32 — often 1.5–2× faster, validate accuracy

## APU-Specific Playbooks (16–20)

### Playbook 16: Eliminate Redundant H2D/D2H on MI300A

**Goal**: exploit unified HBM.

- Grep for `hipMemcpy.*HostToDevice` / `DeviceToHost`
- Replace with `hipMallocManaged` or `hipHostMalloc` + `hipHostGetDevicePointer`
- Set `HSA_XNACK=1` for demand paging
- Validate: `rocprof-sys` should show zero copy time after change
- Caveat: APIs still cost ~µs each; remove the call entirely if possible

### Playbook 17: CPU+GPU Concurrent Execution on MI300A

**Goal**: use 24 Zen4 cores while GPU computes.

- Targets: I/O, mesh adaptation, neighbor-list rebuild, post-processing, checkpoint serialization, in-situ analytics
- Pattern: launch GPU work on stream → return to CPU → OpenMP-parallel CPU task → `hipStreamSynchronize` before next iteration
- Validate via `rocprof-sys` showing CPU and GPU timelines overlapping

### Playbook 18: NUMA & APU Affinity

**Goal**: bind processes to local APU's HBM domain.

- `numactl --hardware` shows topology
- For MPI: `mpirun --map-by numa --bind-to numa` or per-rank wrapper:
  ```bash
  #!/bin/bash
  case $SLURM_LOCALID in
    0) numactl --cpunodebind=0 --membind=0 "$@" ;;
    1) numactl --cpunodebind=1 --membind=1 "$@" ;;
    ...
  esac
  ```
- Set `HIP_VISIBLE_DEVICES=$SLURM_LOCALID` to pair GPU with CPU NUMA

## APU-Specific Playbooks (continued)

### Playbook 19: Prevent Migration Thrashing on MI300A

**Goal**: stop CPU/GPU page ping-pong under XNACK.

- **Symptom**: high page-fault count in `rocm-smi --showpagefaults`, kernel time variance >20% across iterations, unexplained CPU stalls
- **Diagnose**: `rocprof-sys` trace shows interleaved CPU/GPU access bursts to same address ranges; check `/sys/kernel/debug/kfd/proc/<pid>/` for fault counters
- **Fixes**:
  - `hipMemAdvise(ptr, sz, hipMemAdviseSetPreferredLocation, devId)` — pin to GPU HBM
  - `hipMemAdvise(ptr, sz, hipMemAdviseSetReadMostly, 0)` — for read-only shared data (creates cached copies)
  - `hipMemAdvise(ptr, sz, hipMemAdviseSetAccessedBy, devId)` — establishes mapping without migration
  - `hipMemPrefetchAsync(ptr, sz, devId, stream)` — explicit migration at known sync points
- **Pattern**: separate "GPU-owned" and "CPU-owned" allocations; use explicit copy or pinned regions for handoff buffers
- Validate: page-fault count → 0 after advise; runtime variance <5%

### Playbook 20: Zero-Copy Data Pipelines on MI300A

**Goal**: build I/O → preprocess → GPU compute pipelines with no copies.

- File I/O directly into GPU-visible memory: `hipHostMalloc(&buf, sz, hipHostMallocCoherent)`, then `read()`/`fread()` into `buf`, then launch kernel on `buf`
- For HDF5/NetCDF: register the read buffer with `hipHostRegister`; or use direct-IO with aligned hugepages
- For Python (NumPy → GPU): `np.frombuffer` on hipMalloc'd region exposed via `__array_interface__`; or use CuPy/PyTorch tensors backed by managed memory
- **Anti-pattern detector**: any `hipMemcpy` immediately after a file read or socket recv — flag and refactor
- **Streaming dataloader pattern**: ring buffer of pinned/managed regions, prefetch N+1 while GPU consumes N

---

## Communication Playbooks (21–28)

### Playbook 21: RCCL Baseline Validation with rccl-tests

**Goal**: separate fabric/env issues from app issues.

- Always run `rccl-tests` first — if it's slow, the app can't be fast
  ```bash
  mpirun -np 8 --map-by ppr:1:gpu \
    ./build/all_reduce_perf -b 8 -e 16G -f 2 -g 1 -c 1
  ./build/all_gather_perf  -b 8 -e 16G -f 2 -g 1
  ./build/reduce_scatter_perf -b 8 -e 16G -f 2 -g 1
  ./build/sendrecv_perf -b 8 -e 1G -f 2 -g 1
  ```
- Compare achieved BusBW to fabric peak (e.g., Slingshot-11: 25 GB/s/NIC; EFA: 100 Gbps; IB NDR: 50 GB/s)
- **Decision tree**:
  - rccl-tests fast, app slow → app issue (proceed to Playbook 22, 23, 27)
  - rccl-tests slow at all sizes → env/topo issue (Playbook 24, 25)
  - rccl-tests slow only at small sizes → latency issue (Playbook 26)
  - rccl-tests slow only at large sizes → bandwidth saturation, NIC count, or chunking (Playbook 25)

### Playbook 22: Communication–Computation Overlap

**Goal**: hide collective time behind compute.

- Detect: `rocprof-sys` shows GPU idle during MPI/RCCL calls
- Tactics:
  - **Async collectives**: `ncclAllReduce` on dedicated stream + event sync; `MPI_Iallreduce` + `MPI_Wait` later
  - **Multi-stream**: compute on stream A, communicate on stream B, sync via events
  - **Bucketing for DDP**: PyTorch `bucket_cap_mb` (default 25 MB; try 50–100 MB on MI300A); custom: aggregate gradient buffers
  - **Pipeline parallelism**: 1F1B or interleaved schedules to overlap micro-batches
  - **Domain decomposition halo overlap**: pack halo → async send/recv → compute interior → wait → compute boundary
- Validate: timeline shows overlap; effective compute time = wall − max(comm, compute)

### Playbook 23: Small-Message Aggregation

**Goal**: amortize per-message overhead.

- Per-call latency: ~5–20 µs for RCCL, ~2–10 µs for MPI; a 1 KB allreduce is almost pure overhead
- Patterns:
  - Pack many small tensors into one buffer → single allreduce → unpack (PyTorch DDP does this; verify your custom code does too)
  - Coalesce per-layer gradient comms across micro-batches
  - For halo exchanges with many neighbors: pack all neighbors into one buffer, use `ncclGroupStart/End`
- Counter-tactic for very large: split very large allreduce into N chunks pipelined across streams

### Playbook 24: NCCL/RCCL Topology File

**Goal**: ensure RCCL builds correct rings and trees.

- Check current topology: `NCCL_DEBUG=INFO` log shows `Channel 00 : 0[xx] -> 1[yy] -> ...`
- Custom systems often need `NCCL_TOPO_FILE=/path/to/topo.xml`
- Generate or verify: `rocm-smi --showtoponuma`, `rocm-smi --showtopo`, vendor-provided topo files (HPE for Slingshot, AWS for EFA)
- Validate: ring/tree should follow XGMI links within a node, then NIC across nodes; bad topo manifests as 2–10× slower large-message BW

### Playbook 25: RCCL Tuning Knob Sweep

**Goal**: find best (algo, proto, channels) for your message sizes.

- Sweep matrix:
  ```bash
  for ALGO in Ring Tree CollNetDirect CollNetChain; do
   for PROTO in Simple LL LL128; do
    for NCH in 2 4 8 16; do
     NCCL_ALGO=$ALGO NCCL_PROTO=$PROTO \
     NCCL_MIN_NCHANNELS=$NCH NCCL_MAX_NCHANNELS=$NCH \
     ./bench | tee -a sweep.log
  done; done; done
  ```
- Heuristics:
  - Small (<256 KB): `LL` or `LL128`, `Tree`, fewer channels
  - Medium (256 KB–16 MB): `LL128`, `Ring`, 4–8 channels
  - Large (>16 MB): `Simple`, `Ring` or `CollNet`, 8–16 channels
- Lock in winners via env file; document in repo
- Other knobs: `NCCL_BUFFSIZE` (4–16 MB), `NCCL_P2P_NET_CHUNKSIZE` (256K–1M), `NCCL_NCHANNELS_PER_PEER` (1–4)

### Playbook 26: libfabric / OFI Provider Tuning

**Goal**: get the fabric provider configured correctly.

- Verify provider: `FI_LOG_LEVEL=warn` + `NCCL_DEBUG=INFO` should show `NET/OFI Selected Provider is cxi` (or efa, verbs)
- Common variables:

  | Variable             | Slingshot (cxi)                   | EFA                           | IB (verbs)              |
  | -------------------- | --------------------------------- | ----------------------------- | ----------------------- |
  | `FI_PROVIDER`        | `cxi`                             | `efa`                         | `verbs;ofi_rxm`         |
  | Rendezvous threshold | `FI_CXI_RDZV_THRESHOLD=16384`     | `FI_EFA_RDMA_READ_THRESHOLD=` | `FI_OFI_RXM_SAR_LIMIT=` |
  | RX match             | `FI_CXI_RX_MATCH_MODE=hybrid`     | n/a                           | n/a                     |
  | CQ size              | `FI_CXI_DEFAULT_CQ_SIZE=131072`   | `FI_EFA_CQ_READ_SIZE=`        | n/a                     |
  | MR cache             | `FI_MR_CACHE_MONITOR=userfaultfd` | same                          | same                    |
  | Use RDMA             | n/a                               | `FI_EFA_USE_DEVICE_RDMA=1`    | n/a                     |

- **MR cache misconfiguration** is the #1 silent killer — symptom: high CPU usage in registration paths, slow medium messages
- For HPE Slingshot specifically: `FI_CXI_OPTIMIZED_MRS=1`, `FI_CXI_RDZV_PROTO=alt_read`

### Playbook 27: GPU-Aware MPI Pitfalls

**Goal**: ensure MPI actually does GPU-direct, not staging through CPU.

- Cray MPICH: `MPICH_GPU_SUPPORT_ENABLED=1`, `MPICH_GPU_IPC_ENABLED=1`, `MPICH_OFI_NIC_POLICY=NUMA`
- OpenMPI: built `--with-rocm`; verify via `ompi_info --param btl all --level 9 | grep -i rocm`
- Check: `MPICH_VERSION_DISPLAY=1` and `MPICH_ENV_DISPLAY=1` to dump full config at MPI_Init
- Pitfall: passing `hipMallocManaged` pointers to MPI — some stacks don't support; force `hipMalloc` for MPI buffers, or copy through pinned region
- Validate: `rocprof-sys` should show NIC traffic but no CPU-side staging copies

### Playbook 28: Multi-Node Scaling Diagnosis

**Goal**: characterize strong/weak scaling and find the wall.

- Strong scaling sweep: fix problem, vary nodes — plot efficiency vs node count
- Weak scaling sweep: scale problem with nodes — plot time vs node count (should be flat)
- Decompose time per iteration into: compute + comm + idle (load imbalance) + I/O
  ```python
  # using rocprof-sys exported JSON
  for rank in ranks:
      compute_t[rank] = sum(gpu_kernel_durations)
      comm_t[rank]    = sum(rccl + mpi_durations)
      idle_t[rank]    = wall_t - compute_t[rank] - comm_t[rank]
  ```
- Common patterns:
  - Idle dominates → load imbalance → restructure decomposition or use dynamic balancing
  - Comm dominates at scale → reduce frequency (gradient accumulation), use lower precision for comms (FP16/BF16 allreduce), exploit hierarchy (intra-node first)
  - Compute scales but stalls at N nodes → fabric saturation or topology issue (Playbook 24)

---

## ML Framework Playbooks (29–35)

### Playbook 29: PyTorch on ROCm — Build & Verify

**Goal**: ensure correct ROCm-backed PyTorch.

- Verify: `python -c "import torch; print(torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name())"`
- Common issues:
  - Wrong wheel (CUDA wheel installed, no GPUs visible) → reinstall from `https://download.pytorch.org/whl/rocm6.x`
  - Missing `gfx950` support in older wheels → upgrade to ROCm 6.3+ for MI355X
  - `HSA_OVERRIDE_GFX_VERSION=11.0.0` only for unsupported consumer cards — never set on MI300A/355X
- Set sane defaults:
  ```bash
  export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
  export HSA_FORCE_FINE_GRAIN_PCIE=1   # MI300A unified mem
  ```

### Playbook 30: PyTorch TunableOp & hipBLASLt

**Goal**: best GEMM kernel per shape.

- Enable autotuning during a representative warmup run, then lock results:
  ```bash
  # Tuning run
  export PYTORCH_TUNABLEOP_ENABLED=1
  export PYTORCH_TUNABLEOP_TUNING=1
  export PYTORCH_TUNABLEOP_VERBOSE=1
  export PYTORCH_TUNABLEOP_FILENAME=tunableop_$(hostname).csv
  python train.py --max-steps 50

  # Production run (re-use results)
  export PYTORCH_TUNABLEOP_ENABLED=1
  export PYTORCH_TUNABLEOP_TUNING=0
  export PYTORCH_TUNABLEOP_FILENAME=tunableop_$(hostname).csv
  ```
- Per-shape gain typically 5–30%; transformer training with many distinct shapes benefits most
- Combine with `hipblaslt_log_mask=32` to inspect kernel choices
- For MI355X: ensure hipBLASLt version supports MX formats (`hipblaslt --version`)

### Playbook 31: PyTorch SDPA & FlashAttention on ROCm

**Goal**: best attention backend.

- Available backends: math, mem-efficient, flash (CK-based), Triton-flash
- Force/inspect:
  ```python
  from torch.nn.attention import SDPBackend, sdpa_kernel
  with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
      out = F.scaled_dot_product_attention(q, k, v)
  ```
- For long sequences (>4K): CK FlashAttention is usually best on MI300/355
- For very long (>32K) or custom masks: consider AITER kernels or hand-rolled CK
- Verify: profile shows a single fused kernel, not separate matmul + softmax + matmul

### Playbook 32: torch.compile / Inductor on ROCm

**Goal**: get fusion and Triton-generated kernels.

- Default backend works on ROCm; uses Triton-AMD
- Useful flags:
  ```python
  torch._inductor.config.max_autotune = True
  torch._inductor.config.coordinate_descent_tuning = True
  torch._inductor.config.triton.unique_kernel_names = True   # easier profiling
  ```
- Inspect generated code: `TORCH_LOGS=output_code,schedule python ...`
- Common issues: graph breaks (use `torch._dynamo.explain`), recompiles (check `torch._dynamo.config.cache_size_limit`)
- Validate: kernel count drops, fused kernels appear in profile, end-to-end speedup >10% (else compile overhead may dominate)

### Playbook 33: PyTorch Distributed (DDP/FSDP) Tuning

**Goal**: best multi-GPU/multi-node throughput.

- DDP knobs:
  - `bucket_cap_mb=50` (try 25/50/100)
  - `gradient_as_bucket_view=True` (reduces memory)
  - `static_graph=True` if model is static (allows more aggressive fusion)
- FSDP (for large models):
  - `ShardingStrategy.HYBRID_SHARD` for multi-node (shard within node, replicate across)
  - `MixedPrecision(param_dtype=bf16, reduce_dtype=fp32, buffer_dtype=bf16)`
  - `BackwardPrefetch.BACKWARD_PRE` — overlap next-layer all-gather with current backward
  - `limit_all_gathers=True` to bound memory
  - `use_orig_params=True` for compatibility with optimizer state dict
- For MI300A unified mem: FSDP CPU offload is essentially free (no PCIe), use aggressively for large models
- Sanity: GPU util >85% during steady-state training; if lower, comm is exposed

### Playbook 34: JAX on ROCm

**Goal**: best XLA codegen and sharding.

- Install: `pip install jax[rocm]` from AMD index; verify `jax.devices()` shows AMD GPUs
- XLA flags:
  ```bash
  export XLA_FLAGS="--xla_gpu_autotune_level=4 \
                    --xla_gpu_enable_latency_hiding_scheduler=true \
                    --xla_gpu_enable_triton_gemm=true \
                    --xla_gpu_enable_async_collectives=true \
                    --xla_gpu_enable_highest_priority_async_stream=true"
  ```
- Sharding: use `jax.sharding.NamedSharding` with explicit mesh; verify with `jax.debug.visualize_array_sharding`
- Profile with `jax.profiler.trace` → view in Perfetto; or rocprof-sys for system-wide
- Common issue: recompilation on shape changes — use `jax.jit` with `static_argnums`, or pad to fixed shapes

### Playbook 35: vLLM / Inference Server Tuning on ROCm

**Goal**: best tokens/s and latency for LLM serving.

- vLLM has ROCm support; for MI300X/355X use AMD's tuned fork or upstream with `VLLM_USE_TRITON_FLASH_ATTN=1`
- Key knobs:
  - `--tensor-parallel-size`: usually = GPUs/node
  - `--max-num-batched-tokens`: tune for throughput vs latency (4096–16384)
  - `--max-num-seqs`: concurrent sequences (256–1024)
  - `--gpu-memory-utilization 0.92` (MI300X 192GB / MI355X 288GB allows large KV cache)
  - `--kv-cache-dtype fp8` on MI300/355 (validate accuracy)
  - `--quantization` mxfp4/mxfp6 on MI355X (CDNA4 only)
- AITER integration: `VLLM_USE_AITER=1` enables AMD-tuned attention/MoE kernels — often 20–50% gain on MoE models
- Continuous batching is default; verify via metrics endpoint that batch sizes are healthy (>32 typical)
- For MoE models on MI355X: 288 GB enables larger experts in memory; tune `--num-gpu-blocks-override` to maximize KV cache

---

## HPC Workflow & Build Playbooks (36–40)

### Playbook 36: Reproducible Build Matrix

**Goal**: rebuild any prior result in one command.

- Capture environment per run:
  ```bash
  # save_env.sh — call before every benchmark
  mkdir -p runs/$RUN_ID
  rocm-smi --showdriverversion --showhw --showfwinfo > runs/$RUN_ID/hw.txt
  rocminfo > runs/$RUN_ID/rocminfo.txt
  env | grep -E '^(HIP|HSA|ROCM|NCCL|RCCL|FI_|MPICH|OMPI|XLA|PYTORCH|HSA)' \
      | sort > runs/$RUN_ID/env.txt
  pip freeze > runs/$RUN_ID/pip.txt
  git rev-parse HEAD > runs/$RUN_ID/git.txt
  git diff > runs/$RUN_ID/git.diff
  ```
- Use Spack or EasyBuild for system libs; pin ROCm version explicitly (`rocm@6.2.1`)
- Container images (Apptainer/Singularity) for full reproducibility — base on `rocm/dev-ubuntu-22.04:6.2.1`
- Tag every benchmark result with the run ID; never report numbers without an env capture

### Playbook 37: Performance Regression CI

**Goal**: catch perf regressions before merge.

- Set up nightly or per-PR job that:
  1. Builds with fixed toolchain
  2. Runs N representative benchmarks (5–15 min each)
  3. Compares against rolling baseline (median of last 7 days)
  4. Flags >5% regression on any kernel; >2% on end-to-end
- Storage: simple SQLite or Parquet of (date, commit, bench, metric, value); plot with Streamlit/Grafana
- For shared HPC systems: run in a dedicated reservation to reduce noise; report median of N=5 with IQR
- Auto-bisect on regression: `git bisect run ./bench_one.sh`
- Treat performance as a first-class test artifact alongside correctness

### Playbook 38: Roofline-Driven Triage Workflow

**Goal**: turn `rocprof-compute` output into a prioritized work queue.

- Pipeline:
  ```bash
  rocprof-compute profile -n run -- ./app
  rocprof-compute analyze -p workloads/run/MI300A_A1 \
      --list-stats > stats.txt
  python triage.py stats.txt > worklist.md
  ```
- `triage.py` should:
  1. Sort kernels by total time (descending)
  2. For top 10: extract AI, achieved BW, achieved FLOPS, occupancy, VGPR, LDS
  3. Classify each: memory-bound / compute-bound / latency-bound / launch-bound / divergence-bound
  4. Map class → playbook number (e.g., memory-bound → Playbook 1, 7, 8)
  5. Estimate headroom: gap between achieved and roofline ceiling
  6. Output ranked worklist with hypothesized fix per kernel
- Reassess after every change — kernel rank often shifts

## HPC Workflow & Build Playbooks (continued)

### Playbook 39: Numerical Validation Harness

**Goal**: catch silent accuracy regressions from optimization changes.

**Three-tier validation, run after every change:**

1. **Bitwise** (strongest): for deterministic kernels with fixed seed; flag any diff
2. **Tolerance** (most common): per-output relative + absolute tolerance from domain
  - MD energy: `rtol=1e-6, atol=1e-9`
  - CFD residual: `rtol=1e-5`
  - DFT total energy: `atol=1e-6 Hartree`
  - ML loss curves: `rtol=1e-3` over N seeds
3. **Domain metric** (end-to-end): physical/statistical observable
  - MD: total energy drift over 10K steps (<1 ppm)
  - CFD: converged lift/drag coefficients
  - DFT: forces RMS, band gap
  - ML: eval-set accuracy after K steps within ±0.1%

**Determinism controls when needed:**

- PyTorch: `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.backends.cudnn.deterministic=True`
- JAX: `jax.config.update('jax_default_matmul_precision', 'highest')`, fixed PRNG keys
- HIP: avoid atomics in reduction paths; fix kernel launch order; single stream

**Reference harness structure:**

```python
# validate.py
import numpy as np, json, sys

def validate(ref_path, new_path, spec_path):
    spec = json.load(open(spec_path))   # per-tensor tolerances
    ref  = np.load(ref_path)
    new  = np.load(new_path)
    failures = []
    for k, tol in spec.items():
        r, n = ref[k], new[k]
        if not np.allclose(n, r, rtol=tol['rtol'], atol=tol['atol']):
            max_err = np.max(np.abs(n-r))
            rel_err = max_err / (np.max(np.abs(r)) + 1e-30)
            failures.append((k, max_err, rel_err, tol))
    if failures:
        for f in failures: print("FAIL", f)
        sys.exit(1)
    print("PASS")
```

**For mixed-precision changes**: validate against FP64/FP32 reference, not BF16↔BF16 (regressions can hide).
**For stochastic codes** (Monte Carlo, training): validate distributional moments (mean, variance, autocorrelation) over N seeds, not single-run trajectories.

---

### Playbook 40: Lightweight Microbenchmark Library

**Goal**: isolate suspected bottlenecks from the full app for fast iteration.

**Build a per-kernel microbench harness:**

```cpp
// microbench.hpp
template<typename Kernel>
double bench(Kernel k, int warmup=10, int iters=100) {
    for (int i=0; i<warmup; i++) k();
    hipDeviceSynchronize();
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i=0; i<iters; i++) k();
    hipDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double>(t1-t0).count() / iters;
}
```

**Standard microbenches every project should have:**

- HBM bandwidth (STREAM-style: copy, scale, add, triad)
- LDS bandwidth & latency
- Atomic contention (1, 8, 64, all-lanes contending)
- Kernel launch latency (empty kernel)
- HIP graph launch latency vs raw launch
- Single-CU MFMA peak FLOPS per dtype
- All-reduce small (8B), medium (16MB), large (1GB) intra-node and inter-node

**Express as roofline anchors**: e.g., on MI300A, expect STREAM triad ~4.5 TB/s (85% of 5.3 TB/s peak); if your app kernel achieves 2 TB/s on similar AI, headroom is ~2.25×.

**Workflow**: when a top kernel is identified, extract it (with realistic input shapes/data) into a standalone microbench file. Iterate optimization there at 10× speed, then port the winner back. Keep the microbench in a `bench/` directory as a regression artifact.

---

## Debugging & Diagnostics Playbooks (41–45)

### Playbook 41: ROCm-Specific Crash & Hang Triage

**Goal**: rapidly classify and resolve crashes, hangs, and silent failures.

**Crash classes and first-response actions:**


| Symptom                             | Likely cause                 | Diagnostic                                          |
| ----------------------------------- | ---------------------------- | --------------------------------------------------- |
| `hipErrorIllegalAddress`            | OOB access, freed ptr        | `AMD_LOG_LEVEL=4`, rocgdb backtrace                 |
| `Memory access fault by GPU node`   | OOB or null deref            | `dmesg | grep amdgpu`, kfd fault info               |
| Silent NaN/Inf                      | uninit memory, atomic race   | `hipMemset` all allocs in debug, validate per-layer |
| Hang at `hipDeviceSynchronize`      | deadlock, infinite loop      | `rocgdb attach`, check kernel state                 |
| Hang in RCCL                        | mismatched call across ranks | `NCCL_DEBUG=INFO`, `NCCL_DEBUG_SUBSYS=ALL`          |
| `HSA_STATUS_ERROR_OUT_OF_RESOURCES` | too many streams/events      | reuse, pool, reduce in-flight                       |
| Slowly growing memory               | leak or fragmentation        | `rocm-smi --showmemuse` over time                   |


**Standard debug invocation:**

```bash
export AMD_LOG_LEVEL=3                    # HIP runtime logs
export HIP_LAUNCH_BLOCKING=1              # serialize launches
export AMD_SERIALIZE_KERNEL=3             # wait before+after each kernel
export AMD_SERIALIZE_COPY=3
export HSA_ENABLE_SDMA=0                  # disable async DMA (isolation)
rocgdb --args ./app
(rocgdb) set pagination off
(rocgdb) catch throw
(rocgdb) run
# on fault:
(rocgdb) info threads
(rocgdb) thread apply all bt
(rocgdb) info agents
(rocgdb) info devices
```

**For RCCL hangs**: enable `NCCL_DEBUG=INFO` + `NCCL_DEBUG_FILE=/tmp/nccl.%h.%p.log`; compare logs across ranks for last completed collective; mismatched call counts indicate divergent control flow (often a rank-conditional code path).

**For multi-node hangs**: SIGUSR1 handler that dumps backtrace from every rank; py-spy for Python ranks; `gstack <pid>` or `pyrasite` for live inspection.

**For non-deterministic crashes**: enable `HSA_ENABLE_INTERRUPT=0`, run under compute-sanitizer-equivalent (rocm-sanitizer or valgrind on host portions), bisect by disabling kernels.

---

### Playbook 42: ATT (Advanced Thread Trace) for Hot Kernel Analysis

**Goal**: instruction-level visibility into a single CU for the top kernel.

**When to use**: a single kernel dominates runtime, rocprof-compute classifies it but doesn't reveal *why* (e.g., "memory-bound" but achieved BW low).

**Capture:**

```bash
cat > att.txt <<EOF
att: TARGET_CU=0
SE_MASK=0x1
SIMD_SELECT=0xF
ISA_CAPTURE_MODE=2
EOF
rocprofv3 -i att.txt --att --att-target-cu 0 \
          --att-shader-engine-mask 0x1 \
          --kernel-name "myhotkernel" -- ./app
```

**Analysis** (open in rocprof-compute viewer or rocprofiler-trace-decoder):

- **Instruction histogram**: which ISA instructions dominate? `v_mfma_`* should be majority for compute-bound; `global_load`/`buffer_load` for memory-bound
- **Stall reasons** per instruction: `WAITCNT_VMCNT` (waiting on vector memory), `WAITCNT_LGKMCNT` (waiting on LDS/scalar/constant), `BARRIER`, `EXEC_MASK_ZERO` (full divergence)
- **Hotspots in source**: ATT maps back to source line via debug info — find the exact loop iteration causing stalls

**Common ATT findings and fixes:**

- High `WAITCNT_VMCNT` after `global_load` → insufficient prefetch, add `s_waitcnt vmcnt(N)` further from load, or restructure for ILP
- High `WAITCNT_LGKMCNT` → LDS bank conflict or excessive LDS traffic; pad or reduce
- `BARRIER` dominates → too many `__syncthreads()`; split into producer/consumer with `__threadfence_block`
- `EXEC_MASK_ZERO` cycles → divergence; restructure (Playbook 11)

ATT data is large (GBs per second) — profile a single short call, not the whole run.

---

### Playbook 43: Memory Leak & Fragmentation Hunting

**Goal**: stable long-running jobs (training, MD trajectories, CFD time-stepping).

**Detection:**

```bash
# Periodic snapshot during run
while true; do
  echo "=== $(date) ==="
  rocm-smi --showmemuse --showpids
  sleep 60
done > memuse.log

# Or instrumented in-process
hipMemGetInfo(&free_b, &total_b);
fprintf(stderr, "step %d: %.1f/%.1f GB used\n",
        step, (total_b-free_b)/1e9, total_b/1e9);
```

**Leak vs fragmentation distinction:**

- **Leak**: monotonic growth, never released — find via diff of allocations between checkpoints
- **Fragmentation**: free total high but largest free block small; allocation fails despite "free" memory

**Hunting leaks:**

- HIP allocation tracking: build with `-DROCMTRACER_LIBRARY_PATH` and use `roctracer` to log all `hipMalloc`/`hipFree` with stack
- Python: `tracemalloc`, `pympler`, or framework-specific (`torch.cuda.memory_summary()` works on ROCm too as `torch.cuda.memory_allocated()` etc.)
- Common culprits: cached but unbounded tensor lists (loss history, debug tensors), Python references to GPU tensors held by closures, framework graph caches that don't evict

**Fragmentation mitigation:**

- PyTorch: `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` (huge win on ROCm — analogous to CUDA's expandable_segments)
- JAX/XLA: `XLA_PYTHON_CLIENT_PREALLOCATE=true` + `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` to grab once and avoid fragmentation
- Custom HIP: implement a slab allocator on top of `hipMalloc`; never `hipFree`+`hipMalloc` in hot loops
- For extremely long runs (>days): periodic `torch.cuda.empty_cache()` at safe sync points; or restart-from-checkpoint discipline

**MI300A unified memory caveat**: leaks consume the *shared* pool — CPU OOM and GPU OOM happen together. Monitor both `free -h` and `rocm-smi`.

---

### Playbook 44: Performance Variance & Noise Characterization

**Goal**: distinguish real perf changes from noise, especially on shared HPC systems.

**Sources of variance on AMD systems:**

- Boost clock fluctuation under thermal/power constraints (rocm-smi `--showclocks`, `--showpower`)
- DVFS transients during ramp-up (first 2–5 iterations are noisy)
- Page migration on MI300A APU under XNACK (Playbook 19)
- Other tenants on shared XGMI/fabric (multi-job nodes)
- NUMA imbalance from misaligned process placement
- File system cache state for I/O-touching benchmarks
- ECC scrub events (rare but real, ~once per hour)

**Standard measurement protocol:**

1. Lock clocks if possible: `rocm-smi --setperflevel high` (requires root); else accept boost variance
2. Pin processes: `numactl --cpunodebind=N --membind=N` + `HIP_VISIBLE_DEVICES=N`
3. Drop FS cache before I/O benches: `echo 3 | sudo tee /proc/sys/vm/drop_caches`
4. Warmup: discard first 5–10 iterations
5. Measure: ≥30 iterations or ≥30 seconds total (whichever larger)
6. Report: median + IQR (5th–95th percentile), not mean ± stddev (perf distributions are skewed)
7. Repeat the entire run N=5 times across different node allocations if on shared system

**Significance test**: don't claim a win <2× the within-run IQR. For tight changes (1–3%), use Mann-Whitney U test on N≥20 runs each (baseline vs candidate).

**Visualize variance**:

```python
import matplotlib.pyplot as plt
plt.boxplot([baseline_runs, candidate_runs], labels=['base','cand'])
plt.ylabel('iter time (ms)')
```

If boxes overlap → no significant change; report null result and move on.

**Document in every report**: clock state, isolation level (exclusive node? shared?), thermal headroom, and N. A 5% speedup on a thermally-throttled run can vanish on a cool node.

---

### Playbook 45: Long-Running Job Health Monitoring

**Goal**: catch slow degradation, ECC events, throttling in multi-day jobs.

**Continuous monitoring sidecar:**

```bash
#!/bin/bash
# health_monitor.sh — run alongside main job
INTERVAL=30
LOGDIR=health_$(date +%Y%m%d_%H%M%S)
mkdir -p $LOGDIR
while kill -0 $TARGET_PID 2>/dev/null; do
  TS=$(date -Iseconds)
  rocm-smi --showuse --showpower --showtemp --showclocks --showmemuse \
           --json > $LOGDIR/smi_$TS.json
  rocm-smi --showecc > $LOGDIR/ecc_$TS.txt 2>&1
  rocm-smi --showthrottlestatus > $LOGDIR/throttle_$TS.txt 2>&1
  cat /proc/$TARGET_PID/status > $LOGDIR/proc_$TS.txt
  sleep $INTERVAL
done
```

**Post-run analysis:**

- Plot GPU util, mem util, power, temp, SCLK, MCLK over time
- Flag: util drops >20%, temp >85°C sustained, throttle bits set, ECC errors
- Correlate dips with checkpoint times, validation passes, comm-heavy phases

**In-process health probes** (call from training loop every K steps):

```python
def health_check():
    info = subprocess.check_output(['rocm-smi','--json','--showall']).decode()
    info = json.loads(info)
    for gid, g in info.items():
        if 'card' not in gid: continue
        if float(g.get('Temperature (Sensor edge) (C)', 0)) > 85:
            log.warning(f"GPU {gid} hot: {g['Temperature (Sensor edge) (C)']}")
        if int(g.get('GPU memory use (%)', 0)) > 95:
            log.warning(f"GPU {gid} mem critical")
```

**ECC handling**: corrected errors are normal at low rate; uncorrected errors should trigger checkpoint + restart. Most HPC schedulers (SLURM) can be configured to drain nodes with ECC issues.

**For training jobs**: log throughput (tokens/s, steps/s) every K steps; if it drops >10% from baseline and stays low, something's wrong (hot node, fabric congestion, leaking memory) — kill and resubmit rather than waste GPU-hours.

---

## Cross-Cutting & Meta Playbooks (46–50)

### Playbook 46: CUDA→HIP Porting Audit Checklist

**Goal**: systematic review of a freshly hipified codebase for performance landmines.

**Run hipify-perl or hipify-clang first**, then audit for these performance-affecting patterns (hipify handles syntax but not perf semantics):

**Wave-size assumptions** (Playbook 2):

- `warpSize` used as compile-time `32`?
- `__shfl`* masks assume `0xffffffff`?
- `__ballot` return type cast to `uint32_t`?
- Cooperative groups `tile<32>`?
- Reductions hardcode 5-step shuffle?

**Shared memory sizes**:

- Allocations >64 KB (won't fit MI300A LDS)? Need redesign or MI355X target.
- Dynamic shared memory using `hipFuncSetAttribute` for >48 KB?

**Tensor cores**:

- `wmma::` API — replace with `rocwmma::` (drop-in) or `__builtin_amdgcn_mfma_`*?
- FP8 paths use `__nv_fp8_*` types — replace with HIP equivalents?

**Library calls**:

- `cublasLt` epilogues → `hipblasLt` (mostly compatible but verify each enum)?
- `cuDNN` → `MIOpen` (API differs more — often need adapter layer)?
- `cuFFT` callbacks → not supported in rocFFT, refactor needed?
- `cuSPARSE` → `rocSPARSE` (some formats differ)?
- CUB/Thrust → hipCUB/rocThrust (header-only, mostly OK)?

**Memory model**:

- `cudaMallocManaged` on discrete GPUs (MI250X/300X/355X) — works but page migration cost; on MI300A free
- `cudaMemPrefetchAsync` → `hipMemPrefetchAsync` (works)
- Unified memory hints — verify `hipMemAdvise` enums map correctly

**Streams/graphs**:

- CUDA stream priorities — supported in HIP but range may differ
- `cudaGraphConditional` (CUDA 12+) — partially supported in recent ROCm
- `cudaLaunchHostFunc` → `hipLaunchHostFunc` (works)

**Compiler intrinsics**:

- PTX inline asm — must be rewritten as GCN ISA or builtins
- `__syncwarp(mask)` — wave-wide on AMD, mask ignored
- `__activemask()` — works but returns 64-bit

**Build system**:

- CMake `find_package(CUDA)` → `find_package(hip)`
- `.cu` files renamed to `.hip.cpp` or compiled with `hipcc -x hip`
- `CUDA_ARCH_FLAGS` → `--offload-arch=gfx942,gfx950`

**Output**: a markdown checklist file with status (PASS/FAIL/N/A) per item, plus file:line refs for FAILs. Use as the entry point for any new port.

---

### Playbook 47: Domain-Specific Optimization Patterns

**Goal**: pattern library for common scientific workload classes.

**Molecular Dynamics (MD)** (LAMMPS, GROMACS, NAMD, OpenMM, HOOMD):

- Neighbor list rebuild: classic CPU+GPU concurrent opportunity on MI300A (Playbook 17) — rebuild on Zen4 cores while GPU integrates
- PME (Particle Mesh Ewald): rocFFT-bound; tune grid size to be 2^a·3^b·5^c; consider double-precision charges with single-precision FFT
- Non-bonded forces: tile by neighbor-list block; LDS-stage neighbor lists; warp-per-atom or warp-per-pair depending on cutoff/density
- Domain decomp halos (multi-GPU): pack into one buffer per neighbor, async P2P, overlap with bonded forces

**CFD** (OpenFOAM, Nek5000/RS, AMReX, PeleC):

- Finite-volume stencils: memory-bound, optimize via tiling for L2-per-XCD (4 MB)
- Implicit solvers (multigrid, Krylov): SpMV-bound — apply Playbook 15; consider mixed-precision smoother (FP32 smooth, FP64 residual)
- AMR: load balancing across XCDs/CUs is the hardest problem; profile per-rank to find stragglers
- Halo exchange: similar to MD, pack-async-overlap

**DFT / Electronic structure** (VASP, Quantum ESPRESSO, CP2K, NWChem):

- Wave-function FFTs: rocFFT batched plans, plan caching across SCF iterations
- Diagonalization: rocSOLVER `syevd`/`syevj`; for very large matrices, use ELPA-style 2-stage on multi-GPU
- Exchange-correlation: kernel-fusable elementwise on grid; high arithmetic intensity, MFMA-friendly for hybrid functionals
- Mixed precision: BF16 for inner SCF diag, FP64 for energy/gradient

**Climate/Weather** (E3SM, ICON, IFS, MPAS):

- Spectral transforms: similar to FFT but on sphere — Legendre transforms benefit from batched GEMM (rocBLAS strided batched)
- Dynamical core stencils: Playbook 1 tiling critical
- I/O: MI300A unified memory enables zero-copy NetCDF/HDF5 staging (Playbook 20)

**ML for Science** (DeepMD, NequIP, MACE, Allegro, AlphaFold-class):

- Graph NN message passing: scatter/gather bound; use hipCUB segmented reductions
- Equivariant tensor products (e3nn, cuEquivariance-style): often launch-bound from many small GEMMs — fuse via CK or torch.compile
- Inference deployment: AITER + quantization (FP8 on MI300, MX-FP6/4 on MI355X)

**Quantum simulation** (qsim, cuQuantum-equivalents): mostly tensor contractions — map to einsum → cuTensorNet-equivalent

## Cross-Cutting & Meta Playbooks (continued)

### Playbook 47: Domain-Specific Optimization Patterns

**Goal**: pattern library for common scientific workload classes — know what to look for before you even open the profiler.

This playbook is a lookup table: identify the workload class, jump to the relevant subsection, and apply the patterns first. Most CUDA-origin scientific codes have well-known ROCm-specific gotchas in each domain.

---

**Molecular Dynamics (MD)** — LAMMPS, GROMACS, NAMD, OpenMM, HOOMD-blue, AMBER

*Hot kernels typically*: non-bonded force evaluation (~~50–70%), PME/long-range (~~15–30%), neighbor list rebuild (~~5–15%), bonded forces (~~5%), integrator (~1–2%).

- **Neighbor list rebuild**: classic CPU+GPU concurrent opportunity on MI300A (Playbook 17). Most CUDA codes do this on GPU; on MI300A, rebuilding on Zen4 cores while GPU integrates the previous step can recover 5–10% wallclock. Use OpenMP on host, hand off via unified memory pointer.
- **PME (Particle Mesh Ewald)**: rocFFT-bound. Tune grid to be 2^a·3^b·5^c (avoid prime factors); plan-cache across timesteps (Playbook 14). For mixed-precision: double-precision charges with single-precision FFT preserves energy conservation in most force fields.
- **Non-bonded forces**: tile by neighbor-list block; LDS-stage neighbor lists (LDS budget tight on MI300A 64 KB, more comfortable on MI355X 160 KB). Wave-per-atom for short cutoff, wave-per-pair for long cutoff. Sort atoms spatially every N steps to improve coalescing (Playbook 7) and reduce divergence (Playbook 11).
- **Domain decomposition halos** (multi-GPU): pack into one buffer per neighbor direction, async P2P send/recv via RCCL or GPU-aware MPI, overlap with bonded force computation (Playbook 22). Halo size scales with cutoff — measure comm/compute ratio to decide if dynamic load balancing helps.
- **Integrator**: usually trivial, but watch for `atomicAdd` in constraint solvers (SHAKE/LINCS) — Playbook 12.
- **Common ROCm-specific issue**: CUDA versions often hard-code wave-32 reductions in the force kernel — Playbook 2 audit.
- **Validation** (Playbook 39): total energy drift over 10K steps in NVE (<1 ppm/ns is healthy); RDF against reference; diffusion coefficient.

---

**CFD** — OpenFOAM, Nek5000/NekRS, AMReX (PeleC, PeleLM, ERF), SU2, Cantera, MFiX

*Hot kernels typically*: stencil sweeps (memory-bound, 40–60%), implicit solver (SpMV/SpMM, 20–40%), AMR regrid (5–20%), I/O (variable).

- **Finite-volume stencils**: memory-bound, optimize via tiling for L2-per-XCD (4 MB on MI300A, MI355X). Use halo-stencil tiles (e.g., 32×32×32 with 1-cell halo for 3D 7-point). On MI355X with 160 KB LDS, larger tiles fit — recheck CUDA-tuned tile sizes.
- **Implicit solvers** (multigrid, Krylov: GMRES, CG, BiCGSTAB): SpMV-bound — apply Playbook 15 (format selection critical: BSR for block-structured, ELL for uniform). Mixed-precision smoother (FP32 smooth → FP64 residual correction) often 1.5–2× speedup with no convergence loss.
- **AMR (Adaptive Mesh Refinement)**: load balancing across XCDs/CUs is the hardest problem. Profile per-rank to find stragglers; consider Z-order (Morton) curve for tile assignment. AMReX's tiling already exposes this — tune `max_grid_size` and `blocking_factor` per architecture.
- **Halo exchange**: similar to MD, pack-async-overlap. For high-order methods (Nek5000-class spectral element), halos are large per-element — bandwidth-bound, sensitive to RCCL tuning (Playbook 25).
- **I/O**: checkpoint files often dominate at large scale. Use parallel HDF5 with collective I/O; on MI300A, write directly from GPU memory via Playbook 20 (no staging).
- **Common ROCm-specific issue**: many CFD codes use texture memory on CUDA for stencil indexing — replace with `__ldg` or plain global loads on AMD (texture cache mostly absent on CDNA).
- **Validation**: converged drag/lift coefficients within 0.1%; residual L2-norm reduction history matches reference; conservation properties (mass, momentum, energy).

---

**DFT / Electronic Structure** — VASP, Quantum ESPRESSO, CP2K, NWChem, BerkeleyGW, ABINIT, Octopus

*Hot kernels typically*: ZGEMM/DGEMM in subspace diag (30–50%), 3D FFT for wavefunctions (20–40%), exchange-correlation grid (10–20%), nonlocal pseudopotential application (5–15%).

- **Wavefunction FFTs**: rocFFT batched plans across bands and k-points; plan-cache across SCF iterations (rocFFT plans are not free to construct). For very large systems, slab-decomposed 3D FFT with RCCL alltoallv — alltoall is the bottleneck, tune Playbook 25.
- **Diagonalization**: rocSOLVER `syevd`/`syevj` for moderate sizes (<10K); for larger, ELPA-style 2-stage on multi-GPU (ELPA has ROCm support). Subspace iteration (ChASE, Davidson) often beats direct diag for low-eigenpair-count problems.
- **Exchange-correlation on real-space grid**: kernel-fusable elementwise op on grid; high arithmetic intensity for hybrid functionals (HSE, B3LYP) — MFMA-friendly. For meta-GGA, often divergence-bound (Playbook 11) due to per-grid-point branches.
- **Nonlocal pseudopotential**: many small GEMMs (one per atom × angular momentum) — batch with `rocblas_*gemm_strided_batched` or fuse via CK.
- **Mixed precision**: BF16 for inner SCF subspace iterations, FP64 for energy and gradient computation. VASP and QE both have research branches doing this — validate band structure within meV.
- **Common ROCm-specific issue**: complex (Z) routines — verify rocBLAS version supports the dtype; some older rocSOLVER routines lacked complex variants.
- **MI300A unified memory win**: large wavefunction arrays often need to spill to host on memory-tight problems — on MI300A, no spill cost (Playbook 16).
- **Validation** (Playbook 39): total energy to 1e-6 Hartree, forces RMS to 1e-4 Hartree/Bohr, band gap within 10 meV.

---

**Climate / Weather** — E3SM, ICON, IFS, MPAS-A, FV3, NEMO, CESM, COSMO

*Hot kernels typically*: dynamical core stencils (30–50%), physics column (radiation, microphysics, convection: 20–40%), spectral transforms (IFS: ~20%), coupling (5–15%), I/O.

- **Spectral transforms** (IFS, ECMWF): Legendre + Fourier on the sphere. Legendre transform = batched GEMM — use rocBLAS strided batched. Fourier = rocFFT batched. Communication-heavy at scale (transposes between gridpoint and spectral space) — Playbook 25.
- **Dynamical core stencils**: same as CFD; Playbook 1 tiling critical. Many codes (FV3, MPAS) have many small kernels per timestep — fuse aggressively (Playbook 9) or use HIP graphs (Playbook 10).
- **Physics column**: per-column work is often divergent (column-by-column branching on cloud/precip state) — bin columns by regime before launch (Playbook 11). Microphysics schemes (Morrison, Thompson) are notorious.
- **Coupling**: between atmosphere/ocean/land — typically MPI-heavy. On multi-APU nodes, use intra-socket coupling via shared memory before going across nodes.
- **I/O**: massive — climate runs produce TB/day. Use parallel HDF5/NetCDF with async I/O; on MI300A, exploit unified memory for direct write (Playbook 20).
- **Common ROCm-specific issue**: Fortran-heavy codebases — verify HIP-Fortran interop (`-hipfort`) or OpenMP target offload (`-fopenmp --offload-arch=gfx942`) generates good MFMA code; sometimes hand-written HIP kernels needed for hot stencils.
- **Validation**: climatology over 10-year run within natural variability; conserved quantities (global mass, energy) drift <0.1%/century.

---

**ML for Science** — DeepMD-kit, NequIP, MACE, Allegro, SchNet, AlphaFold/OpenFold/RoseTTAFold, GNoME, FourCastNet, GraphCast, Pangu-Weather

*Hot kernels typically*: GEMMs in MLPs (20–40%), tensor product / Clebsch-Gordan ops (equivariant nets: 30–50%), scatter/gather for graph message passing (10–30%), attention (transformer-based: 30–60%).

- **Graph NN message passing** (SchNet, NequIP, MACE): scatter/gather bound. Use hipCUB segmented reductions instead of atomic-based scatter when possible. Sort edges by source node for cache-friendly access (Playbook 7).
- **Equivariant tensor products** (e3nn-based: NequIP, MACE, Allegro): many small GEMMs with irregular shapes. Often launch-bound from per-irrep launches — fuse via CK templates, Triton kernels, or torch.compile (Playbook 32). Apply Playbook 30 (TunableOp) — high payoff because shapes are diverse but stable.
- **AlphaFold-class**: attention dominates. Use CK FlashAttention via PyTorch SDPA (Playbook 31); for variable-length sequences, ensure ragged-tensor path is taken not padded.
- **Weather/climate ML** (FourCastNet, GraphCast, Pangu): mostly transformer (FFT-NO, ViT, swin) or graph-based. Standard ML optimization stack (Playbooks 29–35) applies. Long-context inference benefits from MI355X HBM (288 GB) — single-GPU residency for high-res global models.
- **Inference deployment**: AITER + quantization (FP8 on MI300, MX-FP6/4 on MI355X — Playbook 6). For molecular property prediction in a virtual screen, batch many small molecules per call to amortize launch overhead.
- **Training-specific**: gradient checkpointing aggressive on MI300A (free CPU memory via unified mem); FSDP HYBRID_SHARD for multi-node (Playbook 33).
- **Common ROCm-specific issue**: many ML-for-science codes use CUDA-only extensions (custom CUDA kernels in `setup.py`). Hipify them with `hipify-python` or write HIP equivalents — Playbook 46 audit.
- **Validation**: model accuracy on held-out test set (e.g., DeepMD energy MAE within 1 meV/atom of reference); for inference, output bitwise or near-bitwise across precision changes.

---

**Quantum simulation & tensor networks** — qsim, ITensor, Quimb, PastaQ, custom DMRG/PEPS/MERA codes

*Hot kernels typically*: large dense tensor contractions (60–80%), SVD/QR (10–20%), reshape/permute (5–15%).

- **Tensor contractions**: map to `einsum` → batched GEMM. hipBLASLt with epilogue fusion for chained contractions. For very large bond dimensions, contraction order optimization (cotengra-style) matters more than per-GEMM tuning.
- **SVD/QR**: rocSOLVER `gesvd`/`gesvdj`/`geqrf`. Randomized SVD often beats deterministic for low-rank truncations.
- **Permute/reshape**: pure memory ops, bandwidth-bound. Coalesce via Playbook 7. For frequent transposes in same shape, pre-plan with `rocblas_*geam`.
- **Quantum circuit simulation** (qsim, Qulacs): state vector grows as 2^n — MI355X 288 GB enables ~34-qubit single-GPU; multi-GPU for larger via state-vector partitioning (alltoall-heavy).
- **Validation**: conserved quantities (norm, particle number, total spin) within 1e-10; ground-state energy via variational principle.

---

**Bioinformatics / Genomics** — GROMACS (also MD), MDAnalysis, RAxML-NG, JAX-based protein design tools

Less common on MI300A but increasing — most patterns reduce to MD, GNN, or transformer cases above. Specific note: alignment kernels (Smith-Waterman) are highly divergent — Playbook 11 critical.

---

### Playbook 48: Decision Tree — "What Should I Do First?"

**Goal**: a triage flowchart for arriving at an unfamiliar codebase. When the user hands you a code and says "make it faster," follow this order.

```
START
  │
  ▼
[1] Does it build on ROCm?
  ├─ NO  → run Playbook 46 (CUDA→HIP audit), Playbook 36 (reproducible build).
  │       Get a baseline build before anything else.
  └─ YES → continue
  │
  ▼
[2] Does it run correctly? (Playbook 39 reference comparison)
  ├─ NO  → Playbook 41 (crash triage). Fix correctness FIRST.
  │       Never optimize a broken code.
  └─ YES → continue
  │
  ▼
[3] Capture baseline (Playbook 36 env + wallclock + domain metric).
    Save as runs/baseline/.
  │
  ▼
[4] Single-node or multi-node?
  ├─ SINGLE → go to [5]
  └─ MULTI  → run rccl-tests (Playbook 21).
              ├─ rccl-tests slow? → Playbook 24 (topo), 26 (OFI), 27 (MPI).
              │   FIX FABRIC FIRST — no point optimizing kernels if comm is broken.
              └─ rccl-tests fast → continue to [5]
  │
  ▼
[5] Profile with rocprof-compute (Playbook 38 triage workflow).
    Get top-N kernels by total time.
  │
  ▼
[6] Top kernel covers >40% of GPU time?
  ├─ YES → focus there. Classify via roofline:
  │         memory-bound  → Playbooks 1, 7, 8, 9
  │         compute-bound → Playbooks 5, 6 (MI355X), 3
  │         latency-bound → Playbook 3 (occupancy), prefetch
  │         launch-bound  → Playbooks 9, 10
  │         divergence    → Playbook 11
  └─ NO  → many small kernels — fusion (Playbook 9) or HIP graphs (Playbook 10)
           are usually the biggest wins.
  │
  ▼
[7] On MI300A specifically — check for these unique wins (often missed):
    • Redundant H2D/D2H copies? → Playbook 16
    • CPU idle while GPU runs? → Playbook 17
    • XNACK page thrashing? → Playbook 19
    • I/O staging through host buffers? → Playbook 20
    These are often the LARGEST single wins on MI300A and are completely
    invisible to anyone porting from discrete-GPU thinking.
  │
  ▼
[8] On MI355X specifically:
    • LDS tiles still sized for 64 KB? → resize for 160 KB (Playbook 1)
    • FP16/BF16 GEMMs that could be MX-FP8/6/4? → Playbook 6
    • XCD count is 8 (not 6) — block grid divisible by 8?
  │
  ▼
[9] ML framework code?
    • PyTorch → Playbooks 29, 30, 31, 32, 33
    • JAX     → Playbook 34
    • Inference serving → Playbook 35
  │
  ▼
[10] Multi-node and comm is exposed in profile?
    • Playbook 22 (overlap), 23 (aggregation), 25 (RCCL knobs), 28 (scaling)
  │
  ▼
[11] Apply ONE optimization. Rebuild. Re-profile. Validate (Playbook 39).
     Compare to baseline. Document (Playbook 36).
  │
  ▼
[12] Win confirmed?
  ├─ YES → commit, update baseline, return to [5] for next bottleneck
  └─ NO  → revert, document why it didn't work (still valuable!), try next idea
  │
  ▼
[13] Stop when: top kernel is within 80% of roofline AND comm overlap >80%
     AND no obvious low-hanging fruit remains. Diminishing returns.
     Write final report (Playbook 49).
```

**Time budgeting heuristic** for a typical engagement:

- 20% reconnaissance, profiling, baseline
- 50% iterating on top 2–3 bottlenecks
- 20% validation and regression testing
- 10% reporting and handoff

If you spend >60% on a single bottleneck without a win, step back — you may be on the wrong abstraction level. Try the microbench approach (Playbook 40) or escalate to ATT (Playbook 42).

---

### Playbook 49: Optimization Report Template

**Goal**: standardized writeup that the user can hand to upstream maintainers, internal stakeholders, or future-self.

Save every optimization session as `optimization_reports/YYYY-MM-DD-<short-topic>.md`. Use this template:

```markdown
# <Optimization Title>
**Author**: <name>     **Date**: YYYY-MM-DD
**Code**: <repo URL @ commit>
**Hardware**: <e.g., MI300A, ROCm 6.2.1, El Capitan EAS partition>
**Workload**: <e.g., LAMMPS LJ benchmark, 2.5M atoms, 1000 steps>

## TL;DR
One paragraph: what changed, headline speedup, validation status.
Example: "Replaced explicit hipMemcpy in LAMMPS neighbor list update with
unified-memory pointer access on MI300A. End-to-end 1.18× speedup
(0.412 → 0.349 ns/day). Energy conservation unchanged (drift 0.6 ppm/ns).
Patch is gfx942-conditional and does not affect CUDA build."

## 1. Hypothesis
What did we suspect was the bottleneck and why?
- Pre-change profile observation (cite tool + counter)
- Predicted mechanism of inefficiency
- Predicted gain from the fix

## 2. Baseline
| Metric | Value | Source |
|---|---|---|
| Wall time | X.XX s | `runs/baseline/timing.log` |
| Domain metric (e.g., ns/day) | X.XX | same |
| Top kernel time | X.XX ms (Y%) | rocprof-compute |
| Top kernel achieved BW | X.X TB/s (Y% of peak) | rocprof-compute roofline |
| GPU utilization | XX% | rocm-smi sampling |
| ... | | |

Environment captured in `runs/baseline/env.txt` (Playbook 36).

## 3. Change
**Files modified**: list with line ranges
**Diff summary**: (or attached patch)
**Build/runtime flags added**: if any
**New env vars**: if any
**Conditional compilation**: how CUDA build is preserved

```diff
- hipMemcpy(d_x, h_x, n*sizeof(float), hipMemcpyHostToDevice);
+ #ifdef __HIP_PLATFORM_AMD__
+ // MI300A unified memory: zero-copy
+ float* d_x = h_x;
+ #else
+ hipMemcpy(d_x, h_x, n*sizeof(float), hipMemcpyHostToDevice);
+ #endif
```

## 4. Result

Same metric table as baseline, side by side:


| Metric        | Baseline      | Optimized     | Δ                     |
| ------------- | ------------- | ------------- | --------------------- |
| Wall time     | 0.412 ns/day  | 0.349 ns/day  | **+18.0%**            |
| Top kernel    | 12.3 ms (45%) | 12.3 ms (52%) | (now larger fraction) |
| H2D copy time | 38 ms/step    | 0 ms/step     | **−100%**             |
| ...           |               |               |                       |


Include the new top-kernel list — bottleneck shifts after a win.

## 5. Validation

- Numerical:  passed within tolerance (rtol=1e-6, atol=1e-9)
- Domain metric: total energy drift 0.6 ppm/ns (baseline: 0.5 ppm/ns) — within natural variation
- Performance: no other kernel regressed >2% (table)
- Generalization: tested at problem sizes N=1M, 2.5M, 5M — speedup 1.15–1.21×
- Multi-node: tested at 1, 4, 16 nodes — speedup persists
- Long-run stability: 24h run pending

Variance: median of N=10 runs reported; IQR ±1.2% (Playbook 44).

## 6. Risks & Caveats

- Only applies to MI300A (gfx942 APU). On discrete GPUs, reverts to original path.
- Requires `HSA_XNACK=1`; document in user guide.
- Untested with LAMMPS rebalance feature — may need additional handling for migrated atoms.

## 7. Follow-ups

- Apply same pattern to PPPM real-space part (Playbook 16 audit)
- Investigate whether neighbor list rebuild can run on Zen4 cores concurrently (Playbook 17)
- Upstream PR to LAMMPS with feature flag

## 8. Artifacts

- Baseline run: `runs/baseline/`
- Optimized run: `runs/opt-2024-12-14/`
- Profile (rocprof-compute): `workloads/opt-2024-12-14/`
- Patch: `patches/lammps-mi300a-unified-mem.patch`
- Validation logs: `validation/2024-12-14/`

# Playbook 50

### Playbook 50: Knowledge Capture & Continuous Learning Loop

**Goal**: turn every optimization session into reusable institutional knowledge so the next port of a similar code is 10× faster, and so insights compound across the team rather than evaporating with each engagement.

This is the meta-playbook. The previous 49 are static knowledge; this one is the *process* by which your team's playbook library grows. Most performance work in HPC is rediscovery — someone, somewhere, already solved the same RCCL hang, the same LDS bank-conflict pattern, the same hipBLASLt heuristic miss. The goal is to stop rediscovering.

---

#### Why this matters specifically for ROCm/scientific computing

- **ROCm evolves fast**: behaviors change between 6.0, 6.1, 6.2, 6.3 releases. Notes from 8 months ago may already be stale — but they're still better than nothing, and the *pattern* of debugging usually transfers even when the specific knob doesn't.
- **CDNA3 → CDNA4 transition** (MI300 → MI355X) is happening now: many optimizations are about to be re-derived. Capturing MI300A learnings in a portable form accelerates MI355X bring-up.
- **Open-source scientific codes have long lifetimes**: LAMMPS, GROMACS, VASP, Quantum ESPRESSO have been optimized for decades. Your patches need to survive maintainer turnover, refactors, and upstream merges. Documentation IS the patch's lifeline.
- **The community is small**: a handful of people worldwide are doing serious MI300A optimization on any given scientific code. Sharing learnings (internal team, AMD GPUOpen, code mailing lists, GitHub issues) has outsized impact.

---

#### Tier 1: Per-session capture (every optimization, no exceptions)

Already covered in Playbook 49 (report template). The discipline is to *actually write the report* even when the change is small or the result is null. **Null results are especially valuable** — they save the next person from chasing the same dead end.

Minimum required artifacts per session:

- The markdown report (Playbook 49 template)
- Profile data (`workloads/<run-id>/`)
- Environment capture (`runs/<run-id>/env.txt`, `pip.txt`, `git.diff`)
- Validation logs
- The patch itself (in `patches/` even if not yet upstream)

**Tag everything** with structured metadata in the report frontmatter:

```markdown
---
date: 2024-12-14
hardware: MI300A
rocm_version: 6.2.1
codebase: lammps
codebase_version: 2024-08-29
domain: molecular_dynamics
bottleneck_class: [memory_copy, apu_specific]
playbooks_applied: [16, 17]
result: win              # win | null | regression | inconclusive
speedup: 1.18
upstream_status: not_submitted   # not_submitted | pr_open | merged | rejected
tags: [unified_memory, hipMemcpy, neighbor_list]
---
```

---

#### Tier 2: Team knowledge base (weekly)

Aggregate session reports into a searchable, navigable structure. A simple repo layout:

```
rocm-perf-kb/
├── reports/                       # raw session reports (Tier 1)
│   ├── 2024-12-14-lammps-mi300a-unified-mem.md
│   └── ...
├── patterns/                      # distilled cross-session patterns
│   ├── unified-memory-zerocopy.md
│   ├── rccl-slingshot-tuning.md
│   ├── lds-tile-resize-mi355x.md
│   └── ...
├── codebases/                     # per-code state-of-the-art
│   ├── lammps/
│   │   ├── known-bottlenecks.md
│   │   ├── recommended-env.sh
│   │   ├── applied-patches.md
│   │   └── benchmark-baselines.csv
│   ├── gromacs/
│   ├── vasp/
│   └── ...
├── env-recipes/                   # battle-tested env var sets
│   ├── mi300a-rccl-slingshot.sh
│   ├── mi300a-pytorch-training.sh
│   ├── mi355x-vllm-inference.sh
│   └── ...
├── microbenches/                  # the bench library from Playbook 40
└── INDEX.md                       # searchable index by tag, code, hw, result
```

**Promotion rules** (when does a report become a pattern?):

- The same fix has been applied successfully in ≥3 different codebases → write a `patterns/<name>.md` document
- A specific env var combination has been validated on ≥2 systems → add to `env-recipes/`
- A null result has been reproduced ≥2 times → write a `patterns/anti-pattern-<name>.md` so others stop trying it

**Pattern document template:**

```markdown
# Pattern: <name>
## When to apply
Symptoms / profile signature that indicates this pattern fits.
## Mechanism
Why this works (one paragraph of the underlying hardware/software reason).
## Application
Concrete steps, code snippet, env vars.
## Validation
How to confirm it worked.
## Caveats
When NOT to apply, hardware-specific limits, version dependencies.
## Evidence
Links to the ≥3 reports where this was applied with results.
## ROCm version compatibility
Tested on 6.1, 6.2; behavior differs on 6.3 (note).
```

---

#### Tier 3: Per-codebase state-of-the-art tracking

For each scientific code your team works on regularly, maintain a living document:

```markdown
# LAMMPS on AMD ROCm — State of the Art
**Last updated**: 2024-12-14
**Reference HW**: MI300A (gfx942), ROCm 6.2.1
**LAMMPS version**: 2024-08-29 KOKKOS package + custom HIP backends

## Current best benchmark numbers
| Benchmark | Hardware | Performance | vs. CUDA H100 | Date |
|---|---|---|---|---|
| LJ 2.5M atoms | MI300A | 0.349 ns/day | 0.92× | 2024-12-14 |
| LJ 2.5M atoms | MI300X 8× | 2.41 ns/day | 0.88× | 2024-11-22 |
| Rhodopsin 32K | MI300A | 14.2 ns/day | 0.95× | 2024-12-01 |
| ... | | | | |

## Known bottlenecks (ranked)
1. **PPPM long-range**: rocFFT plan creation overhead per step. *In progress.*
2. **Neighbor list rebuild**: GPU-side, ~8% wall. CPU-concurrent rebuild WIP.
3. **Bonded forces divergence on heterogeneous systems**: low priority.

## Applied patches
| Patch | Date | Status | Report |
|---|---|---|---|
| Unified-mem neighbor list | 2024-12-14 | local | reports/2024-12-14-... |
| Wave-64 reduction fix in pair_lj | 2024-10-03 | upstream merged | reports/2024-10-03-... |
| ... | | | |

## Recommended env (production)
See env-recipes/lammps-mi300a-prod.sh

## Build recipe
[Spack spec or full configure command]

## Known issues / workarounds
- KOKKOS with HIP backend crashes on >2B atoms — open AMD ticket
- ...

## Open questions / future work
- Can we exploit MI355X 160 KB LDS for larger neighbor tiles?
- AITER kernels for ML-potential hybrid (DeepMD + LAMMPS)?
```

Update after every session that touches that codebase. This document IS the answer when a colleague asks "what's the state of LAMMPS on MI300A?"

---

#### Tier 4: Cross-engagement pattern mining (monthly)

Once you have ~20+ session reports, run periodic analysis to find latent patterns:

```python
# mine_patterns.py
import frontmatter, glob, collections

reports = [frontmatter.load(p) for p in glob.glob('reports/*.md')]

# Most common bottleneck classes
classes = collections.Counter()
for r in reports:
    for c in r.metadata.get('bottleneck_class', []):
        classes[c] += 1
print("Most common bottlenecks:", classes.most_common(10))

# Win rate by playbook
wins_by_pb = collections.defaultdict(lambda: [0, 0])  # [wins, total]
for r in reports:
    for pb in r.metadata.get('playbooks_applied', []):
        wins_by_pb[pb][1] += 1
        if r.metadata.get('result') == 'win':
            wins_by_pb[pb][0] += 1
print("Win rate by playbook:")
for pb, (w, t) in sorted(wins_by_pb.items()):
    print(f"  Playbook {pb}: {w}/{t} = {100*w/t:.0f}%")

# Average speedup by playbook (for wins only)
import statistics
speedups = collections.defaultdict(list)
for r in reports:
    if r.metadata.get('result') == 'win':
        for pb in r.metadata.get('playbooks_applied', []):
            speedups[pb].append(r.metadata.get('speedup', 1.0))
print("Median speedup by playbook (wins only):")
for pb, sp in sorted(speedups.items()):
    print(f"  Playbook {pb}: {statistics.median(sp):.2f}× (n={len(sp)})")

# Codes that share bottleneck patterns
from collections import defaultdict
code_bottlenecks = defaultdict(set)
for r in reports:
    code = r.metadata.get('codebase')
    for c in r.metadata.get('bottleneck_class', []):
        code_bottlenecks[code].add(c)
# Find codes with ≥2 bottlenecks in common — candidates for pattern transfer
```

Use the output to:

- **Reprioritize playbooks**: if Playbook 16 (unified-mem) has 85% win rate at median 1.15× speedup on MI300A, apply it FIRST on every new MI300A code, before profiling.
- **Identify gaps**: a bottleneck class with no successful playbook application is a research opportunity — that's where deep investigation pays off.
- **Drive tooling investment**: if 30% of sessions involve the same RCCL diagnostic dance, build a script that automates it.

---

#### Tier 5: External knowledge feedback loop

The ROCm and scientific HPC ecosystems benefit when your learnings flow outward — and you benefit from others' learnings flowing in.

**Outbound (publish your learnings):**

- **Upstream patches**: every session that produced a portable fix should result in a PR to the codebase. Link the report in the PR description.
- **AMD GPUOpen / ROCm GitHub issues**: file detailed bug reports with reproducers when you find compiler/runtime issues. AMD engineers monitor these and fixes flow back into ROCm releases.
- **Code-specific channels**: LAMMPS mailing list, GROMACS Redmine, NWChem forum, etc. Post even short notes ("env var X gave 1.2× on MI300A") — they get indexed by search.
- **Conference talks / papers**: SC, ISC, AMD AI Dev Day, domain-specific (MD, CFD, DFT) conferences. A 15-minute talk synthesizing 6 months of optimization work has enormous leverage.
- **Internal blog / wiki**: even if you can't publish externally, an internal post with the punchline ("we got 1.4× on AlphaFold inference on MI300X by doing X, Y, Z") becomes the #1 onboarding doc for new team members.

**Inbound (capture others' learnings):**

- **Subscribe to**: ROCm release notes, AMD-AI / ROCm GitHub discussions, code-specific issue trackers filtered for "AMD"/"ROCm"/"HIP"/"MI300", relevant arXiv categories, El Capitan / LUMI / Frontier user forums.
- **Track ROCm release notes** for every minor version: each release changes performance characteristics; maintain a `rocm-version-notes.md` with "what changed in 6.3 that affects our code".
- **Attend AMD partner workshops**: AMD runs MI300/355 workshops for OLCF, LLNL, EuroHPC sites — content often isn't published.
- **Reverse-engineer competitor announcements**: when AMD announces "X% speedup on benchmark Y," dig into release notes / blog posts to find which env vars or kernel changes drove it.

---

#### Tier 6: Continuous validation against drift

Knowledge decays. ROCm 6.2 best practices may be wrong for ROCm 6.4. Build the assumption of decay into the process:

- **Quarterly re-baselines**: rerun your top-5 codes' benchmarks on each ROCm minor release. Any regression triggers investigation.
- **"Last validated" stamps**: every pattern document and env-recipe gets a "last validated on ROCm X.Y, date Z" header. Anything older than 6 months gets a 🟡 warning; older than 12 months gets 🔴 — re-validate before applying.
- **Automated CI for env-recipes**: nightly job that runs each `env-recipes/*.sh` against `rccl-tests` and a small representative benchmark; alerts on regression.
- **Hardware refresh impact analysis**: when MI400 / future arch ships, allocate explicit time to re-evaluate every Tier 2 pattern against the new hardware. Many will transfer; some will invert.

---

#### Tier 7: Claude Code / LLM integration (the meta-meta loop)

This skills file IS knowledge capture. Treat it as a living document that grows from your KB:

- **Periodically (quarterly)**: review the past 3 months of Tier 1 reports and Tier 2 patterns, and update this skills.md with anything new learned. New playbooks may be warranted (Playbook 51, 52, ...). Existing playbooks may need revision (e.g., when ROCm 6.4 changes a default behavior).
- **Embed your KB as Claude Code context**: when starting an optimization session, pass not just this skills file but the relevant `codebases/<name>/` document, so Claude knows the current state of the art for *that specific code* — its known bottlenecks, recent patches, recommended env. This avoids re-deriving things you already know.
- **Use Claude to mine the KB**: "Given these 30 session reports, what bottleneck patterns appear across multiple codes?" "Which env vars appear in winning RCCL configurations across our last 10 multi-node runs?" — LLMs excel at this kind of corpus synthesis.
- **Use Claude to generate first-draft reports**: after a session, feed it the profiles, diff, and benchmark numbers; have it produce the Playbook 49-template report; then edit. Cuts reporting friction (the #1 reason reports don't get written).
- **Use Claude to translate patterns across codes**: "Here's the unified-memory pattern that won on LAMMPS — find equivalent opportunities in this GROMACS codebase." Pattern transfer is exactly where LLMs add value.

---

#### The 30-minute weekly ritual

If all of the above feels like too much, the minimum viable version is a 30-minute weekly check-in:

1. **(5 min) Triage**: did any session this week produce a report? If not, why not — was no work done, or did reports get skipped? Fix the process.
2. **(10 min) Promotion review**: any new pattern emerge across recent reports? Promote to Tier 2.
3. **(5 min) Codebase update**: did any session touch a tracked codebase? Update its state-of-the-art doc.
4. **(5 min) Inbound scan**: skim ROCm release notes and 2–3 key issue trackers for anything relevant.
5. **(5 min) Backlog grooming**: what's the next-highest-value thing to work on? Prioritize by (frequency of bottleneck × headroom × portability of fix).

That's it. Compound this over a year and you have an institutional knowledge base that gives you (and Claude Code as your collaborator) a 5–10× edge over starting fresh each time.

---

#### Closing principle

Performance optimization on ROCm — especially on novel hardware like MI300A and MI355X, especially on scientific codes with deep CUDA legacy — is fundamentally a **rediscovery problem**. The hardware is new enough that documentation lags; the codebases are old enough that institutional CUDA knowledge is baked in; the user community is small enough that nobody has indexed everyone's lessons learned.

The team / individual that systematically captures and reuses learnings will, within 12–18 months, dramatically outpace teams that treat each engagement as a one-off. This playbook — and the skills file as a whole — exists to bootstrap that compounding loop.

**Start small**: write one report this week. Promote one pattern next week. Update one codebase doc the week after. The compounding starts the moment you do it twice.

---

# End of Playbooks

This concludes the 50-playbook ROCm Scientific Computing Performance Optimization skill. The playbooks are intended to be applied in the order suggested by Playbook 48 (the decision tree), with Playbook 49 (report template) and Playbook 50 (knowledge capture) as the connective tissue that turns individual sessions into compounding institutional capability.

When invoked by Claude Code, these playbooks should be treated as a working manual: cite playbook numbers in suggestions, use the templates verbatim for reports, and update the skill file itself as new patterns emerge from real engagements.