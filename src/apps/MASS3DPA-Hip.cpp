//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

// Uncomment to add compiler directives loop unrolling
//#define USE_RAJAPERF_UNROLL

#include "MASS3DPA.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_HIP)

#include "common/HipDataUtils.hpp"

#include <iostream>

namespace rajaperf {
namespace apps {

template < size_t block_size >
  __launch_bounds__(block_size)
__global__ void Mass3DPA(const Real_ptr B, const Real_ptr Bt,
                         const Real_ptr D, const Real_ptr X, Real_ptr Y) {

  const Index_type e = hipBlockIdx_x;

  MASS3DPA_0_GPU

  GPU_FOREACH_THREAD_INC(dy, y, mpa::D1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(dx, x, mpa::D1D, mpa::Q1D){
      MASS3DPA_1
    }
    GPU_FOREACH_THREAD_INC(dx, x, mpa::Q1D, mpa::Q1D) {
      MASS3DPA_2
    }
  }
  __syncthreads();
  GPU_FOREACH_THREAD_INC(dy, y, mpa::D1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(qx, x, mpa::Q1D, mpa::Q1D) {
      MASS3DPA_3
    }
  }
  __syncthreads();
  GPU_FOREACH_THREAD_INC(qy, y, mpa::Q1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(qx, x, mpa::Q1D, mpa::Q1D) {
      MASS3DPA_4
    }
  }
  __syncthreads();
  GPU_FOREACH_THREAD_INC(qy, y, mpa::Q1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(qx, x, mpa::Q1D, mpa::Q1D) {
      MASS3DPA_5
    }
  }

  __syncthreads();
  GPU_FOREACH_THREAD_INC(d, y, mpa::D1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(q, x, mpa::Q1D, mpa::Q1D) {
      MASS3DPA_6
    }
  }

  __syncthreads();
  GPU_FOREACH_THREAD_INC(qy, y, mpa::Q1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(dx, x, mpa::D1D, mpa::Q1D) {
      MASS3DPA_7
    }
  }
  __syncthreads();

  GPU_FOREACH_THREAD_INC(dy, y, mpa::D1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(dx, x, mpa::D1D, mpa::Q1D) {
      MASS3DPA_8
    }
  }

  __syncthreads();
  GPU_FOREACH_THREAD_INC(dy, y, mpa::D1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(dx, x, mpa::D1D, mpa::Q1D) {
      MASS3DPA_9
    }
  }
}

// Multi-element-per-block (MEPB) variant.
//
// The baseline launches one thread-block per element, but the block is only
// Q1D*Q1D = 25 threads => a single wavefront with just 25/64 = 39% of its lanes
// active (z is carried in registers, not threads). The kernel is latency-bound
// (~20% VALUBusy, ~80% SIMD idle) with a serial chain of LDS round-trips across
// the 8 sum-factorization phases.
//
// This variant packs MPA_G independent elements into one block as
// blockDim = (Q1D, Q1D, MPA_G), so wavefront/plane g = threadIdx.z owns element
// blockIdx.x*MPA_G + g. Each element gets a private LDS slice (s_sDQ/s_sm0/
// s_sm1 indexed by g) so the elements are fully independent. This both raises
// the active-lane fill (G=2 -> 50/64 = 78% in one wave) and gives the SIMD
// scheduler more independent work to hide LDS/global latency. Tail planes
// (e >= NE) clamp e=0 and skip only the final global Y write, so all threads
// reach every __syncthreads() (no barrier divergence). Bit-identical to the
// baseline (same per-element math and accumulation order).
template < size_t block_size, Index_type MPA_G >
  __launch_bounds__(mpa::Q1D * mpa::Q1D * MPA_G)
__global__ void Mass3DPA_mepb(const Real_ptr B, const Real_ptr Bt,
                              const Real_ptr D, const Real_ptr X, Real_ptr Y,
                              const Index_type NE) {

  const Index_type g  = threadIdx.z;
  const bool active   = (blockIdx.x * MPA_G + g) < NE;
  const Index_type e  = active ? (blockIdx.x * MPA_G + g) : Index_type(0);

  constexpr Index_type MQ1 = mpa::Q1D;
  constexpr Index_type MD1 = mpa::D1D;
  constexpr Index_type MDQ = (MQ1 > MD1) ? MQ1 : MD1;

  __shared__ Real_type s_sDQ[MPA_G][MQ1 * MD1];
  __shared__ Real_type s_sm0[MPA_G][MDQ * MDQ * MDQ];
  __shared__ Real_type s_sm1[MPA_G][MDQ * MDQ * MDQ];

  Real_type *sDQ = s_sDQ[g];
  Real_type *sm0 = s_sm0[g];
  Real_type *sm1 = s_sm1[g];
  Real_type(*Bsmem)[MD1]      = (Real_type(*)[MD1])sDQ;
  Real_type(*Btsmem)[MQ1]     = (Real_type(*)[MQ1])sDQ;
  Real_type(*Xsmem)[MD1][MD1] = (Real_type(*)[MD1][MD1])sm0;
  Real_type(*DDQ)[MD1][MQ1]   = (Real_type(*)[MD1][MQ1])sm1;
  Real_type(*DQQ)[MQ1][MQ1]   = (Real_type(*)[MQ1][MQ1])sm0;
  Real_type(*QQQ)[MQ1][MQ1]   = (Real_type(*)[MQ1][MQ1])sm1;
  Real_type(*QQD)[MQ1][MD1]   = (Real_type(*)[MQ1][MD1])sm0;
  Real_type(*QDD)[MD1][MD1]   = (Real_type(*)[MD1][MD1])sm1;

  GPU_FOREACH_THREAD_INC(dy, y, mpa::D1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(dx, x, mpa::D1D, mpa::Q1D){
      MASS3DPA_1
    }
    GPU_FOREACH_THREAD_INC(dx, x, mpa::Q1D, mpa::Q1D) {
      MASS3DPA_2
    }
  }
  __syncthreads();
  GPU_FOREACH_THREAD_INC(dy, y, mpa::D1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(qx, x, mpa::Q1D, mpa::Q1D) {
      MASS3DPA_3
    }
  }
  __syncthreads();
  GPU_FOREACH_THREAD_INC(qy, y, mpa::Q1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(qx, x, mpa::Q1D, mpa::Q1D) {
      MASS3DPA_4
    }
  }
  __syncthreads();
  GPU_FOREACH_THREAD_INC(qy, y, mpa::Q1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(qx, x, mpa::Q1D, mpa::Q1D) {
      MASS3DPA_5
    }
  }
  __syncthreads();
  GPU_FOREACH_THREAD_INC(d, y, mpa::D1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(q, x, mpa::Q1D, mpa::Q1D) {
      MASS3DPA_6
    }
  }
  __syncthreads();
  GPU_FOREACH_THREAD_INC(qy, y, mpa::Q1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(dx, x, mpa::D1D, mpa::Q1D) {
      MASS3DPA_7
    }
  }
  __syncthreads();
  GPU_FOREACH_THREAD_INC(dy, y, mpa::D1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(dx, x, mpa::D1D, mpa::Q1D) {
      MASS3DPA_8
    }
  }
  __syncthreads();
  GPU_FOREACH_THREAD_INC(dy, y, mpa::D1D, mpa::Q1D) {
    GPU_FOREACH_THREAD_INC(dx, x, mpa::D1D, mpa::Q1D) {
      if (active) {
        MASS3DPA_9
      }
    }
  }
}

template < size_t block_size, size_t tune_idx >
void MASS3DPA::runHipVariantImpl(VariantID vid) {
  setBlockSize(block_size);

  const Index_type run_reps = getRunReps();

  auto res{getHipResource()};

  MASS3DPA_DATA_SETUP;

  switch (vid) {

  case Base_HIP: {

    if constexpr (tune_idx == 0) {

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        dim3 nthreads_per_block(mpa::Q1D, mpa::Q1D, 1);
        constexpr size_t shmem = 0;

        RPlaunchHipKernel( (Mass3DPA<block_size>),
                           NE, nthreads_per_block,
                           shmem, res.get_stream(),
                           B, Bt, D, X, Y );

      }
      stopTimer();

    } else {

      // tune_idx 1/2/3 -> 2/4/8 elements (planes) per block
      constexpr Index_type MPA_G = (tune_idx == 1) ? 2 : (tune_idx == 2) ? 4 : 8;

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        dim3 nthreads_per_block(mpa::Q1D, mpa::Q1D, MPA_G);
        constexpr size_t shmem = 0;
        const Index_type ngrid = (NE + MPA_G - 1) / MPA_G;

        RPlaunchHipKernel( (Mass3DPA_mepb<block_size, MPA_G>),
                           ngrid, nthreads_per_block,
                           shmem, res.get_stream(),
                           B, Bt, D, X, Y, NE );

      }
      stopTimer();
    }

    break;
  }

  case RAJA_HIP: {

   if constexpr (tune_idx == 0) {

    constexpr bool async = true;

    using launch_policy = RAJA::LaunchPolicy<RAJA::hip_launch_t<async, mpa::Q1D*mpa::Q1D>>;

    using outer_x = RAJA::LoopPolicy<RAJA::hip_block_x_direct>;

    using inner_x = RAJA::LoopPolicy<RAJA::hip_thread_size_x_loop<mpa::Q1D>>;

    using inner_y = RAJA::LoopPolicy<RAJA::hip_thread_size_y_loop<mpa::Q1D>>;

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      //clang-format off
      RAJA::launch<launch_policy>( res,
        RAJA::LaunchParams(RAJA::Teams(NE),
                         RAJA::Threads(mpa::Q1D, mpa::Q1D, 1)),
        [=] RAJA_HOST_DEVICE(RAJA::LaunchContext ctx) {
          RAJA::loop<outer_x>(ctx, RAJA::RangeSegment(0, NE),
            [&](Index_type e) {

              MASS3DPA_0_GPU

              RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa::D1D),
                [&](Index_type dy) {
                  RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa::D1D),
                    [&](Index_type dx) {
                      MASS3DPA_1
                    }
                  );  // RAJA::loop<inner_x>

                  RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa::Q1D),
                    [&](Index_type dx) {
                      MASS3DPA_2
                    }
                  );  // RAJA::loop<inner_x>
                } // lambda (dy)
              );  // RAJA::loop<inner_y>

              ctx.teamSync();

              RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa::D1D),
                [&](Index_type dy) {
                  RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa::Q1D),
                    [&](Index_type qx) {
                      MASS3DPA_3
                    }
                  );  // RAJA::loop<inner_x>
                }
              );  // RAJA::loop<inner_y>

              ctx.teamSync();

              RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa::Q1D),
                [&](Index_type qy) {
                  RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa::Q1D),
                    [&](Index_type qx) {
                      MASS3DPA_4
                    }
                  );  // RAJA::loop<inner_x>
                }
              );  // RAJA::loop<inner_y>

              ctx.teamSync();

              RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa::Q1D),
                [&](Index_type qy) {
                  RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa::Q1D),
                    [&](Index_type qx) {
                      MASS3DPA_5
                    }
                  );  // RAJA::loop<inner_x>
                }
              );  // RAJA::loop<inner_y>

              ctx.teamSync();

              RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa::D1D),
                [&](Index_type d) {
                  RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa::Q1D),
                    [&](Index_type q) {
                      MASS3DPA_6
                    }
                  );  // RAJA::loop<inner_x>
                }
              );  // RAJA::loop<inner_y>

              ctx.teamSync();

              RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa::Q1D),
                [&](Index_type qy) {
                  RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa::D1D),
                    [&](Index_type dx) {
                      MASS3DPA_7
                    }
                  );  // RAJA::loop<inner_x
                }
              );  // RAJA::loop<inner_y>

              ctx.teamSync();

              RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa::D1D),
                [&](Index_type dy) {
                  RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa::D1D),
                    [&](Index_type dx) {
                      MASS3DPA_8
                    }
                  );  // RAJA::loop<inner_x>
                }
              );  // RAJA::loop<inner_y>

              ctx.teamSync();

              RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa::D1D),
                [&](Index_type dy) {
                  RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa::D1D),
                    [&](Index_type dx) {
                      MASS3DPA_9
                    }
                  );  // RAJA::loop<inner_x>
                }
              );  // RAJA::loop<inner_y>

            }  // lambda (e)
          );  // RAJA::loop<outer_x>

        }  // outer lambda (ctx)
      );  // RAJA::launch
      //clang-format on

    }  // loop over kernel reps
    stopTimer();

   } // if constexpr (tune_idx == 0)

    break;
  }

  default: {

    getCout() << "\n MASS3DPA : Unknown Hip variant id = " << vid << std::endl;
    break;
  }
  }
}

void MASS3DPA::defineHipVariantTunings()
{
  for (VariantID vid : {Base_HIP, RAJA_HIP}) {

    seq_for(gpu_block_sizes_type{}, [&](auto block_size) {

      if (run_params.numValidGPUBlockSize() == 0u ||
          run_params.validGPUBlockSize(block_size)) {

        if (vid == Base_HIP) {

          addVariantTuning<&MASS3DPA::runHipVariantImpl<block_size, 0>>(
              vid, "block_" + std::to_string(block_size));

          // Multi-element-per-block: pack 2/4/8 independent elements per block
          // to raise the 25/64 wavefront lane fill and hide LDS latency.
          addVariantTuning<&MASS3DPA::runHipVariantImpl<block_size, 1>>(
              vid, "mepb2_" + std::to_string(block_size));

          addVariantTuning<&MASS3DPA::runHipVariantImpl<block_size, 2>>(
              vid, "mepb4_" + std::to_string(block_size));

          addVariantTuning<&MASS3DPA::runHipVariantImpl<block_size, 3>>(
              vid, "mepb8_" + std::to_string(block_size));

        }

        if (vid == RAJA_HIP) {

          addVariantTuning<&MASS3DPA::runHipVariantImpl<block_size, 0>>(
              vid, "block_" + std::to_string(block_size));

        }

      }

    });

  }
}

} // end namespace apps
} // end namespace rajaperf

#endif // RAJA_ENABLE_HIP
