//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "MASS3DEA.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_HIP)

#include "common/HipDataUtils.hpp"

#include <iostream>

namespace rajaperf {
namespace apps {

// Low-register variant of the MASS3DEA_4 sum-factorized contraction.
// Instead of materializing and holding the T[Q1D*Q1D] intermediate live across
// the entire j2/j1 nest, it recomputes t = sum_k3 (s_B[k3][i3]*s_B[k3][j3]) *
// s_D[k1][k2][k3] on the fly, so only U[Q1D] (+scalars) stays live. The math is
// identical to MASS3DEA_4, so the checksum is unchanged; the trade is ~5x more
// FMAs in the k3 contraction in exchange for a much smaller live set.
#define MASS3DEA_4_LOWREG                                                      \
  for (Index_type j3 = 0; j3 < mea::D1D; ++j3) {                              \
    for (Index_type j2 = 0; j2 < mea::D1D; ++j2) {                            \
      Real_type U[mea::Q1D];                                                  \
      for (Index_type k1 = 0; k1 < mea::Q1D; ++k1) {                         \
        U[k1] = 0.0;                                                          \
      }                                                                       \
      for (Index_type k2 = 0; k2 < mea::Q1D; ++k2) {                         \
        const Real_type b2 = s_B[k2][i2] * s_B[k2][j2];                       \
        for (Index_type k1 = 0; k1 < mea::Q1D; ++k1) {                       \
          Real_type t = 0.0;                                                  \
          for (Index_type k3 = 0; k3 < mea::Q1D; ++k3) {                     \
            t += s_B[k3][i3] * s_B[k3][j3] * s_D[k1][k2][k3];                 \
          }                                                                   \
          U[k1] += b2 * t;                                                    \
        }                                                                     \
      }                                                                       \
      for (Index_type j1 = 0; j1 < mea::D1D; ++j1) {                          \
        Real_type val = 0.0;                                                  \
        for (Index_type k1 = 0; k1 < mea::Q1D; ++k1) {                       \
          val += s_B[k1][i1] * s_B[k1][j1] * U[k1];                           \
        }                                                                     \
        MEA_M(i1, i2, i3, j1, j2, j3, e) = val;                              \
      }                                                                       \
    }                                                                         \
  }

template < size_t block_size >
  __launch_bounds__(block_size)
__global__ void Mass3DEA(const Real_ptr B, const Real_ptr D, Real_ptr M) {

  const Index_type e = blockIdx.x;
  const Index_type tid =
      threadIdx.x + mea::D1D * (threadIdx.y + mea::D1D * threadIdx.z);

  MASS3DEA_0

  if (tid < mea::Q1D * mea::D1D) {
    const Index_type q = tid / mea::D1D;
    const Index_type d = tid % mea::D1D;
    MASS3DEA_1
  }

  MASS3DEA_2

  constexpr Index_type nthreads = mea::D1D * mea::D1D * mea::D1D;
  for (Index_type t = tid; t < mea::Q1D * mea::Q1D * mea::Q1D; t += nthreads) {
    const Index_type k1 = t / (mea::Q1D * mea::Q1D);
    const Index_type k2 = (t / mea::Q1D) % mea::Q1D;
    const Index_type k3 = t % mea::Q1D;
    MASS3DEA_3
  }

  __syncthreads();

  const Index_type i1 = threadIdx.x;
  const Index_type i2 = threadIdx.y;
  const Index_type i3 = threadIdx.z;
  MASS3DEA_4

}

template < size_t block_size >
  __launch_bounds__(block_size)
__global__ void Mass3DEA_lowreg(const Real_ptr B, const Real_ptr D, Real_ptr M) {

  const Index_type e = blockIdx.x;
  const Index_type tid =
      threadIdx.x + mea::D1D * (threadIdx.y + mea::D1D * threadIdx.z);

  MASS3DEA_0

  if (tid < mea::Q1D * mea::D1D) {
    const Index_type q = tid / mea::D1D;
    const Index_type d = tid % mea::D1D;
    MASS3DEA_1
  }

  MASS3DEA_2

  constexpr Index_type nthreads = mea::D1D * mea::D1D * mea::D1D;
  for (Index_type t = tid; t < mea::Q1D * mea::Q1D * mea::Q1D; t += nthreads) {
    const Index_type k1 = t / (mea::Q1D * mea::Q1D);
    const Index_type k2 = (t / mea::Q1D) % mea::Q1D;
    const Index_type k3 = t % mea::Q1D;
    MASS3DEA_3
  }

  __syncthreads();

  const Index_type i1 = threadIdx.x;
  const Index_type i2 = threadIdx.y;
  const Index_type i3 = threadIdx.z;
  MASS3DEA_4_LOWREG

}

#define MASS3DEA_HIP_RAJA_LAUNCH                                              \
  {                                                                           \
                                                                              \
    /* clang-format off */                                                    \
    RAJA::launch<launch_policy>(                                              \
      res,                                                                    \
      RAJA::LaunchParams(RAJA::Teams(NE),                                     \
                         RAJA::Threads(mea::D1D, mea::D1D, mea::D1D)),        \
      [=] RAJA_HOST_DEVICE(launch_context ctx) {                              \
                                                                              \
        RAJA::loop<outer_x>(ctx, RAJA::RangeSegment(0, NE),                   \
          [&](Index_type e) {                                                 \
                                                                              \
            MASS3DEA_0                                                        \
                                                                              \
            RAJA::loop<inner_z>(ctx, RAJA::RangeSegment(0, 1),                \
              [&](Index_type) {                                               \
                RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mea::D1D),     \
                  [&](Index_type d) {                                         \
                    RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mea::Q1D), \
                      [&](Index_type q) {                                     \
                        MASS3DEA_1                                            \
                      }                                                       \
                    );                                                        \
                  }                                                           \
                );                                                            \
              }                                                               \
            );                                                                \
                                                                              \
            MASS3DEA_2                                                        \
                                                                              \
            RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mea::Q1D),         \
              [&](Index_type k1) {                                            \
                RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mea::Q1D),     \
                  [&](Index_type k2) {                                        \
                    RAJA::loop<inner_z>(ctx, RAJA::RangeSegment(0, mea::Q1D), \
                      [&](Index_type k3) {                                    \
                        MASS3DEA_3                                            \
                      }                                                       \
                    );                                                        \
                  }                                                           \
                );                                                            \
              }                                                               \
            );                                                                \
                                                                              \
            ctx.teamSync();                                                   \
                                                                              \
            RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mea::D1D),         \
              [&](Index_type i1) {                                            \
                RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mea::D1D),     \
                  [&](Index_type i2) {                                        \
                    RAJA::loop<inner_z>(ctx, RAJA::RangeSegment(0, mea::D1D), \
                      [&](Index_type i3) {                                    \
                        MASS3DEA_4                                            \
                      }                                                       \
                    );                                                        \
                  }                                                           \
                );                                                            \
              }                                                               \
            );                                                                \
                                                                              \
          }                                                                   \
        );                                                                    \
                                                                              \
      }                                                                       \
    );                                                                        \
    /* clang-format on */                                                     \
                                                                              \
  }

// Same as MASS3DEA_HIP_RAJA_LAUNCH but uses the low-register contraction.
#define MASS3DEA_HIP_RAJA_LAUNCH_LOWREG                                       \
  {                                                                           \
                                                                              \
    /* clang-format off */                                                    \
    RAJA::launch<launch_policy>(                                              \
      res,                                                                    \
      RAJA::LaunchParams(RAJA::Teams(NE),                                     \
                         RAJA::Threads(mea::D1D, mea::D1D, mea::D1D)),        \
      [=] RAJA_HOST_DEVICE(launch_context ctx) {                              \
                                                                              \
        RAJA::loop<outer_x>(ctx, RAJA::RangeSegment(0, NE),                   \
          [&](Index_type e) {                                                 \
                                                                              \
            MASS3DEA_0                                                        \
                                                                              \
            RAJA::loop<inner_z>(ctx, RAJA::RangeSegment(0, 1),                \
              [&](Index_type) {                                               \
                RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mea::D1D),     \
                  [&](Index_type d) {                                         \
                    RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mea::Q1D), \
                      [&](Index_type q) {                                     \
                        MASS3DEA_1                                            \
                      }                                                       \
                    );                                                        \
                  }                                                           \
                );                                                            \
              }                                                               \
            );                                                                \
                                                                              \
            MASS3DEA_2                                                        \
                                                                              \
            RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mea::Q1D),         \
              [&](Index_type k1) {                                            \
                RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mea::Q1D),     \
                  [&](Index_type k2) {                                        \
                    RAJA::loop<inner_z>(ctx, RAJA::RangeSegment(0, mea::Q1D), \
                      [&](Index_type k3) {                                    \
                        MASS3DEA_3                                            \
                      }                                                       \
                    );                                                        \
                  }                                                           \
                );                                                            \
              }                                                               \
            );                                                                \
                                                                              \
            ctx.teamSync();                                                   \
                                                                              \
            RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mea::D1D),         \
              [&](Index_type i1) {                                            \
                RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mea::D1D),     \
                  [&](Index_type i2) {                                        \
                    RAJA::loop<inner_z>(ctx, RAJA::RangeSegment(0, mea::D1D), \
                      [&](Index_type i3) {                                    \
                        MASS3DEA_4_LOWREG                                     \
                      }                                                       \
                    );                                                        \
                  }                                                           \
                );                                                            \
              }                                                               \
            );                                                                \
                                                                              \
          }                                                                   \
        );                                                                    \
                                                                              \
      }                                                                       \
    );                                                                        \
    /* clang-format on */                                                     \
                                                                              \
  }

template <size_t block_size, size_t tune_idx>
void MASS3DEA::runHipVariantImpl(VariantID vid)
{
  setBlockSize(block_size);

  const Index_type run_reps = getRunReps();

  auto res{getHipResource()};

  MASS3DEA_DATA_SETUP;

  switch (vid) {

  case Base_HIP: {

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      dim3 nthreads_per_block(mea::D1D, mea::D1D, mea::D1D);
      constexpr size_t shmem = 0;

      if constexpr (tune_idx == 0) {
        RPlaunchHipKernel( (Mass3DEA<block_size>),
                           NE, nthreads_per_block,
                           shmem, res.get_stream(),
                           B, D, M );
      } else if constexpr (tune_idx == 1) {
        RPlaunchHipKernel( (Mass3DEA_lowreg<block_size>),
                           NE, nthreads_per_block,
                           shmem, res.get_stream(),
                           B, D, M );
      }
    }
    stopTimer();

    break;
  }

  case RAJA_HIP: {

    if constexpr (tune_idx == 0) {

      constexpr bool async = true;

      using launch_policy = RAJA::LaunchPolicy<
          RAJA::hip_launch_t<async, mea::D1D * mea::D1D * mea::D1D>>;

      using outer_x = RAJA::LoopPolicy<RAJA::hip_block_x_direct>;

      using inner_x = RAJA::LoopPolicy<RAJA::hip_thread_size_x_loop<mea::D1D>>;

      using inner_y = RAJA::LoopPolicy<RAJA::hip_thread_size_y_loop<mea::D1D>>;

      using inner_z = RAJA::LoopPolicy<RAJA::hip_thread_size_z_loop<mea::D1D>>;

      using launch_context = RAJA::LaunchContext;

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {
        MASS3DEA_HIP_RAJA_LAUNCH;

      }  // loop over kernel reps
      stopTimer();

    } else if constexpr (tune_idx == 1) {

      constexpr bool async = true;

      using launch_policy = RAJA::LaunchPolicy<
          RAJA::hip_launch_t<async, mea::D1D * mea::D1D * mea::D1D>>;

      using outer_x = RAJA::LoopPolicy<RAJA::hip_block_x_direct>;

      using inner_x = RAJA::LoopPolicy<RAJA::hip_thread_size_x_loop<mea::D1D>>;

      using inner_y = RAJA::LoopPolicy<RAJA::hip_thread_size_y_loop<mea::D1D>>;

      using inner_z = RAJA::LoopPolicy<RAJA::hip_thread_size_z_loop<mea::D1D>>;

      //threadIdx, blockDim, blockIdx, gridDim cached
      using CachePolicy = RAJA::HipIndicesAndDims<false, false, true, false>;
      using launch_context =
              RAJA::LaunchContextT<RAJA::HipLaunchContextIndicesAndDimsPolicy<CachePolicy>>;

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {
        MASS3DEA_HIP_RAJA_LAUNCH;

      }  // loop over kernel reps
      stopTimer();

    } else if constexpr (tune_idx == 2) {

      constexpr bool async = true;

      using launch_policy = RAJA::LaunchPolicy<
          RAJA::hip_launch_t<async, mea::D1D * mea::D1D * mea::D1D>>;

      using outer_x = RAJA::LoopPolicy<RAJA::hip_block_x_direct>;

      using inner_x = RAJA::LoopPolicy<RAJA::hip_thread_x_direct>;

      using inner_y = RAJA::LoopPolicy<RAJA::hip_thread_y_direct>;

      using inner_z = RAJA::LoopPolicy<RAJA::hip_thread_z_direct>;

      using CachePolicy = RAJA::HipIndicesAndDims<false, false, true, false>;
      using launch_context =
          RAJA::LaunchContextT<
              RAJA::HipLaunchContextIndicesAndDimsPolicy<CachePolicy>>;

      startTimer();
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {
        MASS3DEA_HIP_RAJA_LAUNCH;
      }
      stopTimer();

    } else if constexpr (tune_idx == 3) {

      // Low-register variant: cached blockIdx + stride-loop policies (as tune 1)
      // but with the reduced-working-set contraction (T[36] not materialized).
      constexpr bool async = true;

      using launch_policy = RAJA::LaunchPolicy<
          RAJA::hip_launch_t<async, mea::D1D * mea::D1D * mea::D1D>>;

      using outer_x = RAJA::LoopPolicy<RAJA::hip_block_x_direct>;

      using inner_x = RAJA::LoopPolicy<RAJA::hip_thread_size_x_loop<mea::D1D>>;

      using inner_y = RAJA::LoopPolicy<RAJA::hip_thread_size_y_loop<mea::D1D>>;

      using inner_z = RAJA::LoopPolicy<RAJA::hip_thread_size_z_loop<mea::D1D>>;

      //threadIdx, blockDim, blockIdx, gridDim cached
      using CachePolicy = RAJA::HipIndicesAndDims<false, false, true, false>;
      using launch_context =
              RAJA::LaunchContextT<RAJA::HipLaunchContextIndicesAndDimsPolicy<CachePolicy>>;

      startTimer();
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {
        MASS3DEA_HIP_RAJA_LAUNCH_LOWREG;
      }
      stopTimer();
    }

    break;
  }

  default: {

    getCout() << "\n MASS3DEA : Unknown Hip variant id = " << vid << std::endl;
    break;
  }
  }
}

#undef MASS3DEA_HIP_RAJA_LAUNCH
#undef MASS3DEA_HIP_RAJA_LAUNCH_LOWREG

void MASS3DEA::defineHipVariantTunings()
{

  for (VariantID vid : {Base_HIP, RAJA_HIP}) {

    seq_for(gpu_block_sizes_type{}, [&](auto block_size) {

      if (run_params.numValidGPUBlockSize() == 0u ||
          run_params.validGPUBlockSize(block_size)) {

        if (vid == Base_HIP) {

          addVariantTuning<&MASS3DEA::runHipVariantImpl<block_size, 0>>(
              vid, "compile_time_block_stride_loop_" + std::to_string(block_size));

          addVariantTuning<&MASS3DEA::runHipVariantImpl<block_size, 1>>(
              vid, "compile_time_block_stride_loop_lowreg_" + std::to_string(block_size));

        }

        if (vid == RAJA_HIP) {

          addVariantTuning<&MASS3DEA::runHipVariantImpl<block_size, 0>>(
              vid, "compile_time_block_stride_loop_" + std::to_string(block_size));

          addVariantTuning<&MASS3DEA::runHipVariantImpl<block_size, 1>>(
              vid, "cached_block_stride_loop_" + std::to_string(block_size));

          addVariantTuning<&MASS3DEA::runHipVariantImpl<block_size, 2>>(
              vid, "cached_block_direct_" + std::to_string(block_size));

          addVariantTuning<&MASS3DEA::runHipVariantImpl<block_size, 3>>(
              vid, "cached_block_stride_loop_lowreg_" + std::to_string(block_size));

        }

      }

    });

  }

}

} // end namespace apps
} // end namespace rajaperf

#endif // RAJA_ENABLE_HIP
