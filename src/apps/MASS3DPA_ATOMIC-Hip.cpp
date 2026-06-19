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

#include "MASS3DPA_ATOMIC.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_HIP)

#include "common/HipDataUtils.hpp"

#include <iostream>

namespace rajaperf {
namespace apps {

template < size_t block_size >
  __launch_bounds__(block_size)
__global__ void Mass3DPA_Atomic(const Real_ptr B,
                                const Real_ptr D, const Real_ptr X, const Index_ptr ElemToDoF, Real_ptr Y) {

  const Index_type e = blockIdx.x;

  MASS3DPA_ATOMIC_0_GPU;


  GPU_FOREACH_THREAD_DIRECT(dz, z, mpa_at::D1D) {
    GPU_FOREACH_THREAD_DIRECT(dy, y, mpa_at::D1D) {
      GPU_FOREACH_THREAD_DIRECT(dx, x, mpa_at::D1D) {
        MASS3DPA_ATOMIC_1;
      }
    }
  }

  GPU_FOREACH_THREAD_DIRECT(dz, z, 1) {
    GPU_FOREACH_THREAD_DIRECT(d, y, mpa_at::D1D) {
      GPU_FOREACH_THREAD_DIRECT(q, x, mpa_at::Q1D) {
        MASS3DPA_ATOMIC_2;
      }
    }
  }
  __syncthreads();


  GPU_FOREACH_THREAD_DIRECT(dz, z, mpa_at::D1D) {
    GPU_FOREACH_THREAD_DIRECT(dy, y, mpa_at::D1D) {
      GPU_FOREACH_THREAD_DIRECT(qx, x, mpa_at::Q1D) {
        MASS3DPA_ATOMIC_3;
      }
    }
  }
  __syncthreads();


  GPU_FOREACH_THREAD_DIRECT(dz, z, mpa_at::D1D) {
    GPU_FOREACH_THREAD_DIRECT(qy, y, mpa_at::Q1D) {
      GPU_FOREACH_THREAD_DIRECT(qx, x, mpa_at::Q1D) {
      MASS3DPA_ATOMIC_4;
      }
    }
  }
  __syncthreads();

  GPU_FOREACH_THREAD_DIRECT(qz, z, mpa_at::Q1D) {
    GPU_FOREACH_THREAD_DIRECT(qy, y, mpa_at::Q1D) {
      GPU_FOREACH_THREAD_DIRECT(qx, x, mpa_at::Q1D) {
        MASS3DPA_ATOMIC_5;
      }
    }
  }
  __syncthreads();

  GPU_FOREACH_THREAD_DIRECT(qz, z, mpa_at::Q1D) {
    GPU_FOREACH_THREAD_DIRECT(qy, y, mpa_at::Q1D) {
      GPU_FOREACH_THREAD_DIRECT(dx, x, mpa_at::D1D) {
      MASS3DPA_ATOMIC_6;
      }
    }
  }
  __syncthreads();

  GPU_FOREACH_THREAD_DIRECT(qz, z, mpa_at::Q1D) {
    GPU_FOREACH_THREAD_DIRECT(dy, y, mpa_at::D1D) {
      GPU_FOREACH_THREAD_DIRECT(dx, x, mpa_at::D1D) {
        MASS3DPA_ATOMIC_7;
      }
    }
  }
  __syncthreads();

  GPU_FOREACH_THREAD_DIRECT(dz, z, mpa_at::D1D) {
    GPU_FOREACH_THREAD_DIRECT(dy, y, mpa_at::D1D) {
      GPU_FOREACH_THREAD_DIRECT(dx, x, mpa_at::D1D) {
      MASS3DPA_ATOMIC_8;
      MASS3DPA_ATOMIC_9(RAJAPERF_ATOMIC_ADD_HIP);
      }
    }
  }

}

// Multi-element-per-block (MEPB) variant.
//
// The baseline launches one thread-block (== exactly one 64-lane wavefront,
// since Q1D^3 = 64) per element. The kernel is latency-bound: the compiler
// already elides every __syncthreads() (single wavefront) but each wave still
// stalls on a long serial chain of LDS round-trips (s_waitcnt lgkmcnt(0)) plus
// scattered global gather/atomic-scatter latency, so it sustains only ~22% of
// HBM bandwidth and ~3% of FP64 peak.
//
// This variant packs MPA_G independent elements (== MPA_G wavefronts) into one
// thread-block so the SIMD scheduler can overlap one element's LDS/global
// latency with another element's compute. Each wavefront g owns a private LDS
// slice (s_*[g]) and a private copy of the basis (s_sm_B[g]), so the elements
// are fully independent; the __syncthreads() calls only provide the intra-wave
// ordering across the aliased sm0/sm1 buffers that the baseline gets for free.
// All waves stay resident through the barriers (inactive tail waves clamp e=0
// and skip only the final atomic) so no barrier divergence can occur.
#define MPA_AT_FOREACH_Z(i, N) if (const Index_type i = lz; i < N)

template < size_t block_size, Index_type MPA_G >
  __launch_bounds__(mpa_at::Q1D * mpa_at::Q1D * mpa_at::Q1D * MPA_G)
__global__ void Mass3DPA_Atomic_mepb(const Real_ptr B,
                                     const Real_ptr D, const Real_ptr X,
                                     const Index_ptr ElemToDoF, Real_ptr Y,
                                     const Index_type NE) {

  const Index_type g  = threadIdx.z / mpa_at::Q1D;
  const Index_type lz = threadIdx.z - g * mpa_at::Q1D;
  const bool active   = (blockIdx.x * MPA_G + g) < NE;
  const Index_type e  = active ? (blockIdx.x * MPA_G + g) : Index_type(0);

  constexpr Index_type MQ1 = mpa_at::Q1D;
  constexpr Index_type MD1 = mpa_at::D1D;
  constexpr Index_type MDQ = (MQ1 > MD1) ? MQ1 : MD1;

  __shared__ Real_type  s_sm_B[MPA_G][MQ1][MD1];
  __shared__ Real_type  s_sm_Bt[MPA_G][MD1][MQ1];
  __shared__ Real_type  s_sm0[MPA_G][MDQ * MDQ * MDQ];
  __shared__ Real_type  s_sm1[MPA_G][MDQ * MDQ * MDQ];
  __shared__ Index_type s_thread_dofs[MPA_G][MD1 * MD1 * MD1];

  Real_type (*sm_B)[MD1]  = s_sm_B[g];
  Real_type (*sm_Bt)[MQ1] = s_sm_Bt[g];
  Real_type  *sm0 = s_sm0[g];
  Real_type  *sm1 = s_sm1[g];
  Index_type *thread_dofs = s_thread_dofs[g];
  Real_type(*sm_X)[MD1][MD1] = (Real_type(*)[MD1][MD1])sm0;
  Real_type(*DDQ)[MD1][MQ1]  = (Real_type(*)[MD1][MQ1])sm1;
  Real_type(*DQQ)[MQ1][MQ1]  = (Real_type(*)[MQ1][MQ1])sm0;
  Real_type(*QQQ)[MQ1][MQ1]  = (Real_type(*)[MQ1][MQ1])sm1;
  Real_type(*QQD)[MQ1][MD1]  = (Real_type(*)[MQ1][MD1])sm0;
  Real_type(*QDD)[MD1][MD1]  = (Real_type(*)[MD1][MD1])sm1;

  MPA_AT_FOREACH_Z(dz, mpa_at::D1D) {
    GPU_FOREACH_THREAD_DIRECT(dy, y, mpa_at::D1D) {
      GPU_FOREACH_THREAD_DIRECT(dx, x, mpa_at::D1D) {
        MASS3DPA_ATOMIC_1;
      }
    }
  }

  MPA_AT_FOREACH_Z(dz, 1) {
    GPU_FOREACH_THREAD_DIRECT(d, y, mpa_at::D1D) {
      GPU_FOREACH_THREAD_DIRECT(q, x, mpa_at::Q1D) {
        MASS3DPA_ATOMIC_2;
      }
    }
  }
  __syncthreads();

  MPA_AT_FOREACH_Z(dz, mpa_at::D1D) {
    GPU_FOREACH_THREAD_DIRECT(dy, y, mpa_at::D1D) {
      GPU_FOREACH_THREAD_DIRECT(qx, x, mpa_at::Q1D) {
        MASS3DPA_ATOMIC_3;
      }
    }
  }
  __syncthreads();

  MPA_AT_FOREACH_Z(dz, mpa_at::D1D) {
    GPU_FOREACH_THREAD_DIRECT(qy, y, mpa_at::Q1D) {
      GPU_FOREACH_THREAD_DIRECT(qx, x, mpa_at::Q1D) {
        MASS3DPA_ATOMIC_4;
      }
    }
  }
  __syncthreads();

  MPA_AT_FOREACH_Z(qz, mpa_at::Q1D) {
    GPU_FOREACH_THREAD_DIRECT(qy, y, mpa_at::Q1D) {
      GPU_FOREACH_THREAD_DIRECT(qx, x, mpa_at::Q1D) {
        MASS3DPA_ATOMIC_5;
      }
    }
  }
  __syncthreads();

  MPA_AT_FOREACH_Z(qz, mpa_at::Q1D) {
    GPU_FOREACH_THREAD_DIRECT(qy, y, mpa_at::Q1D) {
      GPU_FOREACH_THREAD_DIRECT(dx, x, mpa_at::D1D) {
        MASS3DPA_ATOMIC_6;
      }
    }
  }
  __syncthreads();

  MPA_AT_FOREACH_Z(qz, mpa_at::Q1D) {
    GPU_FOREACH_THREAD_DIRECT(dy, y, mpa_at::D1D) {
      GPU_FOREACH_THREAD_DIRECT(dx, x, mpa_at::D1D) {
        MASS3DPA_ATOMIC_7;
      }
    }
  }
  __syncthreads();

  MPA_AT_FOREACH_Z(dz, mpa_at::D1D) {
    GPU_FOREACH_THREAD_DIRECT(dy, y, mpa_at::D1D) {
      GPU_FOREACH_THREAD_DIRECT(dx, x, mpa_at::D1D) {
        MASS3DPA_ATOMIC_8;
        if (active) {
          MASS3DPA_ATOMIC_9(RAJAPERF_ATOMIC_ADD_HIP);
        }
      }
    }
  }
}

#undef MPA_AT_FOREACH_Z

template < size_t block_size, size_t tune_idx >
void MASS3DPA_ATOMIC::runHipVariantImpl(VariantID vid) {
  setBlockSize(block_size);

  const Index_type run_reps = getRunReps();

  auto res{getHipResource()};

  MASS3DPA_ATOMIC_DATA_SETUP;

  switch (vid) {

  case Base_HIP: {

    if constexpr (tune_idx == 0) {

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        dim3 nthreads_per_block(mpa_at::Q1D, mpa_at::Q1D, mpa_at::Q1D);
        constexpr size_t shmem = 0;

        RPlaunchHipKernel( (Mass3DPA_Atomic<block_size>),
                           NE, nthreads_per_block,
                           shmem, res.get_stream(),
                           B, D, X, ElemToDoF, Y );

      }
      stopTimer();

    } else {

      // tune_idx 1/2/3 -> 2/4/8 elements (wavefronts) per block
      constexpr Index_type MPA_G = (tune_idx == 1) ? 2 : (tune_idx == 2) ? 4 : 8;

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        dim3 nthreads_per_block(mpa_at::Q1D, mpa_at::Q1D, mpa_at::Q1D * MPA_G);
        constexpr size_t shmem = 0;
        const Index_type ngrid = (NE + MPA_G - 1) / MPA_G;

        RPlaunchHipKernel( (Mass3DPA_Atomic_mepb<block_size, MPA_G>),
                           ngrid, nthreads_per_block,
                           shmem, res.get_stream(),
                           B, D, X, ElemToDoF, Y, NE );

      }
      stopTimer();
    }

    break;
  }

  case RAJA_HIP: {

   if constexpr (tune_idx == 0) {

    constexpr bool async = true;

    using launch_policy = RAJA::LaunchPolicy<RAJA::hip_launch_t<async, mpa_at::Q1D*mpa_at::Q1D*mpa_at::Q1D>>;

    using outer_x = RAJA::LoopPolicy<RAJA::hip_block_x_direct>;

    using inner_x = RAJA::LoopPolicy<RAJA::hip_thread_size_x_direct<mpa_at::Q1D>>;

    using inner_y = RAJA::LoopPolicy<RAJA::hip_thread_size_y_direct<mpa_at::Q1D>>;

    using inner_z = RAJA::LoopPolicy<RAJA::hip_thread_size_z_direct<mpa_at::Q1D>>;

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      //clang-format off
      RAJA::launch<launch_policy>( res,
        RAJA::LaunchParams(RAJA::Teams(NE),
                         RAJA::Threads(mpa_at::Q1D, mpa_at::Q1D, mpa_at::Q1D)),
        [=] RAJA_HOST_DEVICE(RAJA::LaunchContext ctx) {
          RAJA::loop<outer_x>(ctx, RAJA::RangeSegment(0, NE),
            [&](Index_type e) {


            MASS3DPA_ATOMIC_0_GPU;

            RAJA::loop<inner_z>(ctx, RAJA::RangeSegment(0, mpa_at::D1D),
              [&](Index_type dz) {
                RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa_at::D1D),
                  [&](Index_type dy) {
                    RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa_at::D1D),
                      [&](Index_type dx) {
                      MASS3DPA_ATOMIC_1;
                      } // lambda (dx)
                    ); // RAJA::loop<inner_x>
                  } // lambda (dy)
                ); // RAJA::loop<inner_y>
              } // lambda (dz)
            ); // RAJA::loop<inner_z>


            RAJA::loop<inner_z>(ctx, RAJA::RangeSegment(0, 1),
              [&](Index_type ) {
                RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa_at::D1D),
                  [&](Index_type d) {
                    RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa_at::Q1D),
                      [&](Index_type q) {
                      MASS3DPA_ATOMIC_2;
                      } // lambda (q)
                    ); // RAJA::loop<inner_x>
                  } // lambda (d)
                ); // RAJA::loop<inner_y>
              } // lambda ()
            ); // RAJA::loop<inner_z>
            ctx.teamSync();


            RAJA::loop<inner_z>(ctx, RAJA::RangeSegment(0, mpa_at::D1D),
              [&](Index_type dz) {
                RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa_at::D1D),
                  [&](Index_type dy) {
                    RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa_at::Q1D),
                      [&](Index_type qx) {
                      MASS3DPA_ATOMIC_3;
                      } // lambda (qx)
                    ); // RAJA::loop<inner_x>
                  } // lambda (dy)
                ); // RAJA::loop<inner_y>
              } // lambda (dz)
            ); // RAJA::loop<inner_z>
            ctx.teamSync();

            RAJA::loop<inner_z>(ctx, RAJA::RangeSegment(0, mpa_at::D1D),
              [&](Index_type dz) {
                RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa_at::Q1D),
                  [&](Index_type qy) {
                    RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa_at::Q1D),
                      [&](Index_type qx) {
                      MASS3DPA_ATOMIC_4;
                      } // lambda (qx)
                    ); // RAJA::loop<inner_x>
                  } // lambda (qy)
                ); // RAJA::loop<inner_y>
              } // lambda (dz)
            ); // RAJA::loop<inner_z>
            ctx.teamSync();

            RAJA::loop<inner_z>(ctx, RAJA::RangeSegment(0, mpa_at::Q1D),
              [&](Index_type qz) {
                RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa_at::Q1D),
                  [&](Index_type qy) {
                    RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa_at::Q1D),
                      [&](Index_type qx) {
                      MASS3DPA_ATOMIC_5;
                      } // lambda (qx)
                    ); // RAJA::loop<inner_x>
                  } // lambda (qy)
                ); // RAJA::loop<inner_y>
              } // lambda (qz)
            ); // RAJA::loop<inner_z>
            ctx.teamSync();

            RAJA::loop<inner_z>(ctx, RAJA::RangeSegment(0, mpa_at::Q1D),
              [&](Index_type qz) {
                RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa_at::Q1D),
                  [&](Index_type qy) {
                    RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa_at::D1D),
                      [&](Index_type dx) {
                      MASS3DPA_ATOMIC_6;
                      } // lambda (qx)
                    ); // RAJA::loop<inner_x>
                  } // lambda (qy)
                ); // RAJA::loop<inner_y>
              } // lambda (dz)
            ); // RAJA::loop<inner_z>
            ctx.teamSync();

            RAJA::loop<inner_z>(ctx, RAJA::RangeSegment(0, mpa_at::Q1D),
              [&](Index_type qz) {
                RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa_at::D1D),
                  [&](Index_type dy) {
                    RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa_at::D1D),
                      [&](Index_type dx) {
                      MASS3DPA_ATOMIC_7;
                      } // lambda (qx)
                    ); // RAJA::loop<inner_x>
                  } // lambda (dy)
                ); // RAJA::loop<inner_y>
              } // lambda (dz)
            ); // RAJA::loop<inner_z>
            ctx.teamSync();


            RAJA::loop<inner_z>(ctx, RAJA::RangeSegment(0, mpa_at::D1D),
              [&](Index_type dz) {
                RAJA::loop<inner_y>(ctx, RAJA::RangeSegment(0, mpa_at::D1D),
                  [&](Index_type dy) {
                    RAJA::loop<inner_x>(ctx, RAJA::RangeSegment(0, mpa_at::D1D),
                      [&](Index_type dx) {
                      MASS3DPA_ATOMIC_8;
                      MASS3DPA_ATOMIC_9(RAJAPERF_ATOMIC_ADD_RAJA_HIP);
                      } // lambda (dx)
                    ); // RAJA::loop<inner_x>
                  } // lambda (dy)
                ); // RAJA::loop<inner_y>
              } // lambda (dz)
            ); // RAJA::loop<inner_z>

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

    getCout() << "\n MASS3DPA_ATOMIC : Unknown Hip variant id = " << vid << std::endl;
    break;
  }
  }
}

void MASS3DPA_ATOMIC::defineHipVariantTunings()
{
  for (VariantID vid : {Base_HIP, RAJA_HIP}) {

    seq_for(gpu_block_sizes_type{}, [&](auto block_size) {

      if (run_params.numValidGPUBlockSize() == 0u ||
          run_params.validGPUBlockSize(block_size)) {

        if (vid == Base_HIP) {

          addVariantTuning<&MASS3DPA_ATOMIC::runHipVariantImpl<block_size, 0>>(
              vid, "block_" + std::to_string(block_size));

          // Multi-element-per-block: G=4 is the sweet spot for hiding the
          // scattered atomic/gather latency of this single-wavefront kernel;
          // G=2 was neutral and is omitted. G=8 kept for reference.
          addVariantTuning<&MASS3DPA_ATOMIC::runHipVariantImpl<block_size, 2>>(
              vid, "mepb4_" + std::to_string(block_size));

          addVariantTuning<&MASS3DPA_ATOMIC::runHipVariantImpl<block_size, 3>>(
              vid, "mepb8_" + std::to_string(block_size));

        }

        if (vid == RAJA_HIP) {

          addVariantTuning<&MASS3DPA_ATOMIC::runHipVariantImpl<block_size, 0>>(
              vid, "block_" + std::to_string(block_size));

        }

      }

    });

  }
}

} // end namespace apps
} // end namespace rajaperf

#endif // RAJA_ENABLE_HIP
