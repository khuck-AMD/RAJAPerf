//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "NODAL_ACCUMULATION_3D.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_HIP)

#include "common/HipDataUtils.hpp"

#include "AppsData.hpp"

#include <iostream>

namespace rajaperf
{
namespace apps
{

template < size_t block_size >
__launch_bounds__(block_size)
__global__ void nodal_accumulation_3d(Real_ptr vol,
                      Real_ptr x0, Real_ptr x1,
                      Real_ptr x2, Real_ptr x3,
                      Real_ptr x4, Real_ptr x5,
                      Real_ptr x6, Real_ptr x7,
                      Index_ptr real_zones,
                      Index_type ibegin, Index_type iend)
{
   Index_type ii = blockIdx.x * blockDim.x + threadIdx.x;
   Index_type i = ii + ibegin;
   if (i < iend) {
     NODAL_ACCUMULATION_3D_BODY_INDEX;
     NODAL_ACCUMULATION_3D_BODY(RAJAPERF_ATOMIC_ADD_HIP);
   }
}

// Gather tuning: iterate over real nodes and pull each node's value from the
// (<=8) surrounding real zones (selected by mask), so the write to x is unique
// per thread -> no atomics, deterministic/bit-exact result.
template < size_t block_size >
__launch_bounds__(block_size)
__global__ void nodal_accumulation_3d_gather(Real_ptr x, Real_ptr vol,
                      Real_ptr mask, Index_ptr real_nodes,
                      Index_type jp, Index_type kp,
                      Index_type n_real_nodes)
{
   Index_type ii = blockIdx.x * blockDim.x + threadIdx.x;
   if (ii < n_real_nodes) {
     const Index_type n = real_nodes[ii];
     const Real_type s = mask[n]            * vol[n]
                       + mask[n-1]          * vol[n-1]
                       + mask[n-jp]         * vol[n-jp]
                       + mask[n-jp-1]       * vol[n-jp-1]
                       + mask[n-kp]         * vol[n-kp]
                       + mask[n-kp-1]       * vol[n-kp-1]
                       + mask[n-jp-kp]      * vol[n-jp-kp]
                       + mask[n-jp-kp-1]    * vol[n-jp-kp-1];
     // Accumulate (not overwrite): the suite re-runs the kernel run_reps times
     // without resetting x, so each node must add its contribution every rep to
     // match the atomic baseline. Each thread owns a unique node -> race-free.
     x[n] += 0.125 * s;
   }
}


template < size_t block_size, size_t tune_idx >
void NODAL_ACCUMULATION_3D::runHipVariantImpl(VariantID vid)
{
  setBlockSize(block_size);

  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = m_domain->n_real_zones;

  auto res{getHipResource()};

  NODAL_ACCUMULATION_3D_DATA_SETUP;

  if ( vid == Base_HIP ) {

    if constexpr (tune_idx == 0) {

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend, block_size);
        constexpr size_t shmem = 0;

        RPlaunchHipKernel( (nodal_accumulation_3d<block_size>),
                           grid_size, block_size,
                           shmem, res.get_stream(),
                           vol,
                           x0, x1, x2, x3, x4, x5, x6, x7,
                           real_zones,
                           ibegin, iend );

      }
      stopTimer();

    } else if constexpr (tune_idx == 1) {

      // Atomic-free node-centric gather.
      Real_ptr mask = m_real_zone_mask;
      Index_ptr real_nodes = m_real_nodes;
      const Index_type jp = m_domain->jp;
      const Index_type kp = m_domain->kp;
      const Index_type n_real_nodes = m_domain->n_real_nodes;

      startTimer();
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        const size_t grid_size = RAJA_DIVIDE_CEILING_INT(n_real_nodes, block_size);
        constexpr size_t shmem = 0;

        RPlaunchHipKernel( (nodal_accumulation_3d_gather<block_size>),
                           grid_size, block_size,
                           shmem, res.get_stream(),
                           x, vol, mask, real_nodes,
                           jp, kp, n_real_nodes );

      }
      stopTimer();

    }

  } else if ( vid == RAJA_HIP ) {

    if constexpr (tune_idx == 0) {

      RAJA::TypedListSegment<Index_type> zones(real_zones, iend,
                                               res, RAJA::Unowned);

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RAJA::forall< RAJA::hip_exec<block_size, true /*async*/> >( res,
          zones, [=] __device__ (Index_type i) {
            NODAL_ACCUMULATION_3D_BODY(RAJAPERF_ATOMIC_ADD_RAJA_HIP);
        });

      }
      stopTimer();

    } else if constexpr (tune_idx == 1) {

      // Atomic-free node-centric gather, expressed through RAJA::forall over
      // the real-node range. Each node owns its write -> no atomics needed.
      Real_ptr xx = x;
      Real_ptr vvol = vol;
      Real_ptr mask = m_real_zone_mask;
      Index_ptr real_nodes = m_real_nodes;
      const Index_type jp = m_domain->jp;
      const Index_type kp = m_domain->kp;
      const Index_type n_real_nodes = m_domain->n_real_nodes;

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RAJA::forall< RAJA::hip_exec<block_size, true /*async*/> >( res,
          RAJA::RangeSegment(0, n_real_nodes), [=] __device__ (Index_type ii) {
            const Index_type n = real_nodes[ii];
            const Real_type s = mask[n]          * vvol[n]
                              + mask[n-1]         * vvol[n-1]
                              + mask[n-jp]        * vvol[n-jp]
                              + mask[n-jp-1]      * vvol[n-jp-1]
                              + mask[n-kp]        * vvol[n-kp]
                              + mask[n-kp-1]      * vvol[n-kp-1]
                              + mask[n-jp-kp]     * vvol[n-jp-kp]
                              + mask[n-jp-kp-1]   * vvol[n-jp-kp-1];
            xx[n] += 0.125 * s;
        });

      }
      stopTimer();

    }

  } else {
     getCout() << "\n  NODAL_ACCUMULATION_3D : Unknown Hip variant id = " << vid << std::endl;
  }
}

void NODAL_ACCUMULATION_3D::defineHipVariantTunings()
{
  for (VariantID vid : {Base_HIP, RAJA_HIP}) {

    seq_for(gpu_block_sizes_type{}, [&](auto block_size) {

      if (run_params.numValidGPUBlockSize() == 0u ||
          run_params.validGPUBlockSize(block_size)) {

        if (vid == Base_HIP) {

          addVariantTuning<&NODAL_ACCUMULATION_3D::runHipVariantImpl<block_size, 0>>(
              vid, "block_" + std::to_string(block_size));

          // Atomic-free node-centric gather (deterministic, bit-exact).
          addVariantTuning<&NODAL_ACCUMULATION_3D::runHipVariantImpl<block_size, 1>>(
              vid, "gather_" + std::to_string(block_size));

        }

        if (vid == RAJA_HIP) {

          addVariantTuning<&NODAL_ACCUMULATION_3D::runHipVariantImpl<block_size, 0>>(
              vid, "block_" + std::to_string(block_size));

          // Atomic-free node-centric gather (deterministic, bit-exact).
          addVariantTuning<&NODAL_ACCUMULATION_3D::runHipVariantImpl<block_size, 1>>(
              vid, "gather_" + std::to_string(block_size));

        }

      }

    });

  }
}

} // end namespace apps
} // end namespace rajaperf

#endif  // RAJA_ENABLE_HIP
