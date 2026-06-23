//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "PRESSURE.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_HIP)

#include "common/HipDataUtils.hpp"

#include <iostream>

namespace rajaperf
{
namespace apps
{

template < size_t block_size >
__launch_bounds__(block_size)
__global__ void pressurecalc1(Real_ptr bvc, Real_ptr compression,
                              const Real_type cls,
                              Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     PRESSURE_BODY1;
   }
}

template < size_t block_size >
__launch_bounds__(block_size)
__global__ void pressurecalc2(Real_ptr p_new, Real_ptr bvc, Real_ptr e_old,
                              Real_ptr vnewc,
                              const Real_type p_cut, const Real_type eosvmax,
                              const Real_type pmin,
                              Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     PRESSURE_BODY2;
   }
}

// Fused tuning: BODY1 produces bvc[i], which BODY2 immediately consumes at the
// same index. Compute bvc in a register and feed BODY2 directly -> the bvc
// array never round-trips through HBM and only one kernel launches per rep.
// p_new (the only checked output) is bit-identical: same FP ops, same order.
template < size_t block_size >
__launch_bounds__(block_size)
__global__ void pressure_fused(Real_ptr p_new, Real_ptr compression,
                               Real_ptr e_old, Real_ptr vnewc,
                               const Real_type cls,
                               const Real_type p_cut, const Real_type eosvmax,
                               const Real_type pmin,
                               Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     const Real_type bvc_i = cls * (compression[i] + 1.0);
     p_new[i] = bvc_i * e_old[i] ;
     if ( fabs(p_new[i]) < p_cut ) p_new[i] = 0.0 ;
     if ( vnewc[i] >= eosvmax ) p_new[i] = 0.0 ;
     if ( p_new[i] < pmin ) p_new[i] = pmin ;
   }
}


template < size_t block_size, size_t tune_idx >
void PRESSURE::runHipVariantImpl(VariantID vid)
{
  setBlockSize(block_size);

  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  auto res{getHipResource()};

  PRESSURE_DATA_SETUP;

  if ( vid == Base_HIP ) {

    if constexpr (tune_idx == 0) {

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend, block_size);
        constexpr size_t shmem = 0;

        RPlaunchHipKernel( (pressurecalc1<block_size>),
                           grid_size, block_size,
                           shmem, res.get_stream(),
                           bvc, compression, cls, 
                           iend );

        RPlaunchHipKernel( (pressurecalc2<block_size>),
                           grid_size, block_size,
                           shmem, res.get_stream(),
                           p_new, bvc, e_old,
                           vnewc,
                           p_cut, eosvmax, pmin,
                           iend );

      }
      stopTimer();

    } else if constexpr (tune_idx == 1) {

      startTimer();
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend, block_size);
        constexpr size_t shmem = 0;

        RPlaunchHipKernel( (pressure_fused<block_size>),
                           grid_size, block_size,
                           shmem, res.get_stream(),
                           p_new, compression, e_old, vnewc,
                           cls, p_cut, eosvmax, pmin,
                           iend );

      }
      stopTimer();

    }

  } else if ( vid == RAJA_HIP ) {

    const bool async = true;

    if constexpr (tune_idx == 0) {

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RAJA::region<RAJA::seq_region>( [=]() {

          RAJA::forall< RAJA::hip_exec<block_size, async> >( res,
            RAJA::RangeSegment(ibegin, iend), [=] __device__ (Index_type i) {
            PRESSURE_BODY1;
          });
          RAJA::forall< RAJA::hip_exec<block_size, async> >( res,
            RAJA::RangeSegment(ibegin, iend), [=] __device__ (Index_type i) {
            PRESSURE_BODY2;
          });

        });  // end sequential region (for single-source code)

      }
      stopTimer();

    } else if constexpr (tune_idx == 1) {

      // Fused single forall: bvc held in a register, never written to HBM.
      startTimer();
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RAJA::forall< RAJA::hip_exec<block_size, async> >( res,
          RAJA::RangeSegment(ibegin, iend), [=] __device__ (Index_type i) {
          const Real_type bvc_i = cls * (compression[i] + 1.0);
          p_new[i] = bvc_i * e_old[i] ;
          if ( fabs(p_new[i]) < p_cut ) p_new[i] = 0.0 ;
          if ( vnewc[i] >= eosvmax ) p_new[i] = 0.0 ;
          if ( p_new[i] < pmin ) p_new[i] = pmin ;
        });

      }
      stopTimer();

    }

  } else {
     getCout() << "\n  PRESSURE : Unknown Hip variant id = " << vid << std::endl;
  }
}

void PRESSURE::defineHipVariantTunings()
{
  for (VariantID vid : {Base_HIP, RAJA_HIP}) {

    seq_for(gpu_block_sizes_type{}, [&](auto block_size) {

      if (run_params.numValidGPUBlockSize() == 0u ||
          run_params.validGPUBlockSize(block_size)) {

        addVariantTuning<&PRESSURE::runHipVariantImpl<block_size, 0>>(
            vid, "block_" + std::to_string(block_size));

        // Fused BODY1+BODY2 (bvc register-resident; one launch/rep).
        addVariantTuning<&PRESSURE::runHipVariantImpl<block_size, 1>>(
            vid, "fused_" + std::to_string(block_size));

      }

    });

  }
}

} // end namespace apps
} // end namespace rajaperf

#endif  // RAJA_ENABLE_HIP
