//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "ENERGY.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_HIP)

#include "common/HipDataUtils.hpp"

#include <iostream>

namespace rajaperf
{
namespace apps
{

// Fused body: performs the per-element chain of ENERGY_BODY1..6 entirely in
// registers, writing only the final e_new[i] and q_new[i]. The intermediate
// global stores/loads of e_new and q_new (which round-trip through HBM between
// the 6 separate streaming kernels) are elided. Each FP expression and its
// evaluation order is identical to the unfused bodies, so results are
// bit-identical; this is a pure memory-traffic (bandwidth) optimization.
#define ENERGY_BODY_FUSED                                                      \
  Real_type e_new_l = e_old[i] - 0.5 * delvc[i] *                             \
             (p_old[i] + q_old[i]) + 0.5 * work[i];                           \
                                                                              \
  Real_type q_new_l;                                                          \
  if ( delvc[i] > 0.0 ) {                                                     \
     q_new_l = 0.0 ;                                                          \
  }                                                                           \
  else {                                                                      \
     Real_type vhalf = 1.0 / (1.0 + compHalfStep[i]) ;                        \
     Real_type ssc = ( pbvc[i] * e_new_l                                      \
        + vhalf * vhalf * bvc[i] * pHalfStep[i] ) / rho0 ;                    \
     if ( ssc <= 0.1111111e-36 ) {                                           \
        ssc = 0.3333333e-18 ;                                                 \
     } else {                                                                 \
        ssc = sqrt(ssc) ;                                                     \
     }                                                                        \
     q_new_l = (ssc*ql_old[i] + qq_old[i]) ;                                  \
  }                                                                           \
                                                                              \
  e_new_l = e_new_l + 0.5 * delvc[i]                                          \
             * ( 3.0*(p_old[i] + q_old[i])                                    \
                 - 4.0*(pHalfStep[i] + q_new_l)) ;                            \
                                                                              \
  e_new_l += 0.5 * work[i];                                                   \
  if ( fabs(e_new_l) < e_cut ) { e_new_l = 0.0  ; }                           \
  if ( e_new_l  < emin ) { e_new_l = emin ; }                                 \
                                                                              \
  {                                                                           \
    Real_type q_tilde ;                                                       \
    if (delvc[i] > 0.0) {                                                     \
       q_tilde = 0. ;                                                         \
    }                                                                         \
    else {                                                                    \
       Real_type ssc = ( pbvc[i] * e_new_l                                    \
           + vnewc[i] * vnewc[i] * bvc[i] * p_new[i] ) / rho0 ;               \
       if ( ssc <= 0.1111111e-36 ) {                                         \
          ssc = 0.3333333e-18 ;                                               \
       } else {                                                               \
          ssc = sqrt(ssc) ;                                                   \
       }                                                                      \
       q_tilde = (ssc*ql_old[i] + qq_old[i]) ;                               \
    }                                                                         \
    e_new_l = e_new_l - ( 7.0*(p_old[i] + q_old[i])                          \
                           - 8.0*(pHalfStep[i] + q_new_l)                     \
                           + (p_new[i] + q_tilde)) * delvc[i] / 6.0 ;         \
    if ( fabs(e_new_l) < e_cut ) {                                            \
       e_new_l = 0.0  ;                                                       \
    }                                                                         \
    if ( e_new_l  < emin ) {                                                  \
       e_new_l = emin ;                                                       \
    }                                                                         \
  }                                                                           \
                                                                              \
  if ( delvc[i] <= 0.0 ) {                                                    \
     Real_type ssc = ( pbvc[i] * e_new_l                                      \
             + vnewc[i] * vnewc[i] * bvc[i] * p_new[i] ) / rho0 ;             \
     if ( ssc <= 0.1111111e-36 ) {                                           \
        ssc = 0.3333333e-18 ;                                                 \
     } else {                                                                 \
        ssc = sqrt(ssc) ;                                                     \
     }                                                                        \
     q_new_l = (ssc*ql_old[i] + qq_old[i]) ;                                  \
     if (fabs(q_new_l) < q_cut) q_new_l = 0.0 ;                               \
  }                                                                           \
                                                                              \
  e_new[i] = e_new_l;                                                         \
  q_new[i] = q_new_l;

template < size_t block_size >
__launch_bounds__(block_size)
__global__ void energy_fused(Real_ptr e_new, Real_ptr e_old, Real_ptr delvc,
                             Real_ptr p_new, Real_ptr p_old,
                             Real_ptr q_new, Real_ptr q_old, Real_ptr work,
                             Real_ptr compHalfStep, Real_ptr pHalfStep,
                             Real_ptr bvc, Real_ptr pbvc,
                             Real_ptr ql_old, Real_ptr qq_old, Real_ptr vnewc,
                             Real_type rho0, Real_type e_cut, Real_type emin,
                             Real_type q_cut, Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     ENERGY_BODY_FUSED;
   }
}

template < size_t block_size >
__launch_bounds__(block_size)
__global__ void energycalc1(Real_ptr e_new, Real_ptr e_old, Real_ptr delvc,
                            Real_ptr p_old, Real_ptr q_old, Real_ptr work,
                            Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     ENERGY_BODY1;
   }
}

template < size_t block_size >
__launch_bounds__(block_size)
__global__ void energycalc2(Real_ptr delvc, Real_ptr q_new,
                            Real_ptr compHalfStep, Real_ptr pHalfStep,
                            Real_ptr e_new, Real_ptr bvc, Real_ptr pbvc,
                            Real_ptr ql_old, Real_ptr qq_old,
                            Real_type rho0,
                            Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     ENERGY_BODY2;
   }
}

template < size_t block_size >
__launch_bounds__(block_size)
__global__ void energycalc3(Real_ptr e_new, Real_ptr delvc,
                            Real_ptr p_old, Real_ptr q_old,
                            Real_ptr pHalfStep, Real_ptr q_new,
                            Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     ENERGY_BODY3;
   }
}

template < size_t block_size >
__launch_bounds__(block_size)
__global__ void energycalc4(Real_ptr e_new, Real_ptr work,
                            Real_type e_cut, Real_type emin,
                            Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     ENERGY_BODY4;
   }
}

template < size_t block_size >
__launch_bounds__(block_size)
__global__ void energycalc5(Real_ptr delvc,
                            Real_ptr pbvc, Real_ptr e_new, Real_ptr vnewc,
                            Real_ptr bvc, Real_ptr p_new,
                            Real_ptr ql_old, Real_ptr qq_old,
                            Real_ptr p_old, Real_ptr q_old,
                            Real_ptr pHalfStep, Real_ptr q_new,
                            Real_type rho0, Real_type e_cut, Real_type emin,
                            Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     ENERGY_BODY5;
   }
}

template < size_t block_size >
__launch_bounds__(block_size)
__global__ void energycalc6(Real_ptr delvc,
                            Real_ptr pbvc, Real_ptr e_new, Real_ptr vnewc,
                            Real_ptr bvc, Real_ptr p_new,
                            Real_ptr q_new,
                            Real_ptr ql_old, Real_ptr qq_old,
                            Real_type rho0, Real_type q_cut,
                            Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     ENERGY_BODY6;
   }
}


template < size_t block_size, size_t tune_idx >
void ENERGY::runHipVariantImpl(VariantID vid)
{
  setBlockSize(block_size);

  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  auto res{getHipResource()};

  ENERGY_DATA_SETUP;

  if ( vid == Base_HIP ) {

   if constexpr (tune_idx == 1) {

    startTimer();
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend, block_size);
      constexpr size_t shmem = 0;

      RPlaunchHipKernel( (energy_fused<block_size>),
                         grid_size, block_size,
                         shmem, res.get_stream(),
                         e_new, e_old, delvc,
                         p_new, p_old,
                         q_new, q_old, work,
                         compHalfStep, pHalfStep,
                         bvc, pbvc,
                         ql_old, qq_old, vnewc,
                         rho0, e_cut, emin, q_cut,
                         iend );
    }
    stopTimer();

   } else {

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend, block_size);
      constexpr size_t shmem = 0;

      RPlaunchHipKernel( (energycalc1<block_size>),
                         grid_size, block_size,
                         shmem, res.get_stream(),
                         e_new, e_old, delvc,
                         p_old, q_old, work,
                         iend );

      RPlaunchHipKernel( (energycalc2<block_size>),
                         grid_size, block_size,
                         shmem, res.get_stream(),
                         delvc, q_new,
                         compHalfStep, pHalfStep,
                         e_new, bvc, pbvc,
                         ql_old, qq_old,
                         rho0,
                         iend );

      RPlaunchHipKernel( (energycalc3<block_size>),
                         grid_size, block_size,
                         shmem, res.get_stream(),
                         e_new, delvc,
                         p_old, q_old,
                         pHalfStep, q_new,
                         iend );

      RPlaunchHipKernel( (energycalc4<block_size>),
                         grid_size, block_size,
                         shmem, res.get_stream(),
                         e_new, work,
                         e_cut, emin,
                         iend ); 

      RPlaunchHipKernel( (energycalc5<block_size>),
                         grid_size, block_size,
                         shmem, res.get_stream(),
                         delvc,
                         pbvc, e_new, vnewc,
                         bvc, p_new,
                         ql_old, qq_old,
                         p_old, q_old,
                         pHalfStep, q_new,
                         rho0, e_cut, emin,
                         iend );

      RPlaunchHipKernel( (energycalc6<block_size>),
                         grid_size, block_size,
                         shmem, res.get_stream(),
                         delvc,
                         pbvc, e_new, vnewc,
                         bvc, p_new,
                         q_new,
                         ql_old, qq_old,
                         rho0, q_cut,
                         iend );

    }
    stopTimer();

   }

  } else if ( vid == RAJA_HIP ) {

    const bool async = true;

   if constexpr (tune_idx == 1) {

    startTimer();
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RAJA::forall< RAJA::hip_exec<block_size, async> >( res,
        RAJA::RangeSegment(ibegin, iend), [=] __device__ (Index_type i) {
        ENERGY_BODY_FUSED;
      });

    }
    stopTimer();

   } else {

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RAJA::region<RAJA::seq_region>( [=]() {

        RAJA::forall< RAJA::hip_exec<block_size, async> >( res,
          RAJA::RangeSegment(ibegin, iend), [=] __device__ (Index_type i) {
          ENERGY_BODY1;
        });

        RAJA::forall< RAJA::hip_exec<block_size, async> >( res,
          RAJA::RangeSegment(ibegin, iend), [=] __device__ (Index_type i) {
          ENERGY_BODY2;
        });

        RAJA::forall< RAJA::hip_exec<block_size, async> >( res,
          RAJA::RangeSegment(ibegin, iend), [=] __device__ (Index_type i) {
          ENERGY_BODY3;
        });

        RAJA::forall< RAJA::hip_exec<block_size, async> >( res,
          RAJA::RangeSegment(ibegin, iend), [=] __device__ (Index_type i) {
          ENERGY_BODY4;
        });

        RAJA::forall< RAJA::hip_exec<block_size, async> >( res,
          RAJA::RangeSegment(ibegin, iend), [=] __device__ (Index_type i) {
          ENERGY_BODY5;
        });

        RAJA::forall< RAJA::hip_exec<block_size, async> >( res,
          RAJA::RangeSegment(ibegin, iend), [=] __device__ (Index_type i) {
          ENERGY_BODY6;
        });

      });  // end sequential region (for single-source code)

    }
    stopTimer();

   }

  } else {
     getCout() << "\n  ENERGY : Unknown Hip variant id = " << vid << std::endl;
  }
}

void ENERGY::defineHipVariantTunings()
{
  for (VariantID vid : {Base_HIP, RAJA_HIP}) {

    seq_for(gpu_block_sizes_type{}, [&](auto block_size) {

      if (run_params.numValidGPUBlockSize() == 0u ||
          run_params.validGPUBlockSize(block_size)) {

        // tune_idx == 0 : original six separate streaming kernels
        addVariantTuning<&ENERGY::runHipVariantImpl<block_size, 0>>(
            vid, "block_" + std::to_string(block_size));

        // tune_idx == 1 : single fused kernel (bandwidth optimization)
        addVariantTuning<&ENERGY::runHipVariantImpl<block_size, 1>>(
            vid, "fused_block_" + std::to_string(block_size));

      }
    });
  }
}

} // end namespace apps
} // end namespace rajaperf

#endif  // RAJA_ENABLE_HIP
