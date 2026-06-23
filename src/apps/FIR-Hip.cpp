//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "FIR.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_HIP)

#include "common/HipDataUtils.hpp"

#include <algorithm>
#include <iostream>

namespace rajaperf
{
namespace apps
{

#define USE_HIP_CONSTANT_MEMORY
// #undef USE_HIP_CONSTANT_MEMORY

#if defined(USE_HIP_CONSTANT_MEMORY)

__constant__ Real_type coeff[FIR_COEFFLEN];

#define FIR_DATA_SETUP_HIP \
  CAMP_HIP_API_INVOKE_AND_CHECK( \
      hipMemcpyToSymbolAsync, HIP_SYMBOL(coeff), \
      coeff_array, FIR_COEFFLEN * sizeof(Real_type), \
      0, hipMemcpyHostToDevice, res.get_stream() );


#define FIR_DATA_TEARDOWN_HIP

template < size_t block_size >
__launch_bounds__(block_size)
__global__ void fir(Real_ptr out, Real_ptr in,
                    const Index_type coefflen,
                    Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     FIR_BODY;
   }
}

// Register-strip tuning: each thread produces STRIP consecutive outputs and
// loads the shared input window once into registers, cutting per-output global
// loads from 16*STRIP to (15+STRIP). FIR is L1-load-throughput bound (the
// 16-tap window is L1-cached, so DRAM traffic ~2N but L1 traffic ~16x), so
// fewer redundant loads is the lever. coeff[] is in __constant__ memory.
// Bit-identical: each output's sum uses the same coeff*in terms in the same
// order; only the load source (register vs L1) differs.
template < size_t block_size, Index_type STRIP >
__launch_bounds__(block_size)
__global__ void fir_strip(Real_ptr out, Real_ptr in,
                          const Index_type coefflen,
                          Index_type iend)
{
   const Index_type i0 = (blockIdx.x * block_size + threadIdx.x) * STRIP;
   if (i0 >= iend) return;

   // in[] is allocated with length iend + FIR_COEFFLEN - 1; guard the tail strip
   // so the shared window load never runs past the end of the array.
   const Index_type in_len = iend + FIR_COEFFLEN - 1;
   Real_type win[STRIP + FIR_COEFFLEN - 1];
#pragma unroll
   for (Index_type k = 0; k < STRIP + FIR_COEFFLEN - 1; ++k) {
     const Index_type idx = i0 + k;
     win[k] = (idx < in_len) ? in[idx] : Real_type(0.0);
   }
#pragma unroll
   for (Index_type s = 0; s < STRIP; ++s) {
     const Index_type i = i0 + s;
     if (i < iend) {
       Real_type sum = 0.0;
#pragma unroll
       for (Index_type j = 0; j < FIR_COEFFLEN; ++j) {
         sum += coeff[j] * win[s + j];
       }
       out[i] = sum;
     }
   }
}

#else  // use global memry for coefficients

#define FIR_DATA_SETUP_HIP \
  Real_ptr coeff; \
  \
  Real_ptr tcoeff = &coeff_array[0]; \
  allocData(DataSpace::HipDevice, coeff, FIR_COEFFLEN); \
  copyData(DataSpace::HipDevice, coeff, DataSpace::Host, tcoeff, FIR_COEFFLEN);


#define FIR_DATA_TEARDOWN_HIP \
  deallocData(DataSpace::HipDevice, coeff);

template < size_t block_size >
__launch_bounds__(block_size)
__global__ void fir(Real_ptr out, Real_ptr in,
                    Real_ptr coeff,
                    const Index_type coefflen,
                    Index_type iend)
{
   Index_type i = blockIdx.x * block_size + threadIdx.x;
   if (i < iend) {
     FIR_BODY;
   }
}

#endif


template < size_t block_size, size_t tune_idx >
void FIR::runHipVariantImpl(VariantID vid)
{
  setBlockSize(block_size);

  const Index_type run_reps = getRunReps();
  const Index_type ibegin = 0;
  const Index_type iend = getActualProblemSize();

  auto res{getHipResource()};

  FIR_DATA_SETUP;

  if ( vid == Base_HIP ) {

    FIR_COEFF;

    FIR_DATA_SETUP_HIP;

    if constexpr (tune_idx == 0) {

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend, block_size);
        constexpr size_t shmem = 0;

#if defined(USE_HIP_CONSTANT_MEMORY)
        RPlaunchHipKernel( (fir<block_size>),
                           grid_size, block_size,
                           shmem, res.get_stream(),
                           out, in,
                           coefflen,
                           iend ); 
#else
        RPlaunchHipKernel( (fir<block_size>),
                           grid_size, block_size,
                           shmem, res.get_stream(),
                           out, in,
                           coeff,
                           coefflen,
                           iend ); 
#endif

      }
      stopTimer();

    }
#if defined(USE_HIP_CONSTANT_MEMORY)
    else if constexpr (tune_idx == 1 || tune_idx == 2) {

      constexpr Index_type STRIP = (tune_idx == 1) ? 2 : 4;

      startTimer();
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        const size_t grid_size =
            RAJA_DIVIDE_CEILING_INT(iend, block_size * STRIP);
        constexpr size_t shmem = 0;

        RPlaunchHipKernel( (fir_strip<block_size, STRIP>),
                           grid_size, block_size,
                           shmem, res.get_stream(),
                           out, in,
                           coefflen,
                           iend );

      }
      stopTimer();

    }
#endif

    FIR_DATA_TEARDOWN_HIP;

  } else if ( vid == RAJA_HIP ) {

    FIR_COEFF;

    FIR_DATA_SETUP_HIP;

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

       RAJA::forall< RAJA::hip_exec<block_size, true /*async*/> >( res,
         RAJA::RangeSegment(ibegin, iend), [=] __device__ (Index_type i) {
         FIR_BODY;
       });

    }
    stopTimer();

    FIR_DATA_TEARDOWN_HIP;

  } else {
     getCout() << "\n  FIR : Unknown Hip variant id = " << vid << std::endl;
  }
}

void FIR::defineHipVariantTunings()
{
  for (VariantID vid : {Base_HIP, RAJA_HIP}) {

    seq_for(gpu_block_sizes_type{}, [&](auto block_size) {

      if (run_params.numValidGPUBlockSize() == 0u ||
          run_params.validGPUBlockSize(block_size)) {

        addVariantTuning<&FIR::runHipVariantImpl<block_size, 0>>(
            vid, "block_" + std::to_string(block_size));

#if defined(USE_HIP_CONSTANT_MEMORY)
        if (vid == Base_HIP) {
          // Register-strip window reuse (cuts L1 loads); Base/HIP only.
          addVariantTuning<&FIR::runHipVariantImpl<block_size, 1>>(
              vid, "strip2_" + std::to_string(block_size));
          addVariantTuning<&FIR::runHipVariantImpl<block_size, 2>>(
              vid, "strip4_" + std::to_string(block_size));
        }
#endif

      }

    });

  }
}

} // end namespace apps
} // end namespace rajaperf

#endif  // RAJA_ENABLE_HIP
