//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "INTSC_HEXRECT.hpp"

#include "RAJA/RAJA.hpp"

#if defined(RAJA_ENABLE_HIP)

#include "common/HipDataUtils.hpp"

#include "AppsData.hpp"

#include <iostream>

namespace rajaperf
{
namespace apps
{

// Octant-grouped work mapping (divergence reduction).
//
// Records are laid out as irec = 8*zone + k, where k in [0,8) is the "octant"
// (which of the 8 target zones a donor zone overlaps).  The 8 octants have
// different facet-clip topology, so the default linear mapping (irec = i) packs
// all 8 octants into every wavefront -> maximal branch divergence.  This remap
// makes each wavefront process a single octant.  It is a bijection over
// [0, nrecords) (nrecords is a multiple of 8), so the output is bit-identical;
// only the work-to-thread assignment changes.
RAJA_DEVICE RAJA_INLINE Index_type intsc_octant_remap( Index_type i,
                                                       Index_type nrecords )
{
  Index_type nz   = nrecords >> 3 ;   // nrecords / 8 (= ndzones)
  Index_type k    = i / nz ;          // octant, constant across a wavefront
  Index_type zone = i - k*nz ;        // i % nz
  return (zone << 3) + k ;            // zone*8 + k
}

template < Size_type block_size, bool octant_order >
__launch_bounds__(block_size,3)
__global__ void intsc_hexrect_hip
    ( Real_ptr xdnode,     // [ndnodes] x coordinates for donor
      Real_ptr ydnode,     // [ndnodes] y coordinates for donor
      Real_ptr zdnode,     // [ndnodes] z coordinates for donor
      Int_ptr znlist,      // [donor zones][8] donor zone node list
      Char_ptr ncord_gpu,     //  target dimensions and coordinates
      Int_ptr intsc_d,   // [nrecords] donor zones to intersect
      Int_ptr intsc_t,   // [nrecords] target zones to intersect
      Index_type const nrecords,  // Number of threads (one thread per record)
      Real_ptr records )  // output volumes, moments
{
  Index_type blksize = block_size ;  // blocksize = 64  must <= nth_per_isc
  Index_type blk     = blockIdx.x ;
  Index_type i       = blk*blksize + threadIdx.x ;   // which thread with offset

  Index_type irec ;
  if constexpr ( octant_order ) {
    irec = ( i < nrecords ) ? intsc_octant_remap( i, nrecords )
                            : nrecords ;   // out-of-range guarded in body
  } else {
    irec = i ;
  }

  __shared__ Real_type xd_work[ (3 * max_polygon_pts+1) * block_size ] ;

  // polygons (an odd number of doubles per thread to reduce bank conflicts)
  Real_ptr my_qx = xd_work + (3 * max_polygon_pts+1) * threadIdx.x ;

  INTSC_HEXRECT_BODY ;
}



template < Size_type block_size, size_t tune_idx >
void INTSC_HEXRECT::runHipVariantImpl(VariantID vid)
{
  // tune_idx == 0 : default linear work mapping (irec = i)
  // tune_idx == 1 : octant-grouped work mapping (divergence reduction)
  constexpr bool octant = ( tune_idx == 1 );

  const Index_type run_reps = getRunReps();
  const Index_type ibegin   = 0 ;
  const Index_type iend     = m_nrecords ;

  auto res{getHipResource()};

  INTSC_HEXRECT_DATA_SETUP;

  //  Insert a warmup call to the kernel in order to remove the
  //  time of initialization that affects the first call to the kernel.
  //
  Bool_type const do_warmup = true ;
  if ( do_warmup ) {
    const Size_type grid_size = RAJA_DIVIDE_CEILING_INT(iend, block_size);
    constexpr Size_type shmem = 0;

    RPlaunchHipKernel( (intsc_hexrect_hip<block_size, octant>),
                       grid_size, block_size,
                       shmem, res.get_stream(),
                       m_xdnode, m_ydnode, m_zdnode, m_znlist,
                       m_ncord, m_intsc_d, m_intsc_t,
                       m_nrecords, m_records ) ;
  }

  if ( vid == Base_HIP ) {

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      const Size_type grid_size = RAJA_DIVIDE_CEILING_INT(iend, block_size);
      constexpr Size_type shmem = 0;

      RPlaunchHipKernel( (intsc_hexrect_hip<block_size, octant>),
                         grid_size, block_size,
                         shmem, res.get_stream(),
                         m_xdnode, m_ydnode, m_zdnode, m_znlist,
                         m_ncord, m_intsc_d, m_intsc_t,
                         m_nrecords, m_records ) ;
    }
    stopTimer();

  } else if ( vid == Lambda_HIP ) {

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      const Size_type grid_size = RAJA_DIVIDE_CEILING_INT(iend, block_size);

      auto intsc_hexrect_lambda = [=] __device__ ( Index_type i ) {

          Index_type irec    = octant ? intsc_octant_remap( i, nrecords ) : i ;
          Index_type thridx  = i % block_size ;

          __shared__ Real_type xd_work[(3 * max_polygon_pts+1) * block_size] ;

          Real_ptr my_qx = xd_work + (3 * max_polygon_pts+1) * thridx ;

          INTSC_HEXRECT_BODY;
      } ;

      constexpr Size_type shmem = 0;

      RPlaunchHipKernel( (lambda_hip_forall<block_size,
                          decltype(intsc_hexrect_lambda)>),
                         grid_size, block_size,
                         shmem, res.get_stream(),
                         ibegin, iend,
                         intsc_hexrect_lambda );

    }
    stopTimer();

  } else if ( vid == RAJA_HIP ) {

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      RAJA::forall< RAJA::hip_exec<block_size, true /*async*/> >( res,
        RAJA::RangeSegment(ibegin, iend), [=] __device__ (Index_type i)
          {
            Index_type irec    = octant ? intsc_octant_remap( i, nrecords ) : i ;
            Index_type thridx  = i % block_size ;

            __shared__ Real_type xd_work[(3 * max_polygon_pts+1) * block_size];

            Real_ptr my_qx = xd_work + (3 * max_polygon_pts+1) * thridx ;

            INTSC_HEXRECT_BODY;
          }
      ) ;
    }
    stopTimer();

  } else {
     getCout() << "\n  INTSC_HEXRECT : Unknown Hip variant id = " << vid << std::endl;
  }
}

void INTSC_HEXRECT::defineHipVariantTunings()
{
  for (VariantID vid : {Base_HIP, Lambda_HIP, RAJA_HIP}) {

    seq_for(gpu_block_sizes_type{}, [&](auto block_size) {

      if (run_params.numValidGPUBlockSize() == 0u ||
          run_params.validGPUBlockSize(block_size)) {

        // tune_idx == 0 : original linear work mapping
        addVariantTuning<&INTSC_HEXRECT::runHipVariantImpl<block_size, 0>>(
            vid, "block_" + std::to_string(block_size));

        // tune_idx == 1 : octant-grouped work mapping (divergence reduction)
        addVariantTuning<&INTSC_HEXRECT::runHipVariantImpl<block_size, 1>>(
            vid, "octant_block_" + std::to_string(block_size));

      }
    });
  }
}

} // end namespace apps
} // end namespace rajaperf

#endif  // RAJA_ENABLE_HIP
