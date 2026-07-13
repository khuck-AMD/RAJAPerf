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
#include <string>

namespace rajaperf
{
namespace apps
{

//
//  Data-derived divergence-sort support (general, no mesh-structure assumption)
//  ---------------------------------------------------------------------------
//  The dominant per-record divergence in INTSC_HEXRECT is the number of facets
//  that must be clipped (the trip count of the clip loop in intsc24_hex).  That
//  count is produced at runtime, per record, by intsc24_hex_filter as
//  popcount(clip).  Grouping records with the same clip count into the same
//  wavefronts makes the dominant loop uniform across each wavefront and reduces
//  branch divergence.  Because every record's output lands in record[4*irec],
//  any permutation of the work is bit-for-bit identical; the reorder is purely
//  a scheduling change.  Unlike the reverted octant remap, the key here is read
//  from actual geometry, so it generalizes to arbitrary donor meshes.
//

//  Compute the per-record divergence key = popcount(clip) in [0,24].
__device__ RAJA_INLINE
Int_type intsc_hexrect_clip_count
    ( Index_type irec,
      Real_ptr xdnode, Real_ptr ydnode, Real_ptr zdnode,
      Int_ptr znlist, Char_ptr ncord_gpu,
      Int_ptr intsc_d, Int_ptr intsc_t )
{
  Real_type xd[24] ;
  Real_ptr yd = xd + 8 ;
  Real_ptr zd = yd + 8 ;
  {
    Int_type dzone = intsc_d[irec] ;
    for ( Index_type j=0 ; j<8 ; j++) {
      Int_type node = znlist[ 8*dzone + j ] ;
      xd[j] = xdnode[node] ;
      yd[j] = ydnode[node] ;
      zd[j] = zdnode[node] ;
    }
  }

  Real_const_ptr zplane, yplane, xplane ;
  Int_type jz, jy, jx ;
  {
    auto plane = reinterpret_cast<typename INTSC_HEXRECT::Plane*>(ncord_gpu) ;
    zplane = plane->planes[0] ;
    yplane = plane->planes[1] ;
    xplane = plane->planes[2] ;
    Int_type const nyzones = plane->ncord[1] ;
    Int_type const nxzones = plane->ncord[2] ;
    Int_type tz = intsc_t[irec] ;
    jz = tz / ( nxzones * nyzones ) ;
    jy = ( tz / nxzones ) % nyzones ;
    jx = tz % nxzones ;
  }

  Int_type inside, abovez, clip ;
  intsc24_hex_filter
      ( xd, yd, zd,
        xplane[jx], xplane[jx+1], yplane[jy], yplane[jy+1],
        zplane[jz], zplane[jz+1],
        inside, abovez, clip ) ;

  Int_type nclip = 0 ;
  for ( Index_type bit = 0 ; bit < 24 ; ++bit ) {
    if ( 0 != ( clip & (1<<bit) ) ) { ++nclip ; }
  }
  return nclip ;
}

//  Zero a small integer buffer (used for the histogram bins).
template < Size_type block_size >
__global__ void intsc_hexrect_zero( Int_ptr buf, Index_type n )
{
  Index_type i = blockIdx.x*block_size + threadIdx.x ;
  if ( i < n ) { buf[i] = 0 ; }
}

//  Per-record classify pre-pass: compute key[i] = popcount(clip) and build a
//  histogram of the keys via atomics.
template < Size_type block_size >
__global__ void intsc_hexrect_classify
    ( Real_ptr xdnode, Real_ptr ydnode, Real_ptr zdnode,
      Int_ptr znlist, Char_ptr ncord_gpu,
      Int_ptr intsc_d, Int_ptr intsc_t,
      Index_type const nrecords,
      Int_ptr key, Int_ptr cnt )
{
  Index_type i = blockIdx.x*block_size + threadIdx.x ;
  if ( i < nrecords ) {
    Int_type nclip = intsc_hexrect_clip_count
        ( i, xdnode, ydnode, zdnode, znlist, ncord_gpu, intsc_d, intsc_t ) ;
    key[i] = nclip ;
    atomicAdd( &cnt[nclip], (Int_type)1 ) ;
  }
}

//  Exclusive prefix sum over the (tiny) histogram to get bucket offsets.
//  nclip_nbins is small (25) so a single thread is plenty.
__global__ void intsc_hexrect_scan( Int_ptr cnt, Int_ptr off, Int_type nbins )
{
  if ( blockIdx.x == 0 && threadIdx.x == 0 ) {
    Int_type acc = 0 ;
    for ( Int_type k = 0 ; k < nbins ; ++k ) {
      off[k] = acc ;
      acc += cnt[k] ;
    }
  }
}

//  Scatter record indices into the permutation array, ordered by key.
template < Size_type block_size >
__global__ void intsc_hexrect_scatter
    ( Int_ptr key, Int_ptr off,
      Index_type const nrecords, Int_ptr order )
{
  Index_type i = blockIdx.x*block_size + threadIdx.x ;
  if ( i < nrecords ) {
    Int_type pos = atomicAdd( &off[ key[i] ], (Int_type)1 ) ;
    order[pos] = i ;
  }
}

//  Launch the full counting sort (zero histogram, classify, scan, scatter)
//  producing the permutation `order` that sorts records by clip count.
template < Size_type block_size >
void intsc_hexrect_build_order
    ( camp::resources::Hip res,
      Real_ptr xdnode, Real_ptr ydnode, Real_ptr zdnode,
      Int_ptr znlist, Char_ptr ncord_gpu,
      Int_ptr intsc_d, Int_ptr intsc_t,
      Index_type const nrecords,
      Int_ptr key, Int_ptr cnt, Int_ptr off, Int_ptr order )
{
  const Size_type grid_size = RAJA_DIVIDE_CEILING_INT(nrecords, block_size);
  const Size_type grid_bins =
      RAJA_DIVIDE_CEILING_INT((Size_type)nclip_nbins, block_size);
  constexpr Size_type shmem = 0;

  RPlaunchHipKernel( (intsc_hexrect_zero<block_size>),
                     grid_bins, block_size, shmem, res.get_stream(),
                     cnt, (Index_type)nclip_nbins ) ;

  RPlaunchHipKernel( (intsc_hexrect_classify<block_size>),
                     grid_size, block_size, shmem, res.get_stream(),
                     xdnode, ydnode, zdnode, znlist, ncord_gpu,
                     intsc_d, intsc_t, nrecords, key, cnt ) ;

  RPlaunchHipKernel( (intsc_hexrect_scan),
                     (Size_type)1, (Size_type)1, shmem, res.get_stream(),
                     cnt, off, (Int_type)nclip_nbins ) ;

  RPlaunchHipKernel( (intsc_hexrect_scatter<block_size>),
                     grid_size, block_size, shmem, res.get_stream(),
                     key, off, nrecords, order ) ;
}


template < Size_type block_size, bool sorted >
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
      Real_ptr records,  // output volumes, moments
      Int_ptr order )    // [nrecords] permutation (sorted variant only)
{
  Index_type blksize = block_size ;  // blocksize = 64  must <= nth_per_isc
  Index_type blk     = blockIdx.x ;
  Index_type i       = blk*blksize + threadIdx.x ;   // which thread with offset

  //  Baseline maps thread i directly to record i.  The sorted variant reads
  //  the divergence-ordered permutation so that wavefronts contain records of
  //  similar clip count.  Output still lands in record[4*irec], so the result
  //  is bit-for-bit identical to the baseline.
  Index_type irec = sorted ? ( ( i < nrecords ) ? order[i] : nrecords ) : i ;

  __shared__ Real_type xd_work[ (3 * max_polygon_pts+1) * block_size ] ;

  // polygons (an odd number of doubles per thread to reduce bank conflicts)
  Real_ptr my_qx = xd_work + (3 * max_polygon_pts+1) * threadIdx.x ;

  INTSC_HEXRECT_BODY ;
}



template < Size_type block_size, size_t tune_idx >
void INTSC_HEXRECT::runHipVariantImpl(VariantID vid)
{
  const Index_type run_reps = getRunReps();
  const Index_type ibegin   = 0 ;
  const Index_type iend     = m_nrecords ;

  //  tune_idx 0 : "block_"        baseline linear mapping (irec = i)
  //  tune_idx 1 : "sorted_block_" data-derived divergence sort, order built
  //               once (amortized accounting: setup reused across invocations)
  //  tune_idx 2 : "sortlive_block_" same sort rebuilt every invocation
  //               (per-invocation accounting: classify+sort timed with kernel)
  constexpr bool sorted = ( tune_idx >= 1 ) ;
  constexpr bool live   = ( tune_idx == 2 ) ;

  auto res{getHipResource()};

  INTSC_HEXRECT_DATA_SETUP;

  Int_ptr d_order = nullptr ;
  Int_ptr d_key   = nullptr ;
  Int_ptr d_cnt   = nullptr ;
  Int_ptr d_off   = nullptr ;

  if constexpr ( sorted ) {
    //  Scratch buffers for the counting sort.  Allocated outside the timed
    //  region; tiny relative to the record arrays.
    allocAndInitDataConst( d_order, m_nrecords, (Int_type)0, vid ) ;
    allocAndInitDataConst( d_key,   m_nrecords, (Int_type)0, vid ) ;
    allocAndInitDataConst( d_cnt, (Index_type)nclip_nbins, (Int_type)0, vid ) ;
    allocAndInitDataConst( d_off, (Index_type)nclip_nbins, (Int_type)0, vid ) ;

    //  Build the permutation once so warmup (and the amortized tuning) is
    //  correct.  The live tuning rebuilds it inside the timed loop.
    intsc_hexrect_build_order<block_size>
        ( res, xdnode, ydnode, zdnode, znlist, ncord_gpu,
          intsc_d, intsc_t, m_nrecords, d_key, d_cnt, d_off, d_order ) ;
  }

  //  Insert a warmup call to the kernel in order to remove the
  //  time of initialization that affects the first call to the kernel.
  //
  Bool_type const do_warmup = true ;
  if ( do_warmup ) {
    const Size_type grid_size = RAJA_DIVIDE_CEILING_INT(iend, block_size);
    constexpr Size_type shmem = 0;

    RPlaunchHipKernel( (intsc_hexrect_hip<block_size,sorted>),
                       grid_size, block_size,
                       shmem, res.get_stream(),
                       m_xdnode, m_ydnode, m_zdnode, m_znlist,
                       m_ncord, m_intsc_d, m_intsc_t,
                       m_nrecords, m_records, d_order ) ;
  }

  if ( vid == Base_HIP ) {

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      const Size_type grid_size = RAJA_DIVIDE_CEILING_INT(iend, block_size);
      constexpr Size_type shmem = 0;

      if constexpr ( live ) {
        intsc_hexrect_build_order<block_size>
            ( res, xdnode, ydnode, zdnode, znlist, ncord_gpu,
              intsc_d, intsc_t, m_nrecords, d_key, d_cnt, d_off, d_order ) ;
      }

      RPlaunchHipKernel( (intsc_hexrect_hip<block_size,sorted>),
                         grid_size, block_size,
                         shmem, res.get_stream(),
                         m_xdnode, m_ydnode, m_zdnode, m_znlist,
                         m_ncord, m_intsc_d, m_intsc_t,
                         m_nrecords, m_records, d_order ) ;
    }
    stopTimer();

  } else if ( vid == Lambda_HIP ) {

    startTimer();
    // Loop counter increment uses macro to quiet C++20 compiler warning
    for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

      const Size_type grid_size = RAJA_DIVIDE_CEILING_INT(iend, block_size);

      if constexpr ( live ) {
        intsc_hexrect_build_order<block_size>
            ( res, xdnode, ydnode, zdnode, znlist, ncord_gpu,
              intsc_d, intsc_t, m_nrecords, d_key, d_cnt, d_off, d_order ) ;
      }

      Int_ptr order = d_order ;

      auto intsc_hexrect_lambda = [=] __device__ ( Index_type i ) {

          Index_type irec    = sorted ?
              ( ( i < nrecords ) ? order[i] : nrecords ) : i ;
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

      if constexpr ( live ) {
        intsc_hexrect_build_order<block_size>
            ( res, xdnode, ydnode, zdnode, znlist, ncord_gpu,
              intsc_d, intsc_t, m_nrecords, d_key, d_cnt, d_off, d_order ) ;
      }

      Int_ptr order = d_order ;

      RAJA::forall< RAJA::hip_exec<block_size, true /*async*/> >( res,
        RAJA::RangeSegment(ibegin, iend), [=] __device__ (Index_type i)
          {
            Index_type irec    = sorted ?
                ( ( i < nrecords ) ? order[i] : nrecords ) : i ;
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

  if constexpr ( sorted ) {
    deallocData( d_off, vid ) ;
    deallocData( d_cnt, vid ) ;
    deallocData( d_key, vid ) ;
    deallocData( d_order, vid ) ;
  }
}

void INTSC_HEXRECT::defineHipVariantTunings()
{
  for (VariantID vid : {Base_HIP, Lambda_HIP, RAJA_HIP}) {

    seq_for(gpu_block_sizes_type{}, [&](auto block_size) {

      if (run_params.numValidGPUBlockSize() == 0u ||
          run_params.validGPUBlockSize(block_size)) {

        addVariantTuning<&INTSC_HEXRECT::runHipVariantImpl<block_size, 0>>(
            vid, "block_"+std::to_string(block_size));

        addVariantTuning<&INTSC_HEXRECT::runHipVariantImpl<block_size, 1>>(
            vid, "sorted_block_"+std::to_string(block_size));

        addVariantTuning<&INTSC_HEXRECT::runHipVariantImpl<block_size, 2>>(
            vid, "sortlive_block_"+std::to_string(block_size));
      }

    });
  }
}

} // end namespace apps
} // end namespace rajaperf

#endif  // RAJA_ENABLE_HIP
