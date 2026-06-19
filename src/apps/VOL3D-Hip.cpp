//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other 
// RAJA Project Developers. See top-level LICENSE and COPYRIGHT
// files for dates and other details. No copyright assignment is required
// to contribute to RAJA Performance Suite.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "VOL3D.hpp"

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
__global__ void vol3d(Real_ptr vol,
                      const Real_ptr x0, const Real_ptr x1,
                      const Real_ptr x2, const Real_ptr x3,
                      const Real_ptr x4, const Real_ptr x5,
                      const Real_ptr x6, const Real_ptr x7,
                      const Real_ptr y0, const Real_ptr y1,
                      const Real_ptr y2, const Real_ptr y3,
                      const Real_ptr y4, const Real_ptr y5,
                      const Real_ptr y6, const Real_ptr y7,
                      const Real_ptr z0, const Real_ptr z1,
                      const Real_ptr z2, const Real_ptr z3,
                      const Real_ptr z4, const Real_ptr z5,
                      const Real_ptr z6, const Real_ptr z7,
                      const Real_type vnormq,
                      Index_type ibegin, Index_type iend)
{
   Index_type ii = blockIdx.x * block_size + threadIdx.x;
   Index_type i = ii + ibegin;
   if (i < iend) {
     VOL3D_BODY;
   }
}

// Scalar hex-volume kernel body shared by the reuse tunings. Node coordinates
// are passed by value (8 corner nodes, ordered as the NDPTRSET offsets
// {0,1,jp,jp+1,kp,kp+1,jp+kp,jp+kp+1}). Produces the identical result to
// VOL3D_BODY.
__device__ __forceinline__ Real_type vol3d_hex(
    Real_type X0, Real_type X1, Real_type X2, Real_type X3,
    Real_type X4, Real_type X5, Real_type X6, Real_type X7,
    Real_type Y0, Real_type Y1, Real_type Y2, Real_type Y3,
    Real_type Y4, Real_type Y5, Real_type Y6, Real_type Y7,
    Real_type Z0, Real_type Z1, Real_type Z2, Real_type Z3,
    Real_type Z4, Real_type Z5, Real_type Z6, Real_type Z7,
    Real_type vnormq)
{
  Real_type x71 = X7 - X1, x72 = X7 - X2, x74 = X7 - X4;
  Real_type x30 = X3 - X0, x50 = X5 - X0, x60 = X6 - X0;
  Real_type y71 = Y7 - Y1, y72 = Y7 - Y2, y74 = Y7 - Y4;
  Real_type y30 = Y3 - Y0, y50 = Y5 - Y0, y60 = Y6 - Y0;
  Real_type z71 = Z7 - Z1, z72 = Z7 - Z2, z74 = Z7 - Z4;
  Real_type z30 = Z3 - Z0, z50 = Z5 - Z0, z60 = Z6 - Z0;

  Real_type vol;
  Real_type xps = x71 + x60, yps = y71 + y60, zps = z71 + z60;
  Real_type cyz = y72 * z30 - z72 * y30;
  Real_type czx = z72 * x30 - x72 * z30;
  Real_type cxy = x72 * y30 - y72 * x30;
  vol = xps * cyz + yps * czx + zps * cxy;

  xps = x72 + x50; yps = y72 + y50; zps = z72 + z50;
  cyz = y74 * z60 - z74 * y60;
  czx = z74 * x60 - x74 * z60;
  cxy = x74 * y60 - y74 * x60;
  vol += xps * cyz + yps * czx + zps * cxy;

  xps = x74 + x30; yps = y74 + y30; zps = z74 + z30;
  cyz = y71 * z50 - z71 * y50;
  czx = z71 * x50 - x71 * z50;
  cxy = x71 * y50 - y71 * x50;
  vol += xps * cyz + yps * czx + zps * cxy;

  return vol * vnormq;
}

// Register-strip march: each thread computes STRIP consecutive linear zones
// along i, reusing the "+1" node face of zone i as the "+0" face of zone i+1
// (cuts the 24 coord loads/zone to ~12 after the first). The base pointers x,y,z
// are indexed with the NDPTRSET offsets {0,1,jp,jp+1,kp,kp+1,jp+kp,jp+kp+1};
// node n's "+0 face" = {n, n+jp, n+kp, n+jp+kp}, "+1 face" = those + 1.
template < size_t block_size, int STRIP >
__launch_bounds__(block_size)
__global__ void vol3d_strip(Real_ptr vol,
                      const Real_ptr x, const Real_ptr y, const Real_ptr z,
                      const Index_type jp, const Index_type kp,
                      const Real_type vnormq,
                      Index_type ibegin, Index_type iend)
{
  const Index_type t = blockIdx.x * block_size + threadIdx.x;
  Index_type i = ibegin + t * STRIP;
  if (i >= iend) return;

  const Index_type o2 = jp, o4 = kp, o6 = jp + kp;

  // Leading "+0" face (even corners) of the first zone.
  Real_type fx0 = x[i], fx2 = x[i+o2], fx4 = x[i+o4], fx6 = x[i+o6];
  Real_type fy0 = y[i], fy2 = y[i+o2], fy4 = y[i+o4], fy6 = y[i+o6];
  Real_type fz0 = z[i], fz2 = z[i+o2], fz4 = z[i+o4], fz6 = z[i+o6];

#pragma unroll
  for (int s = 0; s < STRIP; ++s) {
    if (i >= iend) break;
    // Trailing "+1" face (odd corners) at i+1.
    const Index_type i1 = i + 1;
    const Real_type gx1 = x[i1], gx3 = x[i1+o2], gx5 = x[i1+o4], gx7 = x[i1+o6];
    const Real_type gy1 = y[i1], gy3 = y[i1+o2], gy5 = y[i1+o4], gy7 = y[i1+o6];
    const Real_type gz1 = z[i1], gz3 = z[i1+o2], gz5 = z[i1+o4], gz7 = z[i1+o6];

    vol[i] = vol3d_hex(fx0, gx1, fx2, gx3, fx4, gx5, fx6, gx7,
                       fy0, gy1, fy2, gy3, fy4, gy5, fy6, gy7,
                       fz0, gz1, fz2, gz3, fz4, gz5, fz6, gz7,
                       vnormq);

    // The +1 face becomes the next zone's +0 face.
    fx0 = gx1; fx2 = gx3; fx4 = gx5; fx6 = gx7;
    fy0 = gy1; fy2 = gy3; fy4 = gy5; fy6 = gy7;
    fz0 = gz1; fz2 = gz3; fz4 = gz5; fz6 = gz7;
    ++i;
  }
}


template < size_t block_size, size_t tune_idx >
void VOL3D::runHipVariantImpl(VariantID vid)
{
  setBlockSize(block_size);

  const Index_type run_reps = getRunReps();
  const Index_type ibegin = m_domain->fpz;
  const Index_type iend = m_domain->lpz+1;

  auto res{getHipResource()};

  VOL3D_DATA_SETUP;

  if ( vid == Base_HIP ) {

    if constexpr (tune_idx == 0) {

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        const size_t grid_size = RAJA_DIVIDE_CEILING_INT(iend-ibegin, block_size);
        constexpr size_t shmem = 0;

        RPlaunchHipKernel( (vol3d<block_size>),
                           grid_size, block_size,
                           shmem, res.get_stream(),
                           vol,
                           x0, x1, x2, x3, x4, x5, x6, x7,
                           y0, y1, y2, y3, y4, y5, y6, y7,
                           z0, z1, z2, z3, z4, z5, z6, z7,
                           vnormq,
                           ibegin, iend );

      }
      stopTimer();

    } else if constexpr (tune_idx == 1) {

      // tune_idx 1 -> register-strip march of STRIP=2 zones per thread,
      // reusing the shared i-face between the pair (best with large blocks).
      constexpr int STRIP = 2;
      const Index_type jp = m_domain->jp;
      const Index_type kp = m_domain->kp;

      startTimer();
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        const Index_type nstrips = RAJA_DIVIDE_CEILING_INT(iend-ibegin, STRIP);
        const size_t grid_size = RAJA_DIVIDE_CEILING_INT(nstrips, block_size);
        constexpr size_t shmem = 0;

        RPlaunchHipKernel( (vol3d_strip<block_size, STRIP>),
                           grid_size, block_size,
                           shmem, res.get_stream(),
                           vol, x, y, z, jp, kp, vnormq,
                           ibegin, iend );

      }
      stopTimer();
    }

  } else if ( vid == RAJA_HIP ) {

    if constexpr (tune_idx == 0) {

      startTimer();
      // Loop counter increment uses macro to quiet C++20 compiler warning
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RAJA::forall< RAJA::hip_exec<block_size, true /*async*/> >( res,
          RAJA::RangeSegment(ibegin, iend), [=] __device__ (Index_type i) {
          VOL3D_BODY;
        });

      }
      stopTimer();

    } else if constexpr (tune_idx == 1) {

      // Register-strip march expressed through RAJA::forall over the strip
      // count; each lambda invocation walks STRIP zones along i, reusing the
      // shared "+1" face as the next zone's "+0" face. Same result as Base.
      constexpr int STRIP = 2;
      const Index_type jp = m_domain->jp;
      const Index_type kp = m_domain->kp;
      const Index_type nstrips = RAJA_DIVIDE_CEILING_INT(iend-ibegin, STRIP);

      startTimer();
      for (RepIndex_type irep = 0; irep < run_reps; RP_REPCOUNTINC(irep)) {

        RAJA::forall< RAJA::hip_exec<block_size, true /*async*/> >( res,
          RAJA::RangeSegment(0, nstrips), [=] __device__ (Index_type t) {
            Index_type i = ibegin + t * STRIP;
            if (i >= iend) return;
            const Index_type o2 = jp, o4 = kp, o6 = jp + kp;
            Real_type fx0 = x[i], fx2 = x[i+o2], fx4 = x[i+o4], fx6 = x[i+o6];
            Real_type fy0 = y[i], fy2 = y[i+o2], fy4 = y[i+o4], fy6 = y[i+o6];
            Real_type fz0 = z[i], fz2 = z[i+o2], fz4 = z[i+o4], fz6 = z[i+o6];
#pragma unroll
            for (int s = 0; s < STRIP; ++s) {
              if (i >= iend) break;
              const Index_type i1 = i + 1;
              const Real_type gx1 = x[i1], gx3 = x[i1+o2], gx5 = x[i1+o4], gx7 = x[i1+o6];
              const Real_type gy1 = y[i1], gy3 = y[i1+o2], gy5 = y[i1+o4], gy7 = y[i1+o6];
              const Real_type gz1 = z[i1], gz3 = z[i1+o2], gz5 = z[i1+o4], gz7 = z[i1+o6];
              vol[i] = vol3d_hex(fx0, gx1, fx2, gx3, fx4, gx5, fx6, gx7,
                                 fy0, gy1, fy2, gy3, fy4, gy5, fy6, gy7,
                                 fz0, gz1, fz2, gz3, fz4, gz5, fz6, gz7,
                                 vnormq);
              fx0 = gx1; fx2 = gx3; fx4 = gx5; fx6 = gx7;
              fy0 = gy1; fy2 = gy3; fy4 = gy5; fy6 = gy7;
              fz0 = gz1; fz2 = gz3; fz4 = gz5; fz6 = gz7;
              ++i;
            }
        });

      }
      stopTimer();

    }

  } else {
     getCout() << "\n  VOL3D : Unknown Hip variant id = " << vid << std::endl;
  }
}

void VOL3D::defineHipVariantTunings()
{
  for (VariantID vid : {Base_HIP, RAJA_HIP}) {

    seq_for(gpu_block_sizes_type{}, [&](auto block_size) {

      if (run_params.numValidGPUBlockSize() == 0u ||
          run_params.validGPUBlockSize(block_size)) {

        if (vid == Base_HIP) {

          addVariantTuning<&VOL3D::runHipVariantImpl<block_size, 0>>(
              vid, "block_" + std::to_string(block_size));

          // Register-strip march: 2 zones/thread, reusing the shared i-face.
          addVariantTuning<&VOL3D::runHipVariantImpl<block_size, 1>>(
              vid, "strip2_" + std::to_string(block_size));

        }

        if (vid == RAJA_HIP) {

          addVariantTuning<&VOL3D::runHipVariantImpl<block_size, 0>>(
              vid, "block_" + std::to_string(block_size));

          // Register-strip march: 2 zones/thread, reusing the shared i-face.
          addVariantTuning<&VOL3D::runHipVariantImpl<block_size, 1>>(
              vid, "strip2_" + std::to_string(block_size));

        }

      }

    });

  }
}

} // end namespace apps
} // end namespace rajaperf

#endif  // RAJA_ENABLE_HIP
