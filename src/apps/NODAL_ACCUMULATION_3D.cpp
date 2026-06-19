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

#include "AppsData.hpp"
#include "common/DataUtils.hpp"

#include <cmath>


namespace rajaperf
{
namespace apps
{


NODAL_ACCUMULATION_3D::NODAL_ACCUMULATION_3D(const RunParams& params)
  : KernelBase(rajaperf::Apps_NODAL_ACCUMULATION_3D, params)
{
  setDefaultProblemSize(100*100*100);  // See rzmax in ADomain struct
  setDefaultReps(100);

  setSize(params.getTargetSize(getDefaultProblemSize()),
          params.getReps(getDefaultReps()));

  setChecksumConsistency(ChecksumConsistency::Inconsistent);
  setChecksumTolerance(ChecksumTolerance::normal);

  setComplexity(Complexity::N);

  setMaxPerfectLoopDimensions(1);
  setProblemDimensionality(3);

  setUsesFeature(Forall);
  setUsesFeature(Atomic);

  addVariantTunings();
}

void NODAL_ACCUMULATION_3D::setSize(Index_type target_size, Index_type target_reps)
{
  Index_type rzmax = std::cbrt(target_size) + 1 + std::cbrt(3)-1;
  m_domain.reset(new ADomain(rzmax, /* ndims = */ 3));

  m_nodal_array_length = m_domain->nnalls;
  m_zonal_array_length = m_domain->lpz+1;

  setActualProblemSize( m_domain->n_real_zones );
  setRunReps( target_reps );

  setItsPerRep( getActualProblemSize() );
  setKernelsPerRep(1);

  setBytesAllocatedPerRep( 1*sizeof(Real_type) * m_nodal_array_length + // x
                           1*sizeof(Real_type) * m_zonal_array_length + // vol
                           1*sizeof(Index_type) * m_domain->n_real_zones ); // real_zones
  // touched data size, not actual number of stores and loads
  setBytesReadPerRep( 1*sizeof(Index_type) * getItsPerRep() + // real_zones
                      1*sizeof(Real_type) * getItsPerRep() ); // vol
  setBytesWrittenPerRep( 0 );
  setBytesModifyWrittenPerRep( 0 );
  setBytesAtomicModifyWrittenPerRep( 1*sizeof(Real_type) * m_domain->n_real_nodes ); // x (3d nodal stencil pattern: 8 touches per iterate)
  setFLOPsPerRep(9 * getItsPerRep());
}

NODAL_ACCUMULATION_3D::~NODAL_ACCUMULATION_3D()
{
}

void NODAL_ACCUMULATION_3D::setUp(VariantID vid, size_t RAJAPERF_UNUSED_ARG(tune_idx))
{
  allocAndInitDataConst(m_x, m_nodal_array_length, 0.0, vid);
  allocAndInitDataConst(m_vol, m_zonal_array_length, 1.0, vid);

  auto reset_rz = allocAndInitDataConstForInit(m_real_zones, m_domain->n_real_zones,
                                                  static_cast<Index_type>(-1), vid);

  setRealZones_3d(m_real_zones, *m_domain);

  // ---------------------------------------------------------------------
  // Auxiliary connectivity for the atomic-free HIP tunings.  These mirror
  // the structured-mesh indexing used by setRealZones_3d and let the gather
  // and coloring kernels avoid atomics entirely.
  // ---------------------------------------------------------------------
  const Index_type imin = m_domain->imin;
  const Index_type imax = m_domain->imax;
  const Index_type jmin = m_domain->jmin;
  const Index_type jmax = m_domain->jmax;
  const Index_type kmin = m_domain->kmin;
  const Index_type kmax = m_domain->kmax;
  const Index_type jp = m_domain->jp;
  const Index_type kp = m_domain->kp;

  // 1.0 at real-zone linear indices, 0.0 elsewhere (boundary mask for gather).
  auto reset_mask = allocAndInitDataConstForInit(m_real_zone_mask,
                                                  m_zonal_array_length, 0.0, vid);
  // Linear indices of the real nodes (inclusive upper bounds vs. real zones).
  auto reset_rn = allocAndInitDataConstForInit(m_real_nodes, m_domain->n_real_nodes,
                                               static_cast<Index_type>(-1), vid);

  for (Index_type k = kmin; k < kmax; k++) {
    for (Index_type j = jmin; j < jmax; j++) {
      for (Index_type i = imin; i < imax; i++) {
        m_real_zone_mask[i + j*jp + k*kp] = 1.0;
      }
    }
  }

  {
    Index_type idx = 0;
    for (Index_type k = kmin; k <= kmax; k++) {
      for (Index_type j = jmin; j <= jmax; j++) {
        for (Index_type i = imin; i <= imax; i++) {
          m_real_nodes[idx++] = i + j*jp + k*kp;
        }
      }
    }
  }
}

void NODAL_ACCUMULATION_3D::updateChecksum(VariantID vid, size_t RAJAPERF_UNUSED_ARG(tune_idx))
{
  addToChecksum(m_x, m_nodal_array_length, vid);
}

void NODAL_ACCUMULATION_3D::tearDown(VariantID vid, size_t RAJAPERF_UNUSED_ARG(tune_idx))
{
  deallocData(m_x, vid);
  deallocData(m_vol, vid);
  deallocData(m_real_zones, vid);
  deallocData(m_real_zone_mask, vid);
  deallocData(m_real_nodes, vid);
}

} // end namespace apps
} // end namespace rajaperf
