#include "Framework/Conventions/GBuild.h"
#ifdef __GENIE_GPU_ENABLED__
#include "Physics/Charm/XSection/KovalenkoQELCharmPXSec.h"
#include "Physics/PartonDistributions/GRV98LO.h"
#include "gpu_spline/dis.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/ParticleData/PDGUtils.h"
#include <typeinfo>

bool genie::KovalenkoQELCharmPXSec::IntegrateQ2GPU(const Interaction& in,Range1D_t range,
    double tolerance,unsigned max_intervals,int device,double& result) const
{
  if (typeid(*this)!=typeid(KovalenkoQELCharmPXSec) || !in.ExclTag().IsCharmEvent() ||
      !fPDFModel || typeid(*fPDFModel)!=typeid(GRV98LO)) return false;
  const auto* grid=static_cast<const GRV98LO*>(fPDFModel)->GpuGrid();
  if (!grid) return false;
  const auto& init=in.InitState();
  const auto& target=init.Tgt();
  const bool proton=pdg::IsProton(target.HitNucPdg());
  double scale=constants::kGF2/(2*constants::kPi)*ZR(&in);
  if (!in.TestBit(kIAssumeFreeNucleon)) scale*=proton ? target.Z() : target.N();
  const gpu_spline::QELCharm p{init.ProbeE(kRfHitNucRest),target.HitNucMass(),MRes(&in),
                               ResDM(&in),fMo*fMo,scale,proton};
  return gpu_spline::QELCharmIntegral(p,*grid,range.min,range.max,tolerance,max_intervals,device,result);
}
#endif
