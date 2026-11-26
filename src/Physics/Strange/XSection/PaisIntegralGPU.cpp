#include "Framework/Conventions/GBuild.h"
#ifdef __GENIE_GPU_ENABLED__
#include "Physics/Strange/XSection/PaisQELLambdaPXSec.h"
#include "Framework/Conventions/Constants.h"
#include "Physics/QuasiElastic/XSection/QELGpuUtils.h"
#include "Physics/QuasiElastic/XSection/DipoleAxialFormFactorModel.h"
#include "Physics/QuasiElastic/XSection/LwlynSmithFFDeltaS.h"
#include "Physics/QuasiElastic/XSection/ELFormFactorsModelI.h"
#include "Framework/ParticleData/PDGCodes.h"
#include "Framework/ParticleData/PDGUtils.h"
#include "gpu_spline/elastic_nucleon.h"
#include <algorithm>
#include <cmath>
#include <typeinfo>

bool genie::PaisQELLambdaPXSec::IntegrateQ2GPU(const Interaction& in,Range1D_t range,
    double tolerance,unsigned max_intervals,int device,double& result) const
{
  using namespace constants;
  if (typeid(*this)!=typeid(PaisQELLambdaPXSec) || !fFormFactorsModel ||
      typeid(*fFormFactorsModel)!=typeid(LwlynSmithFFDeltaS)) return false;
  const auto& cfg=fFormFactorsModel->GetConfig();
  const auto* elastic=static_cast<const LwlynSmithFFDeltaS*>(fFormFactorsModel)->ElasticModel();
  const auto* axial=fFormFactorsModel->SubAlg("AxialFormFactorModel");
  if (typeid(*axial)!=typeid(DipoleAxialFormFactorModel)) return false;
  const auto& init=in.InitState();
  const auto& target=init.Tgt();
  const int h=in.ExclTag().StrangeHadronPdg();
  if (h!=kPdgLambda && h!=kPdgSigmaM && h!=kPdgSigma0) return false;
  gpu_spline::Hyperon p{};
  if (!utils::PrepareElasticGpuParameters(elastic,target,p.form_factors)) return false;
  p.form_factors.fa0=axial->GetConfig().GetDouble("QEL-FA0");
  p.form_factors.ma2=std::pow(axial->GetConfig().GetDouble("QEL-Ma"),2);
  p.mass=target.HitNucMass(); p.hyperon_mass=MHyperon(&in); p.energy=init.ProbeE(kRfHitNucRest);
  p.lepton_mass2=std::pow(in.FSPrimLepton()->Mass(),2);
  p.antineutrino=pdg::IsAntiNeutrino(init.ProbePdg());
  const double f=cfg.GetDouble("SU3-F"), d=cfg.GetDouble("SU3-D"), ratio=f/(d+f);
  p.combine_neutron=h!=kPdgLambda;
  p.vector_weight=h==kPdgLambda ? -kSqrt3/kSqrt2 : h==kPdgSigmaM ? -1. : -kSqrt2/2;
  p.axial_weight=h==kPdgLambda ? -(1+2*ratio)/kSqrt6 : -p.vector_weight*(1-2*ratio);
  p.scale=kGF2*fSin8c2/(2*kPi);
  if (!in.TestBit(kIAssumeFreeNucleon)) p.scale*=pdg::IsProton(target.HitNucPdg()) ? target.Z() : target.N();
  return gpu_spline::HyperonIntegral(p,range.min,range.max,tolerance,
                                     8*std::min(max_intervals,65536u),device,result);
}
#endif
