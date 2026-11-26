#include "Framework/Conventions/GBuild.h"
#ifdef __GENIE_GPU_ENABLED__
#include "Physics/HELepton/XSection/HELeptonXSec.h"
#include "Physics/HELepton/XSection/HENuElPXSec.h"
#include "Physics/HELepton/XSection/GLRESPXSec.h"
#include "Physics/HELepton/XSection/PhotonCOHPXSec.h"
#include "Physics/HELepton/XSection/PhotonBorn.h"
#include "Physics/HELepton/XSection/PhotonRESPXSec.h"
#include "Physics/HELepton/XSection/PhotonStrucFunc.h"
#include <algorithm>
#include <cmath>
#include "Framework/Conventions/Constants.h"
#include "Framework/Messenger/Messenger.h"
#include "Framework/ParticleData/PDGUtils.h"
#include "gpu_spline/he_electron.h"
#include "gpu_spline/gpu_hadron_tensor.h"
#include "gpu_spline/gpu_status.h"
#include <typeinfo>

bool genie::HELeptonXSec::TryElectronGPU(const XSecAlgorithmI* model,const Interaction& in,double& result) const
{
  if (!gpuspline::GpuHadronTensor::IsGpuEnabled()) return false;
  if (typeid(*model)==typeid(PhotonCOHPXSec) && in.ProcInfo().IsPhotonCoherent()) {
    const auto& m=static_cast<const PhotonCOHPXSec&>(*model);
    const auto& init=in.InitState();
    const auto& target=init.Tgt();
    const int flavor=std::abs(init.ProbePdg()), z=target.Z();
    if (flavor!=12 && flavor!=14 && flavor!=16) return false;
    const double ml=flavor==12 ? constants::kElectronMass : flavor==14 ? constants::kMuonMass : constants::kTauMass;
    const gpu_spline::CoherentPhoton p{init.ProbeE(kRfLab),z*constants::kProtonMass+target.N()*constants::kNeutronMass,
        ml,constants::kMw,m.Diffuseness(),m.RadiusScale()*std::cbrt(target.A()),m.fBorn->GetReAlpha()*z*z};
    const PhotonBorn born{constants::kMw2,constants::kPi2,m.fBorn->falpha.Rho2(),m.fBorn->fsw2.Re()};
    try {
      if (gpu_spline::CoherentPhotonIntegral(p,born,1.e-3,fGSLMaxEval,gpuspline::GpuHadronTensor::DefaultDevice(),result)) {
        gpu_spline::RecordDeviceIntegral();
        return true;
      }
    } catch (const gpu_spline::GpuDeviceError& e) {
      if (gpu_spline::DisableGpu(e.what())) LOG("HELeptonXSec",pWARN) << e.what();
    }
    return false;
  }
  const bool photon=typeid(*model)==typeid(PhotonRESPXSec) && in.ProcInfo().IsPhotonResonance();
  if (!photon && !in.ProcInfo().IsGlashowResonance()) return false;
  gpu_spline::HEElectron p{};
  p.resonance=typeid(*model)==typeid(GLRESPXSec);
  const Born* born=nullptr;
  const auto& init=in.InitState();
  p.scale=in.TestBit(kIAssumeFreeElectron) ? 1. : init.Tgt().Z();
  const int final=in.ExclTag().FinalLeptonPdg();
  if (photon) {
    const auto& m=static_cast<const PhotonRESPXSec&>(*model);
    born=m.fBorn.get();
    const auto& target=init.Tgt();
    p.scale=in.TestBit(kIAssumeFreeNucleon) ? 1. : pdg::IsProton(target.HitNucPdg()) ? target.Z() : target.N();
    if (pdg::IsPion(final)) { p.min_hadron_mass2=m.fWmin*m.fWmin; p.scale*=64.41/10.63; }
    p.resonance=true;
  } else if (p.resonance) {
    const auto& m=static_cast<const GLRESPXSec&>(*model);
    born=m.fBorn.get();
    if (pdg::IsPion(final)) {
      p.min_hadron_mass2=m.fWmin*m.fWmin;
      p.scale*=64.41/10.63;
    }
  } else if (typeid(*model)==typeid(HENuElPXSec)) born=static_cast<const HENuElPXSec*>(model)->fBorn.get();
  else return false;
  p.energy=init.ProbeE(kRfLab);
  p.electron_mass=constants::kElectronMass;
  const double ml=in.FSPrimLepton()->Mass();
  p.final_mass2=ml*ml;
  p.real_alpha=born->falpha.Re();
  auto pack=[](TComplex a) { return gpu_spline::ComplexCoupling{a.Re(),a.Im()}; };
  p.w_mass2=pack(born->fmw2c);
  p.z_mass2=pack(born->fmz2c);
  const auto cc=pack(born->falpha/born->fsw2);
  const TComplex neutral=born->falpha*born->fgav/born->fcw2/born->fsw2;
  const auto plus=pack(neutral*(born->fgae+born->fgbe));
  const auto minus=pack(neutral*(born->fgae-born->fgbe));
  const int probe=init.ProbePdg();
  if (p.resonance) {
    p.w[0]=cc;
    if (photon ? std::abs(final)+1==std::abs(probe) : final==11) { p.z[0]=plus; p.z[1]=minus; }
  } else {
    const bool electron=pdg::IsNuE(probe);
    if (electron || in.ProcInfo().IsWeakCC()) p.w[1]=cc;
    if (electron || !in.ProcInfo().IsWeakCC()) {
      p.z[0]=probe>0 ? minus : plus;
      p.z[1]=probe>0 ? plus : minus;
    }
  }
  // Native VEGAS configures only its evaluation budget. Require two consecutive
  // device refinements within 0.01% before accepting the deterministic result.
  try {
    const int device=gpuspline::GpuHadronTensor::DefaultDevice();
    bool converged;
    if (photon) {
      const auto& m=static_cast<const PhotonRESPXSec&>(*model);
      const double mass=init.Tgt().HitNucMass(), s=mass*mass+2*mass*p.energy;
      const double xmin=std::max({m.fxPDFmin,m.fQ2PDFmin/(2*mass*p.energy),p.min_hadron_mass2/s});
      const gpu_spline::IncoherentPhoton input{p,s,mass*mass,xmin};
      auto* tables=PhotonStrucFunc::Instance();
      const int nucleon=init.Tgt().HitNucPdg();
      converged=gpu_spline::IncoherentPhotonIntegral(input,[&](double x){return tables->EvalSF(nucleon,probe,x);},
                                                     1.e-4,fGSLMaxEval,device,result);
    } else {
      converged=gpu_spline::HEElectronIntegral(p,1.e-4,fGSLMaxEval,device,result);
    }
    if (converged) {
      gpu_spline::RecordDeviceIntegral();
      return true;
    }
  } catch (const gpu_spline::GpuDeviceError& e) {
    if (gpu_spline::DisableGpu(e.what())) LOG("HELeptonXSec",pWARN) << e.what();
  }
  return false;
}
#endif
