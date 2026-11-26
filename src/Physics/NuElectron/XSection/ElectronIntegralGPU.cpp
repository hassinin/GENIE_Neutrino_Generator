#include "Physics/NuElectron/XSection/ElectronIntegralGPU.h"
#ifdef __GENIE_GPU_ENABLED__
#include "Physics/NuElectron/XSection/NuElectronPXSec.h"
#include "Physics/NuElectron/XSection/BardinIMDRadCorPXSec.h"
#include "Physics/NuElectron/XSection/IMDAnnihilationPXSec.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Messenger/Messenger.h"
#include "Framework/ParticleData/PDGUtils.h"
#include "gpu_spline/leptonic_integral.h"
#include "gpu_spline/gpu_hadron_tensor.h"
#include "gpu_spline/gpu_status.h"
#include <algorithm>
#include <typeinfo>

bool genie::ElectronIntegralGPU::Integrate(const XSecAlgorithmI* model, const Interaction& in,
    Range1D_t range, double tolerance, unsigned budget, double& result)
{
  if (!gpuspline::GpuHadronTensor::IsGpuEnabled() || in.TestBit(kIAssumeFreeElectron)) return false;
  using namespace constants;
  const double E=in.InitState().ProbeE(kRfLab), me=kElectronMass, two_me_e=2*me*E;
  const double electrons=in.InitState().Tgt().Z();
  const int probe=in.InitState().ProbePdg();
  gpu_spline::LeptonicModel params{};
  double offset=1., lower=0., upper=1.;
  if (typeid(*model)==typeid(NuElectronPXSec)) {
    const auto& elastic=static_cast<const NuElectronPXSec&>(*model);
    const bool electron=pdg::IsNuE(probe) || pdg::IsAntiNuE(probe);
    if (!electron && !in.ProcInfo().IsWeakNC()) return false;
    if (!pdg::IsNeutrino(probe) && !pdg::IsAntiNeutrino(probe)) return false;
    const double em=(electron ? -0.5 : 0.5)-elastic.fSin28w, ep=-elastic.fSin28w;
    const double variable=pdg::IsAntiNeutrino(probe) ? em*em : ep*ep;
    params.polynomial[0]=em*em+ep*ep;
    params.polynomial[1]=-2*variable-ep*em*me/E;
    params.polynomial[2]=variable;
    params.scale=kGF2*two_me_e*electrons/kPi;
    offset-=me/E;
    upper=1/(1+0.5*me/E);
  } else if (typeid(*model)==typeid(IMDAnnihilationPXSec)) {
    const double delta=kMuonMass2-kElectronMass2;
    params.polynomial[0]=two_me_e-delta;
    params.polynomial[1]=delta-2*two_me_e;
    params.polynomial[2]=two_me_e;
    params.scale=kGF2*electrons/kPi;
    offset-=(kMuonMass2+kElectronMass2)/two_me_e;
    upper=1-kMuonMass2/(two_me_e+kElectronMass2);
  } else if (typeid(*model)==typeid(BardinIMDRadCorPXSec)) {
    const auto& bardin=static_cast<const BardinIMDRadCorPXSec&>(*model);
    params.process=gpu_spline::LeptonicProcess::Bardin;
    params.re=me/(2*E);
    params.r=kMuonMass2/kElectronMass2*params.re;
    if (params.r>=1.) return false;
    params.alpha_over_pi=kAem/kPi;
    params.scale=kGF2*two_me_e*electrons/kPi;
    for (int i=0;i<6;++i) for (int k=-3;k<=2;++k)
      params.bardin[i][k+3]=bardin.C(i+1,k,params.r);
    lower=params.r+params.re;
    upper=std::min(1.-1.e-5,1+params.re+params.r*params.re/(1+params.re));
  } else return false;
  lower=std::max(lower,offset-range.max);
  upper=std::min(upper,offset-range.min);
  try {
    if (gpu_spline::LeptonicIntegral(params,lower,upper,tolerance,budget,
                                     gpuspline::GpuHadronTensor::DefaultDevice(),result)) {
      gpu_spline::RecordDeviceIntegral();
      return true;
    }
  } catch (const gpu_spline::GpuDeviceError& e) {
    if (gpu_spline::DisableGpu(e.what())) LOG("NuEXSec",pWARN) << e.what();
  }
  return false;
}
#endif
