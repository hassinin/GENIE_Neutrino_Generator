//____________________________________________________________________________
/*
 Copyright (c) 2003-2026, The GENIE Collaboration
 For the full text of the license visit http://copyright.genie-mc.org

 Costas Andreopoulos <c.andreopoulos \at cern.ch>
 University of Liverpool
*/
//____________________________________________________________________________

#include "Framework/Conventions/GBuild.h"
#ifdef __GENIE_GPU_ENABLED__
#include "Physics/Coherent/XSection/PattonCEvNSPXSec.h"
#include "gpu_spline/leptonic_integral.h"
#include "gpu_spline/gpu_hadron_tensor.h"
#include "gpu_spline/gpu_status.h"
#include <cmath>
#include <typeinfo>
#endif
#include <TMath.h>
#include <Math/IFunction.h>
#include <Math/Integrator.h>

#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/Units.h"
#include "Framework/Messenger/Messenger.h"
#include "Framework/Numerical/GSLUtils.h"
#include "Physics/Coherent/XSection/CEvNSXSec.h"
#include "Physics/XSectionIntegration/GSLXSecFunc.h"

using namespace genie;
using namespace genie::constants;
using namespace genie::utils;

//____________________________________________________________________________
CEvNSXSec::CEvNSXSec() :
XSecIntegratorI("genie::CEvNSXSec")
{

}
//____________________________________________________________________________
CEvNSXSec::CEvNSXSec(string config) :
XSecIntegratorI("genie::CEvNSXSec", config)
{

}
//____________________________________________________________________________
CEvNSXSec::~CEvNSXSec()
{

}
//____________________________________________________________________________
double CEvNSXSec::Integrate(
      const XSecAlgorithmI * model, const Interaction * in) const
{
  if(! model->ValidProcess(in) ) return 0.;

  const KPhaseSpace & kps = in->PhaseSpace();
  if(!kps.IsAboveThreshold()) {
     LOG("CEvNS", pDEBUG)  << "*** Below energy threshold";
     return 0;
  }

  Range1D_t Q2 = kps.Q2Lim();
  LOG("CEvNS", pNOTICE)
      << "Q2 integration range = [" << Q2.min << ", " << Q2.max << "] GeV^2";
  assert(Q2.min > 0. && Q2.min < Q2.max);

#ifdef __GENIE_GPU_ENABLED__
  if (in->InitState().Tgt().IsNucleus() && typeid(*model)==typeid(PattonCEvNSPXSec) && gpuspline::GpuHadronTensor::IsGpuEnabled()) {
    const auto& patton=static_cast<const PattonCEvNSPXSec&>(*model);
    const auto& target=in->InitState().Tgt();
    const double E=in->InitState().ProbeE(kRfLab), M=target.Mass(), N=target.N();
    // These configured radial moments depend only on A. Evaluate once per
    // integral and transfer the coefficients of the nuclear form factor.
    const double density=patton.NuclearDensityMoment(target.A(),0);
    if (std::isfinite(density) && density > 0.) {
      gpu_spline::LeptonicModel params{};
      params.process=gpu_spline::LeptonicProcess::CoherentElastic;
      params.energy=E; params.mass=M;
      params.scale=0.25*constants::kGF2/constants::kPi*E*E*M*M*N*N;
      const double denominators[]={6.,120.,5040.};
      for (int i=0;i<3;++i) {
        const int power=2*(i+1);
        params.moments[i]=patton.NuclearDensityMoment(target.A(),power)/density
                        *std::pow(units::fm,power)/denominators[i];
      }
      double total;
      try {
        if (gpu_spline::LeptonicIntegral(params,Q2.min,Q2.max,fGSLRelTol,fGSLMaxEval,
                                        gpuspline::GpuHadronTensor::DefaultDevice(),total)) {
          gpu_spline::RecordDeviceIntegral();
          return total;
        }
      } catch (const gpu_spline::GpuDeviceError& e) {
        if (gpu_spline::DisableGpu(e.what())) LOG("CEvNS",pWARN) << e.what();
      }
    }
  }
#endif
  Interaction * interaction = new Interaction(*in);
  interaction->SetBit(kISkipProcessChk);
  interaction->SetBit(kISkipKinematicChk);

  ROOT::Math::IntegrationOneDim::Type ig_type =
          utils::gsl::Integration1DimTypeFromString(fGSLIntgType);
  ROOT::Math::IBaseFunctionOneDim * func =
      new utils::gsl::dXSec_dQ2_E(model, interaction);
  double abstol = 1; // We mostly care about relative tolerance
  ROOT::Math::Integrator ig(*func,ig_type,abstol,fGSLRelTol,fGSLMaxEval);
  double xsec = ig.Integral(Q2.min, Q2.max) * (1E-38 * units::cm2); // units: GeV^-2

  delete func;

  const InitialState & init_state = in->InitState();
  double Ev = init_state.ProbeE(kRfLab);
  LOG("CEvNS", pINFO)
    << "XSec[CEvNS] (E = " << Ev << " GeV) = " << xsec/(units::cm2) << " cm^2";

  delete interaction;

  return xsec;
}
//____________________________________________________________________________
void CEvNSXSec::Configure(const Registry & config)
{
  Algorithm::Configure(config);
  this->LoadConfig();
}
//____________________________________________________________________________
void CEvNSXSec::Configure(string config)
{
  Algorithm::Configure(config);
  this->LoadConfig();
}
//____________________________________________________________________________
void CEvNSXSec::LoadConfig(void)
{
  // Get GSL integration type & relative tolerance
  this->GetParamDef("gsl-integration-type",   fGSLIntgType, string("adaptive"));
  this->GetParamDef("gsl-relative-tolerance", fGSLRelTol,   1E-2);

  // max and minimum number of integrand evaluations
  int max_eval, min_eval ;
  this->GetParamDef("gsl-max-eval", max_eval, 500000);
  this->GetParamDef("gsl-min-eval", min_eval, 5000  );
  fGSLMaxEval = (unsigned int) max_eval ;
  fGSLMinEval = (unsigned int) min_eval ;

  // LOG("CEvNS", pDEBUG) << *this;
}
//____________________________________________________________________________
