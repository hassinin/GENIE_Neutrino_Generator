//____________________________________________________________________________
/*
 Copyright (c) 2003-2026, The GENIE Collaboration
 For the full text of the license visit http://copyright.genie-mc.org

 Costas Andreopoulos <c.andreopoulos \at cern.ch>
 University of Liverpool 
*/
//____________________________________________________________________________

#include <TMath.h>
#include <Math/IFunction.h>
#include <Math/Integrator.h>

#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Conventions/GBuild.h"
#ifdef __GENIE_GPU_ENABLED__
#include "Physics/QuasiElastic/XSection/AhrensNCELPXSec.h"
#include "Physics/QuasiElastic/XSection/RosenbluthPXSec.h"
#include "Physics/QuasiElastic/XSection/ELFormFactorsModelI.h"
#include "Physics/QuasiElastic/XSection/QELGpuUtils.h"
#include "gpu_spline/elastic_nucleon.h"
#include "Physics/XSectionIntegration/GpuQ2IntegralI.h"
#include "Physics/NuclearState/NuclearData.h"
#include "Framework/Numerical/Spline.h"
#include <vector>
#include "gpu_spline/gpu_hadron_tensor.h"
#include "gpu_spline/gpu_status.h"
#include <algorithm>
#include <typeinfo>
#include <cmath>
#endif
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/Units.h"
#include "Framework/Conventions/KineVar.h"
#include "Framework/Conventions/RefFrame.h"
#include "Physics/QuasiElastic/XSection/QELXSec.h"

#include "Physics/NuclearState/NuclearModelI.h"
#include "Physics/XSectionIntegration/GSLXSecFunc.h"
#include "Framework/Messenger/Messenger.h"
#include "Framework/Numerical/RandomGen.h"
#include "Framework/ParticleData/PDGUtils.h"
#include "Framework/Utils/KineUtils.h"
#include "Physics/NuclearState/NuclearUtils.h"
#include "Framework/Utils/Range1.h"
#include "Framework/Numerical/GSLUtils.h"

using namespace genie;
using namespace genie::constants;

//____________________________________________________________________________
QELXSec::QELXSec() :
XSecIntegratorI("genie::QELXSec")
{

}
//____________________________________________________________________________
QELXSec::QELXSec(string config) :
XSecIntegratorI("genie::QELXSec", config)
{

}
//____________________________________________________________________________
QELXSec::~QELXSec()
{

}
//____________________________________________________________________________
double QELXSec::Integrate(
                  const XSecAlgorithmI * model, const Interaction * in) const
{
  LOG("QELXSec",pDEBUG) << "Beginning integrate";
  if(! model->ValidProcess(in)) return 0.;

  const KPhaseSpace & kps = in->PhaseSpace();
  if(!kps.IsAboveThreshold()) {
     LOG("QELXSec", pDEBUG)  << "*** Below energy threshold";
     return 0;
  }
  Range1D_t rQ2 = kps.Limits(kKVQ2);
  if(rQ2.min<0 || rQ2.max<0) return 0;
  LOG("QELXSec", pDEBUG)
          << "Q2 integration range = (" << rQ2.min << ", " << rQ2.max << ")";

  Interaction * interaction = new Interaction(*in);
  interaction->SetBit(kISkipProcessChk);
  interaction->SetBit(kISkipKinematicChk);

#ifdef __GENIE_GPU_ENABLED__
  double device_result;
  if (TryElasticGPU(model,*interaction,rQ2,device_result)) {
    delete interaction;
    return device_result;
  }
#endif
  ROOT::Math::IBaseFunctionOneDim * func = new
      utils::gsl::dXSec_dQ2_E(model, interaction);
  ROOT::Math::IntegrationOneDim::Type ig_type =
      utils::gsl::Integration1DimTypeFromString(fGSLIntgType);

  double abstol = 0; //We mostly care about relative tolerance
  ROOT::Math::Integrator ig(*func,ig_type,abstol,fGSLRelTol,fGSLMaxSizeOfSubintervals, fGSLRule);
  double xsec = ig.Integral(rQ2.min, rQ2.max) * (1E-38 * units::cm2);

  //LOG("QELXSec", pDEBUG) << "XSec[QEL] (E = " << E << ") = " << xsec;

  delete func;
  delete interaction;

  return xsec;
}
#ifdef __GENIE_GPU_ENABLED__
bool QELXSec::TryElasticGPU(const XSecAlgorithmI* model, const Interaction& in,
                            Range1D_t range, double& result) const
{
  if (!gpuspline::GpuHadronTensor::IsGpuEnabled()) return false;
  const auto& init=in.InitState();
  const auto& target=init.Tgt();
  const bool proton=pdg::IsProton(target.HitNucPdg());
  if (!proton && !pdg::IsNeutron(target.HitNucPdg())) return false;
  const bool free=in.TestBit(kIAssumeFreeNucleon);
  if (const auto* provider=dynamic_cast<const GpuQ2IntegralI*>(model)) {
    try {
      if (provider->IntegrateQ2GPU(in,range,fGSLRelTol,fGSLMaxSizeOfSubintervals,
                                   gpuspline::GpuHadronTensor::DefaultDevice(),result)) {
        gpu_spline::RecordDeviceIntegral();
        return true;
      }
    } catch (const gpu_spline::GpuDeviceError& e) {
      if (gpu_spline::DisableGpu(e.what())) LOG("QELXSec",pWARN) << e.what();
    }
    return false;
  }
  std::vector<gpu_spline::IntervalCoeffs> deuterium;
  gpu_spline::ElasticNucleon p{};
  p.energy=init.ProbeE(kRfHitNucRest);
  p.mass=target.HitNucMass();
  p.proton=proton;
  if (typeid(*model)==typeid(AhrensNCELPXSec) && in.ProcInfo().IsWeakNC()) {
    const auto& m=static_cast<const AhrensNCELPXSec&>(*model);
    const int sign=proton ? 1 : -1;
    p.ge0=1.5*m.fkGamma + sign*0.5*m.fkAlpha;
    p.gm0=1.5*m.fkGamma*(m.fMuP+m.fMuN) + sign*0.5*m.fkAlpha*(m.fMuP-m.fMuN);
    p.ga0=-sign*0.5*m.fFa0*(1+sign*m.fEta);
    p.ma2=m.fMa2; p.mv2=m.fMv2;
    p.antineutrino=pdg::IsAntiNeutrino(init.ProbePdg());
    p.scale=0.5*kGF2/kPi;
  } else if (typeid(*model)==typeid(RosenbluthPXSec) && in.ProcInfo().IsEM()) {
    const auto& m=static_cast<const RosenbluthPXSec&>(*model);
    if (!utils::PrepareElasticGpuParameters(m.fElFFModel,target,p.form_factors)) return false;
    p.electromagnetic=true;
    p.scale=0.25*kAem2*kPi*(free ? 1. : m.fXSecEMScale);
  } else return false;
  if (!free) {
    p.scale*=proton ? target.Z() : target.N();
    if (target.A()==2) {
      const auto& table=NuclearData::Instance()->DeuteriumSuppressionSpline();
      const auto* spline=table.GetAsTSpline();
      p.d2_min=NuclearData::DeuteriumQ2Min();
      p.d2_max=NuclearData::DeuteriumQ2Max();
      if (!spline || table.NKnots()<2 || table.XMin()>p.d2_min || table.XMax()<p.d2_max) return false;
      // The measured table has positive knots. GENIE uses a separate linear
      // interpolation rule next to zeros in custom tables.
      for (int i=0;i<table.NKnots();++i) if (!(table.GetKnotY(i)>0.)) return false;
      deuterium.resize(table.NKnots()-1);
      for (int i=0;i<table.NKnots()-1;++i) {
        auto& c=deuterium[i];
        spline->GetCoeff(i,c.x,c.a,c.b,c.c,c.d);
      }
      p.deuterium=deuterium.data();
      p.intervals=deuterium.size();
    } else if (target.IsNucleus()) {
      utils::nuclear::QELSuppressionFermiMomenta("Default",&in,p.kfi,p.kff);
      p.suppression_mass=target.HitNucP4().M();
      if (!(p.kfi>0. && p.kff>0. && p.suppression_mass>0.)) return false;
    }
  }
  // GSL specifies a subinterval budget here. Each composite GPU panel has eight nodes.
  const unsigned budget=8*std::min<unsigned>(fGSLMaxSizeOfSubintervals,65536);
  try {
    if (gpu_spline::ElasticNucleonIntegral(p,range.min,range.max,fGSLRelTol,budget,
                                           gpuspline::GpuHadronTensor::DefaultDevice(),result)) {
      gpu_spline::RecordDeviceIntegral();
      return true;
    }
  } catch (const gpu_spline::GpuDeviceError& e) {
    if (gpu_spline::DisableGpu(e.what())) LOG("QELXSec",pWARN) << e.what();
  }
  return false;
}
#endif
//____________________________________________________________________________
void QELXSec::Configure(const Registry & config)
{
  Algorithm::Configure(config);
  this->LoadConfig();
}
//____________________________________________________________________________
void QELXSec::Configure(string config)
{
  Algorithm::Configure(config);
  this->LoadConfig();
}
//____________________________________________________________________________
void QELXSec::LoadConfig(void)
{
  // Get GSL integration type & relative tolerance
	GetParamDef( "gsl-integration-type", fGSLIntgType, string("adaptive"));
	GetParamDef( "gsl-relative-tolerance", fGSLRelTol, 0.001 ) ;
	int max_size_of_subintervals;
	GetParamDef( "gsl-max-size-of-subintervals", max_size_of_subintervals, 40000);
	fGSLMaxSizeOfSubintervals = (unsigned int) max_size_of_subintervals;
	int rule;
	GetParamDef( "gsl-rule", rule, 3);
	fGSLRule = (unsigned int) rule;
    if (fGSLRule>6) fGSLRule=3;
}
//____________________________________________________________________________
