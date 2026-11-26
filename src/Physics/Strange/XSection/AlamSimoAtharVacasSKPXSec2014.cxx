//____________________________________________________________________________
/*
 Copyright (c) 2003-2026, The GENIE Collaboration
 For the full text of the license visit http://copyright.genie-mc.org

 Chris Marshall and Martti Nirkko
 based on fortran code provided by M. Sajjad Athar
*/
//____________________________________________________________________________

#include <TMath.h>

#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/RefFrame.h"
#include "Framework/Conventions/KineVar.h"
#include "Framework/Messenger/Messenger.h"
#include "Framework/ParticleData/PDGUtils.h"
#include "Framework/ParticleData/PDGCodes.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/KineUtils.h"
#include "Framework/Numerical/MathUtils.h"
#include "Physics/Strange/XSection/AlamSimoAtharVacasSKPXSec2014.h"
#include "Physics/XSectionIntegration/XSecIntegratorI.h"
#include "Physics/NuclearState/NuclearUtils.h"

using namespace genie;
using namespace genie::utils;
using namespace genie::constants;

//____________________________________________________________________________
AlamSimoAtharVacasSKPXSec2014::AlamSimoAtharVacasSKPXSec2014() :
XSecAlgorithmI("genie::AlamSimoAtharVacasSKPXSec2014")
{

}
//____________________________________________________________________________
AlamSimoAtharVacasSKPXSec2014::AlamSimoAtharVacasSKPXSec2014(string config) :
XSecAlgorithmI("genie::AlamSimoAtharVacasSKPXSec2014", config)
{

}
//____________________________________________________________________________
AlamSimoAtharVacasSKPXSec2014::~AlamSimoAtharVacasSKPXSec2014()
{

}
//____________________________________________________________________________
double AlamSimoAtharVacasSKPXSec2014::XSec(
              const Interaction * interaction, KinePhaseSpace_t /*kps*/) const
{
  // Check whether interaction is valid
  if(! this -> ValidProcess    (interaction) ) return 0.;
  if(! this -> ValidKinematics (interaction) ) return 0.;

  SingleKaonPoint p{};
  if (!PreparePoint(*interaction,p)) return 0.;
  const auto& k=interaction->Kine();
  return p.Differential(k.GetKV(kKVTl),k.GetKV(kKVTk),k.GetKV(kKVctl),k.GetKV(kKVphikq));
}

bool AlamSimoAtharVacasSKPXSec2014::PreparePoint(const Interaction& in, SingleKaonPoint& p) const
{
  p=fParameters;
  p.Enu=in.InitState().ProbeE(kRfHitNucRest);
  p.aml=in.FSPrimLepton()->Mass();
  // Fill reaction type (NN=1, NP=2, PP=3)
  p.reactionType = 0; // mutable
  int numProtons  = in.ExclTag().NProtons();
  int numNeutrons = in.ExclTag().NNeutrons();
  int kaonPDG     = in.ExclTag().StrangeHadronPdg();
  if      (numProtons==0 && numNeutrons==1 && kaonPDG==kPdgKP) p.reactionType=1;
  else if (numProtons==1 && numNeutrons==0 && kaonPDG==kPdgK0) p.reactionType=2;
  else if (numProtons==1 && numNeutrons==0 && kaonPDG==kPdgKP) p.reactionType=3;
  else {
    LOG("SKXSec", pERROR)
      << "Reaction not defined! This should NEVER happen!"
      << "\n - numProtons  = " << numProtons
      << "\n - numNeutrons = " << numNeutrons
      << "\n - kaonPDG     = " << kaonPDG;
    return false;
  }

  // Set reaction parameters, which are mutables used in the matrix element calculations
  if (p.reactionType == 1) {
    p.amSig = PDGLibrary::Instance()->Find(kPdgSigmaM)->Mass();
    p.amk   = PDGLibrary::Instance()->Find(kPdgKP)->Mass();
    p.ampi  = kPi0Mass;
    p.am    = kNeutronMass;
  }
  else if (p.reactionType == 2) {
    p.amSig = PDGLibrary::Instance()->Find(kPdgSigma0)->Mass();
    p.amk   = PDGLibrary::Instance()->Find(kPdgK0)->Mass();
    p.ampi  = kPionMass;
    p.am    = kNeutronMass;
  }
  else if (p.reactionType == 3) {
    p.amSig = PDGLibrary::Instance()->Find(kPdgSigma0)->Mass();
    p.amk   = PDGLibrary::Instance()->Find(kPdgKP)->Mass();
    p.ampi  = kPi0Mass;
    p.am    = kProtonMass;
  }
  else {
    return false;
  }

  p.count=p.reactionType==3 ? in.InitState().Tgt().Z() : in.InitState().Tgt().N();
  return true;
}
//____________________________________________________________________________
double AlamSimoAtharVacasSKPXSec2014::Integral(const Interaction * interaction) const
{
  double xsec = fXSecIntegrator->Integrate(this,interaction);
  return xsec;
}
//____________________________________________________________________________
bool AlamSimoAtharVacasSKPXSec2014::ValidProcess(const Interaction * interaction) const
{
  if(interaction->TestBit(kISkipProcessChk)) return true;

  const ProcessInfo & proc_info = interaction->ProcInfo();
  if(!proc_info.IsSingleKaon() || !proc_info.IsWeakCC()) return false;

  return true;
}
//____________________________________________________________________________
void AlamSimoAtharVacasSKPXSec2014::Configure(const Registry & config)
{
  Algorithm::Configure(config);
  this->LoadConfig();
}
//____________________________________________________________________________
void AlamSimoAtharVacasSKPXSec2014::Configure(string config)
{
  Algorithm::Configure(config);
  this->LoadConfig();
}
//____________________________________________________________________________
void AlamSimoAtharVacasSKPXSec2014::LoadConfig(void)
{
  fXSecIntegrator =
      dynamic_cast<const XSecIntegratorI *> (this->SubAlg("XSec-Integrator"));
  assert(fXSecIntegrator);

  fParameters.amLam = PDGLibrary::Instance()->Find(kPdgLambda)->Mass();
  double amup, amun;
  fParameters.amEta = PDGLibrary::Instance()->Find(kPdgEta)->Mass();

  GetParam( "CKM-Vus", fParameters.Vus ) ;
  // fParameters.fpi is 0.0924 in Athar's code, use the same one that is already in UserPhysicsOptions
  GetParam( "PionDecayConstant",fParameters.fpi ) ;

  GetParam( "SU3-D", fParameters.d ) ;
  GetParam( "SU3-F", fParameters.f ) ;
  fParameters.g = kGF;                              // Fermi coupling
  // we really want the anomolous moment, but the one in UserPhysicsOptions is the full moment, despite the name
  GetParam( "AnomMagnMoment-P", amup ) ;
  amup -= 1 ;
  GetParam( "AnomMagnMoment-N", amun ) ;

  fParameters.Fm1 = -(amup+2.0*amun)/(2.0*kNeutronMass);
  fParameters.Fm2 = -3.0*amup/(2.0*kNeutronMass);

}
//____________________________________________________________________________





























    // NOTE: Please to not continue reading.





























    // WARNING: Go back, or you may be eaten by raptors.





























    // DANGER: HERE BE DRAGONS





























// *****************************************************************************
// The following are lengthy matrix calculations that must not be tampered with.
// *****************************************************************************

//____________________________________________________________________________
#include "Physics/Strange/XSection/SingleKaonMatrix.icc"
