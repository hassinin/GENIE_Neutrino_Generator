//_________________________________________________________________________
/*
 Copyright (c) 2003-2026, The GENIE Collaboration
 For the full text of the license visit http://copyright.genie-mc.org

 Valencia 2020 exclusive MEC model implementation.
 Reference: J.E. Sobczyk, J. Nieves, F. Sanchez, PRC 102, 024601 (2020).
*/
//_________________________________________________________________________

#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include "Framework/Conventions/Units.h"
#include "Framework/Messenger/Messenger.h"
#include "Framework/ParticleData/PDGCodes.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/ParticleData/PDGUtils.h"
#include "Framework/Utils/KineUtils.h"
#include "Physics/HadronTensors/Valencia2020HadronTensorModel.h"
#include "Physics/HadronTensors/LabFrameHadronTensorI.h"
#include "Physics/Multinucleon/XSection/Valencia2020MECPXSec.h"
#include "Physics/Multinucleon/XSection/Valencia2020NuWroAcceptance.h"
#include "Physics/Multinucleon/XSection/MECUtils.h"
#include "Physics/XSectionIntegration/XSecIntegratorI.h"

using namespace genie;
using namespace genie::constants;

//_________________________________________________________________________
Valencia2020MECPXSec::Valencia2020MECPXSec() :
XSecAlgorithmI("genie::Valencia2020MECPXSec")
{

}
//_________________________________________________________________________
Valencia2020MECPXSec::Valencia2020MECPXSec(string config) :
XSecAlgorithmI("genie::Valencia2020MECPXSec", config)
{

}
//_________________________________________________________________________
Valencia2020MECPXSec::~Valencia2020MECPXSec()
{

}
//_________________________________________________________________________
void Valencia2020MECPXSec::GetRawChannelCrossSections(
  const Interaction * i, double & pp, double & np, double & pn,
  double & three, double & total) const
{
  RawChannelCrossSections(fHadronTensorModel, i, pp, np, pn, three, total);
}
//_________________________________________________________________________
void Valencia2020MECPXSec::GetUnmaskedRawChannelCrossSections(
  const Interaction * i, double & pp, double & np, double & pn,
  double & three, double & total) const
{
  RawChannelCrossSections(fUnmaskedHadronTensorModel, i, pp, np, pn, three, total);
}
//_________________________________________________________________________
void Valencia2020MECPXSec::RawChannelCrossSections(
  const HadronTensorModelI * model,
  const Interaction * interaction,
  double & xsec_pp,
  double & xsec_np,
  double & xsec_pn,
  double & xsec_3p3h,
  double & xsec_tot) const
{
  xsec_pp = 0.;
  xsec_np = 0.;
  xsec_pn = 0.;
  xsec_3p3h = 0.;
  xsec_tot = 0.;

  if (!this->ValidProcess(interaction)) return;

  int target_pdg = interaction->InitState().Tgt().Pdg();
  int A_request = pdg::IonPdgCodeToA(target_pdg);

  int tensor_pdg = target_pdg;
  // The raw Valencia 2020 tables are tabulated per nucleon.
  // Scale by the target mass number A_request to obtain the whole-nucleus cross section.
  double a_scale = (double)A_request;

  if (A_request >= 9 && A_request < 15) {
    tensor_pdg = kPdgTgtC12;
  }
  else if (A_request >= 15 && A_request < 22) {
    tensor_pdg = kPdgTgtO16;
  }
  else if (A_request >= 22) {
    // 40Ca grid: nearest available table for every A >= 22, including 40Ar
    // and heavy nuclei (Fe56, Pb208). Per-nucleon response, scaled by A.
    tensor_pdg = kPdgTgtCa40;
  }
  else {
    // A < 9 (no lighter table): C12 per-nucleon response.
    tensor_pdg = kPdgTgtC12;
  }
  if (NuWroCompatible()) {
    const int Z = interaction->InitState().Tgt().Z();
    tensor_pdg = Z > 12 ? kPdgTgtCa40 : (Z > 6 ? kPdgTgtO16 : kPdgTgtC12);
  }
  // There is no Valencia table below C12: say so once per light target.
  if (A_request < 9 && tensor_pdg == kPdgTgtC12 &&
      fLightTargetsNotified.insert(target_pdg).second) {
    LOG("Valencia2020MEC", pNOTICE)
      << "Target " << target_pdg << " (A = " << A_request << " < 9) uses the "
      << "C12 per-nucleon Valencia2020 tables scaled by A (proxy, untested)";
  }

  const LabFrameHadronTensorI* tensor_pp = dynamic_cast<const LabFrameHadronTensorI*>(
    model->GetTensor(tensor_pdg, genie::kHT_MEC_Valencia2020_pp));
  const LabFrameHadronTensorI* tensor_np = dynamic_cast<const LabFrameHadronTensorI*>(
    model->GetTensor(tensor_pdg, genie::kHT_MEC_Valencia2020_np));
  const LabFrameHadronTensorI* tensor_pn = dynamic_cast<const LabFrameHadronTensorI*>(
    model->GetTensor(tensor_pdg, genie::kHT_MEC_Valencia2020_pn));
  const LabFrameHadronTensorI* tensor_3p3h = dynamic_cast<const LabFrameHadronTensorI*>(
    model->GetTensor(tensor_pdg, genie::kHT_MEC_Valencia2020_3p3h));

  if (!tensor_pp || !tensor_np || !tensor_pn) {
    LOG("Valencia2020MEC", pWARN) << "Failed to load hadron tensors for pdg " << tensor_pdg;
    return;
  }

  // Check kinematic range
  double Tl = interaction->Kine().GetKV(kKVTl);
  double cos_l = interaction->Kine().GetKV(kKVctl);
  double ml = interaction->FSPrimLepton()->Mass();
  double El = Tl + ml;
  double Ev = interaction->InitState().ProbeE(kRfLab);
  double Q0 = Ev - El;
  if (!std::isfinite(Tl) || !std::isfinite(cos_l) || Tl < 0. ||
      std::abs(cos_l) > 1. || Q0 <= 0. || Ev <= ml) return;

  double mv = interaction->InitState().Probe()->Mass();
  double pv = std::sqrt(std::max(0., Ev*Ev - mv*mv));
  double pl = std::sqrt(std::max(0., El*El - ml*ml));
  double Q3 = std::sqrt(std::max(0., pv*pv + pl*pl - 2.0*pv*pl*cos_l));

  if (Q3 < 0.01 || Q3 > tensor_pp->qMagMax() ||
      (!NuWroCompatible() && Q3*Q3-Q0*Q0 < genie::controls::kMinQ2Limit)) {
    return;
  }

  const double Q_value = EnergyShift(interaction);

  // Validate the actual interpolation coordinate, not the unshifted transfer.
  const double omega = Q0 - Q_value;
  if (omega <= 0. || omega > tensor_pp->q0Max() || omega > Q3) return;

  a_scale *= fXSecCCScale;
  if (fMECScaleAlg) {
    // MECScaleAlg (e.g. MECScaleVsW) reads kKVQ0/kKVQ3. Callers set only
    // Tl and cos(theta_l) (event sampler, envelope scans) while the spline
    // integrand also sets Q0/Q3; set them here so every path scales alike.
    // Same convention as the integrand: unshifted q0 = E_nu - E_l, |q|.
    Interaction scaled(*interaction);
    scaled.KinePtr()->SetKV(kKVQ0, Q0);
    scaled.KinePtr()->SetKV(kKVQ3, Q3);
    a_scale *= fMECScaleAlg->GetScaling(scaled);
  }

  const auto contract = [&](const LabFrameHadronTensorI* tensor) {
    double result = tensor->dSigma_dT_dCosTheta(interaction, Q_value);
    if (fNuWroW4SinTheta) {
      // Native NuWro mec_kind=6 writes sin^2(theta) where
      // the exact contraction L_mu_nu q^mu q^nu = m_l^2 (k.k') gives
      // sin^2(theta/2) in the massive-lepton W4 term (Nieves et al.,
      // Phys. Rev. C 72, 019902, erratum to Eq. 10). Add the difference
      // only for configurations reproducing the legacy NuWro result.
      const double w4 = .5*(tensor->zz(omega,Q3).real()
                          -tensor->xx(omega,Q3).real())/(Q3*Q3);
      result += 2./kPi*pl*El*kGF2*ml*ml*w4*(1.-cos_l*cos_l-.5*(1.-cos_l));
    }
    return result*a_scale;
  };
  xsec_pp = contract(tensor_pp);
  xsec_np = contract(tensor_np);
  xsec_pn = contract(tensor_pn);

  if (fInclude3p3h && tensor_3p3h) {
    // NuWro applies the physical spacelike-transfer guard to 3p3h; the
    // two-body guard instead uses the shifted transfer checked above.
    if (!NuWroCompatible() || Q3 > Q0) xsec_3p3h = contract(tensor_3p3h);
  }

  xsec_tot = xsec_pp + xsec_np + xsec_pn + xsec_3p3h;
}
//_________________________________________________________________________
double Valencia2020MECPXSec::EnergyShift(const Interaction * interaction) const
{
  const Target & target = interaction->InitState().Tgt();
  const int probe = interaction->InitState().ProbePdg();
  double shift;
  if (fEnergyShiftPrescription == "NuWro") {
    // Exact E_corr constants and Z boundaries from NuWro mec_kind=6,
    // mecevent_2020Valencia.{h,cc}, commit ca4d1d9690a44e261c26f690b833c87ce6be4058.
    // This selects only the energy shift; tensor selection remains unchanged.
    const bool anti = pdg::IsAntiNeutrino(probe);
    if (target.Z() > 12)     shift = anti ? 0.001822 : 0.013809;
    else if (target.Z() > 6) shift = anti ? 0.010931 : 0.014906;
    else                    shift = anti ? 0.013878 : 0.016827;
  } else {
    shift = utils::mec::Qvalue(target.Pdg(), probe);
  }
  // Preserve the existing optional relative systematic shift for either base.
  if (fQvalueShifter) shift += shift * fQvalueShifter->Shift(target);
  return shift;
}
//_________________________________________________________________________
void Valencia2020MECPXSec::GetChannelCrossSections(
  const Interaction * interaction, double & pp, double & np, double & pn,
  double & three, double & total) const
{
  auto weights=ProposalWeights(interaction);
  if (NuWroNative() && (weights[0]+weights[1]+weights[2]+weights[3])>0.) {
    const auto loss=utils::valencia2020::NuWroRetryLoss(*interaction);
    for (int ch=0; ch<4; ++ch) weights[ch]*=1.-loss[ch];
  }
  pp=weights[0]; np=weights[1]; pn=weights[2]; three=weights[3];
  total=pp+np+pn+three;
}
//_________________________________________________________________________
std::array<double,4> Valencia2020MECPXSec::ProposalWeights(const Interaction* interaction) const
{
  std::array<double,4> raw;
  double total;
  GetRawChannelCrossSections(interaction,raw[0],raw[1],raw[2],raw[3],total);
  return NuWroCompatible() ? utils::valencia2020::NuWroChannelWeights(raw) :
                             utils::valencia2020::ProjectChannelWeights(raw);
}
//_________________________________________________________________________
double Valencia2020MECPXSec::XSec(
  const Interaction * interaction, KinePhaseSpace_t kps) const
{
  if (kps == kPSWQ2fE) {
    double Q2 = interaction->Kine().GetKV(kKVQ2);
    double W = interaction->Kine().GetKV(kKVW);

    const InitialState& init_state = interaction->InitState();
    double mv = init_state.Probe()->Mass();
    double Ev = init_state.ProbeE(kRfLab);
    double pv = std::sqrt(std::max(0., Ev*Ev - mv*mv));

    const TLorentzVector& hit_nuc_P4 = init_state.Tgt().HitNucP4();
    double M = hit_nuc_P4.M();
    if (M <= 0. || pv <= 0.) return 0.;

    double ml = interaction->FSPrimLepton()->Mass();
    double Tl = Ev - ml - ((W*W + Q2 - M*M) / (2.*M));
    double El = Tl + ml;
    double pl = std::sqrt(std::max(0., El*El - ml*ml));
    if (Tl < 0. || pl <= 0.) return 0.;
    double ctl = (2.*Ev*El - Q2 - mv*mv - ml*ml) / (2. * pv * pl);

    interaction->KinePtr()->SetKV(kKVTl, Tl);
    interaction->KinePtr()->SetKV(kKVctl, ctl);
  }

  double xsec_pp, xsec_np, xsec_pn, xsec_3p3h, xsec_tot;
  this->GetChannelCrossSections(interaction, xsec_pp, xsec_np, xsec_pn, xsec_3p3h, xsec_tot);

  double xsec = xsec_tot;

  // Specific hit cluster channel query (if requested)
  int hit_nuc = interaction->InitState().Tgt().HitNucPdg();
  if (hit_nuc == kPdgClusterNP) {
    // In neutrino CC, the pp outgoing channel comes from initial np
    xsec = xsec_pp;
  } else if (hit_nuc == (interaction->InitState().ProbePdg() > 0 ?
                         kPdgClusterNN : kPdgClusterPP)) {
    xsec = xsec_np + xsec_pn;
  } else if (pdg::Is3NucleonCluster(hit_nuc)) {
    xsec = xsec_3p3h;
  } else if (hit_nuc != 0) {
    xsec = 0.;
  }

  if (kps != kPSTlctl && kps != kPSWQ2fE) {
    LOG("Valencia2020MEC", pWARN)
      << "Unsupported transformation from "
      << KinePhaseSpace::AsString(kPSTlctl) << " to "
      << KinePhaseSpace::AsString(kps);
    xsec = 0;
  } else if (kps == kPSWQ2fE && xsec != 0.) {
    double J = utils::kinematics::Jacobian(interaction, kPSTlctl, kps);
    xsec *= J;
  }

  return xsec;
}
//_________________________________________________________________________
double Valencia2020MECPXSec::Integral(const Interaction * interaction) const
{
  // Splines must be inclusive (2p2h + 3p3h). A nucleon-cluster hit code means
  // the MEC interaction list was built with SetDiNucleonCode=true: XSec would
  // then return single channels and the 3p3h rate would be silently lost.
  const int hit = interaction->InitState().Tgt().HitNucPdg();
  if (pdg::IsNucleonCluster(hit)) {
    LOG("Valencia2020MECPXSec", pFATAL) << "Valencia2020 splines require an "
      "inclusive MEC interaction (no nucleon-cluster hit code), got " << hit
      << ". Set SetDiNucleonCode=false in MECInteractionListGenerator for this tune.";
    exit(78);
  }
  double xsec = fXSecIntegrator->Integrate(this, interaction);
  return xsec;
}
//_________________________________________________________________________
bool Valencia2020MECPXSec::ValidProcess(const Interaction * interaction) const
{
  if (!interaction->TestBit(kISkipProcessChk)) {
    const ProcessInfo & proc_info = interaction->ProcInfo();
    const bool valid = proc_info.IsMEC() && proc_info.IsWeakCC() &&
      interaction->InitState().Tgt().A() >= 4 &&
      (pdg::IsNeutrino(interaction->InitState().ProbePdg()) ||
       pdg::IsAntiNeutrino(interaction->InitState().ProbePdg()));
    if (!valid) return false;
  }
  // Checked even with kISkipProcessChk (cached, cheap): otherwise EnergyShift
  // -> utils::mec::Qvalue would exit() for a target whose CC daughter nucleus
  // is not in the PDG table (light/exotic targets). Such targets get zero.
  if (fEnergyShiftPrescription == "TargetQValue" &&
      !this->TargetQValueAvailable(interaction->InitState().Tgt().Pdg(),
                                   interaction->InitState().ProbePdg())) {
    return false;
  }
  return true;
}
//_________________________________________________________________________
bool Valencia2020MECPXSec::TargetQValueAvailable(
  int target_pdg, int probe_pdg) const
{
  // Mirrors utils::mec::Qvalue (MECUtils.cxx): it looks up the target and
  // target+10000 (Z+1) for probe_pdg > 0, target-10000 (Z-1) otherwise.
  const int sign = probe_pdg > 0 ? +1 : -1;
  const std::pair<int,int> key(target_pdg, sign);
  if (fQvalueTargetsOK.count(key)) return true;
  if (fQvalueTargetsMissing.count(key)) return false;

  const int near_pdg = target_pdg + sign*10000;
  PDGLibrary * pdglib = PDGLibrary::Instance();
  const bool has_target = pdglib->Find(target_pdg, false) != nullptr;
  const bool has_near   = pdglib->Find(near_pdg,   false) != nullptr;
  if (has_target && has_near) {
    fQvalueTargetsOK.insert(key);
    return true;
  }
  fQvalueTargetsMissing.insert(key);
  std::string missing;
  if (!has_target) missing = std::to_string(target_pdg);
  if (!has_near) missing += (missing.empty() ? "" : " and ") + std::to_string(near_pdg);
  LOG("Valencia2020MEC", pWARN)
    << "Valencia2020 TargetQValue energy shift for target " << target_pdg
    << (sign > 0 ? " (neutrino)" : " (antineutrino)") << " needs nucleus "
    << missing << ", missing from the PDG table: this MEC process is disabled "
    << "(zero cross section) for this target";
  return false;
}
//_________________________________________________________________________
void Valencia2020MECPXSec::Configure(const Registry & config)
{
  Algorithm::Configure(config);
  this->LoadConfig();
}
//____________________________________________________________________________
void Valencia2020MECPXSec::Configure(string config)
{
  Algorithm::Configure(config);
  this->LoadConfig();
}
//_________________________________________________________________________
void Valencia2020MECPXSec::LoadConfig(void)
{
  bool good_config = true;

  GetParamDef("MEC-CC-XSecScale", fXSecCCScale, 1.0);
  GetParamDef("MEC-NC-XSecScale", fXSecNCScale, 1.0); // unused: CC-only model
  GetParamDef("Include3p3h", fInclude3p3h, true);
  GetParamDef("NuWroW4SinTheta", fNuWroW4SinTheta, false);
  GetParamDef("PreFSIPrescription", fPreFSIPrescription, string("GENIE"));
  if (fPreFSIPrescription != "GENIE" && !NuWroCompatible()) {
    good_config = false;
    LOG("Valencia2020MECPXSec", pERROR) << "Unknown PreFSIPrescription: " << fPreFSIPrescription;
  }
  GetParamDef("EnergyShiftPrescription", fEnergyShiftPrescription, string("TargetQValue"));
  if (NuWroCompatible() && fEnergyShiftPrescription != "NuWro") {
    good_config = false;
    LOG("Valencia2020MECPXSec", pERROR) << "NuWro pre-FSI mode requires NuWro energy shift";
  }
  if (fEnergyShiftPrescription != "TargetQValue" && fEnergyShiftPrescription != "NuWro") {
    good_config = false;
    LOG("Valencia2020MECPXSec", pERROR)
      << "EnergyShiftPrescription must be TargetQValue or NuWro, got "
      << fEnergyShiftPrescription;
  }

  fHadronTensorModel = dynamic_cast<const HadronTensorModelI *>(this->SubAlg("HadronTensorAlg"));
  if (!fHadronTensorModel) {
    good_config = false;
    LOG("Valencia2020MECPXSec", pERROR) << "The required HadronTensorAlg does not exist.";
  }

  fUnmaskedHadronTensorModel = fHadronTensorModel;
  // Reuse the main tensor model when the Unmasked set adds nothing of its own
  // (no channel-isolation overlay): avoids loading every table twice.
  bool unmasked_differs = false;
  if (GetConfig().Exists("UnmaskedHadronTensorAlg")) {
    const RgAlg unmasked = GetConfig().GetAlg("UnmaskedHadronTensorAlg");
    const RgAlg main_alg = GetConfig().GetAlg("HadronTensorAlg");
    const Registry * own = AlgConfigPool::Instance()->FindRegistry(unmasked.name, unmasked.config);
    unmasked_differs = unmasked.name != main_alg.name ||
      (unmasked.config != main_alg.config && own && own->NEntries() > 0);
  }
  if (unmasked_differs) {
    fUnmaskedHadronTensorModel = dynamic_cast<const HadronTensorModelI *>(
      this->SubAlg("UnmaskedHadronTensorAlg"));
    if (!fUnmaskedHadronTensorModel) {
      good_config = false;
      LOG("Valencia2020MECPXSec", pERROR) << "UnmaskedHadronTensorAlg does not exist.";
    }
  }

  fXSecIntegrator = dynamic_cast<const XSecIntegratorI *>(this->SubAlg("NumericalIntegrationAlg"));
  if (!fXSecIntegrator) {
    good_config = false;
    LOG("Valencia2020MECPXSec", pERROR) << "The required NumericalIntegrationAlg does not exist.";
  }

  fQvalueShifter = nullptr;
  if (GetConfig().Exists("QvalueShifterAlg")) {
    fQvalueShifter = dynamic_cast<const QvalueShifter *>(this->SubAlg("QvalueShifterAlg"));
  }

  fMECScaleAlg = nullptr;
  if (GetConfig().Exists("MECScaleAlg")) {
    fMECScaleAlg = dynamic_cast<const XSecScaleI *>(this->SubAlg("MECScaleAlg"));
  }

  if (!good_config) {
    LOG("Valencia2020MECPXSec", pFATAL) << "Configuration has failed.";
    exit(78);
  }
}
