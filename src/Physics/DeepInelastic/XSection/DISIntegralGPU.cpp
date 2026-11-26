#include "Framework/Conventions/GBuild.h"
#ifdef __GENIE_GPU_ENABLED__
#include "Physics/DeepInelastic/XSection/DISXSec.h"
#include "Physics/Charm/XSection/AivazisCharmPXSecLO.h"
#include "Physics/Charm/XSection/BYCharmXSec.h"
#include "Physics/Charm/XSection/SlowRsclCharmDISPXSecLO.h"
#include "Physics/DeepInelastic/XSection/KNOTunedQPMDISPXSec.h"
#include "Physics/DeepInelastic/XSection/BY00StrucFunc.h"
#include "Physics/DeepInelastic/XSection/BYPDF.h"
#include "Physics/DeepInelastic/NuclearModel/BY00DISNuclearModel.h"
#include "Physics/PartonDistributions/GRV98LO.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Messenger/Messenger.h"
#include "Framework/ParticleData/PDGUtils.h"
#include "Framework/Utils/KineUtils.h"
#include "Framework/Utils/CacheBranchFx.h"
#include "gpu_spline/dis.h"
#include "gpu_spline/gpu_hadron_tensor.h"
#include "gpu_spline/gpu_status.h"
#include <gsl/gsl_integration.h>
#include <algorithm>
#include <cmath>
#include <iterator>
#include <memory>
#include <typeinfo>
#include <vector>

// Resolve only exact implementations. An independently configured PDF or
// nuclear model continues to supply its native structure functions.
const gpu_spline::GrvGrid* genie::QPMDISPXSec::BodekYangGrid(
    const Interaction& in, gpu_spline::BodekYangDIS& p) const
{
  p = {};
  const auto* sf = dynamic_cast<const BY00StrucFunc*>(fDISSFModel);
  if (!sf || typeid(*sf)!=typeid(BY00StrucFunc)) return nullptr;
  const auto& target = in.InitState().Tgt();
  const bool neutron = pdg::IsNeutron(target.HitNucPdg());
  if ((!neutron && !pdg::IsProton(target.HitNucPdg())) ||
      (neutron ? target.N()==0 : target.Z()==0) || !target.HitQrkIsSet()) return nullptr;
  if (sf->fIncludeNuclMod &&
      (!sf->fDISNuclCorr || typeid(*sf->fDISNuclCorr)!=typeid(BY00DISNuclearModel) ||
       (target.A()>=2 && !in.TestBit(kINoNuclearCorrection) && !in.TestBit(kIAssumeFreeNucleon))))
    return nullptr;
  const auto* pdf = dynamic_cast<const BYPDF*>(sf->SubAlg("PDF-Set"));
  if (!pdf || typeid(*pdf)!=typeid(BYPDF)) return nullptr;
  const auto* grv = dynamic_cast<const GRV98LO*>(pdf->fBasePDFModel);
  if (!grv || typeid(*grv)!=typeid(GRV98LO)) return nullptr;
  const int quark = target.HitQrkPdg(), flavor = std::abs(quark);
  const bool sea = target.HitSeaQrk(), up = flavor==2;
  if (flavor<1 || flavor>3 || (!sea && (quark<0 || flavor==3))) return nullptr;
  const int probe = in.InitState().ProbePdg();
  const bool nu = pdg::IsNeutrino(probe), antinu = pdg::IsAntiNeutrino(probe);
  if (in.ProcInfo().IsEM()) {
    if (!pdg::IsChargedLepton(probe)) return nullptr;
    p.f2_weight = up ? 4./9. : 1./9.;
    p.xf3_weight = 0.;
  } else {
    if (!nu && !antinu) return nullptr;
    if (in.ProcInfo().IsWeakCC()) {
      if ((nu && ((quark>0)==up)) || (antinu && ((quark<0)==up))) return nullptr;
      p.f2_weight = 2*(up ? sf->fVud2+sf->fVus2 : flavor==1 ? sf->fVud2 : sf->fVus2);
      p.xf3_weight = p.f2_weight;
    } else {
      const double axial = up ? 0.5 : -0.5;
      const double vector = axial - 2*(up ? 2./3. : -1./3.)*sf->fSin2thw;
      p.f2_weight = vector*vector+axial*axial;
      p.xf3_weight = (nu ? 2. : -2.)*vector*axial;
    }
    if (quark<0) p.xf3_weight = -p.xf3_weight;
  }
  p.flavor = flavor==3 ? 4 : (sea ? 2 : 0) + (neutron==up ? 1 : 0);
  p.a=sf->fA; p.b=sf->fB;
  p.cs[0]=sf->fCsU; p.cs[1]=sf->fCsD;
  p.cv1[0]=sf->fCv1U; p.cv1[1]=sf->fCv1D;
  p.cv2[0]=sf->fCv2U; p.cv2[1]=sf->fCv2D;
  p.qmin=std::max(sf->fQ2min,pdf->fQ2min);
  p.low_q2=sf->fLowQ2CutoffF1F2;
  p.proton2=constants::kProtonMass2;
  p.nucleon2=constants::kNucleonMass2;
  if (pdf->fApplyDelta) {
    p.pdf_delta[0]=pdf->fX0;
    p.pdf_delta[1]=pdf->fX1;
    p.pdf_delta[2]=pdf->fX2;
  }
  p.up_scale=pdf->fUpScale; p.down_scale=pdf->fDownScale;
  p.use_r=sf->fIncludeR;
  p.bjorken_relations=sf->fUse2016Corrections;
  return grv->GpuGrid();
}

bool genie::DISXSec::PartonIntegralGPU(const XSecAlgorithmI* model, const Interaction& in,
                                       Range1D_t wr, Range1D_t qr, double& result) const
{
  using namespace constants;
  if (!gpuspline::GpuHadronTensor::IsGpuEnabled() || in.TestBit(kISkipKinematicChk))
    return false;
  const auto* kno = dynamic_cast<const KNOTunedQPMDISPXSec*>(model);
  if (kno && (typeid(*kno) != typeid(KNOTunedQPMDISPXSec) ||
              (!kno->fUseCache && typeid(*kno->fHadronizationModel) != typeid(AGKYLowW2019))))
    return false;
  const auto* qpm = kno ? kno->fDISModel : dynamic_cast<const QPMDISPXSec*>(model);
  const auto* by_charm=typeid(*model)==typeid(BYCharmXSec) ? static_cast<const BYCharmXSec*>(model) : nullptr;
  const auto& init = in.InitState();
  const auto& target = init.Tgt();
  const bool cc = in.ProcInfo().IsWeakCC(), em = in.ProcInfo().IsEM();
  if (!cc && !em && !in.ProcInfo().IsWeakNC()) return false;
  const double E = init.ProbeE(kRfHitNucRest), M = target.HitNucMass();
  const double ml = in.FSPrimLepton()->Mass(), boson = cc ? kMw2 : kMz2;
  gpu_spline::DISKinematics params{E,M,ml*ml,0.,boson,em,
                                    cc && pdg::IsAntiNeutrino(init.ProbePdg())};
  gpu_spline::BodekYangDIS by{};
  gpu_spline::CharmDIS charm{};
  const gpu_spline::GrvGrid* grid=nullptr;
  double scale=1.;
  const bool proton=pdg::IsProton(target.HitNucPdg());
  if (qpm) {
    if (typeid(*qpm)!=typeid(QPMDISPXSec) || !qpm->ValidProcess(&in)) return false;
    const double g2 = em ? kAem2*kPi2/(2*qpm->fSin48w) : kGF2*boson*boson;
    params.coupling = g2*M*E/kPi;
    if (!in.TestBit(kIAssumeFreeNucleon)) {
      scale = cc ? qpm->fCCScale : (em ? qpm->fEMScale : qpm->fNCScale);
      scale *= proton ? target.Z() : target.N();
    }
    grid=qpm->BodekYangGrid(in,by);
  } else if (by_charm) {
    if (!cc || !by_charm->ValidProcess(&in) || !target.HitQrkIsSet()) return false;
    params.coupling=kGF2*kMw2*kMw2*M*E/kPi;
    if (!in.TestBit(kIAssumeFreeNucleon)) scale=proton ? target.Z() : target.N();
  } else {
    if (!cc || (!proton && !pdg::IsNeutron(target.HitNucPdg()))) return false;
    const PDFModelI* pdf=nullptr;
    double vcd2, vcs2;
    if (typeid(*model)==typeid(AivazisCharmPXSecLO)) {
      const auto& m=static_cast<const AivazisCharmPXSecLO&>(*model);
      pdf=m.fPDFModel; charm.mass2=m.fMc2; vcd2=m.fVcd2; vcs2=m.fVcs2;
    } else if (typeid(*model)==typeid(SlowRsclCharmDISPXSecLO)) {
      const auto& m=static_cast<const SlowRsclCharmDISPXSecLO&>(*model);
      pdf=m.fPDFModel; charm.mass2=m.fMc2; vcd2=m.fVcd2; vcs2=m.fVcs2;
      charm.slow_rescaling=true;
      if (!in.TestBit(kIAssumeFreeNucleon)) scale=proton ? target.Z() : target.N();
    } else return false;
    if (!pdf || typeid(*pdf)!=typeid(GRV98LO)) return false;
    grid=static_cast<const GRV98LO*>(pdf)->GpuGrid();
    if (!grid) return false;
    params.coupling=kGF2/kPi;
    charm.down_index=proton ? 1 : 0;
    const bool anti=pdg::IsAntiNeutrino(init.ProbePdg());
    const bool set=target.HitQrkIsSet(), sea=target.HitSeaQrk();
    const int q=set ? target.HitQrkPdg() : 0;
    const int down=anti ? -1 : 1, strange=anti ? -3 : 3;
    charm.valence_weight=!anti && (!set || (q==down && !sea)) ? vcd2 : 0.;
    charm.sea_weight=!set || (q==down && sea) ? vcd2 : 0.;
    charm.strange_weight=!set || (q==strange && sea) ? vcs2 : 0.;
    if (charm.valence_weight+charm.sea_weight+charm.strange_weight==0.) return false;
  }
  if (scale < 0. || !(wr.max > wr.min && qr.max > qr.min)) return false;
  const double rest_mass = init.Tgt().HitNucP4().M();
  Interaction scan(in);
  // Interaction's copy constructor copies its physics records, excluding TObject bits.
  scan.SetBit(kINoNuclearCorrection,in.TestBit(kINoNuclearCorrection));
  scan.SetBit(kIAssumeFreeNucleon,in.TestBit(kIAssumeFreeNucleon));
  scan.SetBit(kISkipProcessChk,in.TestBit(kISkipProcessChk));
  std::vector<double> edges{wr.min,wr.max};
  if (kno) {
    for (double w : {kNeutronMass+kPionMass+1.e-3,kno->fWcut})
      if (w>wr.min && w<wr.max) edges.push_back(w);
    if (!kno->fUseCache) {
      // AGKY's maximum multiplicity changes at integer pion thresholds.
      for (int i=1; i<=18; ++i) {
        const double w = kNeutronMass+i*kPionMass;
        if (w>wr.min && w<wr.max && w<kno->fWcut) edges.push_back(w);
      }
    }
    std::sort(edges.begin(),edges.end());
  }
  int stable = 0;
  size_t used = 0;
  double previous = 0.;
  const CacheBranchFx* suppression_cache = nullptr;
  try {
    for (int n=12; n<=768; n*=2) {
      const size_t count = (edges.size()-1)*n*n;
      if (fGSLMaxEval<=0 || used+count > static_cast<size_t>(fGSLMaxEval)) return false;
      std::unique_ptr<gsl_integration_glfixed_table,decltype(&gsl_integration_glfixed_table_free)>
        rule(gsl_integration_glfixed_table_alloc(n), gsl_integration_glfixed_table_free);
      if (!rule) return false;
      std::vector<double> u(n), w(n);
      for (int i=0; i<n; ++i) gsl_integration_glfixed_point(0,1,i,&u[i],&w[i],rule.get());
      std::vector<gpu_spline::DISPoint> points;
      std::vector<gpu_spline::DISRow> rows;
      if (grid) rows.reserve((edges.size()-1)*n);
      else points.reserve(count);
      for (size_t panel=1; panel<edges.size(); ++panel) {
        const double dw = edges[panel]-edges[panel-1];
        for (int i=0; i<n; ++i) {
          const double W = edges[panel-1]+dw*std::pow(std::sin(kPi*u[i]/2),2);
          scan.KinePtr()->SetW(W);
          // BYCharmXSec evaluates the full rectangular domain passed by DISXSec.
          // Its differential model does not impose the Q2 limit at fixed W.
          const auto limits = by_charm ? qr : scan.PhaseSpace().Q2Lim_W();
          const double lower = std::max(qr.min,limits.min), upper = std::min(qr.max,limits.max);
          if (lower<0. || upper<=lower) continue;
          // EM has a photon pole. Use log(Q2) there, log(1+Q2) for weak currents.
          const double offset = em ? 0. : 1.;
          if (lower+offset <= 0.) return false;
          const double loglo = std::log(lower+offset), span = std::log(upper+offset)-loglo;
          double weight = scale*dw*(kPi/2)*std::sin(kPi*u[i])*w[i]*span;
          if (kno) {
            scan.KinePtr()->SetQ2(std::exp(loglo+span*u[0])-offset);
            utils::kinematics::UpdateXYFromWQ2(&scan);
            weight *= kno->DISRESJoinSuppressionFactor(&scan,&suppression_cache);
          }
          if (weight==0.) continue;
          if (grid) {
            rows.push_back({W,loglo,span,weight});
            continue;
          }
          for (int j=0; j<n; ++j) {
            const double q2 = std::exp(loglo+span*u[j])-offset;
            scan.KinePtr()->SetQ2(q2);
            utils::kinematics::UpdateXYFromWQ2(&scan);
            const double jac = utils::kinematics::Jacobian(&scan,kPSxyfE,kPSWQ2fE);
            const double point_weight=weight*jac*(q2+offset)*w[j];
            if (by_charm) {
              by_charm->Calculate(&scan);
              points.push_back({scan.Kine().x(),scan.Kine().y(),by_charm->fF1,by_charm->fF2,
                                by_charm->fF3,by_charm->fF4,by_charm->fF5,point_weight});
            } else {
              qpm->fDISSF.Calculate(&scan);
              const auto& f=qpm->fDISSF;
              points.push_back({scan.Kine().x(),scan.Kine().y(),f.F1(),f.F2(),f.F3(),f.F4(),f.F5(),point_weight});
            }
          }
        }
      }
      used += count;
      const int device = gpuspline::GpuHadronTensor::DefaultDevice();
      double sum;
      if (grid && !qpm) sum=gpu_spline::CharmDISIntegral(params,rest_mass,charm,*grid,rows.data(),
                                                  rows.size(),u.data(),w.data(),n,device);
      else if (grid) sum=gpu_spline::BodekYangIntegral(params,rest_mass,by,*grid,rows.data(),
                                                       rows.size(),u.data(),w.data(),n,device);
      else sum=gpu_spline::DISIntegral(params,points.data(),points.size(),device);
      if (!std::isfinite(sum) || sum<0.) return false;
      if (n == 12 && suppression_cache) {
        // The native linear spline smooths each multiplicity step across
        // two adjacent tabulated masses. Resolve both ends of those ramps.
        const auto& knots = suppression_cache->Map();
        auto split_ramp = [&](double threshold) {
          const auto upper = knots.lower_bound(threshold);
          if (upper == knots.begin() || upper == knots.end()) return;
          for (double mass : {std::prev(upper)->first,upper->first})
            if (wr.min < mass && mass < wr.max && mass < kno->fWcut) edges.push_back(mass);
        };
        for (int i=1; i<=18; ++i) split_ramp(kNeutronMass+i*kPionMass);
        split_ramp(kno->fWcut);
        std::sort(edges.begin(),edges.end());
        edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
      }
      stable = sum>0. && std::abs(sum-previous)<=fGSLRelTol*sum ? stable+1 : 0;
      if (stable>=2 && static_cast<long>(used)>=fGSLMinEval) {
        result = sum;
        gpu_spline::RecordDeviceIntegral();
        LOG("DISXSec",pINFO) << "GPU DIS integral converged at order " << n
                            << (!grid ? " (native structure functions)" : qpm ? " (device Bodek-Yang PDFs)" : " (device GRV98 charm)");
        return true;
      }
      previous = sum;
    }
  } catch (const gpu_spline::GpuDeviceError& e) {
    if (gpu_spline::DisableGpu(e.what())) LOG("DISXSec",pWARN) << e.what();
  }
  return false;
}
#else
#include "Physics/DeepInelastic/XSection/QPMDISPXSec.h"
const gpu_spline::GrvGrid* genie::QPMDISPXSec::BodekYangGrid(
    const Interaction&, gpu_spline::BodekYangDIS&) const { return nullptr; }
#endif
