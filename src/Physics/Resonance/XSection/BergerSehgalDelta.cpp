#include "Physics/Resonance/XSection/BergerSehgalDelta.h"
#ifdef __GENIE_GPU_ENABLED__
#include "Physics/Resonance/XSection/BergerSehgalRESPXSec2014.h"
#include "Physics/Resonance/XSection/ReinSehgalRESPXSec.h"
#include "Physics/NuclearState/FermiMomentumTablePool.h"
#include "Physics/NuclearState/FermiMomentumTable.h"
#include "Physics/NuclearState/NuclearUtils.h"
#include "Framework/Numerical/Spline.h"
#include "Physics/Resonance/XSection/KuzminLyubushkinNaumovRESPXSec2014.h"
#include "Physics/Resonance/XSection/RSHelicityAmplModelI.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Messenger/Messenger.h"
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Framework/ParticleData/PDGUtils.h"
#include "Framework/Utils/BWFunc.h"
#include "Framework/Conventions/Controls.h"
#include "gpu_spline/gpu_hadron_tensor.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <gsl/gsl_integration.h>
#include <typeinfo>

using namespace genie;

bool BergerSehgalDelta::Prepare(const XSecAlgorithmI* model, const Interaction* in)
{
  // Preserve the generator's established specialized CC Delta path.
  return in && in->ExclTag().Resonance() == kP33_1232 && in->ProcInfo().IsWeakCC() &&
         model && typeid(*model) == typeid(BergerSehgalRESPXSec2014) && PrepareForSpline(model,in) && fDelta;
}

bool BergerSehgalDelta::PrepareForSpline(const XSecAlgorithmI* model, const Interaction* in)
{
  if (!model || !in || !gpuspline::GpuHadronTensor::IsGpuEnabled() ||
      !model->ValidProcess(in) || !in->PhaseSpace().IsAboveThreshold()) return false;
  const auto res = in->ExclTag().Resonance();
  if (res < kP33_1232 || res > kF17_1970) return false;
  fResponse = {};
  fGammaWidth = false;
  if (typeid(*model) == typeid(ReinSehgalRESPXSec)) {
    const auto& rs = static_cast<const ReinSehgalRESPXSec&>(*model);
    fResponse.rein_sehgal = true;
    fGammaWidth = utils::res::IsDelta(res);
    if (!PrepareCommon(rs,in)) return false;
    if (rs.fUsingNuTauScaling && in->ProcInfo().IsWeakCC()) {
      const int probe = in->InitState().ProbePdg();
      const auto* spline = pdg::IsNuTau(probe) ? rs.fNuTauRdSpl :
                           pdg::IsAntiNuTau(probe) ? rs.fNuTauBarRdSpl : nullptr;
      if (spline && fResponse.form.energy < spline->XMax())
        fResponse.form.coupling *= spline->Evaluate(fResponse.form.energy);
    }
    return true;
  }
  if (typeid(*model) != typeid(BergerSehgalRESPXSec2014) &&
      typeid(*model) != typeid(KuzminLyubushkinNaumovRESPXSec2014)) return false;
  const auto& m = static_cast<const BSKLNBaseRESPXSec2014&>(*model);
  fResponse.pion_pole = m.fBRS;
  fResponse.schwinger_vector = !m.fGVMiniBooNE && m.fGVSaritaSchwinger;
  fResponse.schwinger_axial = !m.fGAMiniBooNE && m.fGASaritaSchwinger;
  fResponse.axial_correction = fResponse.schwinger_axial ? m.fcII/m.fMb2 : 0.;
  auto& form = fResponse.form;
  form.ca50=m.fCa50; form.cv3=m.fCv3; form.cv4=m.fCv4;
  form.cv51=m.fCv51; form.cv52=m.fCv52;
  form.tuned_vector=m.fGVMiniBooNE;
  form.tuned_axial=m.fGAMiniBooNE;
  return PrepareCommon(m,in);
}

template<class Model>
bool BergerSehgalDelta::PrepareCommon(const Model& m, const Interaction* in)
{
  const auto res = in->ExclTag().Resonance();
  const InitialState& init = in->InitState();
  const Target& tgt = init.Tgt();
  const bool free = in->TestBit(kIAssumeFreeNucleon);
  const bool cc = in->ProcInfo().IsWeakCC(), em = in->ProcInfo().IsEM();
  if (!cc && !em && !in->ProcInfo().IsWeakNC()) return false;
  const int probe = init.ProbePdg();
  const bool anti = pdg::IsAntiNeutrino(probe) || pdg::IsPosChargedLepton(probe);
  const bool proton = pdg::IsProton(tgt.HitNucPdg());
  if (!(anti || pdg::IsNeutrino(probe) || pdg::IsNegChargedLepton(probe)) ||
      (!proton && !pdg::IsNeutron(tgt.HitNucPdg()))) return false;
  const double centers = free ? 1 : (proton ? tgt.Z() : tgt.N());
  const double isospin = (cc && proton != anti) ? (utils::res::IsDelta(res) ? 3. : 0.) : 1.;
  const double g2 = em ? 8*constants::kAem2*constants::kPi2 :
                    (cc ? constants::kGF2*m.fVud2 : constants::kGF2);
  const double scale = em ? m.fXSecScaleEM : (cc ? m.fXSecScaleCC : m.fXSecScaleNC);
  if (m.fUsePauliBlocking && !free && tgt.A()!=1) {
    if (tgt.A()<6 || !m.fUseRFGParametrization) {
      const auto* table = FermiMomentumTablePool::Instance()->GetTable(m.fKFTable);
      fResponse.fermi_momentum = table->FindClosestKF(pdg::IonPdgCode(tgt.A(),tgt.Z()),tgt.HitNucPdg());
    } else {
      fResponse.fermi_momentum = utils::nuclear::FermiMomentumForIsoscalarNucleonParametrization(tgt)
                               * std::pow(2.*centers/tgt.A(),1./3.);
    }
    if (fResponse.fermi_momentum<=0. && fResponse.rein_sehgal) return false;
  }
  fDelta = cc && res==kP33_1232 && fResponse.pion_pole && !fResponse.schwinger_vector &&
           !fResponse.schwinger_axial && fResponse.fermi_momentum==0.;
  auto& form = fResponse.form;
  form.energy=init.ProbeE(kRfHitNucRest); form.nucleon_mass=tgt.HitNucMass();
  form.lepton_mass=in->FSPrimLepton()->Mass(); form.ma2=m.fMa2; form.mv2=m.fMv2;
  form.zeta=m.fZeta; form.coupling=g2/((fDelta ? 16 : 8)*constants::kPi)*scale*centers*isospin;
  form.pion_mass2=constants::kPionMass2; form.antineutrino=anti;
  fResponse.level = utils::res::ResonanceIndex(res);
  fResponse.omega = m.fOmega;
  fResponse.massive_current = cc && !fResponse.rein_sehgal;
  fResponse.electromagnetic = em;
  if (!fDelta) {
    // At lambda=1 the unit FKR vectors give exactly the linear coefficients
    // of the native helicity model, including its configured Weinberg angle.
    const auto* helicities = cc ? m.fHAmplModelCC : (em ?
        (proton ? m.fHAmplModelEMp : m.fHAmplModelEMn) :
        (proton ? m.fHAmplModelNCp : m.fHAmplModelNCn));
    double FKR::* const fields[] = {&FKR::Rplus, &FKR::Rminus, &FKR::R,
        &FKR::Tplus, &FKR::Tminus, &FKR::T, &FKR::S, &FKR::B, &FKR::C};
    for (int j = 0; j < gpu_spline::TermCount; ++j) {
      FKR basis;
      basis.Lamda = 1.;
      basis.*fields[j] = 1.;
      const auto& a = helicities->Compute(res,basis);
      const double values[] = {a.AmpPlus1(),a.AmpPlus3(),a.AmpMinus1(),
                               a.AmpMinus3(),a.Amp0Plus(),a.Amp0Minus()};
      for (int i = 0; i < 6; ++i) fResponse.amplitudes[i][j] = values[i];
    }
  }
  fMass = utils::res::Mass(res);
  fWidth = utils::res::Width(res);
  fOrbital = utils::res::OrbitalAngularMom(res);
  fNorm = m.fNormBW ? utils::res::BWNorm(res, m.fN0ResMaxNWidths,
                                         m.fN2ResMaxNWidths, m.fGnResMaxNWidths) : 1.;
  fWghtBW = m.fWghtBW;
  fJoin = m.fUsingDisResJoin ? m.fWcut : std::numeric_limits<double>::infinity();
  // In the reference model even an N=0 resonance passes through the general width cut.
  const double widths = fResponse.level == 0 ? m.fN0ResMaxNWidths :
                        (fResponse.level == 2 ? m.fN2ResMaxNWidths : m.fGnResMaxNWidths);
  fWidthLimit = m.fNormBW ? fMass+std::min(widths,m.fGnResMaxNWidths)*fWidth
                          : std::numeric_limits<double>::infinity();
  return true;
}

double BergerSehgalDelta::WLimit() const { return std::min(fJoin, fWidthLimit); }

double BergerSehgalDelta::WThreshold() const
{
  // The L=1 running width in BreitWignerL vanishes below the N pi0 threshold
  // throughout the physical GENIE resonance W range.
  return fWghtBW ? constants::kNucleonMass+(fGammaWidth ? 0. : constants::kPi0Mass) : 0.;
}

double BergerSehgalDelta::WWeight(double W) const
{
  if (W >= fJoin || W > fWidthLimit) return 0.;
  if (!fWghtBW) return 1.;
  if (fGammaWidth) return utils::bwfunc::BreitWignerLGamma(W,fOrbital,fMass,fWidth,fNorm);
  return utils::bwfunc::BreitWignerL(W,fOrbital,fMass,fWidth,fNorm);
}

bool BergerSehgalDelta::TryIntegral(const XSecAlgorithmI* model, const Interaction* in,
    double wmin, double wmax, double qmin, double qmax, double relTol, int maxEval, double& result)
{
  if (!PrepareForSpline(model,in)) return false;
  using constants::kPi;
  const double wLow = std::max(wmin,WThreshold());
  double wHigh = std::min(wmax,WLimit());
  if (wHigh <= wLow || Vanishes()) { result=0.; return true; }
  Interaction scan(*in);
  // At fixed neutrino energy the weak inelastic Q2 interval shrinks with W.
  // GENIE's minimum Q2 cut can close it before the nominal W endpoint.
  // Locate that endpoint before applying the smooth quadrature map.
  if (in->ProcInfo().IsWeak()) {
    auto has_phase_space = [&](double W) {
      scan.KinePtr()->SetW(W);
      const auto q = scan.PhaseSpace().Q2Lim_W();
      return q.min >= 0. && std::min(qmax,q.max) > std::max(qmin,q.min);
    };
    if (has_phase_space(wLow) && !has_phase_space(wHigh)) {
      double low = wLow;
      for (;;) {
        const double mid = low + (wHigh-low)/2;
        if (mid == low || mid == wHigh) break;
        if (has_phase_space(mid)) low = mid;
        else wHigh = mid;
      }
    }
  }
  std::vector<double> edges{wLow};
  if (in->ProcInfo().IsWeakCC()) {
    // At forward scattering E_l - |p_l| = (Q2 + m_l^2)/(2 E_nu).
    // Here the physical lower Q2 bound crosses the integrator's fixed cut.
    const double cut = std::max(qmin,controls::kMinQ2Limit);
    const double mass = in->InitState().Tgt().HitNucP4().M();
    const double ml = fResponse.form.lepton_mass, energy = fResponse.form.energy;
    const double minus = (cut+ml*ml)/(2*energy);
    if (minus > 0. && minus < ml) {
      const double lepton_energy = 0.5*(minus+ml*ml/minus);
      const double w2 = mass*mass+2*mass*(energy-lepton_energy)-cut;
      if (w2 > wLow*wLow && w2 < wHigh*wHigh) edges.push_back(std::sqrt(w2));
    }
  }
  edges.push_back(wHigh);
  const int panels = static_cast<int>(edges.size())-1;
  // Open Gauss-Legendre nodes avoid evaluating singular helicity endpoints.
  // Smooth the W endpoints and integrate in log(1+Q2/GeV^2) to resolve
  // the form factors even when the incident energy is hundreds of GeV.
  double previous = 0.;
  int used = 0, stable = 0;
  for (int n=16; n<=2048 && panels*n*n<=maxEval-used; n*=2) {
    std::unique_ptr<gsl_integration_glfixed_table, decltype(&gsl_integration_glfixed_table_free)>
      table(gsl_integration_glfixed_table_alloc(n), gsl_integration_glfixed_table_free);
    if (!table) break;
    std::vector<double> nodes(n), weights(n);
    for (int i=0; i<n; ++i)
      gsl_integration_glfixed_point(0.,1.,i,&nodes[i],&weights[i],table.get());
    std::vector<gpu_spline::ResonanceRow> rows;
    rows.reserve(panels*n);
    for (int panel=0; panel<panels; ++panel) {
      const double wSpan = edges[panel+1]-edges[panel];
      for (int i=0; i<n; ++i) {
        const double angle = kPi*nodes[i];
        const double W = edges[panel] + wSpan*std::pow(std::sin(0.5*angle),2);
        scan.KinePtr()->SetW(W);
        Range1D_t q = scan.PhaseSpace().Q2Lim_W();
        q.min = std::max(q.min,qmin);
        q.max = std::min(q.max,qmax);
        if (q.min<0. || q.max<=q.min) continue;
        const double lo = std::log1p(q.min), span = std::log1p(q.max)-lo;
        const double rowWeight = weights[i]*wSpan*(kPi/2)*std::sin(angle)*WWeight(W)*span;
        rows.push_back({W,lo,span,rowWeight});
      }
    }
    double sum;
    try {
      const int device = gpuspline::GpuHadronTensor::DefaultDevice();
      sum = fDelta ? gpu_spline::DeltaRowIntegral(fResponse.form,rows.data(),rows.size(),
                                                  nodes.data(),weights.data(),n,device)
                   : gpu_spline::ResonanceRowIntegral(fResponse,rows.data(),rows.size(),
                                                      nodes.data(),weights.data(),n,device);
    } catch (const gpu_spline::GpuDeviceError& e) {
      if (gpu_spline::DisableGpu(e.what())) LOG("BergerSehgalDelta",pWARN) << e.what();
      return false;
    }
    if (!std::isfinite(sum) || sum < 0.) return false;
    used += panels*n*n;
    stable = sum>0. && std::abs(sum-previous)<=relTol*sum ? stable+1 : 0;
    if (stable==2) {
      gpu_spline::RecordDeviceIntegral();
      LOG("ReinSehgalResCF",pINFO) << "GPU resonance integral converged at order " << n;
      result = sum;
      return true;
    }
    previous = sum;
  }
  return false;
}

bool BergerSehgalDelta::Batch(const std::vector<gpu_spline::DeltaPoint>& points,
                               std::vector<double>& xs) const
{
  xs.resize(points.size());
  try {
    const int device = gpuspline::GpuHadronTensor::DefaultDevice();
    if (fDelta)
      gpu_spline::DeltaCrossSections(fResponse.form, points.data(), points.size(), xs.data(), device);
    else
      gpu_spline::ResonanceCrossSections(fResponse, points.data(), points.size(), xs.data(), device);
  } catch (const gpu_spline::GpuDeviceError& e) {
    if (gpu_spline::DisableGpu(e.what())) LOG("BergerSehgalDelta",pWARN) << e.what();
    return false;
  }
  return std::all_of(xs.begin(), xs.end(), [](double x) { return std::isfinite(x) && x>=0.; });
}
#endif
