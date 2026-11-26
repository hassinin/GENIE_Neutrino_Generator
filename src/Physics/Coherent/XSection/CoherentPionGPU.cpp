#include "Framework/Conventions/GBuild.h"
#ifdef __GENIE_GPU_ENABLED__
#include "Physics/Coherent/XSection/COHXSec.h"
#include "Physics/Coherent/XSection/BergerSehgalCOHPiPXSec2015.h"
#include "Physics/Coherent/XSection/CoherentPionIntegral.h"
#include "Physics/Coherent/XSection/ReinSehgalCOHPiPXSec.h"
#include "Physics/Coherent/XSection/BergerSehgalFMCOHPiPXSec2015.h"
#include "Framework/Conventions/Units.h"
#include "Framework/Utils/HadXSUtils.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Messenger/Messenger.h"
#include "Framework/Utils/KineUtils.h"
#include "gpu_spline/coherent_pion.h"
#include "gpu_spline/gpu_hadron_tensor.h"
#include "gpu_spline/gpu_status.h"
#include <gsl/gsl_integration.h>
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

bool genie::COHXSec::BergerPionIntegral(const BergerSehgalCOHPiPXSec2015& model,
                                        const Interaction& in, double& result) const
{
  if (!gpuspline::GpuHadronTensor::IsGpuEnabled() || in.TestBit(kISkipKinematicChk))
    return false;
  const double E = in.InitState().ProbeE(kRfLab), M = in.InitState().Tgt().Mass();
  const double ml = in.FSPrimLepton()->Mass();
  const bool charged = in.ProcInfo().IsWeakCC();
  const double mpi = charged ? constants::kPionMass : constants::kPi0Mass;
  const auto yl = in.PhaseSpace().YLim(), xl = in.PhaseSpace().XLim();
  if (yl.min >= yl.max || fQ2Max <= controls::kASmallNum) return false;

  // Split at the transition between the measured pion-carbon fit and the
  // high-energy pion-nucleon parametrization, and at its momentum breaks.
  std::vector<double> edges = {yl.min, yl.max};
  for (double epi : {mpi+1.+mpi*mpi/(2*M), std::hypot(mpi,1.2),
                     std::hypot(mpi,1.5), std::hypot(mpi,1.9)}) {
    const double y = epi/E;
    if (yl.min < y && y < yl.max) edges.push_back(y);
  }
  for (double tpi : utils::hadxs::berger::PionNucleusEnergyBins()) {
    const double y=(mpi+tpi+mpi*mpi/(2*M))/E;
    if (yl.min<y && y<yl.max) edges.push_back(y);
  }
  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(),edges.end()),edges.end());

  Interaction scan(in);
  scan.SetBit(kISkipProcessChk);
  scan.SetBit(kISkipKinematicChk); // bounds below implement COH's x and y checks
  double previous = 0.;
  int stable = 0, used = 0;
  try {
    for (int n = 8; n <= 512; n *= 2) {
      std::unique_ptr<gsl_integration_glfixed_table, decltype(&gsl_integration_glfixed_table_free)>
        rule(gsl_integration_glfixed_table_alloc(n), gsl_integration_glfixed_table_free);
      if (!rule) return false;
      std::vector<double> u(n), w(n);
      for (int i = 0; i < n; ++i)
        gsl_integration_glfixed_point(0., 1., i, &u[i], &w[i], rule.get());
      std::vector<CoherentPionIntegral> points;
      for (size_t panel = 1; panel < edges.size(); ++panel) {
        const double dy = edges[panel] - edges[panel-1];
        for (int i = 0; i < n; ++i) {
          const double y = edges[panel-1] + dy*u[i], epi = y*E;
          scan.KinePtr()->Sety(y);
          const double lo = std::max({controls::kASmallNum, 2*M*epi*xl.min,
                                      charged ? ml*ml*y/(1.-y) : 0.});
          const double hi = std::min({fQ2Max, 2*M*epi*xl.max, 4*E*E*(1.-y),
                                      2*M*(epi-mpi)-mpi*mpi});
          if (hi <= lo) continue;
          const double transition = 2*M*(epi-mpi-1.) - mpi*mpi;
          const double qedges[] = {lo, std::max(lo, std::min(hi,transition)), hi};
          for (int part = 0; part < 2; ++part) {
            const double dq = qedges[part+1]-qedges[part];
            if (dq == 0.) continue;
            if (static_cast<long>(used) + static_cast<long>(points.size()) + n > fGSLMaxEval)
              return false;
            for (int j = 0; j < n; ++j) {
              const double q2 = qedges[part]+dq*u[j]*u[j];
              scan.KinePtr()->SetQ2(q2);
              utils::kinematics::UpdateXFromQ2Y(&scan);
              points.emplace_back();
              model.Differential(&scan, kPSQ2yfE, &points.back());
              points.back().scale *= dy*w[i] * 2*dq*u[j]*w[j];
            }
          }
        }
      }
      if (points.empty()) return false;
      std::vector<double> values(points.size());
      gpu_spline::CoherentPionIntegrals(points.data(), points.size(), values.data(),
                                        gpuspline::GpuHadronTensor::DefaultDevice());
      double sum = 0.;
      for (double v : values) {
        if (!std::isfinite(v) || v < 0.) return false;
        sum += v;
      }
      if (!std::isfinite(sum)) return false;
      used += points.size();
      stable = sum > 0. && std::abs(sum-previous) <= fGSLRelTol*sum ? stable+1 : 0;
      if (stable >= 2 && used >= fGSLMinEval) {
        gpu_spline::RecordDeviceIntegral();
        LOG("COHXSec",pINFO) << "GPU coherent pion integral converged at order " << n;
        result = sum;
        return true;
      }
      previous = sum;
    }
  } catch (const gpu_spline::GpuDeviceError& e) {
    if (gpu_spline::DisableGpu(e.what())) LOG("COHXSec",pWARN) << e.what();
  }
  return false;
}

bool genie::COHXSec::PionRowIntegral(const XSecAlgorithmI& model, const Interaction& in,
                                    double& result) const
{
  using namespace constants;
  using namespace utils::hadxs;
  if (!gpuspline::GpuHadronTensor::IsGpuEnabled() || in.TestBit(kISkipKinematicChk)) return false;
  const auto* fm = dynamic_cast<const BergerSehgalFMCOHPiPXSec2015*>(&model);
  const auto* rs = dynamic_cast<const ReinSehgalCOHPiPXSec*>(&model);
  if (typeid(model)!=typeid(BergerSehgalFMCOHPiPXSec2015) &&
      typeid(model)!=typeid(ReinSehgalCOHPiPXSec)) return false;
  const bool cc=in.ProcInfo().IsWeakCC();
  const auto& init=in.InitState();
  const double A=init.Tgt().A(), M=init.Tgt().Mass(), E=init.ProbeE(kRfLab);
  const double mpi=(fm && !cc) ? kPi0Mass : kPionMass, mpi2=mpi*mpi;
  const double ro=(fm ? fm->fRo : rs->fRo)*units::fermi, a13=std::pow(A,1./3.);
  const double ma=fm ? fm->fMa : rs->fMa, ml=in.FSPrimLepton()->Mass();
  const double slope=0.33333*ro*ro*a13*a13, attenuation=9*a13/(16*kPi*ro*ro);
  const gpu_spline::CoherentModel params{E,M,kNucleonMass,mpi2,kPionMass2,ml*ml,
                         ma*ma,slope,fm ? fm->fCos8c2 : 1.,fm!=nullptr,cc,fm || rs->fModPCAC};
  const auto xl=in.PhaseSpace().XLim(), yl=in.PhaseSpace().YLim();
  if (yl.min>=yl.max || xl.min>=xl.max) return false;
  std::vector<double> edges{yl.min,yl.max};
  auto split=[&](double epi) {
    const double y=epi/E;
    if (y>yl.min && y<yl.max) edges.push_back(y);
  };
  split(mpi);
  if (rs) {
    // The tabulated pion-nucleon cross sections interpolate in log momentum.
    for (int i=0; i<kInelNDataPoints; ++i)
      split(std::hypot(mpi,std::pow(10.,kInelMinLog10P+i*kIneldLog10P)));
  } else {
    for (double tpi : berger::PionNucleusEnergyBins()) split(mpi+tpi);
  }
  std::sort(edges.begin(),edges.end());
  edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
  double previous=0.;
  size_t used=0;
  int stable=0;
  try {
    for (int n=8; n<=512; n=fm ? n+n/2 : 2*n) {
      std::unique_ptr<gsl_integration_glfixed_table,decltype(&gsl_integration_glfixed_table_free)>
        rule(gsl_integration_glfixed_table_alloc(n),gsl_integration_glfixed_table_free);
      if (!rule) return false;
      std::vector<double> u(n), weights(n);
      for (int j=0; j<n; ++j) gsl_integration_glfixed_point(0,1,j,&u[j],&weights[j],rule.get());
      // Resolve the carbon data in separate y panels. The smooth Q2
      // integrand needs fewer nodes than the low-|t| peak.
      const int ny=fm ? n/2 : n;
      std::unique_ptr<gsl_integration_glfixed_table,decltype(&gsl_integration_glfixed_table_free)>
          yrule(gsl_integration_glfixed_table_alloc(ny),gsl_integration_glfixed_table_free);
      if (!yrule) return false;
      std::vector<double> uy(ny),wy(ny);
      for (int i=0; i<ny; ++i) gsl_integration_glfixed_point(0,1,i,&uy[i],&wy[i],yrule.get());
      std::vector<gpu_spline::CoherentRow> rows;
      for (size_t k=1; k<edges.size(); ++k) for (int i=0; i<ny; ++i) {
        const double dy=edges[k]-edges[k-1], y=edges[k-1]+dy*uy[i], nu=y*E;
        if (nu<=mpi) continue;
        const double weight=wy[i]*dy;
        const double pcac_min=cc && params.modified_pcac ? ml*ml*y/(1-y) : 0.;
        if (rs) {
          const double lo=std::max(xl.min,pcac_min/(2*kNucleonMass*nu));
          if (lo>=xl.max) continue;
          const double sig=TotalPionNucleonXSec(nu);
          gpu_spline::CoherentRow row{};
          row.y=y; row.lower=lo; row.span=xl.max-lo;
          row.weight=weight*kGF2*kNucleonMass/(32*kPi3)*std::pow(0.93*mpi,2)*A*A
              *E*(1-y)*sig*sig*(1+rs->fReIm*rs->fReIm)*std::exp(-attenuation*InelasticPionNucleonXSec(nu));
          rows.push_back(row);
        } else {
          const double tmin=controls::kASmallNum;
          const double change=std::max(tmin,std::min(fTMax,2*M*(nu-mpi-1.)));
          const double tedges[]={tmin,change,fTMax};
          for (int part=0; part<2; ++part) for (int j=0; j<n; ++j) {
            const double dt=tedges[part+1]-tedges[part];
            if (dt<=0.) continue;
            const double t=tedges[part]+dt*u[j]*u[j], recoil=t/(2*M), epi=nu-recoil;
            const double ppi=std::sqrt(std::max(0.,epi*epi-mpi2));
            const double width=2*std::abs(recoil*epi-ppi*std::sqrt(recoil*recoil+t));
            // |cos(theta_pi)| <= 1 and the native x, COM-momentum and leptonic limits.
            const double lo=std::max({controls::kASmallNum,pcac_min,2*M*nu*xl.min,t-mpi2-width});
            const double hi=std::min({fQ2Max,2*M*nu*xl.max,4*E*E*(1-y),
                                      2*M*(nu-mpi)-mpi2,t-mpi2+width});
            if (hi<=lo) continue;
            gpu_spline::CoherentRow row{};
            row.y=y; row.t=t; row.lower=lo; row.span=hi-lo;
            row.weight=weight*2*dt*u[j]*weights[j]*kGF2*std::pow(0.93*mpi,2)*E*(1-y)/(4*kPi2);
            row.carbon_fit=epi-mpi<=1. && !fm->fRSPionXSec;
            if (row.carbon_fit) {
              berger::PionNucleusExponents(epi-mpi,1.,A,row.amplitude,row.slope);
              row.weight*=0.5*units::mb;
            } else {
              const double sig=berger::TotalPionNucleonXSec(epi,cc);
              row.amplitude[0]=A*A*sig*sig/(16*kPi)
                              *std::exp(-slope*t-attenuation*berger::InelasticPionNucleonXSec(epi,cc));
            }
            rows.push_back(row);
          }
        }
        if (used+rows.size()*n>static_cast<size_t>(fGSLMaxEval)) return false;
      }
      if (rows.empty()) return false;
      used+=rows.size()*n;
      const double sum=gpu_spline::CoherentRowIntegral(params,rows.data(),rows.size(),
                                      u.data(),weights.data(),n,gpuspline::GpuHadronTensor::DefaultDevice());
      if (!std::isfinite(sum) || sum<0.) return false;
      LOG("COHXSec",pDEBUG) << model.Id().Name() << " GPU order " << n << ", integral " << sum
                            << ", evaluations " << used;
      stable=sum>0. && std::abs(sum-previous)<=fGSLRelTol*sum ? stable+1 : 0;
      if (stable>=2 && used>=static_cast<size_t>(fGSLMinEval)) {
        gpu_spline::RecordDeviceIntegral();
        result=sum;
        return true;
      }
      previous=sum;
    }
  } catch (const gpu_spline::GpuDeviceError& e) {
    if (gpu_spline::DisableGpu(e.what())) LOG("COHXSec",pWARN) << e.what();
  }
  return false;
}
#endif
