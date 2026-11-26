//____________________________________________________________________________
/*
 Copyright (c) 2003-2026, The GENIE Collaboration
 For the full text of the license visit http://copyright.genie-mc.org

*/
//____________________________________________________________________________

#include <TMath.h>
#include <algorithm>
#include <limits>
#include <queue>
#include <Math/IFunction.h>
#include <Math/IntegratorMultiDim.h>
#include "Math/AdaptiveIntegratorMultiDim.h"

#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/GBuild.h"
#ifdef __GENIE_GPU_ENABLED__
#include "gpu_spline/gpu_status.h"
#endif
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/Units.h"
#include "Framework/Conventions/KineVar.h"
#include "Framework/Conventions/KinePhaseSpace.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Messenger/Messenger.h"
#include "Physics/Multinucleon/XSection/MECXSec.h"
#include "Physics/Multinucleon/XSection/MECUtils.h"
#include "Framework/Numerical/Spline.h"
#include "Framework/ParticleData/PDGCodes.h"
#include "Framework/ParticleData/PDGUtils.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Numerical/MathUtils.h"
#include "Framework/Utils/KineUtils.h"
#include "Framework/Utils/Range1.h"
#include "Framework/Numerical/GSLUtils.h"
#include "Framework/Utils/XSecSplineList.h"
#include "Physics/Multinucleon/XSection/SuSAv2MECPXSec.h"
#include "Physics/Multinucleon/XSection/NievesSimoVacasMECPXSec2016.h"
#include "Physics/QuasiElastic/XSection/SuSAv2QELPXSec.h"
#include "Framework/EventGen/HybridXSecAlgorithm.h"
#include "Physics/Multinucleon/XSection/MartiniEricsonChanfrayMarteauMECPXSec2024.h"
#include "Physics/QuasiElastic/XSection/MartiniQELPXSec.h"
#include "Physics/HadronTensors/TensorContractionBatch.h"
#include "Physics/HadronTensors/TabulatedLabFrameHadronTensor.h"
#include "Physics/HadronTensors/HadronTensorI.h"

using namespace genie;
using namespace genie::constants;
using namespace genie::controls;
using namespace genie::utils;

namespace {
// Nested three-point Gauss and seven-point Kronrod rules on [-1,1].
// The embedded rules estimate the error independently along each kinematic axis.
constexpr double nodes[] = {-0.9604912687080203, -0.7745966692414834, -0.4342437493468026,
                             0., 0.4342437493468026, 0.7745966692414834, 0.9604912687080203};
constexpr double kronrod[] = {0.1046562260264673, 0.2684880898683334, 0.4013974147759622,
                              0.4509165386584741, 0.4013974147759622, 0.2684880898683334, 0.1046562260264673};
constexpr double gauss[] = {0., 5./9., 0., 8./9., 0., 5./9., 0.};

struct TensorRegion {
  TensorContractionBatch::Point center, half;
  double integral = 0., error = 0.;
  int split = 0;
  bool operator<(const TensorRegion & other) const { return error < other.error; }
};

bool IntegrateTensorModel(utils::mec::gsl::d2Xsec_dTCosth & integrand,
    const double * low, const double * high, bool resolve_low_q0, double tolerance, unsigned int budget,
    double & result)
{
  constexpr unsigned int points_per_region = 49;
  constexpr int angle_bins = 8;
  if (!std::isfinite(tolerance) || tolerance <= 0.) return false;

  TensorContractionBatch batch;
  std::priority_queue<TensorRegion> queue;
  std::vector<TensorRegion> pending;
  const double q0_max = high[0]-low[0];
  double q0_start = 0.;
  auto add_band = [&](double q0_end, int intervals) {
    q0_end = std::min(q0_end, q0_max);
    if (q0_end <= q0_start) return;
    const double dt = (q0_end-q0_start)/intervals;
    for (int i = 0; i < intervals; ++i) {
      const double t = high[0]-(q0_start+(i+0.5)*dt);
      for (int j = 0; j < angle_bins; ++j) {
        double a = static_cast<double>(j)/angle_bins, b = static_cast<double>(j+1)/angle_bins;
        if (resolve_low_q0) { a *= a; b *= b; }
        const double dc = (high[1]-low[1])*(b-a);
        const double c = high[1]-(high[1]-low[1])*(a+b)/2.;
        pending.push_back({{t, c}, {dt/2., dc/2.}});
      }
    }
    q0_start = q0_end;
  };
  // Separate the physical table switches and resolve narrow low-q0 resonances
  // before using the embedded rule to decide where further points are needed.
  if (resolve_low_q0) {
    const bool fine = budget >= 100000;
    add_band(SuSAv2QELPXSec::kLowTableEnd, fine ? 128 : 8);
    add_band(SuSAv2QELPXSec::kMediumTableEnd, fine ? 32 : 4);
    add_band(q0_max, fine ? 24 : 4);
  } else {
    add_band(q0_max, 8);
  }
  if (pending.size()*points_per_region > budget) return false;

  double total = 0., total_error = 0.;
  while (!pending.empty()) {
    std::vector<TensorContractionBatch::Point> points;
    points.reserve(pending.size()*points_per_region);
    for (const auto & region : pending)
      for (double x : nodes)
        for (double y : nodes)
          points.push_back({region.center[0]+region.half[0]*x, region.center[1]+region.half[1]*y});
    budget -= points.size();
    batch.SetPoints(std::move(points));

    size_t index = 0;
    for (auto & region : pending) {
      double fine = 0., coarse_T = 0., coarse_cos = 0., coarse = 0.;
      for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
          const double value = integrand(batch.Select(index++).data());
          if (!std::isfinite(value)) return false;
          fine       += kronrod[i]*kronrod[j]*value;
          coarse_T   += gauss[i]*kronrod[j]*value;
          coarse_cos += kronrod[i]*gauss[j]*value;
          coarse     += gauss[i]*gauss[j]*value;
        }
      }
      const double area_scale = region.half[0]*region.half[1];
      const double err_T = std::abs(fine-coarse_T), err_cos = std::abs(fine-coarse_cos);
      region.integral = area_scale*fine;
      region.error = area_scale*std::max({err_T, err_cos, std::abs(fine-coarse)});
      region.split = err_T >= err_cos ? 0 : 1;
      total += region.integral;
      total_error += region.error;
      queue.push(region);
    }
    if (!batch.UsedDevice() || !TabulatedLabFrameHadronTensor::GpuEnabled()) return false;
    if (total > 0. && total_error <= tolerance*total) {
      result = total;
      return true;
    }

    pending.clear();
    // Refine the highest-error rectangles together to amortize device transfers.
    const size_t splits = std::min<size_t>({8, queue.size(), budget/(2*points_per_region)});
    for (size_t i = 0; i < splits; ++i) {
      auto region = queue.top();
      if (region.error <= 0.) break;
      queue.pop();
      total -= region.integral;
      total_error -= region.error;
      const int axis = region.split;
      region.half[axis] *= 0.5;
      region.center[axis] -= region.half[axis];
      pending.push_back(region);
      region.center[axis] += 2.*region.half[axis];
      pending.push_back(region);
    }
  }
  return false;
}
}

//____________________________________________________________________________
MECXSec::MECXSec() :
XSecIntegratorI("genie::MECXSec")
{

}
//____________________________________________________________________________
MECXSec::MECXSec(string config) :
XSecIntegratorI("genie::MECXSec", config)
{

}
//____________________________________________________________________________
MECXSec::~MECXSec()
{

}
//____________________________________________________________________________
double MECXSec::Integrate(
      const XSecAlgorithmI * model, const Interaction * in) const
{
  if(! model->ValidProcess(in) ) return 0.;

  const KPhaseSpace & kps = in->PhaseSpace(); // only OK phase space for this
  if(!kps.IsAboveThreshold()) {
     LOG("MECXSec", pDEBUG)  << "*** Below energy threshold";
     return 0;
  }

  Interaction interaction(*in);
  interaction.SetBit(kISkipProcessChk);
  interaction.SetBit(kISkipKinematicChk);

  // T, costh limits
  double Enu = in->InitState().ProbeE(kRfLab);
  double LepMass = in->FSPrimLepton()->Mass();
  double TMax = Enu - LepMass;
  double TMin = 0.0;
  double CosthMax = 1.0;
  double CosthMin = -1.0;
  if (Enu < fQ3Max) {
    TMin = 0 ;
    CosthMin = -1 ;
  } else {
    TMin = TMath::Sqrt(TMath::Power(LepMass, 2) + TMath::Power((Enu - fQ3Max), 2)) - LepMass;
    CosthMin = TMath::Sqrt(1 - TMath::Power((fQ3Max / Enu ), 2));
  }

  double kine_min[2] = { TMin,  CosthMin };
  double kine_max[2] = { TMax,  CosthMax };

  utils::mec::gsl::d2Xsec_dTCosth func(model, interaction, Enu, LepMass);

  // Attempt GPU-accelerated 2D numerical quadrature if GPU is enabled
  if ( TabulatedLabFrameHadronTensor::GpuEnabled() ) {
    // Match the native CPU's rectangular integration domain above. NSV-Q3Max
    // sets those bounds; the CPU integrand imposes no additional Q3 cut.
    // Event-generation rejection sampling has its own Q3 cut and keeps it.
    const double integration_q3_max = std::numeric_limits<double>::infinity();
    double Q2min = in->ProcInfo().IsEM() ?
      genie::utils::kinematics::electromagnetic::kMinQ2Limit :
      genie::controls::kMinQ2Limit;

    unsigned int remaining = fGSLMaxEval;
    const auto * hybrid = dynamic_cast<const HybridXSecAlgorithm*>(model);
    const XSecAlgorithmI * selected = hybrid ? hybrid->ChooseXSecAlg(*in) : model;
    // 1. SuSAv2 MEC
    const SuSAv2MECPXSec* susa_mec = dynamic_cast<const SuSAv2MECPXSec*>(selected);
    if ( susa_mec && susa_mec->SupportsGpuTensor() && susa_mec->HadronTensorModel() ) {
      int probe_pdg = in->InitState().ProbePdg();
      int tensor_pdg = kPdgTgtC12;
      HadronTensorType_t tensor_type = (pdg::IsNeutrino(probe_pdg) || pdg::IsAntiNeutrino(probe_pdg)) ?
        kHT_MEC_FullAll : kHT_MEC_EM;
      const TabulatedLabFrameHadronTensor* tensor = dynamic_cast<const TabulatedLabFrameHadronTensor*>(
        susa_mec->HadronTensorModel()->GetTensor(tensor_pdg, tensor_type));
      if ( tensor && tensor->HasGpuTensor() ) {
        double Delta_Q_value = susa_mec->Qvalue(*in);
        double Vud = 0.97427;
        const genie::Registry* temp_reg = genie::AlgConfigPool::Instance()->CommonList("Param", "CKM");
        if (temp_reg) Vud = temp_reg->GetDouble("CKM-Vud");
        double gpu_xsec = 0.0;
        bool ok = tensor->IntegrateGPUWithBudget(
          probe_pdg, Enu, in->InitState().Probe()->Mass(), LepMass,
          Delta_Q_value, TMin, TMax, CosthMin, CosthMax,
          integration_q3_max, Q2min, true /* use_rosenbluth */, Vud,
          gpu_xsec, fGSLRelTol, remaining);
        if ( ok ) {
          double scale = susa_mec->ScalingFactor(*in);
          return gpu_xsec * scale;
        }
      }
    }

    // 2. SuSAv2 QEL 1p1h (direct or wrapped in HybridXSecAlgorithm)
    const auto * susa_qel = dynamic_cast<const SuSAv2QELPXSec*>(selected);
    if ( susa_qel && susa_qel->IsSuSAv2() && susa_qel->HadronTensorModel() ) {
      int tensor_pdg = kPdgTgtC12;
      HadronTensorType_t tensor_type = kHT_QE_Full;
      if ( in->ProcInfo().IsEM() ) {
        int hit_nuc_pdg = in->InitState().Tgt().HitNucPdg();
        if ( pdg::IsProton(hit_nuc_pdg) ) tensor_type = kHT_QE_EM_proton;
        else if ( pdg::IsNeutron(hit_nuc_pdg) ) tensor_type = kHT_QE_EM_neutron;
        else tensor_type = kHT_QE_EM;
      }
      const TabulatedLabFrameHadronTensor* tensor = dynamic_cast<const TabulatedLabFrameHadronTensor*>(
        susa_qel->HadronTensorModel()->GetTensor(tensor_pdg, tensor_type));
      if ( tensor && tensor->HasGpuTensor() ) {
        double Delta_Q_value = susa_qel->Qvalue(*in);
        double Vud = 0.97427;
        const genie::Registry* temp_reg = genie::AlgConfigPool::Instance()->CommonList("Param", "CKM");
        if (temp_reg) Vud = temp_reg->GetDouble("CKM-Vud");
        double gpu_xsec = 0.0;
        bool ok = tensor->IntegrateGPUWithBudget(
          in->InitState().ProbePdg(), Enu, in->InitState().Probe()->Mass(), LepMass,
          Delta_Q_value, TMin, TMax, CosthMin, CosthMax,
          integration_q3_max, Q2min, true /* use_rosenbluth */, Vud,
          gpu_xsec, fGSLRelTol, remaining);
        if ( ok ) {
          double scale = susa_qel->ScalingFactor(*in);
          return gpu_xsec * scale;
        }
      }
    }

    // 3. Nieves MEC
    const NievesSimoVacasMECPXSec2016* nieves_mec = dynamic_cast<const NievesSimoVacasMECPXSec2016*>(selected);
    if ( nieves_mec && nieves_mec->SupportsGpuTensor() && nieves_mec->HadronTensorModel() ) {
      int target_pdg = in->InitState().Tgt().Pdg();
      int probe_pdg = in->InitState().ProbePdg();
      int tensor_pdg = kPdgTgtC12;
      if ( target_pdg == tensor_pdg ) {
        const bool pn = in->InitState().Tgt().HitNucPdg() == kPdgClusterNP;
        const bool delta = in->ExclTag().KnownResonance();
        HadronTensorType_t tensor_type = delta ?
          (pn ? kHT_MEC_Deltapn : kHT_MEC_DeltaAll) :
          (pn ? kHT_MEC_Fullpn : kHT_MEC_FullAll);
        const TabulatedLabFrameHadronTensor* tensor = dynamic_cast<const TabulatedLabFrameHadronTensor*>(
          nieves_mec->HadronTensorModel()->GetTensor(tensor_pdg, tensor_type));
        if ( tensor && tensor->HasGpuTensor() ) {
          double Q_value = genie::utils::mec::Qvalue(target_pdg, probe_pdg);
          double gpu_xsec = 0.0;
          bool ok = tensor->IntegrateGPUWithBudget(
            probe_pdg, Enu, in->InitState().Probe()->Mass(), LepMass,
            Q_value, TMin, TMax, CosthMin, CosthMax,
            integration_q3_max, 0.0 /* Valencia has no SuSAv2 Q2 cut */, false, 0.97427,
            gpu_xsec, fGSLRelTol, remaining);
          if ( ok ) {
            return gpu_xsec * nieves_mec->TensorScale(*in);
          }
        }
      }
    }
    if (susa_qel || susa_mec || nieves_mec ||
        dynamic_cast<const MartiniQELPXSec*>(selected) ||
        dynamic_cast<const MartiniEricsonChanfrayMarteauMECPXSec2024*>(selected)) {
      double result;
      const bool resolve_low_q0 = susa_qel && !susa_qel->IsSuSAv2();
      if (IntegrateTensorModel(func, kine_min, kine_max, resolve_low_q0, fGSLRelTol, remaining, result)) {
#ifdef __GENIE_GPU_ENABLED__
        gpu_spline::RecordDeviceIntegral();
#endif
        LOG("MECXSec", pINFO) << "Converged GPU tensor integral for " << selected->Id().Key();
        return result;
      }
      LOG("MECXSec", pINFO) << "Using configured integrator for " << selected->Id().Key()
                            << " after tensor grid refinement";
    }
  }

  double xsec = 0;

  double abstol = 1; //We mostly care about relative tolerance.
  ROOT::Math::IntegrationMultiDim::Type ig_type =
    utils::gsl::IntegrationNDimTypeFromString(fGSLIntgType);
  ROOT::Math::IntegratorMultiDim ig(func, ig_type, abstol, fGSLRelTol, fGSLMaxEval);

  xsec = ig.Integral(kine_min, kine_max);

  return xsec;
}
//____________________________________________________________________________
void MECXSec::Configure(const Registry & config)
{
  Algorithm::Configure(config);
  this->LoadConfig();
}
//____________________________________________________________________________
void MECXSec::Configure(string config)
{
  Algorithm::Configure(config);
  this->LoadConfig();
}
//____________________________________________________________________________
void MECXSec::LoadConfig(void)
{
  GetParam( "NSV-Q3Max", fQ3Max ) ;

  // Get GSL integration type & relative tolerance
  GetParamDef( "gsl-integration-type", fGSLIntgType, string("vegas") ) ;

  int max ;
  GetParamDef( "gsl-max-eval", max, 20000 ) ;
  fGSLMaxEval    = (unsigned int) max ;

  GetParamDef( "gsl-relative-tolerance", fGSLRelTol, 0.01 ) ;
  GetParamDef( "split-integral", fSplitIntegral, true ) ;

}
