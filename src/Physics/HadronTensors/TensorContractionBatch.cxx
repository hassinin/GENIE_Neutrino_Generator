#include "Physics/HadronTensors/TensorContractionBatch.h"
#include "Physics/HadronTensors/TabulatedLabFrameHadronTensor.h"
#include "Framework/Conventions/GBuild.h"
#include <TRandom.h>
#include <cmath>
#include <utility>

#ifdef __GENIE_GPU_ENABLED__
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Messenger/Messenger.h"
#include "gpu_spline/gpu_hadron_tensor.h"
#include "gpu_spline/gpu_status.h"
#endif

namespace genie {
thread_local TensorContractionBatch * TensorContractionBatch::current = nullptr;

TensorContractionBatch::TensorContractionBatch(bool enabled)
  : fPrevious(current), fEnabled(enabled && TabulatedLabFrameHadronTensor::GpuEnabled()),
    fUsedDevice(false), fIndex(0)
{
  current = fEnabled ? this : nullptr;
}

TensorContractionBatch::~TensorContractionBatch() { current = fPrevious; }

void TensorContractionBatch::SetPoints(std::vector<Point> points)
{
  fResponses.clear();
  fPoints = std::move(points);
  fIndex = 0;
}

void TensorContractionBatch::NextUniform(TRandom & rng, double Tmin, double Tmax,
    double cmin, double cmax, double & T, double & cosine)
{
  auto draw = [&]() -> Point {
    return {Tmin + (Tmax-Tmin)*rng.Rndm(), cmin + (cmax-cmin)*rng.Rndm()};
  };
  Point point;
  if (fEnabled) {
    if (fPoints.empty() || ++fIndex >= fPoints.size()) {
      fResponses.clear();
      fPoints.resize(64);
      for (Point & proposal : fPoints) proposal = draw();
      fIndex = 0;
    }
    point = fPoints[fIndex];
  } else {
    point = draw();
  }
  T = point[0];
  cosine = point[1];
}

bool TensorContractionBatch::Lookup(const TabulatedLabFrameHadronTensor & tensor,
    int pdg, double energy, double mass, double T, double cosine, double ml,
    double shift, bool rosenbluth, double & result)
{
#ifdef __GENIE_GPU_ENABLED__
  auto * batch = current;
  if (!batch || batch->fIndex >= batch->fPoints.size()) return false;
  const Point & point = batch->fPoints[batch->fIndex];
  if (point[0] != T || point[1] != cosine || !batch->fEnabled) return false;

  // A batch belongs to one integration or sampling call. A model can request
  // several tables, including a different table on either side of a q0 split.
  for (const auto & response : batch->fResponses) {
    if (response.tensor == &tensor && response.pdg == pdg && response.energy == energy &&
        response.mass == mass && response.ml == ml && response.shift == shift &&
        response.rosenbluth == rosenbluth) {
      result = response.values[batch->fIndex];
      return std::isfinite(result);
    }
  }
  if (!tensor.HasGpuTensor()) {
    batch->fEnabled = false;
    return false;
  }
  std::vector<gpuspline::MecQuery> queries;
  queries.reserve(batch->fPoints.size());
  for (const auto & p : batch->fPoints)
    queries.push_back({pdg, energy, mass, p[0], p[1], ml, shift});
  Response response{&tensor, pdg, energy, mass, ml, shift, rosenbluth,
                    std::vector<double>(queries.size())};
  double Vud = 1.;
  if (rosenbluth && (std::abs(pdg) == 12 || std::abs(pdg) == 14 || std::abs(pdg) == 16))
    Vud = AlgConfigPool::Instance()->CommonList("Param", "CKM")->GetDouble("CKM-Vud");
  try {
    if (!tensor.GetGpuTensor()->EvalTableBatchGPU(queries.data(), response.values.data(),
        static_cast<int>(queries.size()), rosenbluth, Vud)) return false;
  } catch (const gpu_spline::GpuDeviceError & e) {
    batch->fEnabled = false;
    if (gpu_spline::DisableGpu(e.what()))
      LOG("TabulatedLabFrameHadronTensor", pERROR) << "GPU tensor contraction failed: " << e.what()
          << ". Continuing on the CPU.";
    return false;
  }
  result = response.values[batch->fIndex];
  batch->fResponses.push_back(std::move(response));
  batch->fUsedDevice = true;
  return std::isfinite(result);
#else
  return false;
#endif
}
}
