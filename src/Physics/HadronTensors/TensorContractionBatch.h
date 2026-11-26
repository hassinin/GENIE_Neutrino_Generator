// Concurrent table contractions for one GENIE integration grid or set of proposals.
#ifndef GENIE_TENSOR_CONTRACTION_BATCH_H
#define GENIE_TENSOR_CONTRACTION_BATCH_H

#include <array>
#include <cstddef>
#include <vector>
class TRandom;
namespace genie {
class TabulatedLabFrameHadronTensor;

class TensorContractionBatch {
public:
  using Point = std::array<double, 2>; // lepton kinetic energy and scattering cosine
  explicit TensorContractionBatch(bool enabled = true);
  ~TensorContractionBatch();
  TensorContractionBatch(const TensorContractionBatch &) = delete;
  TensorContractionBatch & operator=(const TensorContractionBatch &) = delete;

  void SetPoints(std::vector<Point> points);
  const Point & Select(std::size_t index) { fIndex = index; return fPoints.at(index); }
  bool UsedDevice() const { return fUsedDevice; }
  // Draw uniform proposals from GENIE's kinematics stream.
  void NextUniform(TRandom & rng, double Tmin, double Tmax, double cmin, double cmax,
                   double & T, double & cosine);

  static bool Lookup(const TabulatedLabFrameHadronTensor & tensor, int pdg, double energy,
                     double mass, double T, double cosine, double ml, double shift,
                     bool rosenbluth, double & result);

private:
  struct Response {
    const TabulatedLabFrameHadronTensor * tensor;
    int pdg;
    double energy, mass, ml, shift;
    bool rosenbluth;
    std::vector<double> values;
  };
  static thread_local TensorContractionBatch * current;
  TensorContractionBatch * fPrevious;
  bool fEnabled, fUsedDevice;
  std::size_t fIndex;
  std::vector<Point> fPoints;
  std::vector<Response> fResponses;
};
}
#endif
