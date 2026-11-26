// Batched resonance evaluator shared by the spline and CC Delta event paths.
#ifndef GENIE_BERGER_SEHGAL_DELTA_H
#define GENIE_BERGER_SEHGAL_DELTA_H

#include "Framework/Conventions/GBuild.h"
#ifdef __GENIE_GPU_ENABLED__
#include "gpu_spline/resonance.h"
#include <vector>

namespace genie {
class Interaction;
class XSecAlgorithmI;

class BergerSehgalDelta {
public:
  bool Prepare(const XSecAlgorithmI* model, const Interaction* in);
  bool PrepareForSpline(const XSecAlgorithmI* model, const Interaction* in);
  bool TryIntegral(const XSecAlgorithmI*, const Interaction*, double wmin, double wmax,
                   double qmin, double qmax, double relTol, int maxEval, double& result);
  bool Vanishes() const { return fResponse.form.coupling == 0.; }
  double WWeight(double W) const;
  double WLimit() const;
  double WThreshold() const;
  bool Batch(const std::vector<gpu_spline::DeltaPoint>& points, std::vector<double>& xs) const;
private:
  template<class Model> bool PrepareCommon(const Model&, const Interaction*);
  gpu_spline::ResonanceResponse fResponse{};
  int fOrbital;
  bool fDelta;
  double fMass, fWidth, fNorm, fJoin, fWidthLimit;
  bool fWghtBW, fGammaWidth;
};
}
#endif
#endif
