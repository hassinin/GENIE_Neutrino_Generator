#ifndef GENIE_ELECTRON_INTEGRAL_GPU_H
#define GENIE_ELECTRON_INTEGRAL_GPU_H
#include "Framework/Conventions/GBuild.h"
#ifdef __GENIE_GPU_ENABLED__
#include "Framework/Utils/Range1.h"
namespace genie {
class Interaction;
class XSecAlgorithmI;
class ElectronIntegralGPU {
public:
  static bool Integrate(const XSecAlgorithmI*, const Interaction&, Range1D_t y,
                        double tolerance, unsigned budget, double& result);
};
}
#endif
#endif
