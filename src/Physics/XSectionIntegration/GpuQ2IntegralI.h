#ifndef GENIE_GPU_Q2_INTEGRAL_I_H
#define GENIE_GPU_Q2_INTEGRAL_I_H
#include "Framework/Utils/Range1.h"
namespace genie {
class Interaction;
// Optional capability for models integrated by QELXSec. The model supplies
// its configured d(sigma)/dQ2 physics. Returning false selects native GSL.
class GpuQ2IntegralI {
public:
  virtual ~GpuQ2IntegralI() = default;
  virtual bool IntegrateQ2GPU(const Interaction&,Range1D_t,double relative_tolerance,
                              unsigned max_subintervals,int device,double& result) const = 0;
};
}
#endif
