// Parameters of the Berger-Sehgal logarithmic midpoint integral over |t|.
// The two exponentials interpolate the bounding pion-carbon measurements.
#ifndef GENIE_COHERENT_PION_INTEGRAL_H
#define GENIE_COHERENT_PION_INTEGRAL_H
#include <cmath>

namespace genie {
struct CoherentPionIntegral {
  double log_min = 0., log_step = 0.;
  double amplitude[2] = {}, slope[2] = {};
  double scale = 0.;

#if defined(__CUDACC__) || defined(__HIPCC__)
  __host__ __device__
#endif
  double Evaluate() const
  {
    if (scale == 0.) return 0.;
    double sum = 0.;
    double log_t = log_min - 0.5 * log_step;
    for (int i = 0; i < 100; ++i) {
      log_t += log_step;
      const double t = exp(log_t);
      double value = amplitude[0] * exp(-slope[0] * t);
      if (amplitude[1] != 0.) value += amplitude[1] * exp(-slope[1] * t);
      sum += t * log_step * value;
    }
    return scale * sum;
  }
};
}
#endif
