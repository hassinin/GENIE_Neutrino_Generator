// Copyright (c) 2003-2026, The GENIE Collaboration
#ifndef GENIE_PHOTON_BORN_H
#define GENIE_PHOTON_BORN_H
#include <cmath>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define GENIE_PHOTON_INLINE __host__ __device__ inline
#else
#define GENIE_PHOTON_INLINE inline
#endif
namespace genie {
// The transverse and longitudinal matrix elements from Born are shared by
// the native and GPU integrators. Couplings are obtained from the configured Born model.
struct PhotonBorn {
  double kMw2, kPi2, alpha2, sw2;
  GENIE_PHOTON_INLINE double PXSecPhoton_T(double s12, double s13, double Q2, double ml2) const
  {
    const double ME2 = (4*alpha2*kPi2*(pow(ml2,4)*s12*(2*pow(kMw2,2)*pow(s12,2) - 2*kMw2*Q2*s12*s13 + pow(Q2,2)*s13*(-s12 + s13)) +
     pow(ml2,3)*(-2*pow(kMw2,3)*pow(s12,3) + pow(Q2,2)*(s12 - s13)*s13*(-(Q2*s12) + pow(s12,2) + Q2*s13 - 3*s12*s13) +
        2*pow(kMw2,2)*pow(s12,2)*(3*Q2*s12 - 2*pow(s12,2) + 2*Q2*s13 + s12*s13) +
        kMw2*Q2*s12*(Q2*pow(s12,2) - Q2*pow(s13,2) - 2*s12*pow(s13,2))) +
     pow(ml2,2)*(-6*pow(kMw2,4)*pow(s12,3) + 2*kMw2*Q2*
         (-(Q2*s12*(s12 - 3*s13)) + pow(Q2,2)*(s12 - s13) + pow(s12,2)*(s12 - s13))*(s12 - s13)*s13 +
        pow(Q2,2)*(s12 - s13)*pow(s13,2)*(-2*Q2*s12 + 2*pow(s12,2) + 2*Q2*s13 - 3*s12*s13) +
        2*pow(kMw2,3)*pow(s12,2)*(2*pow(s12,2) - 3*Q2*(2*s12 + s13)) +
        pow(kMw2,2)*s12*(2*pow(s12,2)*pow(s12 - s13,2) + pow(Q2,2)*(s12 - s13)*s13 -
           2*Q2*s12*(pow(s12,2) - 8*s12*s13 - 2*pow(s13,2)))) -
     2*pow(kMw2,2)*pow(s12,2)*(2*pow(kMw2,4)*s12 + pow(Q2,2)*pow(s13,2)*(-s12 + s13) -
        2*pow(kMw2,3)*(2*pow(s12,2) - Q2*s13 + s12*s13) +
        pow(kMw2,2)*(4*Q2*s12*(s12 - 2*s13) + pow(Q2,2)*(-s12 + s13) + 2*s12*pow(s12 + s13,2)) +
        2*kMw2*s13*(pow(Q2,2)*(s12 - s13) - s12*(pow(s12,2) + pow(s13,2)) + Q2*(-pow(s12,2) + 2*s12*s13 + pow(s13,2)))) +
     ml2*(10*pow(kMw2,5)*pow(s12,3) - pow(Q2,2)*(Q2 - s12)*pow(s12 - s13,2)*pow(s13,3) +
        2*pow(kMw2,4)*pow(s12,2)*(3*Q2*s12 - 4*pow(s12,2) + 4*Q2*s13 - 3*s12*s13) +
        kMw2*Q2*(s12 - s13)*pow(s13,2)*(2*pow(Q2,2)*(s12 - s13) + 2*pow(s12,2)*(s12 - s13) + Q2*s12*(-3*s12 + 5*s13)) +
        pow(kMw2,3)*s12*(2*Q2*s12*(5*pow(s12,2) - 16*s12*s13 - pow(s13,2)) +
           pow(Q2,2)*(-3*pow(s12,2) + 2*s12*s13 + pow(s13,2)) + 2*pow(s12,2)*(pow(s12,2) + 6*s12*s13 + pow(s13,2))) -
        pow(kMw2,2)*s13*(pow(Q2,3)*pow(s12 - s13,2) - 2*pow(s12,3)*pow(s12 - s13,2) +
           pow(Q2,2)*s12*(-5*pow(s12,2) + 8*s12*s13 - 3*pow(s13,2)) +
           2*Q2*pow(s12,2)*(3*pow(s12,2) - 9*s12*s13 + 2*pow(s13,2))))))/(pow(kMw2,3)*pow(s12,2)*pow(ml2 - kMw2 + s13,2)*pow(ml2 - kMw2 - s12 + s13,2)*sw2);
    return fmax(0.,ME2);
  }
  GENIE_PHOTON_INLINE double PXSecPhoton_L(double s12, double s13, double Q2, double ml2) const
  {
    const double ME2 = 2*alpha2*Q2*pow(kMw2,-3)*kPi2*pow(s12,-2)*pow(ml2 - kMw2 + s13,-2)*pow(ml2 - kMw2 - s12 + s13,-2)*
 ((s12 - s13)*pow(ml2,5)*pow(s12,2) - 2*s12*pow(ml2,4)*(2*kMw2*pow(s12,2) - (Q2 - s12)*(-3*s12*s13 + pow(s12,2) + 2*pow(s13,2))) +
   pow(ml2,3)*(-2*(s12 - s13)*pow(kMw2,2)*pow(s12,2) +
      2*kMw2*s12*(Q2*(9*s12*s13 - 5*pow(s12,2) - 2*pow(s13,2)) + s12*(-11*s12*s13 + 3*pow(s12,2) + 4*pow(s13,2))) +
      (s12 - s13)*(pow(Q2,2)*pow(s12 - 2*s13,2) + pow(s12,2)*(-6*s12*s13 + pow(s12,2) + 6*pow(s13,2)) -
         2*Q2*s12*(-5*s12*s13 + pow(s12,2) + 6*pow(s13,2)))) +
   2*pow(ml2,2)*(4*(2*s12 - s13)*pow(kMw2,3)*pow(s12,2) +
      (Q2 - s12)*s13*(Q2*(s12 - 2*s13) + s12*(-s12 + s13))*(-3*s12*s13 + pow(s12,2) + 2*pow(s13,2)) +
      s12*pow(kMw2,2)*(Q2*(-11*s12*s13 + 7*pow(s12,2) - 2*pow(s13,2)) + s12*(15*s12*s13 - 11*pow(s12,2) + 2*pow(s13,2))) -
      kMw2*((s12 - s13)*pow(Q2,2)*pow(s12 - 2*s13,2) + pow(s12,2)*(-11*s13*pow(s12,2) + pow(s12,3) + 20*s12*pow(s13,2) - 8*pow(s13,3)) -
         2*Q2*s12*(-10*s13*pow(s12,2) + pow(s12,3) + 17*s12*pow(s13,2) - 6*pow(s13,3)))) +
   4*pow(kMw2,2)*pow(s12,2)*(-(s13*(Q2 - 7*s12 + 4*s13)*pow(kMw2,2)) + (s12 - 2*s13)*pow(kMw2,3) + kMw2*(2*Q2 - s12 - 2*s13)*pow(s13,2) +
      (-Q2 + s12)*pow(s13,3)) + ml2*(-15*(s12 - s13)*pow(kMw2,4)*pow(s12,2) +
      2*s12*pow(kMw2,3)*(Q2*(7*s12*s13 - 3*pow(s12,2) + 2*pow(s13,2)) + s12*(-21*s12*s13 + 9*pow(s12,2) + 4*pow(s13,2))) +
      pow(kMw2,2)*((s12 - s13)*pow(Q2,2)*pow(s12 - 2*s13,2) +
         pow(s12,2)*(-31*s13*pow(s12,2) + pow(s12,3) + 60*s12*pow(s13,2) - 14*pow(s13,3)) -
         2*Q2*s12*(-14*s13*pow(s12,2) + pow(s12,3) + 27*s12*pow(s13,2) - 6*pow(s13,3))) -
      2*kMw2*s13*((s12 - s13)*pow(Q2,2)*pow(s12 - 2*s13,2) +
         pow(s12,2)*(-8*s13*pow(s12,2) + pow(s12,3) + 11*s12*pow(s13,2) - 4*pow(s13,3)) +
         Q2*s12*(15*s13*pow(s12,2) - 2*pow(s12,3) - 25*s12*pow(s13,2) + 10*pow(s13,3))) +
      (s12 - s13)*pow(s13,2)*pow(Q2*(s12 - 2*s13) + s12*(-s12 + s13),2)))/sw2;
    return fmax(0.,ME2);
  }
};
}
#undef GENIE_PHOTON_INLINE
#endif
