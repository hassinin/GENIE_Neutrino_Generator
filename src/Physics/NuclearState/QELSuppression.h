// Nuclear suppression for quasielastic scattering, adapted from NeuGEN by GENIE.
// Copyright (c) 2003-2026, The GENIE Collaboration
#ifndef GENIE_QEL_SUPPRESSION_H
#define GENIE_QEL_SUPPRESSION_H
#include <cmath>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define GENIE_QEL_INLINE __host__ __device__ inline
#else
#define GENIE_QEL_INLINE inline
#endif
namespace genie { namespace utils { namespace nuclear { namespace detail {
constexpr double qel_pi=3.14159265358979323846;

GENIE_QEL_INLINE double FmArea(
                         double alpha, double beta, double kf, double pmax)
{
// Adapted from NeuGEN's fm_area() used in r_factor()

  double kf3 = pow(kf,3.);
  double sum = 4.*qel_pi* (alpha * kf3/3. + beta*(1./kf - 1./pmax));
  return sum;
}

GENIE_QEL_INLINE double FmI2(double alpha, double beta,
               double a, double b,  double kFi, double /*kFf*/, double /*q*/)
{
// Adapted from NeuGEN's fm_integral2() used in r_factor()

  double integral2 = 0;

  if(kFi < a) {
     integral2 = beta * (1./a - 1./b);

  } else if(kFi > b) {
     double a3 = pow(a,3);
     double b3 = pow(b,3);
     integral2 = alpha/3. * (b3 - a3);

  } else {
     double a3   = pow(a,3);
     double kFi3 = pow(kFi,3);

     integral2 = alpha/3. * (kFi3 - a3) + beta * (1./kFi - 1./b);
  }
  return integral2;
}

GENIE_QEL_INLINE double FmI1(double alpha, double beta,
                       double a, double b,  double kFi, double kFf, double q)
{
// Adapted from NeuGEN's fm_integral1() used in r_factor()

  double f=0;

  double q2   = pow(q,  2);
  double a2   = pow(a,  2);
  double b2   = pow(b,  2);
  double kFi2 = pow(kFi,2);
  double kFf2 = pow(kFf,2);

  if(kFi < a) {
     double lg = log(b/a);

     f = -beta * (kFf2-q2)/(4.*q) * (1./a2 - 1./b2) + beta/(2.*q) * lg;

  } else if (kFi > b) {
     double a4 = pow(a2,2);
     double b4 = pow(b2,2);

     f = - (kFf2-q2) * alpha/(4.*q) * (b2-a2) + alpha/(8.*q) * (b4-a4);

  } else {
     double a4   = pow(a2,2);
     double kFi4 = pow(kFi2,2);
     double lg   = log(b/kFi);

     f = - alpha*(kFf2-q2)/(4.*q)*(kFi2-a2) + alpha/(8.*q)*(kFi4 - a4)
         - beta*(kFf2-q2)/(4.*q)*(1./kFi2 - 1./b2) + beta/(2.*q)*lg;
  }

  double integral2 = FmI2(alpha,beta,a,b,kFi,kFf,q);
  double integral1 = integral2 + f;

  return integral1;
}

GENIE_QEL_INLINE double RQEFG_generic (
            double q2, double Mn, double kFi, double kFf, double pmax)
{
// Computes the nuclear suppression of the QEL differential cross section
//
// Inputs:
//  - q2   : momentum transfer (< 0)
//  - Mn   : hit nucleon mass (nucleon can be off the mass shell)
//  - kFi  : Fermi momentum, initial state (hit) nucleon @ nuclear target
//  - kFf  : Fermi momentum, final state (recoil) nucleon @ nuclear target
//  - pmax : A Fermi momentum cutoff
//
// A direct adaptation of NeuGEN's qelnuc() and r_factor()
//
// Hugh's comments from the original code:
// "This routine is based on an analytic calculation of the rejection factor
//  in the Fermi Gas model using the form for the fermi momentum distribution
//  given in the  Bodek and Ritchie paper.  [P.R.  D23 (1981) 1070]
//  R is the ratio of the differential cross section from the nuclear material
//  specified by (kf,pf) to the differential cross section for a free nucleon".
//  (kf,pf = Fermi Gas model Fermi momentum for initial,final nucleons)
//

  double R = 1.;

  // Compute magnitude of the 3-momentum transfer to the nucleon
  double Mn2    = Mn*Mn;
  double magq2  = q2 * (0.25*q2/Mn2 - 1.);
  double q      = sqrt(fmax(0.,magq2));

  double kfa   = kFi * 2./qel_pi;
  double kfa2  = pow(kfa,2);
  double kFi4  = pow(kFi,4);
  double rkf   = 1./(1. - kFi/4.);
  double alpha = 1. - 6.*kfa2;
  double beta  = 2. * rkf * kfa2 * kFi4;

  double fm_area = FmArea(alpha,beta,kFi,pmax);

  if (q <= kFf) {

     double p1   = kFf - q;
     double p2   = kFf + q;
     double fmi1 = FmI1(alpha,beta,p1,p2,  kFi,kFf,q);
     double fmi2 = FmI2(alpha,beta,p2,pmax,kFi,kFf,q);

     R = 2*qel_pi * (fmi1 + 2*fmi2) / fm_area;

  } else if (q > kFf && q <= (pmax-kFf)) {

     double p1    = q - kFf;
     double p2    = q + kFf;
     double fmi1  = FmI1(alpha,beta, p1, p2,   kFi, kFf,q);
     double fmi2a = FmI2(alpha,beta, 0., p1,   kFi, kFf,q);
     double fmi2b = FmI2(alpha,beta, p2, pmax, kFi, kFf,q);

     R = 2*qel_pi * (fmi1 + 2*(fmi2a+fmi2b)) / fm_area;

  } else if (q > (pmax-kFf) && q <= (pmax+kFf)) {

     double p1   = q - kFf;
     double fmi2 = FmI2(alpha,beta, 0.,p1,  kFi,kFf,q);
     double fmi1 = FmI1(alpha,beta, p1,pmax,kFi,kFf,q);

     R = 2*qel_pi * (2.*fmi2 + fmi1) / fm_area;

  } else if (q > (pmax+kFf)) {
     R = 1.;

  } else {
     return NAN;
  }
  return R;
}
}}}}
#undef GENIE_QEL_INLINE
#endif
