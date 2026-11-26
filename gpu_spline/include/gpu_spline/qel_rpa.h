#ifndef GPU_SPLINE_QEL_RPA_H
#define GPU_SPLINE_QEL_RPA_H
// Nucleon and Delta Lindhard functions used by NievesQELCCPXSec.
// Real energy, spacelike momentum transfer. Natural units within each function.
#include "portable_gpu.h"
#if defined(__CUDACC__) || defined(__HIPCC__)
#include <thrust/complex.h>
#else
#include <complex>
#endif
namespace gpu_spline { namespace nieves_rpa {
#if defined(__CUDACC__) || defined(__HIPCC__)
using Complex = thrust::complex<double>;
#else
using Complex = std::complex<double>;
#endif
constexpr double pi=3.14159265358979323846;
GPU_HOST_DEVICE inline double sq(double v) { return v*v; }

GPU_HOST_DEVICE inline double real_lindhard(double e,double q,double k,double m)
{
    const double ef=sqrt(m*m+k*k), q2=e*e-q*q, ds=sqrt(1-4*m*m/q2);
    const double low=sqrt(m*m+sq(k-q)), high=sqrt(m*m+sq(k+q));
    const double l1=log((k+ef)/m);
    const double l2=log(fabs((ef+e-low)/(ef+e-high)))+log(fabs((ef+e+low)/(ef+e+high)));
    const double b=sq(2*m*m*q/q2);
    const double l3=log(fabs((sq(2*k+e*ds)-q*q)/(sq(2*k-e*ds)-q*q)))+
                    log(fabs((sq(k-ef*ds)-b)/(sq(k+ef*ds)-b)));
    return (m*m/(pi*pi))*(-l1+l2*(2*ef+e)/(2*q)-l3*ds/4);
}

GPU_HOST_DEVICE inline double delta_width(double s)
{
    constexpr double m=4.7592, pion=0.7045;
    if (s<=sq(m+pion)) return 0.;
    const double root=sqrt(s);
    const double q=sqrt(sq(s)+sq(sq(pion))+sq(sq(m))-2*(s*sq(pion)+s*sq(m)+sq(pion*m)))/(2*root);
    return sq(2.13)/(12*pi)*q*q*q/root*(m+sqrt(m*m+q*q))/sq(pion);
}
GPU_HOST_DEVICE inline Complex zeta(Complex z)
{
    if (abs(z)>50.) return 2./(3.*z)+2./(15.*z*z*z);
    if (abs(z)<0.01) return 2.*z-2./3.*z*z*z-Complex(0.,pi/2)*(1.-z*z);
    return z+(1.-z*z)*log((z+1.)/(z-1.))/2.;
}
GPU_HOST_DEVICE inline void coefficients(double energy,double momentum,double q2,double mass,
    double pion2,double hbarc,double rho,double fprime,double& cn,double& ct,double& cl)
{
    const double e=energy/hbarc, q=momentum/hbarc, m=mass/hbarc;
    const double k=cbrt(1.5*pi*pi*rho), kgev=k*hbarc;
    const double ef=sqrt(mass*mass+kgev*kgev);
    const double a=(-energy+momentum*sqrt(1-4*mass*mass/q2))/2;
    const double imaginary=-mass*mass/(pi*momentum)*(ef-fmax(mass,fmax(ef-energy,a)));
    const Complex nucleon((real_lindhard(e,q,k,m)+real_lindhard(-e,q,k,m))*sq(hbarc),imaginary);
    constexpr double nucleon_mass=4.7592, delta_mass=6.2433;
    const double s=sq(nucleon_mass)+e*e-q*q;
    const double shift=2*e*sqrt(sq(nucleon_mass)+0.6*k*k);
    const double factor=delta_mass/(q*k), gap=q*q/(2*delta_mass)+delta_mass-nucleon_mass;
    const Complex z(factor*(e-gap),factor*delta_width(s+shift)/2);
    const Complex zp(factor*(-e-gap),factor*delta_width(s-shift)/2);
    const Complex delta=(2./3.*rho*factor*sq(2.13*hbarc))*(zeta(z)+zeta(zp));
    const double vt=0.08*4*pi/pion2*(2*sq((6.25-0.5929)/(6.25-q2))*sq(momentum)/(q2-0.5929)+0.63);
    const double vl=0.08*4*pi/pion2*(sq((1.44-pion2)/(1.44-q2))*sq(momentum)/(q2-pion2)+0.63);
    cn=1/norm(1.-nucleon*(fprime/sq(hbarc)));
    ct=1/norm(1.-(nucleon+delta)*vt);
    cl=1/norm(1.-(nucleon+delta)*vl);
}
} }
#endif
