#include "gpu_spline/leptonic_integral.h"
#include "gpu_spline/portable_gpu.h"
#include "gpu_spline/elastic_nucleon.h"
#include "Physics/NuclearState/QELSuppression.h"
#include <cmath>
#include <vector>

namespace gpu_spline {
namespace {
// Li2 for real z < 1. Map the power series to |z| <= 1/2.
GPU_DEVICE double dilog_series(double x)
{
    double sum=x, power=x;
    for (int n=2; n<=55; ++n) { power*=x; sum+=power/(n*n); }
    return sum;
}
GPU_DEVICE double dilog(double z)
{
    constexpr double pi2_over_six=1.6449340668482264365;
    if (z<0.) {
        const double log_one=log1p(-z);
        const double t=z/(z-1.);
        if (t<=0.5) return -dilog_series(t)-0.5*log_one*log_one;
        return -pi2_over_six+log(t)*(-log_one)+dilog_series(1/(1-z))-0.5*log_one*log_one;
    }
    if (z<=0.5) return dilog_series(z);
    return pi2_over_six-log(z)*log1p(-z)-dilog_series(1-z);
}
GPU_DEVICE double bardin_li2(double z)
{
    // GENIE integrates log(1-z*t)/t over [0.01,0.99], with this sign.
    return dilog(0.01*z)-dilog(0.99*z);
}
GPU_DEVICE double integrand(const LeptonicModel& p, double x)
{
    if (p.process==LeptonicProcess::Quadratic)
        return p.scale*(p.polynomial[0]+x*(p.polynomial[1]+x*p.polynomial[2]));
    if (p.process==LeptonicProcess::CoherentElastic) {
        const double den=2*p.energy*p.mass+x, t=x*p.energy/den;
        const double form=fmax(0.,1-x*(p.moments[0]-x*(p.moments[1]-x*p.moments[2])));
        const double kinematic=fmax(0.,2-2*t/p.energy+t*(t-p.mass)/(p.energy*p.energy));
        return p.scale*kinematic*form*form/(den*den);
    }
    const double y=x, r=p.r, ry=r/y, lry=log1p(-ry), ly=log(y/r), l1y=log1p(-y);
    double poly[6];
    for (int i=0; i<6; ++i) {
        double sum=p.bardin[i][5];
        for (int k=4; k>=0; --k) sum=sum*y+p.bardin[i][k];
        poly[i]=sum/(y*y*y);
    }
    const double fa=(1-r)*(log(y*y/(r*p.re))*lry+ly*l1y-bardin_li2(r)+bardin_li2(y)
             +bardin_li2((r-y)/(1-y))+1.5*(1-r)*log1p(-r))
        +0.5*(1+3*r)*(bardin_li2((1-ry)/(1-r))-bardin_li2((y-r)/(1-r))
             -ly*log((y-r)/(1-r)))
        +poly[0]-poly[1]*log(r)-poly[2]*log(p.re)+poly[3]*log(y)
             +poly[4]*l1y+poly[5]*(1-ry)*lry;
    return p.scale*(1-r+p.alpha_over_pi*fa);
}
// Strumia and Vissani, Eqs. (3), (5), (6), (14) and (15), using the
// same nucleon mass splitting, form factors and corrections as native GENIE.
GPU_DEVICE double integrand(const InverseBetaDecay& p, double q2)
{
    constexpr double pi=3.14159265358979323846;
    const double m=(p.proton_mass+p.neutron_mass)/2, m2=m*m;
    const double delta=p.neutron_mass-p.proton_mass;
    const double mi=p.proton ? p.proton_mass : p.neutron_mass;
    const double mf=p.proton ? p.neutron_mass : p.proton_mass;
    const double ml2=p.electron_mass*p.electron_mass, t=-q2;
    const double ee=p.energy+(t-mf*mf+mi*mi)/(2*mi);
    const double su=(2*mi*(p.energy+ee)-ml2)*(p.proton ? 1 : -1);
    const double tau=t/(4*m2), v=1-t/p.mv2, a=1-t/p.ma2;
    const double den=(1-tau)*v*v;
    if (!(ee>p.epsilon && fabs(den)>p.epsilon && fabs(a)>p.epsilon &&
          fabs(p.pion_mass2-t)>p.epsilon)) return NAN;
    const double f1=(1-(1+p.magnetic_difference)*tau)/den, f2=p.magnetic_difference/den;
    const double g1=p.axial_zero/(a*a), g2=2*m2*g1/(p.pion_mass2-t);
    const double f=4*f1*f1, g=4*g1*g1, h=f2*f2, j=4*g2*g2*ml2/m2;
    const double fg=g1*(f1+f2), k=8*f1*f2, l=16*g1*g2*ml2;
    const double tp=t+ml2, tm=t-ml2;
    const double first=tm*(f*(4*m2+tp)+g*(-4*m2+tp)+h*(t*t/m2+4*tp)
                           +j*t+k*(2*t+ml2)+l);
    const double second=delta*delta*((f+t*h/m2)*(4*m2+tm)+g*(4*m2-tm)
                                     +j*tm+k*(2*t-ml2)+l);
    const double A=first-second-32*ml2*m*delta*fg;
    const double B=16*t*fg+4*ml2*delta*(h+f1*f2+2*g1*g2)/m2;
    const double C=f+g-t*h/m2;
    double correction=1+p.alpha/pi*(6+1.5*log(p.proton_mass/(2*ee))
                                     +1.2*pow(p.electron_mass/ee,1.5));
    if (!p.proton) {
        const double eta=2*pi*p.alpha/sqrt(1-ml2/(ee*ee));
        correction*=eta/(-expm1(-eta));
    }
    return p.normalization*(A-su*(B-su*C))*correction;
}
GPU_DEVICE double integrand(const Hyperon& p,double q2)
{
    double ep,en,mp,mn;
    qel_sachs(p.form_factors,q2,ep,en,mp,mn);
    const double m=p.mass,m2=m*m,t=q2/(4*m2),e=p.energy,e2=e*e;
    const double ge=ep+(p.combine_neutron ? 2*en : 0.), gm=mp+(p.combine_neutron ? 2*mn : 0.);
    const double f1=p.vector_weight*(ge+t*gm)/(1+t), f2=p.vector_weight*(gm-ge)/(1+t);
    const double axial_den=1+q2/p.form_factors.ma2, fa=p.axial_weight*p.form_factors.fa0/(axial_den*axial_den);
    const double h=p.hyperon_mass, plus=h+m, minus=h-m, v=(h*h-m2+q2)/(2*m);
    const double su=4*m*e-p.lepton_mass2-2*v*m, f12=f1+f2;
    const double w1=((minus*minus+q2)*f12*f12+(plus*plus+q2)*fa*fa)/(4*m2);
    const double v2=f12-plus*f2/(2*m);
    const double w2=fa*fa+v2*v2+q2*f2*f2/(4*m2), w3=2*fa*f12;
    const double response=8*m2*q2*w1-4*(m2*v*v+q2)*w2
        +(p.antineutrino ? 1. : -1.)*2*su*q2*w3+su*su*w2;
    return fmax(0.,response)*p.scale/(16*m2*e2);
}
// Integrate in log(Q2) for electron scattering to resolve the photon pole.
GPU_DEVICE double integrand(const ElasticNucleon& p, double variable)
{
    const double q2=p.electromagnetic ? exp(variable) : variable;
    const double tau=q2/(4*p.mass*p.mass), e=p.energy;
    double value;
    if (p.electromagnetic) {
        double gep, gen, gmp, gmn;
        qel_sachs(p.form_factors,q2,gep,gen,gmp,gmn);
        const double ge=p.proton ? gep : gen, gm=p.proton ? gmp : gmn;
        const double sin2=p.mass*q2/(4*p.mass*e*e-2*e*q2), cos2=1-sin2;
        const double ep=e/(1+2*e*sin2/p.mass);
        // Combine the Mott factor with 1/epsilon before dividing by cos²(theta/2).
        value=(cos2*ge*ge + tau*(cos2+2*(1+tau)*sin2)*gm*gm)
               /((1+tau)*e*e*e*ep*sin2*sin2)*q2;
    } else {
        const double v=1+q2/p.mv2, a=1+q2/p.ma2;
        const double ge=p.ge0/(v*v), gm=p.gm0/(v*v), ga=p.ga0/(a*a);
        const double fa=1-p.mass*tau/e, fb=tau*(1+tau)*p.mass*p.mass/(e*e);
        value=ge*ge/(1+tau)*(fa*fa-fb)+(ga*ga+tau*gm*gm/(1+tau))*(fa*fa+fb)
              +(p.antineutrino ? -1. : 1.)*4*tau*p.mass/e*gm*ga*fa;
    }
    double suppression=p.kfi>0. ? genie::utils::nuclear::detail::RQEFG_generic(
                                                -q2,p.suppression_mass,p.kfi,p.kff,0.5) : 1.;
    if (p.deuterium && q2<=p.d2_max) {
        const double x=fmax(q2,p.d2_min);
        int lo=0,hi=p.intervals;
        while (hi-lo>1) {
            const int mid=(lo+hi)/2;
            if (p.deuterium[mid].x>x) hi=mid;
            else lo=mid;
        }
        const auto& c=p.deuterium[lo];
        const double dx=x-c.x;
        suppression=c.a+dx*(c.b+dx*(c.c+dx*c.d));
    }
    return value*p.scale*suppression;
}
template<class Model>
GPU_GLOBAL void quadrature(Model p, double lo, double span, unsigned n, double* partial)
{
    // Composite open eight-point Gauss rule. Smooth both lepton endpoints
    // to resolve the radiative logarithms close to threshold.
    const double nodes[]={0.0198550717512319,0.101666761293187,0.237233795041836,0.408282678752175,
                          0.591717321247825,0.762766204958164,0.898333238706813,0.980144928248768};
    const double weights[]={0.0506142681451881,0.111190517226687,0.156853322938944,0.181341891689181,
                            0.181341891689181,0.156853322938944,0.111190517226687,0.0506142681451881};
    constexpr double pi=3.14159265358979323846;
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    GPU_SHARED double values[128];
    double value=0.;
    if (i<n) {
        const double u=8*(i/8+nodes[i%8])/n, sine=sin(0.5*pi*u);
        value=integrand(p,lo+span*sine*sine)*weights[i%8]*span*(4*pi/n)*sin(pi*u);
    }
    const unsigned lane=threadIdx.x;
    values[lane]=value;
    __syncthreads();
    for (unsigned stride=64; stride; stride/=2) {
        if (lane<stride) values[lane]+=values[lane+stride];
        __syncthreads();
    }
    if (!lane) partial[blockIdx.x]=values[0];
}
}

template<class Model>
static bool integrate(const Model& model, double lo, double hi, double tolerance,
                      unsigned max_evaluations, int device, double& result)
{
    if (!(lo<hi && tolerance>0.)) return false;
    GPU_CHECK(gpuSetDevice(device));
    double previous=0.;
    unsigned used=0, stable=0;
    for (unsigned n=32; n<=65536 && n<=max_evaluations-used; n*=2) {
        const unsigned blocks=(n+127)/128;
        DeviceBuffer<double> output(blocks);
        quadrature<<<blocks,128>>>(model,lo,hi-lo,n,output.get());
        GPU_CHECK(gpuGetLastError());
        std::vector<double> partial(blocks);
        GPU_CHECK(gpuMemcpy(partial.data(),output.get(),blocks*sizeof(double),gpuMemcpyDeviceToHost));
        double sum=0.;
        for (double value : partial) sum+=value;
        if (!std::isfinite(sum) || sum<=0.) return false;
        stable=std::abs(sum-previous)<=tolerance*sum ? stable+1 : 0;
        if (stable>=2) { result=sum; return true; }
        previous=sum;
        used+=n;
    }
    return false;
}

bool LeptonicIntegral(const LeptonicModel& model, double lo, double hi, double tolerance,
                      unsigned budget, int device, double& result)
{
    return integrate(model,lo,hi,tolerance,budget,device,result);
}
bool InverseBetaIntegral(const InverseBetaDecay& p,double lo,double hi,double tolerance,
                         unsigned budget,int device,double& result)
{
    return integrate(p,lo,hi,tolerance,budget,device,result);
}
bool HyperonIntegral(const Hyperon& p,double lo,double hi,double tolerance,
                     unsigned budget,int device,double& result)
{
    return integrate(p,lo,hi,tolerance,budget,device,result);
}
bool ElasticNucleonIntegral(const ElasticNucleon& model, double lo, double hi, double tolerance,
                            unsigned budget, int device, double& result)
{
    if (model.electromagnetic) {
        if (!(lo>0.)) return false;
        lo=std::log(lo);
        hi=std::log(hi);
    }
    if (model.deuterium) {
        GPU_CHECK(gpuSetDevice(device));
        DeviceBuffer<IntervalCoeffs> coefficients(model.intervals);
        GPU_CHECK(gpuMemcpy(coefficients.get(),model.deuterium,model.intervals*sizeof(IntervalCoeffs),gpuMemcpyHostToDevice));
        ElasticNucleon input=model;
        input.deuterium=coefficients.get();
        return integrate(input,lo,hi,tolerance,budget,device,result);
    }
    return integrate(model,lo,hi,tolerance,budget,device,result);
}
}
