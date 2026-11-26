#include "gpu_spline/he_electron.h"
#include "Physics/HELepton/XSection/PhotonBorn.h"
#include "gpu_spline/portable_gpu.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace gpu_spline {
namespace {
constexpr double pi=3.14159265358979323846;

GPU_HOST_DEVICE double node(int i,int n,double& weight)
{
    const double nodes[]={0.06943184420297371,0.33000947820757187,0.6699905217924281,0.9305681557970262};
    const double weights[]={0.1739274225687269,0.3260725774312731,0.3260725774312731,0.1739274225687269};
    const double u=4*(i/4+nodes[i%4])/n, s=sin(pi*u/2);
    weight=weights[i%4]*(2*pi/n)*sin(pi*u);
    return s*s;
}

GPU_DEVICE ComplexCoupling amplitude(ComplexCoupling c,double invariant,ComplexCoupling pole)
{
    const double re=invariant-pole.re,im=-pole.im,den=re*re+im*im;
    return {(c.re*re+c.im*im)/den,(c.im*re-c.re*im)/den};
}

GPU_DEVICE double response(const HEElectron& p,double sr,double tr,double mi2)
{
    const double u=mi2+p.final_mass2-sr-tr;
    const double factor[]={(tr-p.final_mass2)*(tr-mi2),(sr-p.final_mass2)*(sr-mi2)};
    double me=0.;
    for (int i=0;i<2;++i) {
        const auto w=amplitude(p.w[i],p.resonance ? sr : tr,p.w_mass2);
        const auto z=amplitude(p.z[i],u,p.z_mass2);
        const double re=w.re+z.re,im=w.im+z.im;
        me+=factor[i]*(re*re+im*im);
    }
    return fmax(0.,me);
}

GPU_GLOBAL void integrate(HEElectron p,int n,int panels,double* partial)
{
    const int lane=threadIdx.x,i=blockIdx.x*blockDim.x+lane;
    GPU_SHARED double terms[128];
    double value=0.;
    if (i<n*n*panels) {
        const double m=p.electron_mass,mi2=m*m,mo2=p.final_mass2,e=p.energy,s=mi2+2*m*e;
        double w1,w2;
        const double c=2*node(i/(n*panels),n,w1)-1., b=node(i%n,n,w2);
        const double t=0.5*((fabs((s-mi2)*(s-mo2))*c+mi2*mo2)/s+mi2+mo2-s);
        const double zeta=t<0. ? p.real_alpha/pi*(log(-t/mi2)-1.) : 0.;
        if (zeta>0.) {
            double edges[5]={0.,1.,1.,1.,1.};
            if (panels==4) {
                for (int j=1;j<=3;++j) {
                    const double sr=p.w_mass2.re+(2-j)*p.w_mass2.im;
                    edges[j]=pow(fmin(1.,fmax(0.,1-sr/s)),zeta);
                }
                edges[4]=1.;
            }
            const int panel=(i/n)%panels;
            const double width=edges[panel+1]-edges[panel];
            const double n2=edges[panel]+b*width;
            if (width>0. && n2>0.) {
                const double omx=pow(n2,1./zeta),sr=s*(1-omx),tr=t*(1-omx);
                const double frac=(mi2-tr)/(2*m*e);
                const double fminu=m/(m+2*e)+(mo2-mi2)/(2*e*(m+2*e));
                const double fmaxu=1-(mo2-mi2)/(2*e*m);
                if (frac>=fminu && frac<=fmaxu && sr>=p.min_hadron_mass2) {
                    const double soft=exp(zeta*(0.75-0.57721566490153286)-lgamma(1+zeta))+omx*(omx-2)/(2*n2);
                    value=2*w1*w2*width*p.scale*soft*response(p,sr,tr,mi2)*pi/(4*(s-mi2));
                }
            }
        }
    }
    terms[lane]=value;
    __syncthreads();
    for(int stride=64;stride;stride/=2) {
        if(lane<stride) terms[lane]+=terms[lane+stride];
        __syncthreads();
    }
    if(!lane) partial[blockIdx.x]=terms[0];
}
struct PhotonRow { double sr, weight; };

GPU_GLOBAL void photon_resonance(IncoherentPhoton p,const PhotonRow* rows,int n,int count,double* partial)
{
    const int lane=threadIdx.x,i=blockIdx.x*blockDim.x+lane;
    GPU_SHARED double values[128];
    double value=0.;
    if (i<count*n) {
        const PhotonRow row=rows[i/n];
        double weight;
        const double c=2*node(i%n,n,weight)-1;
        const double ml2=p.born.final_mass2;
        const double t=(fabs(row.sr-ml2)*c+ml2-row.sr)/2;
        value=2*weight*row.weight*response(p.born,row.sr,t,0.);
    }
    values[lane]=value;
    __syncthreads();
    for (int stride=64;stride;stride/=2) {
        if (lane<stride) values[lane]+=values[lane+stride];
        __syncthreads();
    }
    if (!lane) partial[blockIdx.x]=values[0];
}
GPU_DEVICE double charge_form(double q2,const CoherentPhoton& p)
{
    const double q=sqrt(q2), r=p.radius, pa=pi*p.diffuseness;
    const double form=3*pa/((r*r+pa*pa)*q*r*sinh(pa*q))
                      *(pa*sin(q*r)/tanh(pa*q) - r*cos(q*r));
    return form*form;
}
GPU_GLOBAL void photon_integral(CoherentPhoton p,genie::PhotonBorn born,double loglo,double logspan,
                                int n,double* partial)
{
    const int lane=threadIdx.x,i=blockIdx.x*blockDim.x+lane;
    GPU_SHARED double terms[128];
    double value=0.;
    if (i<2*n*n*n) {
        double wa,ws,wq;
        const double e=p.energy,m=p.target_mass,l=p.lepton_mass,mw=p.w_mass;
        const double s12=exp(loglo+logspan*node((i/n)%n,n,ws));
        const double qmin=s12*s12*m/(2*e*(2*e*m-s12)), qmax=s12-(mw+l)*(mw+l);
        if (qmin>0. && qmax>qmin) {
            const double qspan=log(qmax/qmin),q2=qmin*exp(qspan*node(i%n,n,wq)), s=s12-q2;
            const double w=mw*mw/s, m2=l*l/s;
            const double phase=sqrt(fmax(0.,(1-(mw+l)*(mw+l)/s)*(1-(mw-l)*(mw-l)/s)));
            // Resolve both angular propagator poles. Each half integrates away
            // from one endpoint in log(distance + distance to the nearest pole).
            const int sign=i/(n*n*n)==0 ? -1 : 1;
            const double center=s12/2*(1+w-m2), slope=s12/2*phase;
            const double edge=center-sign*slope;
            const double gap=fmin(fabs(edge+ l*l-mw*mw),fabs(edge+l*l-mw*mw-s12));
            const double offset=fmax(1.e-15,gap/fmax(slope,1.e-300)), span=log1p(1/offset);
            const double v=span*node((i/(n*n))%n,n,wa), c=sign*(1-offset*expm1(v));
            const double s13=center-c*slope, frac=s12/(2*e);
            const double mt=born.PXSecPhoton_T(s12,s13,q2,l*l)*(1-frac/m-frac*frac/q2);
            const double ml=born.PXSecPhoton_L(s12,s13,q2,l*l)*(1-frac/(2*m))*(1-frac/(2*m));
            value=(mt+ml)*phase*qspan*logspan*p.scale*charge_form(q2,p)/(32*pi*pi*s12)
                 *wa*ws*wq*offset*exp(v)*span;
        }
    }
    terms[lane]=value;
    __syncthreads();
    for(int stride=64;stride;stride/=2) {
        if(lane<stride) terms[lane]+=terms[lane+stride];
        __syncthreads();
    }
    if(!lane) partial[blockIdx.x]=terms[0];
}

}

bool IncoherentPhotonIntegral(const IncoherentPhoton& p,const std::function<double(double)>& sf,
                              double tolerance,unsigned budget,int device,double& result)
{
    // The multiplicative log-x Jacobian in the native differential cross
    // section converts dn2 into d(log x). Place panel boundaries at the W pole.
    if (!(p.xmin>0. && p.xmin<1. && p.s*p.xmin>p.nucleon_mass2 && tolerance>0.)) return false;
    std::vector<double> edges{std::log(p.xmin),0.};
    for (int offset : {-1,0,1}) {
        const double x=(p.born.w_mass2.re+offset*p.born.w_mass2.im)/p.s;
        if (x>p.xmin && x<1.) edges.push_back(std::log(x));
    }
    std::sort(edges.begin(),edges.end());
    const int panels=edges.size()-1;
    GPU_CHECK(gpuSetDevice(device));
    unsigned used=0;
    int stable=0;
    double previous=0.;
    for (int n : {8,16,24,32,48,64,96,128,192,256,384}) {
        const unsigned count=n*n*panels, blocks=(count+127)/128;
        if (count>budget-used) return false;
        std::vector<PhotonRow> rows;
        rows.reserve(n*panels);
        for (int k=0;k<panels;++k) {
            const double span=edges[k+1]-edges[k];
            for (int j=0;j<n;++j) {
                double weight;
                const double x=std::exp(edges[k]+span*node(j,n,weight)),sr=x*p.s;
                rows.push_back({sr,p.born.scale*pi/4*weight*span*sf(x)/(sr-p.nucleon_mass2)});
            }
        }
        DeviceBuffer<PhotonRow> input(rows.size());
        GPU_CHECK(gpuMemcpy(input.get(),rows.data(),rows.size()*sizeof(PhotonRow),gpuMemcpyHostToDevice));
        DeviceBuffer<double> out(blocks);
        photon_resonance<<<blocks,128>>>(p,input.get(),n,rows.size(),out.get());
        GPU_CHECK(gpuGetLastError());
        std::vector<double> sums(blocks);
        GPU_CHECK(gpuMemcpy(sums.data(),out.get(),blocks*sizeof(double),gpuMemcpyDeviceToHost));
        double sum=0.;
        for (double v : sums) sum+=v;
        if (!(sum>0.) || !std::isfinite(sum)) return false;
        stable=std::abs(sum-previous)<=tolerance*sum ? stable+1 : 0;
        if (stable>=2) { result=sum; return true; }
        previous=sum;
        used+=count;
    }
    return false;
}

bool CoherentPhotonIntegral(const CoherentPhoton& p,const genie::PhotonBorn& born,double tolerance,
                            unsigned budget,int device,double& result)
{
    const double e=p.energy,m=p.target_mass,l=p.w_mass+p.lepton_mass,l2=l*l;
    const double delta=(2*e*m-l2)*(2*e*m-l2)-4*m*m*l2;
    if (!(delta>0. && m>0. && e>0. && tolerance>0.)) return false;
    const double a=l2+2*e*m, root=sqrt(delta);
    const double hi=e/(2*e+m)*(a+root);
    // Rationalized lower limit avoids subtracting nearly equal numbers at high E.
    const double lo=4*e*m*l2/(a+root);
    if (!(hi>lo && lo>0.)) return false;
    GPU_CHECK(gpuSetDevice(device));
    double previous=0.;
    int stable=0;
    unsigned used=0;
    for (int n : {4,8,12,16,20,28,36,44,52,64}) {
        const unsigned count=2*n*n*n, blocks=(count+127)/128;
        if (count>budget-used) return false;
        DeviceBuffer<double> out(blocks);
        photon_integral<<<blocks,128>>>(p,born,std::log(lo),std::log(hi/lo),n,out.get());
        GPU_CHECK(gpuGetLastError());
        std::vector<double> sums(blocks);
        GPU_CHECK(gpuMemcpy(sums.data(),out.get(),blocks*sizeof(double),gpuMemcpyDeviceToHost));
        double sum=0.; for (double v:sums) sum+=v;
        if (!(sum>0.) || !std::isfinite(sum)) return false;
        stable=std::abs(sum-previous)<=tolerance*sum ? stable+1 : 0;
        if (stable>=2) { result=sum; return true; }
        previous=sum; used+=count;
    }
    return false;
}

bool HEElectronIntegral(const HEElectron& p,double tolerance,unsigned budget,int device,double& result)
{
    if (!(p.energy>0. && p.electron_mass>0. && tolerance>0.)) return false;
    const int panels=p.resonance ? 4 : 1;
    GPU_CHECK(gpuSetDevice(device));
    double prev=0.;
    int stable=0;
    unsigned used=0;
    for (int n : {8,16,24,32,48,64,96,128,192,256,384,512}) {
        const unsigned count=n*n*panels,blocks=(count+127)/128;
        if (count>budget-used) return false;
        DeviceBuffer<double> out(blocks);
        integrate<<<blocks,128>>>(p,n,panels,out.get());
        GPU_CHECK(gpuGetLastError());
        std::vector<double> sums(blocks);
        GPU_CHECK(gpuMemcpy(sums.data(),out.get(),blocks*sizeof(double),gpuMemcpyDeviceToHost));
        double sum=0.;
        for(double v:sums) sum+=v;
        if (!(sum>0.) || !std::isfinite(sum)) return false;
        stable=std::abs(sum-prev)<=tolerance*sum ? stable+1 : 0;
        if (stable>=2) { result=sum; return true; }
        prev=sum;
        used+=count;
    }
    return false;
}
}
