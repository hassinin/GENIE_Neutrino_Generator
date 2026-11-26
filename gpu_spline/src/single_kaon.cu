#include "gpu_spline/single_kaon.h"
#include "gpu_spline/portable_gpu.h"
#include "Physics/Strange/XSection/SingleKaonMatrix.icc"
#include <algorithm>
#include <vector>

namespace gpu_spline {
namespace {
constexpr double pi=3.14159265358979323846;

// Composite four-point Gauss rule on [0,1], with an endpoint transformation.
GPU_DEVICE double coordinate(int i,int n,double& weight)
{
    const double nodes[]={0.06943184420297371,0.33000947820757187,
                          0.6699905217924281,0.9305681557970262};
    const double weights[]={0.1739274225687269,0.3260725774312731,
                            0.3260725774312731,0.1739274225687269};
    const double u=4*(i/4+nodes[i%4])/n, s=sin(pi*u/2);
    weight=weights[i%4]*(2*pi/n)*sin(pi*u);
    return s*s;
}

GPU_GLOBAL void integrate(genie::SingleKaonPoint p,double phi,double tl_min,double tl_span,
                          double tmax,int n,double* partial)
{
    const int i=blockIdx.x*blockDim.x+threadIdx.x, lane=threadIdx.x;
    GPU_SHARED double values[128];
    double value=0.;
    if (i<n*n*n) {
        double wl,wc,wk;
        const double tl=tl_min+tl_span*coordinate(i/(n*n),n,wl);
        const double el=p.aml+tl, pl=sqrt(tl*(tl+2*p.aml)), nu=p.Enu-el;
        const double eh=p.am+nu, threshold=p.am+p.amk;
        const double cmin=fmax(-1.,(threshold*threshold-p.am*p.am-p.aml*p.aml
                                    -2*p.am*nu+2*p.Enu*el)/(2*p.Enu*pl));
        // The configured native integral truncates log(1-cos(theta_l)) at -20.
        const double cmax=1.-exp(-20.);
        if (cmin<cmax) {
            const double c=cmin+(cmax-cmin)*coordinate((i/n)%n,n,wc);
            const double q2=pl*pl+p.Enu*p.Enu-2*p.Enu*pl*c, w2=eh*eh-q2;
            // At fixed outgoing lepton the kaon and recoil are a two-body system.
            // Boost the kaon energy range from the hadronic rest frame to the lab.
            const double k=w2+p.amk*p.amk-p.am*p.am;
            const double lambda=(w2-threshold*threshold)*(w2-(p.am-p.amk)*(p.am-p.amk));
            const double delta=sqrt(fmax(0.,q2*lambda));
            const double low=fmax(0.,(eh*k-delta)/(2*w2)-p.amk);
            const double high=fmin(tmax,fmin(nu-p.amk,(eh*k+delta)/(2*w2)-p.amk));
            if (high>low) {
                const double tk=low+(high-low)*coordinate(i%n,n,wk);
                value=p.Differential(tl,tk,c,phi)*2*pi*wl*wc*wk*tl_span*(cmax-cmin)*(high-low);
            }
        }
    }
    values[lane]=value;
    __syncthreads();
    for (int stride=64;stride;stride/=2) {
        if (lane<stride) values[lane]+=values[lane+stride];
        __syncthreads();
    }
    if (!lane) partial[blockIdx.x]=values[0];
}
}
bool SingleKaonIntegral(const genie::SingleKaonPoint& p,double lab_energy,double tmax,
                        double tolerance,int budget,int device,double& result)
{
    if (!(p.Enu>0. && p.am>0. && p.amk>0. && tmax>0. && tolerance>0.)) return false;
    const double s=p.am*(p.am+2*p.Enu), threshold=p.am+p.amk, ml=p.aml;
    const double lambda=(s-(threshold+ml)*(threshold+ml))*(s-(threshold-ml)*(threshold-ml));
    if (!(lambda>0. && std::sqrt(s)>threshold+ml)) return false;
    const double central=(p.Enu+p.am)*(s+ml*ml-threshold*threshold)/(2*s);
    const double half=p.Enu*std::sqrt(lambda)/(2*s);
    const double tl_max=std::min(tmax,central+half-ml);
    const double tl_min=s+ml*ml-2*(p.Enu+p.am)*ml>=threshold*threshold ?
                        0. : std::max(0.,central-half-ml);
    if (!(tl_max>tl_min)) return false;
    const double phi=pi*(0.5+0.025*std::min(2.,std::max(0.,lab_energy-1.)));
    GPU_CHECK(gpuSetDevice(device));
    double previous=0.;
    int used=0, stable=0;
    for (int n : {4,8,12,16,20,24,32,40,48,64,80}) {
        const int count=n*n*n, blocks=(count+127)/128;
        if (count>budget-used) return false;
        DeviceBuffer<double> out(blocks);
        integrate<<<blocks,128>>>(p,phi,tl_min,tl_max-tl_min,tmax,n,out.get());
        GPU_CHECK(gpuGetLastError());
        std::vector<double> terms(blocks);
        GPU_CHECK(gpuMemcpy(terms.data(),out.get(),blocks*sizeof(double),gpuMemcpyDeviceToHost));
        double sum=0.;
        for (double v : terms) sum+=v;
        if (!(sum>0.) || !std::isfinite(sum)) return false;
        stable=std::abs(sum-previous)<=tolerance*sum ? stable+1 : 0;
        if (stable>=2) { result=sum; return true; }
        previous=sum;
        used+=count;
    }
    return false;
}
}
