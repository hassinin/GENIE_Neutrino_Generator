#include "gpu_spline/dis.h"
#include "gpu_spline/portable_gpu.h"
#include <vector>

namespace gpu_spline {
#include "bodek_yang.cuh"
namespace {
GPU_DEVICE double inclusive_response(const DISKinematics& p, const DISPoint& s)
{
    const double x = s.x, y = s.y, em = p.energy*p.mass, e2 = p.energy*p.energy;
    const double m2 = p.lepton_mass2, q2 = 2*x*y*em;
    const double den = p.electromagnetic ? q2 : q2+p.boson_mass2;
    const double t1 = y*(x*y+m2/(2*em));
    const double t2 = 1-y-p.mass*x*y/(2*p.energy)-m2/(4*e2);
    const double t3 = (p.negative_f3 ? -1. : 1.)*(x*y*(1-y/2)-y*m2/(4*em));
    const double t4 = x*y*m2/(2*em)+m2*m2/(4*em*em);
    const double t5 = -m2/em;
    const double response = t1*s.f1+t2*s.f2+t3*s.f3+t4*s.f4+t5*s.f5;
    return isfinite(response) ? fmax(0.,response)*s.weight*p.coupling/(den*den) : NAN;
}

// Both native leading-order charm models use GRV98 at a mass-corrected x.
// p.coupling is GF^2/pi. The propagator convention follows GENIE's charm models.
GPU_DEVICE double charm_response(const DISKinematics& p, const CharmDIS& charm,
                                 const GrvGrid& grid, const DISPoint& s)
{
    const double x=s.x, y=s.y, q2=2*p.mass*p.energy*x*y;
    const double eta = charm.slow_rescaling ? x : 2*x/(1+sqrt(1+4*x*x*p.mass*p.mass/q2));
    const double xi = eta*(1+charm.mass2/q2);
    if (!(xi>0. && xi<=1.)) return 0.;
    double pdf[5];
    grv_pdfs(grid,xi,q2,pdf);
    const int d=charm.down_index;
    const double partons=(charm.valence_weight*pdf[d]+charm.sea_weight*pdf[d+2]
                          +charm.strange_weight*pdf[4])/xi;
    const double propagator=1+q2/p.boson_mass2;
    // y^2*(f1+f2) = 1 + mc^2*(1-y)/Q^2 in the Aivazis convention.
    const double shape=charm.slow_rescaling ? y+xi*(1-y)/x : 1+charm.mass2*(1-y)/q2;
    return s.weight*p.coupling*propagator*propagator*q2/y*shape*partons;
}
enum class Response { NativeStructure, BodekYang, Charm };

template<Response response>
GPU_GLOBAL void integrate(DISKinematics p, const DISPoint* points, size_t count, double* partial,
                          BodekYangDIS by, CharmDIS charm, const GrvGrid* grid, const DISRow* rows,
                          const double* nodes, const double* weights, int order, double rest_mass)
{
    GPU_SHARED double terms[128];
    const int lane = threadIdx.x;
    const size_t i = blockIdx.x*blockDim.x+lane;
    double value = 0.;
    if (i < count) {
        DISPoint s{};
        if (response!=Response::NativeStructure) {
            const DISRow row = rows[i/order];
            const int j = i%order;
            const double shifted = exp(row.log_q2_min+row.log_span*nodes[j]);
            const double q2 = shifted-(p.electromagnetic ? 0. : 1.);
            const double transfer = row.w*row.w-rest_mass*rest_mass+q2;
            const double me = rest_mass*p.energy;
            s.x = fmin(1.,fmax(0.,q2/transfer));
            s.y = fmin(1.,fmax(0.,transfer/(2*me)));
            s.weight = row.weight*row.w/(2*me*me*s.y)*shifted*weights[j];
            if (response==Response::Charm) value=charm_response(p,charm,*grid,s);
            else {
                by_structure(*grid,by,s,q2);
                value=inclusive_response(p,s);
            }
        } else value=inclusive_response(p,points[i]);

    }
    terms[lane] = value;
    __syncthreads();
    for (int stride=64; stride; stride/=2) {
        if (lane < stride) terms[lane] += terms[lane+stride];
        __syncthreads();
    }
    if (!lane) partial[blockIdx.x] = terms[0];
}

GPU_DEVICE double charm_xibar(double q2,double mass,double v,double mo2)
{
    return (q2 + (1+mo2/(q2+mo2))*mo2)/(mass*(v+sqrt(v*v+q2)));
}

// The inner variable is the PDF argument of Kovalenko's DR. The outer
// variable is log(1+Q2), covering the same range as GENIE's QEL integrator.
GPU_GLOBAL void qel_charm(QELCharm p,const GrvGrid* grid,double lower,double span,int n,double* partial)
{
    const double nodes[]={0.06943184420297371,0.33000947820757187,
                          0.6699905217924281,0.9305681557970262};
    const double weights[]={0.1739274225687269,0.3260725774312731,
                            0.3260725774312731,0.1739274225687269};
    const int lane=threadIdx.x,i=blockIdx.x*blockDim.x+lane;
    GPU_SHARED double terms[128];
    double value=0.;
    if (i<n*n) {
        const int iq=i/n,ix=i%n;
        const double u=4*(iq/4+nodes[iq%4])/n;
        const double q2=expm1(lower+span*u);
        const double mr=p.resonance_mass, m=p.mass, e=p.energy;
        const double v=(mr*mr-m*m+q2)/(2*m), plus=mr+p.delta_mass;
        const double vp=(plus*plus-m*m+q2)/(2*m);
        const double xi=charm_xibar(q2,m,v,p.mo2), x0=charm_xibar(q2,m,vp,p.mo2);
        const double dx=0.999-x0;
        const double x=x0+dx*4*(ix/4+nodes[ix%4])/n;
        if (x>0. && x<=1.) {
            double pdf[5];
            grv_pdfs(*grid,x,q2,pdf);
            const double k=(1-v/e+q2/(4*e*e)+q2/(2*m*e*xi))*sqrt(v*v+q2)/(v*xi);
            value=p.scale*k*pdf[p.proton ? 1 : 0]*dx*span*(1+q2)
                 *weights[ix%4]*weights[iq%4]*16/(n*n);
        }
    }
    terms[lane]=value;
    __syncthreads();
    for (int stride=64;stride;stride/=2) {
        if (lane<stride) terms[lane]+=terms[lane+stride];
        __syncthreads();
    }
    if (!lane) partial[blockIdx.x]=terms[0];
}

double reduce(DeviceBuffer<double>& partial, size_t blocks)
{
    GPU_CHECK(gpuGetLastError());
    std::vector<double> sums(blocks);
    GPU_CHECK(gpuMemcpy(sums.data(),partial.get(),blocks*sizeof(double),gpuMemcpyDeviceToHost));
    double total = 0.;
    for (double v : sums) total += v;
    return total;
}
}

bool QELCharmIntegral(const QELCharm& p,const GrvGrid& grid,double q2min,double q2max,
                      double tolerance,unsigned max_subintervals,int device,double& result)
{
    if (!(q2max>q2min && q2min>=0. && p.mass>0. && p.mo2>0. && tolerance>0.)) return false;
    GPU_CHECK(gpuSetDevice(device));
    DeviceBuffer<GrvGrid> dev_grid(1);
    GPU_CHECK(gpuMemcpy(dev_grid.get(),&grid,sizeof(grid),gpuMemcpyHostToDevice));
    const double lo=std::log1p(q2min), span=std::log1p(q2max)-lo;
    double prev=0.;
    int stable=0;
    for (int n=16;n<=1024 && static_cast<unsigned>(n/4)<=max_subintervals;n*=2) {
        const int blocks=(n*n+127)/128;
        DeviceBuffer<double> partial(blocks);
        qel_charm<<<blocks,128>>>(p,dev_grid.get(),lo,span,n,partial.get());
        const double sum=reduce(partial,blocks);
        if (!std::isfinite(sum) || sum<=0.) return false;
        stable=std::abs(sum-prev)<=tolerance*sum ? stable+1 : 0;
        if (stable>=2) { result=sum; return true; }
        prev=sum;
    }
    return false;
}
double DISIntegral(const DISKinematics& params, const DISPoint* points, size_t count, int device)
{
    if (!count) return 0.;
    GPU_CHECK(gpuSetDevice(device));
    const size_t blocks = (count+127)/128;
    DeviceBuffer<DISPoint> input(count);
    DeviceBuffer<double> partial(blocks);
    GPU_CHECK(gpuMemcpy(input.get(),points,count*sizeof(*points),gpuMemcpyHostToDevice));
    integrate<Response::NativeStructure><<<blocks,128>>>(params,input.get(),count,partial.get(),{},{},nullptr,
                                     nullptr,nullptr,nullptr,0,0.);
    return reduce(partial,blocks);
}

template<Response response>
static double grid_integral(const DISKinematics& params, double rest_mass, const BodekYangDIS& by, const CharmDIS& charm,
                         const GrvGrid& grid, const DISRow* rows, size_t nrow,
                         const double* nodes, const double* weights, int n, int device)
{
    if (!nrow) return 0.;
    GPU_CHECK(gpuSetDevice(device));
    const size_t count=nrow*n, blocks=(count+127)/128;
    DeviceBuffer<DISRow> dev_rows(nrow);
    DeviceBuffer<GrvGrid> dev_grid(1);
    DeviceBuffer<double> dev_nodes(n), dev_weights(n), partial(blocks);
    GPU_CHECK(gpuMemcpy(dev_rows.get(),rows,nrow*sizeof(*rows),gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dev_grid.get(),&grid,sizeof(grid),gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dev_nodes.get(),nodes,n*sizeof(double),gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dev_weights.get(),weights,n*sizeof(double),gpuMemcpyHostToDevice));
    integrate<response><<<blocks,128>>>(params,nullptr,count,partial.get(),by,charm,dev_grid.get(),
                                   dev_rows.get(),dev_nodes.get(),dev_weights.get(),n,rest_mass);
    return reduce(partial,blocks);
}

double BodekYangIntegral(const DISKinematics& params, double rest_mass, const BodekYangDIS& by,
                         const GrvGrid& grid, const DISRow* rows, size_t nrow,
                         const double* nodes, const double* weights, int n, int device)
{
    return grid_integral<Response::BodekYang>(params,rest_mass,by,{},grid,rows,nrow,nodes,weights,n,device);
}

double CharmDISIntegral(const DISKinematics& params, double rest_mass, const CharmDIS& charm,
                        const GrvGrid& grid, const DISRow* rows, size_t nrow,
                        const double* nodes, const double* weights, int n, int device)
{
    return grid_integral<Response::Charm>(params,rest_mass,{},charm,grid,rows,nrow,nodes,weights,n,device);
}
}
