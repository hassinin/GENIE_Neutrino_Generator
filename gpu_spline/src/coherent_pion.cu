#include "gpu_spline/coherent_pion.h"
#include "gpu_spline/portable_gpu.h"
#include <vector>
#include "Physics/Coherent/XSection/CoherentPionIntegral.h"

namespace gpu_spline {
namespace {
GPU_GLOBAL void integrate(const genie::CoherentPionIntegral* points,
                          std::size_t count, double* values)
{
    const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) values[i] = points[i].Evaluate();
}
GPU_DEVICE double evaluate(const CoherentModel& p, const CoherentRow& row, double variable)
{
    const double E=p.energy, y=row.y, nu=E*y, mpi2=p.pion_mass2;
    const double q2=p.finite_mass ? variable : 2*p.nucleon_mass*nu*variable;
    const double den=q2+p.charged_pion_mass2, ga=p.ma2/(p.ma2+q2);
    double response;
    if (p.finite_mass) {
        const double M=p.target_mass, transfer=2*M*nu-q2-mpi2;
        const double pstar2=(transfer*transfer-4*M*M*mpi2)/(4*(M*M+2*M*nu-q2));
        if (pstar2<=0.) return 0.;
        double dsig = row.amplitude[0];
        if (row.carbon_fit) {
            dsig = (row.amplitude[0]*exp(-row.t*row.slope[0]/pstar2)
                   +row.amplitude[1]*exp(-row.t*row.slope[1]/pstar2))/pstar2;
        }
        response = dsig*(1-q2/(4*E*E*(1-y)))/sqrt(nu*nu+q2);
    } else {
        const double mx=p.nucleon_mass*variable/nu, r=mpi2/(nu*nu);
        const double a=1+mx-0.5*r, b=sqrt(1+2*mx)*sqrt(1-r);
        response=(exp(-p.slope*2*nu*nu*(a-b))-exp(-p.slope*2*nu*nu*(a+b)))/p.slope;
    }
    double pcac=ga*ga;
    if (p.charged) {
        if (p.modified_pcac) {
            const double qmin=p.lepton_mass2*y/(1-y);
            if (q2<=qmin) return 0.;
            const double lead=(p.finite_mass ? ga : 1.)-0.5*qmin/den;
            pcac=lead*lead+0.25*y*qmin*(q2-qmin)/(den*den);
            if (!p.finite_mass) pcac*=ga*ga;
        }
        pcac*=2*p.cos_cabibbo2;
    }
    return row.weight*response*pcac;
}

GPU_GLOBAL void integrateRows(CoherentModel p, const CoherentRow* rows, size_t count,
                              const double* nodes, const double* weights, int order, double* sums)
{
    GPU_SHARED double values[128];
    const unsigned int lane=threadIdx.x;
    const size_t index=blockIdx.x*blockDim.x+lane;
    double value=0.;
    if (index<count) {
        const auto& row=rows[index/order];
        const int j=index%order;
        const double u=nodes[j];
        value=evaluate(p,row,row.lower+row.span*u*u)*2*row.span*u*weights[j];
    }
    values[lane]=value;
    __syncthreads();
    for (int stride=64; stride; stride/=2) {
        if (lane<stride) values[lane]+=values[lane+stride];
        __syncthreads();
    }
    if (lane==0) sums[blockIdx.x]=values[0];
}
}

double CoherentRowIntegral(const CoherentModel& p, const CoherentRow* rows, size_t nrows,
                           const double* nodes, const double* weights, int n, int device)
{
    if (!nrows) return 0.;
    GPU_CHECK(gpuSetDevice(device));
    const size_t count=nrows*n, blocks=(count+127)/128;
    DeviceBuffer<CoherentRow> dev_rows(nrows);
    DeviceBuffer<double> dev_nodes(n), dev_weights(n), dev_sums(blocks);
    GPU_CHECK(gpuMemcpy(dev_rows.get(),rows,nrows*sizeof(*rows),gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dev_nodes.get(),nodes,n*sizeof(double),gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(dev_weights.get(),weights,n*sizeof(double),gpuMemcpyHostToDevice));
    integrateRows<<<blocks,128>>>(p,dev_rows.get(),count,dev_nodes.get(),dev_weights.get(),n,dev_sums.get());
    GPU_CHECK(gpuGetLastError());
    std::vector<double> sums(blocks);
    GPU_CHECK(gpuMemcpy(sums.data(),dev_sums.get(),blocks*sizeof(double),gpuMemcpyDeviceToHost));
    double sum=0.;
    for (double s : sums) sum+=s;
    return sum;
}


void CoherentPionIntegrals(const genie::CoherentPionIntegral* points,
                           std::size_t count, double* values, int device)
{
    if (!count) return;
    GPU_CHECK(gpuSetDevice(device));
    DeviceBuffer<genie::CoherentPionIntegral> input(count);
    DeviceBuffer<double> output(count);
    GPU_CHECK(gpuMemcpy(input.get(), points, count * sizeof(*points), gpuMemcpyHostToDevice));
    integrate<<<(count + 127) / 128, 128>>>(input.get(), count, output.get());
    GPU_CHECK(gpuGetLastError());
    GPU_CHECK(gpuMemcpy(values, output.get(), count * sizeof(*values), gpuMemcpyDeviceToHost));
}
}
