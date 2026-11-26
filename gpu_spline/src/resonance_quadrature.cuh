#ifndef GPU_SPLINE_RESONANCE_QUADRATURE_CUH
#define GPU_SPLINE_RESONANCE_QUADRATURE_CUH

#include "gpu_spline/delta1232.h"
#include "gpu_spline/portable_gpu.h"
#include <cmath>
#include <vector>

namespace gpu_spline {
namespace detail {

// Each block integrates one fixed-W row. GENIE supplies the physical Q2
// bounds, Breit-Wigner weight and quadrature rule for that row.
template<class Evaluator, class Model>
GPU_GLOBAL void integrate_resonance_rows(Model model, const ResonanceRow* rows,
    const double* nodes, const double* weights, unsigned order, double* sums)
{
    GPU_SHARED double values[128];
    const unsigned lane = threadIdx.x;
    const auto row = rows[blockIdx.x];
    double sum = 0.;
    for (unsigned j = lane; j < order; j += blockDim.x) {
        const double q2 = expm1(row.log_min + row.log_span * nodes[j]);
        const DeltaPoint point{row.w, q2, row.weight * weights[j] * (1 + q2)};
        const double value = Evaluator{}(model, point);
        sum += value >= 0. && isfinite(value) ? value : NAN;
    }
    values[lane] = sum;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride; stride /= 2) {
        if (lane < stride) values[lane] += values[lane + stride];
        __syncthreads();
    }
    if (!lane) sums[blockIdx.x] = values[0];
}

template<class Evaluator, class Model>
double integrate_resonance(const Model& model, const ResonanceRow* rows, std::size_t count,
                           const double* nodes, const double* weights, unsigned order, int device)
{
    if (!count || !order) return 0.;
    GPU_CHECK(gpuSetDevice(device));
    DeviceBuffer<ResonanceRow> device_rows(count);
    DeviceBuffer<double> device_nodes(order), device_weights(order), sums(count);
    GPU_CHECK(gpuMemcpy(device_rows.get(), rows, count * sizeof(*rows), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(device_nodes.get(), nodes, order * sizeof(*nodes), gpuMemcpyHostToDevice));
    GPU_CHECK(gpuMemcpy(device_weights.get(), weights, order * sizeof(*weights), gpuMemcpyHostToDevice));
    integrate_resonance_rows<Evaluator><<<count,128>>>(model, device_rows.get(), device_nodes.get(),
                                                       device_weights.get(), order, sums.get());
    GPU_CHECK(gpuGetLastError());
    std::vector<double> totals(count);
    GPU_CHECK(gpuMemcpy(totals.data(), sums.get(), count * sizeof(double), gpuMemcpyDeviceToHost));
    double total = 0.;
    for (double row : totals) total += row;
    return total;
}

} // namespace detail
} // namespace gpu_spline
#endif
