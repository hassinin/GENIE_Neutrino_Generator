#include "gpu_spline/delta1232.h"
#include "gpu_spline/portable_gpu.h"
#include "resonance_quadrature.cuh"

namespace gpu_spline {
namespace {

GPU_DEVICE inline double square(double x) { return x*x; }

// Berger-Sehgal CC response specialized to the P33(1232) helicity amplitudes.
// For this resonance the two transverse responses are 8 R_+^2 and 8 R_-^2,
// and the longitudinal response is 16 C^2. Both lepton helicities contribute.
GPU_DEVICE double evaluate(const Delta1232& p, const DeltaPoint& point)
{
    if (point.weight == 0.) return 0.;
    const double W = point.W, t = point.Q2, M = p.nucleon_mass, E = p.energy;
    const double v = (W*W - M*M + t)/(2*M);
    const double q = sqrt(v*v + t);
    const double El = E - v, Pl = sqrt(El*El - square(p.lepton_mass));
    const double costh = (2*E*El - t - square(p.lepton_mass))/(2*E*Pl);
    const double vstar = (M*v - t)/W, qstar = sqrt(t + vstar*vstar);
    const double aM = M + (W*W + t + M*M)/(2*W);
    const double go = sqrt(1 + t/(4*M*M));
    const double gv_dipole = 1/square(1+t/p.mv2), ga_dipole = 1/square(1+t/p.ma2);
    const double corr = sqrt(1+t/square(M+W));
    double gv = go*gv_dipole, ga = go*ga_dipole;
    if (p.tuned_vector) {
        const double cv0 = 1/(1+t/(4*p.mv2));
        const double cv3 = p.cv3*cv0*gv_dipole;
        const double cv4 = -p.cv4*cv0*gv_dipole;
        const double cv5 = p.cv51*cv0/square(1+t/(p.mv2*p.cv52));
        const double common = (cv4*(W*W-t-M*M) + cv5*(W*W+t-M*M))/(2*M*M);
        const double gv3 = cv3*(W+M)/M + common;
        const double gv1 = cv3*(M*M+t+M*W)/(W*M) + common;
        gv = corr*sqrt(3*gv3*gv3+gv1*gv1)/(4*sqrt(3.));
    }
    if (p.tuned_axial)
        ga = 0.5*sqrt(3.)*corr*(1-(W*W-t-M*M)/(8*M*M))*p.ca50*ga_dipole;

    const double rv = sqrt(2.)*(M*q/W)*(W+M)*gv/(square(W+M)+t);
    const double ra = (sqrt(2.)/6)*p.zeta*(ga/W)*(W+M);
    const double left = (W/M)*8*square(rv+ra), right = (W/M)*8*square(rv-ra);
    const double long_factor = 2*W/3 - t/aM;
    double response = 0.;
    for (int h = -1; h <= 1; h += 2) {
        const double amplitude = sqrt(E*(El-h*Pl));
        const double A = amplitude*sqrt(1-h*costh);
        const double B = amplitude*sqrt(1+h*costh);
        const double j0 = A/W*(M-El-h*Pl);
        const double jx = B/q*(Pl-h*E);
        const double jy = h*B;
        const double jz = A/(W*q)*((E+h*Pl)*(M-El) + Pl*(h*E+2*E*costh-Pl));
        const double signed_y = p.antineutrino ? -jy : jy;
        response += 0.5*(left*square(jx-signed_y) + right*square(jx+signed_y));

        // Contract cS*C before squaring. The longitudinal polarization
        // normalization cancels, including at a zero helicity current.
        const double c = p.zeta*ga/(2*W*qstar) * (
            (j0*qstar-jz*vstar)*(1./3+vstar/aM) + jz*long_factor
            + (j0*vstar-jz*qstar)*qstar*long_factor/(p.pion_mass2+t));
        response += 16*(M/W)*q*q*square(c);
    }
    // sig0 * K^2 = (GF^2 Vud^2 / 16 pi) * (W/M) / E^2.
    return p.coupling*(W/M)*response*point.weight/(E*E);
}

struct DeltaEvaluator {
    GPU_DEVICE double operator()(const Delta1232& model, const DeltaPoint& point) const {
        return evaluate(model, point);
    }
};

GPU_GLOBAL void evaluate_batch(Delta1232 p, const DeltaPoint* points, std::size_t count,
                               double* results)
{
    const std::size_t i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < count) results[i] = evaluate(p, points[i]);
}
} // namespace

double DeltaRowIntegral(const Delta1232& model, const ResonanceRow* rows, std::size_t count,
                        const double* nodes, const double* weights, unsigned order, int device)
{
    return detail::integrate_resonance<DeltaEvaluator>(model, rows, count, nodes, weights, order, device);
}

void DeltaCrossSections(const Delta1232& model, const DeltaPoint* points,
                        std::size_t count, double* results, int device)
{
    if (!count) return;
    GPU_CHECK(gpuSetDevice(device));
    DeviceBuffer<DeltaPoint> input(count);
    DeviceBuffer<double> output(count);
    GPU_CHECK(gpuMemcpy(input.get(), points, count*sizeof(*points), gpuMemcpyHostToDevice));
    evaluate_batch<<<(count+127)/128,128>>>(model, input.get(), count, output.get());
    GPU_CHECK(gpuGetLastError());
    GPU_CHECK(gpuMemcpy(results, output.get(), count*sizeof(*results), gpuMemcpyDeviceToHost));
}
} // namespace gpu_spline
