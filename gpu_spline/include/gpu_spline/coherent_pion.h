#ifndef GPU_SPLINE_COHERENT_PION_H
#define GPU_SPLINE_COHERENT_PION_H
#include <cstddef>
namespace genie { struct CoherentPionIntegral; }
namespace gpu_spline {
// Rows factor the native pion-nucleus response at fixed y (RS) or y,t (FM).
struct CoherentRow {
    double y, t, lower, span, weight;
    double amplitude[2], slope[2];
    bool carbon_fit;
};
struct CoherentModel {
    double energy, target_mass, nucleon_mass, pion_mass2, charged_pion_mass2;
    double lepton_mass2, ma2, slope, cos_cabibbo2;
    bool finite_mass, charged, modified_pcac;
};
double CoherentRowIntegral(const CoherentModel&, const CoherentRow*, std::size_t rows,
                           const double* nodes, const double* weights, int order, int device);
void CoherentPionIntegrals(const genie::CoherentPionIntegral* points,
                           std::size_t count, double* values, int device);
}
#endif
