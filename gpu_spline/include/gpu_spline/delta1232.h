#ifndef GPU_SPLINE_DELTA1232_H
#define GPU_SPLINE_DELTA1232_H

#include <cstddef>

namespace gpu_spline {

// Constant for one charged-current Berger-Sehgal Delta(1232) interaction.
// Masses, form factors and the overall coupling come from the configured model.
struct Delta1232 {
    double energy, nucleon_mass, lepton_mass;
    double ma2, mv2, ca50, cv3, cv4, cv51, cv52, zeta;
    double coupling, pion_mass2;
    bool antineutrino, tuned_vector, tuned_axial;
};

struct DeltaPoint {
    double W, Q2, weight;  // weight includes GENIE's Breit-Wigner at W
};

struct ResonanceRow {
    double w, log_min, log_span, weight;
};

double DeltaRowIntegral(const Delta1232& model, const ResonanceRow* rows, std::size_t count,
                        const double* nodes, const double* weights, unsigned order, int device);

void DeltaCrossSections(const Delta1232& model, const DeltaPoint* points,
                        std::size_t count, double* results, int device);

} // namespace gpu_spline
#endif
