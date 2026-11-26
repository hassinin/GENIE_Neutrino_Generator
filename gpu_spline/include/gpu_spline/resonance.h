#ifndef GPU_SPLINE_RESONANCE_H
#define GPU_SPLINE_RESONANCE_H
#include "gpu_spline/delta1232.h"

namespace gpu_spline {
// For fixed oscillator level the native helicity amplitudes are linear in
// these nine FKR terms after their corresponding powers of lambda are applied.
enum FkrTerm { Rplus, Rminus, Rvector, Tplus, Tminus, Tvector, Scalar, B, C, TermCount };
struct ResonanceResponse {
    Delta1232 form;
    double amplitudes[6][TermCount];
    double omega, fermi_momentum, axial_correction;
    int level;
    bool massive_current, electromagnetic, pion_pole, rein_sehgal;
    bool schwinger_vector, schwinger_axial;
};
double ResonanceRowIntegral(const ResonanceResponse& model, const ResonanceRow* rows, std::size_t count,
                            const double* nodes, const double* weights, unsigned order, int device);

void ResonanceCrossSections(const ResonanceResponse&, const DeltaPoint*, std::size_t,
                            double* results, int device);
}
#endif
