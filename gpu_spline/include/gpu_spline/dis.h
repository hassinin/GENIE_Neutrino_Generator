#ifndef GPU_SPLINE_DIS_H
#define GPU_SPLINE_DIS_H
#include <cstddef>
#include "gpu_spline/grv98.h"
namespace gpu_spline {
struct DISKinematics {
    double energy, mass, lepton_mass2, coupling, boson_mass2;
    bool electromagnetic, negative_f3;
};
struct DISPoint {
    double x, y, f1, f2, f3, f4, f5, weight;
};
// The input structure functions come from the configured GENIE model.
// Weights include the Jacobian, target scale and optional DIS/RES join.
double DISIntegral(const DISKinematics&, const DISPoint*, std::size_t, int device);
struct DISRow { double w, log_q2_min, log_span, weight; };
struct QELCharm {
    double energy, mass, resonance_mass, delta_mass, mo2, scale;
    bool proton;
};
bool QELCharmIntegral(const QELCharm&,const GrvGrid&,double q2min,double q2max,double tolerance,
                      unsigned max_subintervals,int device,double& result);
struct CharmDIS {
    double mass2, valence_weight, sea_weight, strange_weight;
    int down_index; // down-valence slot in the proton PDF after isospin exchange
    bool slow_rescaling;
};
double CharmDISIntegral(const DISKinematics&, double rest_mass, const CharmDIS&,
                        const GrvGrid&, const DISRow*, std::size_t rows,
                        const double* nodes, const double* weights, int order, int device);
double BodekYangIntegral(const DISKinematics&, double rest_mass, const BodekYangDIS&,
                        const GrvGrid&, const DISRow*, std::size_t rows,
                        const double* nodes, const double* weights, int order, int device);
}
#endif
