#ifndef GPU_SPLINE_ELASTIC_NUCLEON_H
#define GPU_SPLINE_ELASTIC_NUCLEON_H
#include "gpu_spline/qel_integrand.h"
#include "gpu_spline/spline_types.h"
namespace gpu_spline {
struct ElasticNucleon {
    QelParameters form_factors{};
    double energy, mass, suppression_mass, kfi, kff, scale;
    double ge0, gm0, ga0, mv2, ma2;
    const IntervalCoeffs* deuterium;
    int intervals;
    double d2_min, d2_max;
    bool electromagnetic, proton, antineutrino;
};
struct Hyperon {
    QelParameters form_factors{};
    double energy,mass,hyperon_mass,lepton_mass2,axial_weight,vector_weight,scale;
    bool combine_neutron, antineutrino;
};
bool HyperonIntegral(const Hyperon&,double q2min,double q2max,double tolerance,
                     unsigned max_evaluations,int device,double& result);
bool ElasticNucleonIntegral(const ElasticNucleon&, double q2min, double q2max, double tolerance,
                           unsigned max_evaluations, int device, double& result);
}
#endif
