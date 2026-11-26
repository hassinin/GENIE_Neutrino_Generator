#ifndef GPU_SPLINE_LEPTONIC_INTEGRAL_H
#define GPU_SPLINE_LEPTONIC_INTEGRAL_H
namespace gpu_spline {
// The independent variable is the model's lepton energy fraction for electron
// scattering and Q2 for coherent elastic scattering.
enum class LeptonicProcess { Quadratic, Bardin, CoherentElastic };
struct LeptonicModel {
    LeptonicProcess process{};
    double scale=1., polynomial[3]{};
    double re=0., r=0., alpha_over_pi=0., bardin[6][6]{};
    double energy=0., mass=0., moments[3]{};
};
struct InverseBetaDecay {
    double energy, proton_mass, neutron_mass, electron_mass, pion_mass2;
    double alpha, normalization, axial_zero, ma2, mv2, magnetic_difference, epsilon;
    bool proton;
};
bool InverseBetaIntegral(const InverseBetaDecay&, double lo, double hi, double tolerance,
                        unsigned budget, int device, double& result);
// False requests GENIE's configured integration method for this energy.
bool LeptonicIntegral(const LeptonicModel&, double lo, double hi, double tolerance,
                      unsigned max_evaluations, int device, double& result);
}
#endif
