#ifndef GPU_SPLINE_HE_ELECTRON_H
#define GPU_SPLINE_HE_ELECTRON_H
#include <functional>
namespace genie { struct PhotonBorn; }
namespace gpu_spline {
struct ComplexCoupling { double re, im; };
struct HEElectron {
    double energy, electron_mass, final_mass2, real_alpha, scale, min_hadron_mass2;
    ComplexCoupling w_mass2,z_mass2,w[2],z[2];
    bool resonance;
};
struct IncoherentPhoton {
    HEElectron born;
    double s, nucleon_mass2, xmin;
};
bool IncoherentPhotonIntegral(const IncoherentPhoton&,const std::function<double(double)>& structure_function,
                              double tolerance,unsigned budget,int device,double& result);
struct CoherentPhoton {
    double energy, target_mass, lepton_mass, w_mass, diffuseness, radius, scale;
};
bool CoherentPhotonIntegral(const CoherentPhoton&,const genie::PhotonBorn&,double tolerance,
                            unsigned budget,int device,double& result);
bool HEElectronIntegral(const HEElectron&,double tolerance,unsigned budget,int device,double& result);
}
#endif
