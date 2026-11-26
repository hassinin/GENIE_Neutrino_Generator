#ifndef GPU_SPLINE_SINGLE_KAON_H
#define GPU_SPLINE_SINGLE_KAON_H
namespace genie { struct SingleKaonPoint; }
namespace gpu_spline {
bool SingleKaonIntegral(const genie::SingleKaonPoint&,double lab_energy,double max_kinetic,
                        double tolerance,int budget,int device,double& result);
}
#endif
