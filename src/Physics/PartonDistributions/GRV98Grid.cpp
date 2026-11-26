#include "Physics/PartonDistributions/GRV98LO.h"
#include "Framework/Conventions/GBuild.h"
#ifdef __GENIE_GPU_ENABLED__
#include "gpu_spline/grv98.h"
#include "Framework/Messenger/Messenger.h"
#include <algorithm>
#include <cmath>
#include <mutex>

const gpu_spline::GrvGrid* genie::GRV98LO::GpuGrid() const
{
  static std::mutex cache_mutex;
  std::lock_guard<std::mutex> lock(cache_mutex);
  if (!fInitialized || fGpuGridAttempted) return fGpuGrid.get();
  fGpuGridAttempted=true;
  auto grid = std::make_shared<gpu_spline::GrvGrid>();
  static_assert(kNXbj == gpu_spline::GrvGrid::NX && kNQ2 == gpu_spline::GrvGrid::NQ,"GRV98 grid dimensions");
  std::copy_n(fGridLogXbj,kNXbj,grid->log_x);
  std::copy_n(fGridLogQ2,kNQ2,grid->log_q);
  const Interpolator2D* tables[] = {fXUVF.get(),fXDVF.get(),fXDEF.get(),fXUDF.get(),fXSF.get()};
  // ROOT's Delaunay interpolator need not return the data value exactly
  // on the convex hull. Use the original GRV knots for all four corners.
  for (int q=0; q<kNQ2; ++q) for (int ix=0; ix<kNXbj-1; ++ix) {
    const double x=fGridXbj[ix], rem=1-x, root=std::sqrt(x), sea=std::pow(x,-0.2);
    const double divisors[] = {std::pow(rem,3)*root, std::pow(rem,4)*root,
                               std::pow(rem,7)*root, std::pow(rem,7)*sea, std::pow(rem,7)*sea};
    for (int f=0; f<grid->NF; ++f) grid->field[q][ix][f]=fParton[f][q][ix]/divisors[f];
  }
  // Sample strictly inside a triangle. On a shared edge, older versions of
  // ROOT may shift x slightly to recover a missing triangle.
  const double u=0.31, v=0.43;
  for (int q=0; q<kNQ2-1; ++q) for (int x=0; x<kNXbj-1; ++x) {
    const double lx = grid->log_x[x]+u*(grid->log_x[x+1]-grid->log_x[x]);
    const double lq = grid->log_q[q]+v*(grid->log_q[q+1]-grid->log_q[q]);
    for (int f=0; f<grid->NF; ++f) {
      const double sample = tables[f]->Eval(lx,lq);
      const double a=grid->field[q][x][f], b=grid->field[q][x+1][f];
      const double c=grid->field[q+1][x][f], d=grid->field[q+1][x+1][f];
      const double plane = a+(b-a)*u+(c-a)*v, cross = a-b-c+d;
      const double values[] = {plane,plane+cross*u*v,plane+cross*std::min(u,v)};
      int best=0;
      for (int k=1; k<3; ++k)
        if (std::abs(values[k]-sample)<std::abs(values[best]-sample)) best=k;
      if (!std::isfinite(sample) || std::abs(values[best]-sample)>
          1.e-10*std::max({1.,std::abs(a),std::abs(b),std::abs(c),std::abs(d)})) {
        LOG("GRV98LO",pWARN) << "Native interpolation is unavailable on the GPU for this grid";
        return nullptr;
      }
      grid->diagonal[q][x][f]=best-1;
    }
  }
  fGpuGrid=grid;
  return fGpuGrid.get();
}
#else
const gpu_spline::GrvGrid* genie::GRV98LO::GpuGrid() const { return nullptr; }
#endif
