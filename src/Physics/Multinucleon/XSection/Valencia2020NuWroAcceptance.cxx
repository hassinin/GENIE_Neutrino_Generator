// Marginalize the finite hadronic retry limit in NuWro mec_kind=6. This
// correction belongs in both the integrated rate and the lepton/channel draw.
#include "Physics/Multinucleon/XSection/Valencia2020NuWroAcceptance.h"
#include "Physics/Multinucleon/EventGen/Valencia2020NuWro.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGCodes.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include <gsl/gsl_qrng.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

namespace genie { namespace utils { namespace valencia2020 {
namespace {
constexpr int kQIntervals = 240;
constexpr double kQStep = .005, kEnergyStep = .00025;
constexpr int kSamples = 65536;
struct Trial {
  double energy, momentum2, parallel, backward_energy_cut;
};

struct ChannelKinematics {
  const NuWroDensity& density;
  const double proton_fraction, mp, mn;
  const bool three, first_proton, second_proton;
  const double m1, m2, mf, mb, rest, dm2;

  ChannelKinematics(int Z, int N, bool anti, int channel)
    : density(NuWroDensityFor(Z,N)), proton_fraction(double(Z)/(Z+N)),
      mp(PDGLibrary::Instance()->Find(kPdgProton)->Mass()),
      mn(PDGLibrary::Instance()->Find(kPdgNeutron)->Mass()), three(channel==3),
      first_proton(anti && channel!=0), second_proton(channel==0 || anti),
      m1(first_proton ? mp:mn), m2(second_proton ? mp:mn),
      mf(((channel!=1) != anti) ? mp:mn), mb(((channel!=2) != anti) ? mp:mn),
      rest(three ? mn+2.*mp : mf+mb), dm2(mb*mb-mf*mf) {}

  bool Sample(const double* u, Trial& trial) const {
    const double r=density.RadiusQuantile(u[0]);
    const double kfp=density.FermiMomentum(kPdgProton,r), kfn=density.FermiMomentum(kPdgNeutron,r);
    const double kf=three ? (u[7]<proton_fraction ? kfp:kfn) : (first_proton ? kfp:kfn);
    double p1=kf*std::cbrt(u[1]);
    double p2=(three ? kf : (second_proton ? kfp:kfn))*std::cbrt(u[2]);
    if (!three && p1>.246 && p2>.246) return false; // inner redraw does not count as a trial
    if (p1<p2) std::swap(p1,p2);
    double p2sum=std::max(0.,p1*p1+p2*p2+2.*p1*p2*(2.*u[3]-1.));
    const double mbar=.5*(mp+mn);
    const double tf=std::hypot(mbar,kf)-mbar;
    double energy;
    if (three) {
      const double p3=kf*std::cbrt(u[4]);
      energy=std::hypot(mp,p1)+std::hypot(mp,p2)+std::hypot(mp,p3);
      p2sum=std::max(0.,p2sum+p3*p3+2.*std::sqrt(p2sum)*p3*(2.*u[5]-1.));
    } else {
      energy=std::min(std::hypot(m1,p1)+std::hypot(m2,p2),m1+m2+2.*tf+.007);
    }
    trial={energy,p2sum,std::sqrt(p2sum)*(2.*u[6]-1.),mb+tf};
    return true;
  }
  double MinimumEnergy(const Trial& trial, double q) const {
    const double momentum2=std::max(0.,q*q+trial.momentum2+2.*q*trial.parallel);
    const double minimum=std::sqrt(rest*rest+momentum2);
    double energy=minimum;
    if (!three) {
      // At threshold the backward daughter's lab energy at cos(theta*)=0
      // is S/2 [1+(mb^2-mf^2)/(S^2-P^2)]. Solve for its Fermi cut.
      for (int n=0; n<3; ++n)
        energy=std::max(minimum,2.*trial.backward_energy_cut/(1.+dm2/(energy*energy-momentum2)));
    }
    return energy;
  }
};

struct RetryTable {
  std::array<std::vector<float>,kQIntervals+1> lost;

  RetryTable(int Z, int N, bool anti, int channel) {
    const ChannelKinematics kinematics(Z,N,anti,channel);
    std::unique_ptr<gsl_qrng,decltype(&gsl_qrng_free)> seq(gsl_qrng_alloc(gsl_qrng_sobol,8),gsl_qrng_free);
    std::vector<Trial> trials;
    trials.reserve(kSamples);
    for (int i=0; i<kSamples; ++i) {
      double u[8];
      gsl_qrng_get(seq.get(),u);
      Trial trial;
      if (kinematics.Sample(u,trial)) trials.push_back(trial);
    }

    // Each trial is allowed above a threshold in q0. Histogram those
    // thresholds once, then interpolate the resulting loss in (q0,|q|).
    // NuWro zeroes the weight even if proposal number 50 succeeds.
    for (int iq=0; iq<=kQIntervals; ++iq) {
      const double q=iq*kQStep;
      std::vector<unsigned> entries(4801);
      for (const auto& trial : trials) {
        const double energy=kinematics.MinimumEnergy(trial,q);
        const int bin=std::max(0,int(std::ceil((energy-trial.energy)/kEnergyStep)));
        if (bin<int(entries.size())) ++entries[bin];
      }
      unsigned passes=0;
      for (unsigned n:entries) {
        passes+=n;
        const double loss=std::pow(1.-double(passes)/trials.size(),49);
        lost[iq].push_back(loss>1.e-14 ? loss : 0.);
        if (loss<=1.e-14) break;
      }
    }
  }

  double Loss(double q0, int iq, double mix) const {
    const double slot=q0/kEnergyStep;
    const unsigned i=unsigned(slot);
    const auto at=[&](int row) {
      const auto& v=lost[row];
      if (i>=v.size()) return 0.;
      const double next=i+1<v.size() ? v[i+1]:0.;
      return v[i]+(slot-i)*(next-v[i]);
    };
    const double a=at(iq);
    return a+mix*(at(iq+1)-a);
  }
};
} // namespace

bool NuWroPassesTrials(const Target& target, bool anti, int channel, double q0,
                       double q, unsigned attempts, TRandom& rng)
{
  ChannelKinematics kinematics(target.Z(),target.N(),anti,channel);
  Trial trial;
  for (unsigned i=0; i<attempts; ++i) {
    double u[8];
    do { rng.RndmArray(8,u); } while (!kinematics.Sample(u,trial));
    const double energy=trial.energy+q0;
    const double w2=energy*energy-(q*q+trial.momentum2+2.*q*trial.parallel);
    if (w2>kinematics.rest*kinematics.rest && (kinematics.three ||
        .5*energy*(1.+kinematics.dm2/w2)>trial.backward_energy_cut)) return true;
  }
  return false;
}

std::array<double,4> NuWroRetryLoss(const Interaction& interaction)
{
  const auto& init=interaction.InitState();
  const auto& target=init.Tgt();
  const double E=init.ProbeE(kRfLab), T=interaction.Kine().GetKV(kKVTl);
  const double ml=interaction.FSPrimLepton()->Mass();
  const double q0=E-ml-T;
  if (q0<=0. || T<0.) return {{1.,1.,1.,1.}};
  const double p=std::sqrt(T*(T+2.*ml)), c=interaction.Kine().GetKV(kKVctl);
  const double q=std::sqrt(std::max(0.,E*E+p*p-2.*E*p*c));
  const double slot=std::min(double(kQIntervals),q/kQStep);
  const int iq=std::min(int(slot),kQIntervals-1);
  const bool anti=init.ProbePdg()<0;
  static thread_local std::map<std::tuple<int,int,bool,int>,RetryTable> cache;
  std::array<double,4> loss;
  for (int ch=0; ch<4; ++ch) {
    const auto key=std::make_tuple(target.Z(),target.N(),anti && ch!=3,ch);
    auto it=cache.find(key);
    if (it==cache.end())
      it=cache.emplace(std::piecewise_construct,std::forward_as_tuple(key),
                       std::forward_as_tuple(target.Z(),target.N(),anti,ch)).first;
    loss[ch]=it->second.Loss(q0,iq,slot-iq);
  }
  return loss;
}
}}}
