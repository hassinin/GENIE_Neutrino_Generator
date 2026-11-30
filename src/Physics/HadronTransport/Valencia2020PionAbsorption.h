// Two-nucleon pion absorption for a tagged Valencia2020 primary in GENIE hN.
#ifndef GENIE_VALENCIA2020_PION_ABSORPTION_H
#define GENIE_VALENCIA2020_PION_ABSORPTION_H

#include "Framework/GHEP/GHepRecord.h"
#include "Framework/GHEP/GHepParticle.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/ParticleData/PDGCodes.h"
#include "Physics/NuclearState/NuclearModelI.h"
#include "Physics/HadronTransport/INukeException.h"
#include "Physics/HadronTransport/INukeHadroFates2018.h"
#include <cmath>

namespace genie {
namespace utils {
template<class HadronData, class TwoBodyKinematics>
void AbsorbValencia2020Pion(GHepRecord& event, GHepParticle& pion,
    int target1, int target2, int outgoing1, int outgoing2,
    HadronData& data, TwoBodyKinematics scatter, bool use_fermi, double fermi_scale,
    const NuclearModelI& nuclear_model, int& remnant_a, int& remnant_z, TLorentzVector& remnant_p4)
{
  const auto particles = PDGLibrary::Instance();
  Target target(event.TargetNucleus()->Pdg());
  auto incoming = [&](int pdg) {
    TVector3 momentum;
    if (use_fermi) {
      target.SetHitNucPdg(pdg);
      nuclear_model.GenerateNucleon(target);
      momentum = fermi_scale * nuclear_model.Momentum3();
    }
    const double mass = particles->Find(pdg)->Mass();
    return TLorentzVector(momentum, std::sqrt(momentum.Mag2() + mass*mass));
  };
  const auto first = incoming(target1);
  const auto pair = first + incoming(target2);
  const double cosine = data.IntBounce(&pion, target1, outgoing1, kIHNFtAbs);
  if (cosine < -1.) {
    pion.SetStatus(kIStStableFinalState);
    event.AddParticle(pion);
    return;
  }
  TLorentzVector p1, p2;
  if (!scatter(particles->Find(outgoing1)->Mass(), particles->Find(outgoing2)->Mass(),
               *pion.P4(), pair, p1, p2, cosine, remnant_p4, 0.)) {
    exceptions::INukeException error;
    error.SetReason("Pion absorption kinematics through TwoBodyKinematics failed");
    throw error;
  }
  // The absorbed pion transfers its charge to the outgoing pair. Remove only
  // the two sampled target nucleons, with their original charge and momentum.
  remnant_a -= 2;
  remnant_z -= (target1 == kPdgProton) + (target2 == kPdgProton);
  remnant_p4 -= pair;
  GHepParticle other(pion);
  other.SetPdgCode(outgoing2);
  other.SetMomentum(p2);
  other.SetStatus(kIStHadronInTheNucleus);
  pion.SetPdgCode(outgoing1);
  pion.SetMomentum(p1);
  pion.SetStatus(kIStHadronInTheNucleus);
  event.AddParticle(pion);
  event.AddParticle(other);
}
}
}
#endif
