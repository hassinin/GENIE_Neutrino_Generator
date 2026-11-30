#include "Physics/HadronTransport/ExternalMECTransport.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "Framework/GHEP/GHepRecord.h"
#include "Framework/GHEP/GHepParticle.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Messenger/Messenger.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/ParticleData/PDGUtils.h"

using namespace genie;

namespace {
bool SameMomentum(const TLorentzVector& a, const TLorentzVector& b)
{
  const auto d = a-b;
  return std::abs(d.E()) < 1.e-12 && d.P() < 1.e-12;
}

struct Product {
  GHepParticle* particle;
  double mass;
  TLorentzVector momentum;
};

// Transport codes generate a channel using their own target masses. Hold the
// outgoing species, internal directions and relative CM momenta fixed. The
// common momentum scale is uniquely determined above the channel threshold.
bool EmbedChannel(GHepRecord& record, const GHepParticle& original_remnant, int nprimaries)
{
  const auto target = record.TargetNucleus();
  const auto lepton = record.FinalStatePrimaryLepton();
  TLorentzVector available = *target->P4() + *record.Probe()->P4() - *lepton->P4();
  TLorentzVector generated;
  int baryons = 0, charge = 0, escaped = 0;
  double mass_sum = 0.;
  std::vector<Product> products;
  for (int i=0; i<record.GetEntriesFast(); ++i) {
    auto p = record.Particle(i);
    if (p == lepton) continue;
    if (p->Status() != kIStStableFinalState && p->Status() != kIStFinalStateNuclearRemnant) continue;
    const int code = p->Pdg();
    // An unidentified fragment cannot establish the proposed channel or its threshold.
    if (pdg::IsPseudoParticle(code)) return false;
    const auto species = PDGLibrary::Instance()->Find(code, false);
    if (!species || !std::isfinite(p->E()) || !std::isfinite(p->P4()->P()) || p->E() < 0.) return false;
    if (pdg::IsIon(code)) {
      baryons += p->A();
      charge += p->Z();
    } else {
      if (std::string(species->ParticleClass()) == "Baryon") baryons += code > 0 ? 1 : -1;
      charge += std::lround(species->Charge()/3.);
    }
    const auto mother = p->FirstMother() >= 0 ? record.Particle(p->FirstMother()) : nullptr;
    if (mother && mother->Status() == kIStHadronInTheNucleus && mother->RescatterCode() == 1 &&
        mother->Pdg() == code && SameMomentum(*p->P4(), *mother->P4())) {
      available -= *p->P4();
      ++escaped;
      continue;
    }
    products.push_back({p, species->Mass(), *p->P4()});
    mass_sum += species->Mass();
    generated += *p->P4();
  }

  if (baryons != target->A() || charge != target->Z() - std::lround(lepton->Charge()/3.)) return false;
  if (escaped == nprimaries && products.size() == 1 &&
      products.front().particle->Pdg() == original_remnant.Pdg() &&
      SameMomentum(generated, *original_remnant.P4())) {
    // No scattering. The incoming GENIE residual may already be off shell.
    return SameMomentum(available, generated);
  }
  if (products.empty() || available.E() <= 0. || available.M2() <= 0. ||
      generated.E() <= 0. || generated.M2() <= 0.) return false;
  const double mass = available.M();
  if (mass < mass_sum) return false;
  if (products.size() == 1) {
    if (std::abs(mass - mass_sum) > 1.e-12) return false;
    products.front().particle->SetMomentum(available);
    return true;
  }

  double sum_p = 0.;
  for (auto& product : products) {
    product.momentum.Boost(-generated.BoostVector());
    sum_p += product.momentum.P();
  }
  if (sum_p == 0. && mass > mass_sum) return false;
  double low = 0., high = sum_p > 0. ? mass/sum_p : 0.;
  for (int i=0; i<64; ++i) {
    const double scale = .5*(low+high);
    double energy = 0.;
    for (const auto& product : products)
      energy += std::hypot(product.mass, scale*product.momentum.P());
    if (energy < mass) low = scale;
    else high = scale;
  }
  const double scale = .5*(low+high);
  TLorentzVector sum;
  for (auto& product : products) {
    TLorentzVector p;
    p.SetVectM(scale*product.momentum.Vect(), product.mass);
    p.Boost(available.BoostVector());
    product.particle->SetMomentum(p);
    sum += p;
  }
  const auto delta = sum - available;
  return std::abs(delta.E()) < 1.e-9 && delta.P() < 1.e-9;
}
}

void genie::utils::TransportExternalMEC(GHepRecord* event, const char* model,
                                        const std::function<void(GHepRecord*)>& cascade)
{
  if (!event->Summary() || !event->Summary()->ExclTag().IsValencia2020()) {
    cascade(event);
    return;
  }
  const auto hit = event->HitNucleon();
  const int n = hit ? pdg::NucleonClusterSize(hit->Pdg()) : 0;
  const auto remnant = event->RemnantNucleus();
  if (!event->Summary()->ProcInfo().IsMEC() || !event->Summary()->ProcInfo().IsWeakCC() ||
      (n != 2 && n != 3) || event->Summary()->ExclTag().NNucleons() != n || !remnant) {
    cascade(event);
    return;
  }

  // Each attempt starts with the identical primary event. Never commit a
  // partial cascade or redraw the primary interaction to repair a closed channel.
  for (int trial=1; trial<=1000; ++trial) {
    GHepRecord candidate(*event);
    cascade(&candidate);
    if (EmbedChannel(candidate, *remnant, n)) {
      event->Copy(candidate);
      if (trial > 1) LOG("HadTransp", pINFO) << model << " accepted exclusive MEC cascade on trial " << trial;
      return;
    }
  }
  throw std::runtime_error(std::string(model) + " exhausted exclusive MEC transport retries at fixed primaries");
}
