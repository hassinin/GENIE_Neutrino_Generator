#ifndef GENIE_VALENCIA2020_NUWRO_ACCEPTANCE_H
#define GENIE_VALENCIA2020_NUWRO_ACCEPTANCE_H

#include <array>
class TRandom;

namespace genie {
class Interaction;
class Target;
namespace utils { namespace valencia2020 {

// Probability of exhausting the 49 usable incoming configurations in NuWro
// ca4d1d9, for the same-charge, np, pn and three-body channels, respectively.
std::array<double,4> NuWroRetryLoss(const Interaction& interaction);
// Draw incoming configurations for event generation at fixed transfer in GeV.
bool NuWroPassesTrials(const Target& target, bool anti, int channel, double q0,
                       double q, unsigned attempts, TRandom& rng);

}}}
#endif
