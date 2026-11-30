// Embed an external cascade's exclusive nucleon-knockout channel in GHEP.
#ifndef GENIE_EXTERNAL_MEC_TRANSPORT_H
#define GENIE_EXTERNAL_MEC_TRANSPORT_H

#include <functional>

namespace genie {
class GHepRecord;
namespace utils {
void TransportExternalMEC(GHepRecord* event, const char* model,
                          const std::function<void(GHepRecord*)>& cascade);
}
}
#endif
