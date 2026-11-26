#
# Makefile for GENIE Neutrino Generator
#
# Costas Andreopoulos <c.andreopoulos \at cern.ch>
#

SHELL    = /bin/sh
NAME     = all
MAKEFILE = Makefile

# Include machine specific flags and locations (inc. files & libs)
#
include $(GENIE)/src/make/Make.include

PACKAGE           = Physics/Resonance/XSection
PACKAGE_ABBREV    = PhResXS
DICTIONARY        = _ROOT_DICT_$(PACKAGE_ABBREV)
LIBNAME           = libG$(PACKAGE_ABBREV)
EXTRA_EXT_LIBS    = $(GPUSPLINE_LIBS)

all     : rootcint lib lib-link
install : install-inc install-lib

BergerSehgalDelta.o ReinSehgalRESXSecWithCacheFast.o ReinSehgalRESXSec.o ReinSehgalRESXSecWithCache.o: $(GENIE)/src/make/Make.config $(GENIE)/src/Physics/Resonance/XSection/BergerSehgalDelta.h
ifeq ($(strip $(GOPT_ENABLE_GPU)),YES)
EXTRA_EXT_LIBS += $(GSL_LIBRARIES)
ReinSehgalRESXSecWithCacheFast.o: $(GENIE)/gpu_spline/include/gpu_spline/gpu_status.h $(GENIE)/gpu_spline/include/gpu_spline/gpu_hadron_tensor.h
BergerSehgalDelta.o ReinSehgalRESXSecWithCacheFast.o ReinSehgalRESXSec.o ReinSehgalRESXSecWithCache.o: $(GENIE)/gpu_spline/include/gpu_spline/delta1232.h $(GENIE)/gpu_spline/include/gpu_spline/resonance.h
endif

# Include standard package makefile targets
#
include $(GENIE)/src/make/Make.std-package-targets

FORCE:
