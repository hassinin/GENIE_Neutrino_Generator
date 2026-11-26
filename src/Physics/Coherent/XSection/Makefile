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

PACKAGE           = Physics/Coherent/XSection
PACKAGE_ABBREV    = PhCohXS
DICTIONARY        = _ROOT_DICT_$(PACKAGE_ABBREV)
LIBNAME           = libG$(PACKAGE_ABBREV)

all     : rootcint lib lib-link
install : install-inc install-lib

BergerSehgalCOHPiPXSec2015.o CoherentPionGPU.o: CoherentPionIntegral.h BergerSehgalCOHPiPXSec2015.h
CEvNSXSec.o: PattonCEvNSPXSec.h $(GENIE)/src/make/Make.config
CoherentPionGPU.o COHXSec.o: COHXSec.h $(GENIE)/src/make/Make.config
ifeq ($(strip $(GOPT_ENABLE_GPU)),YES)
EXTRA_EXT_LIBS = $(GPUSPLINE_LIBS) $(GSL_LIBRARIES)
CEvNSXSec.o: $(GENIE)/gpu_spline/include/gpu_spline/leptonic_integral.h
CoherentPionGPU.o: ReinSehgalCOHPiPXSec.h BergerSehgalFMCOHPiPXSec2015.h $(GENIE)/gpu_spline/include/gpu_spline/coherent_pion.h
endif

# Include standard package makefile targets
#
include $(GENIE)/src/make/Make.std-package-targets


FORCE:
