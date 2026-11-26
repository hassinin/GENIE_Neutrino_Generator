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

PACKAGE           = Physics/Charm/XSection
PACKAGE_ABBREV    = PhChmXS
DICTIONARY        = _ROOT_DICT_$(PACKAGE_ABBREV)
LIBNAME           = libG$(PACKAGE_ABBREV)
EXTRA_EXT_LIBS    =

all     : rootcint lib lib-link
install : install-inc install-lib

KovalenkoQELCharmPXSec.o KovalenkoIntegralGPU.o: KovalenkoQELCharmPXSec.h $(GENIE)/src/make/Make.config
ifeq ($(strip $(GOPT_ENABLE_GPU)),YES)
EXTRA_EXT_LIBS = $(GPUSPLINE_LIBS) -L$(GENIE_LIB_PATH) -lGPhPDF
KovalenkoIntegralGPU.o: $(GENIE)/gpu_spline/include/gpu_spline/dis.h $(GENIE)/src/Physics/PartonDistributions/GRV98LO.h
endif

# Include standard package makefile targets
#
include $(GENIE)/src/make/Make.std-package-targets

FORCE:
