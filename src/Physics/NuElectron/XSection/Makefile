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

PACKAGE           = Physics/NuElectron/XSection
PACKAGE_ABBREV    = PhNuElXS
DICTIONARY        = _ROOT_DICT_$(PACKAGE_ABBREV)
LIBNAME           = libG$(PACKAGE_ABBREV)
EXTRA_EXT_LIBS    =

all     : rootcint lib lib-link
install : install-inc install-lib

IMDXSec.o NuElectronXSec.o ElectronIntegralGPU.o: ElectronIntegralGPU.h $(GENIE)/src/make/Make.config
ifeq ($(strip $(GOPT_ENABLE_GPU)),YES)
EXTRA_EXT_LIBS += $(GPUSPLINE_LIBS)
ElectronIntegralGPU.o: NuElectronPXSec.h BardinIMDRadCorPXSec.h $(GENIE)/gpu_spline/include/gpu_spline/leptonic_integral.h
endif

# Include standard package makefile targets
#
include $(GENIE)/src/make/Make.std-package-targets

FORCE:
