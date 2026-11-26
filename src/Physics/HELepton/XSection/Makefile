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

PACKAGE           = Physics/HELepton/XSection
PACKAGE_ABBREV    = PhHELptnXS
DICTIONARY        = _ROOT_DICT_$(PACKAGE_ABBREV)
LIBNAME           = libG$(PACKAGE_ABBREV)
EXTRA_EXT_LIBS    =

all     : rootcint lib lib-link
install : install-inc install-lib

Born.o HEElectronGPU.o: PhotonBorn.h
HEElectronGPU.o HELeptonXSec.o: HELeptonXSec.h $(GENIE)/src/make/Make.config
ifeq ($(strip $(GOPT_ENABLE_GPU)),YES)
EXTRA_EXT_LIBS = $(GPUSPLINE_LIBS)
HEElectronGPU.o: GLRESPXSec.h HENuElPXSec.h PhotonCOHPXSec.h PhotonRESPXSec.h PhotonStrucFunc.h Born.h $(GENIE)/gpu_spline/include/gpu_spline/he_electron.h
endif

# Include standard package makefile targets
#
include $(GENIE)/src/make/Make.std-package-targets

FORCE:
