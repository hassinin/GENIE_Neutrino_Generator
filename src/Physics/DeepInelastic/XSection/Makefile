#
# Makefile for GENIE Neutrino Generator
#
# Costas Andreopoulos <c.andreopoulos \at cern.ch>
#

SHELL = /bin/sh
NAME = all
MAKEFILE = Makefile

# Include machine specific flags and locations (inc. files & libs)
#
include $(GENIE)/src/make/Make.include

PACKAGE           = Physics/DeepInelastic/XSection
PACKAGE_ABBREV    = PhDISXS
DICTIONARY        = _ROOT_DICT_$(PACKAGE_ABBREV)
LIBNAME           = libG$(PACKAGE_ABBREV)
EXTRA_EXT_LIBS    =

all     : rootcint lib lib-link
install : install-inc install-lib

DISXSec.o DISIntegralGPU.o: DISXSec.h $(GENIE)/src/make/Make.config
ifeq ($(strip $(GOPT_ENABLE_GPU)),YES)
EXTRA_EXT_LIBS = $(GPUSPLINE_LIBS) $(GSL_LIBRARIES) -L$(GENIE_LIB_PATH) -lGPhDISNucl -lGPhPDF -lGPhChmXS
DISIntegralGPU.o: $(GENIE)/src/Physics/Charm/XSection/AivazisCharmPXSecLO.h $(GENIE)/src/Physics/Charm/XSection/SlowRsclCharmDISPXSecLO.h
DISIntegralGPU.o: $(GENIE)/src/Physics/Charm/XSection/BYCharmXSec.h
DISXSec.o: $(GENIE)/gpu_spline/include/gpu_spline/gpu_hadron_tensor.h
DISIntegralGPU.o: $(GENIE)/src/Framework/Utils/CacheBranchFx.h
DISIntegralGPU.o: QPMDISPXSec.h KNOTunedQPMDISPXSec.h BY00StrucFunc.h BYPDF.h   $(GENIE)/gpu_spline/include/gpu_spline/dis.h $(GENIE)/gpu_spline/include/gpu_spline/grv98.h   $(GENIE)/src/Physics/PartonDistributions/GRV98LO.h
endif

# Include standard package makefile targets
#
include $(GENIE)/src/make/Make.std-package-targets

FORCE:
