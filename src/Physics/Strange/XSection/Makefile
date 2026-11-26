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

PACKAGE           = Physics/Strange/XSection
PACKAGE_ABBREV    = PhStrXS
DICTIONARY        = _ROOT_DICT_$(PACKAGE_ABBREV)
LIBNAME           = libG$(PACKAGE_ABBREV)
EXTRA_EXT_LIBS    =

all     : rootcint lib lib-link
install : install-inc install-lib

PaisQELLambdaPXSec.o PaisIntegralGPU.o: PaisQELLambdaPXSec.h $(GENIE)/src/make/Make.config
AlamSimoAtharVacasSKPXSec2014.o: SingleKaonPoint.h SingleKaonMatrix.icc AlamSimoAtharVacasSKPXSec2014.h
AlamSimoAtharVacasSKXSec.o: AlamSimoAtharVacasSKPXSec2014.h SingleKaonPoint.h $(GENIE)/src/make/Make.config
ifeq ($(strip $(GOPT_ENABLE_GPU)),YES)
EXTRA_EXT_LIBS = $(GPUSPLINE_LIBS) -L$(GENIE_LIB_PATH) -lGPhQELXS
PaisIntegralGPU.o: $(GENIE)/gpu_spline/include/gpu_spline/qel_integrand.h $(GENIE)/gpu_spline/include/gpu_spline/elastic_nucleon.h $(GENIE)/src/Physics/QuasiElastic/XSection/QELGpuUtils.h
AlamSimoAtharVacasSKXSec.o: $(GENIE)/gpu_spline/include/gpu_spline/single_kaon.h
endif

# Include standard package makefile targets
#
include $(GENIE)/src/make/Make.std-package-targets

FORCE:
