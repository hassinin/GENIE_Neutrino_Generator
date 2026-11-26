//____________________________________________________________________________
/*!

\class    genie::AlamSimoAtharVacasSKPXSec2014

\brief    Differential cross section model for single kaon production.

\ref      Weak Kaon Production off the Nucleon
          M. Rafi Alam, I. Ruiz Simo, M. Sajjad Athar and M.J. Vicente Vacas
          Physical Review D82 (2010) 033001; arXiv:1004.5484 [hep-ph]

\author   Chris Marshall and Martti Nirkko
          based on fortran code provided by M. Sajjad Athar

\created  2014-02-14

\cpright  Copyright (c) 2003-2026, The GENIE Collaboration
          For the full text of the license visit http://copyright.genie-mc.org          
*/
//____________________________________________________________________________

#ifndef _ALAM_SIMO_ATHAR_VACAS_SINGLE_KAON_PXSEC_2014_H_
#define _ALAM_SIMO_ATHAR_VACAS_SINGLE_KAON_PXSEC_2014_H_

#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Physics/Strange/XSection/SingleKaonPoint.h"

namespace genie {

class XSecIntegratorI;

class AlamSimoAtharVacasSKPXSec2014 : public XSecAlgorithmI {

public:
  AlamSimoAtharVacasSKPXSec2014();
  AlamSimoAtharVacasSKPXSec2014(string config);
  virtual ~AlamSimoAtharVacasSKPXSec2014();

  // XSecAlgorithmI interface implementation
  double XSec            (const Interaction * i, KinePhaseSpace_t k) const;
  double Integral        (const Interaction * i) const;
  bool   ValidProcess    (const Interaction * i) const;

  // Override the Algorithm::Configure methods to load configuration
  // data to private data members
  void Configure (const Registry & config);
  void Configure (string param_set);

private:

  void LoadConfig(void);

  const XSecIntegratorI * fXSecIntegrator;  ///< cross section integrator

  friend class AlamSimoAtharVacasSKXSec;
  bool PreparePoint(const Interaction&,SingleKaonPoint&) const;
  SingleKaonPoint fParameters{};

};

}       // genie namespace
#endif  // _ALAM_SIMO_ATHAR_VACAS_SINGLE_KAON_PXSEC_2014_H_
