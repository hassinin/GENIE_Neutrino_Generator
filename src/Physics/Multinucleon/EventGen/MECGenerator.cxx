//____________________________________________________________________________
/*
 Copyright (c) 2003-2026, The GENIE Collaboration
 For the full text of the license visit http://copyright.genie-mc.org

 Costas Andreopoulos <c.andreopoulos \at cern.ch>
 University of Liverpool

 Steve Dytman <dytman+ \at pitt.edu>
 Pittsburgh University
*/
//____________________________________________________________________________

#include <TMath.h>
#include <memory>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <sstream>
#include <cstdlib>
#include <stdexcept>
#include "Physics/Multinucleon/EventGen/Valencia2020Kinematics.h"
#include "Physics/Multinucleon/EventGen/Valencia2020NuWro.h"
#include "Physics/Multinucleon/XSection/Valencia2020NuWroAcceptance.h"
#include "Math/Minimizer.h"
#include "Math/Factory.h"

#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/EventGen/EVGThreadException.h"
#include "Framework/EventGen/RunningThreadInfo.h"
#include "Framework/EventGen/EventGeneratorI.h"
#include "Framework/GHEP/GHepStatus.h"
#include "Framework/GHEP/GHepFlags.h"
#include "Framework/GHEP/GHepParticle.h"
#include "Framework/GHEP/GHepRecord.h"
#include "Framework/Messenger/Messenger.h"
#include "Physics/Common/PrimaryLeptonUtils.h"
#include "Physics/Common/VertexGenerator.h"
#include "Physics/Multinucleon/EventGen/MECGenerator.h"
#include "Physics/Multinucleon/XSection/MECUtils.h"
#include "Physics/Multinucleon/XSection/SuSAv2MECPXSec.h"
#include "Physics/Multinucleon/XSection/MartiniEricsonChanfrayMarteauMECPXSec2024.h"
#include "Physics/Multinucleon/XSection/Valencia2020MECPXSec.h"

#include "Physics/NuclearState/NuclearModelI.h"
#include "Physics/HadronTensors/HadronTensorI.h"
#include "Framework/Numerical/RandomGen.h"
#include "Framework/ParticleData/PDGCodes.h"
#include "Framework/ParticleData/PDGUtils.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/KineUtils.h"
#include "Framework/Utils/PrintUtils.h"

using namespace genie;
using namespace genie::utils;
using namespace genie::constants;
using namespace genie::controls;

//___________________________________________________________________________
MECGenerator::MECGenerator() :
EventRecordVisitorI("genie::MECGenerator")
{

}
//___________________________________________________________________________
MECGenerator::MECGenerator(string config) :
EventRecordVisitorI("genie::MECGenerator", config)
{

}
//___________________________________________________________________________
MECGenerator::~MECGenerator()
{
  this->PrintValencia2020Summary();
}
//___________________________________________________________________________
void MECGenerator::PrintValencia2020Summary(void) const
{
  // Unconditional (not subject to message thresholds): the user must see
  // how many Valencia2020 events were discarded or used a fallback.
  if (fValenciaGenerated + fValenciaSkipped > 0) {
    std::cerr << "\n[Valencia2020 summary] hadronized=" << fValenciaGenerated
      << " skipped=" << fValenciaSkipped << " (hadronic exhaustion " << fValenciaSkippedHadronic
      << ", lepton stage " << fValenciaSkipped-fValenciaSkippedHadronic << ")";
    if (fValenciaNuWroChargeAndEnergy)
      std::cerr << " charge_and_energy=NuWro";
    if (fValenciaRemovalIgnored)
      std::cerr << " removal_energy=ignored("
        << (fValenciaNuWroChargeAndEnergy ? "NuWroChargeAndEnergy" : "NuWroCompatible") << ")";
    else if (fValenciaRemovalEnergy)
      std::cerr << " removal_energy_charged=" << fValenciaRemovalCharged
        << " removal_energy_fallbacks=" << fValenciaRemovalFallbacks;
    else
      std::cerr << " removal_energy=off";
    if (fValenciaNuWro3p3h)
      std::cerr << " nuwro_3p3h_pauli_flag=" << fValenciaNuWro3p3hPauli << "/" << fValenciaNuWro3p3h;
    std::cerr << " envelope_raises=" << fValenciaEnvelopeRaises
      << " dense_envelope_fallbacks=" << fValenciaDenseFallbacks
      << " envelope_inflation=" << fValenciaEnvelopeInflation << "\n"
      << "[Valencia2020 summary] Skipped events were regenerated from scratch (process"
         " reselected), so the skipped fraction is the MEC rate deficit; fallbacks keep"
         " the event but do not charge removal energy.\n";
  }
}
//___________________________________________________________________________
void MECGenerator::ProcessEventRecord(GHepRecord * event) const
{
  //-- Access cross section algorithm for running thread
  RunningThreadInfo * rtinfo = RunningThreadInfo::Instance();
  const EventGeneratorI * evg = rtinfo->RunningThread();
  fXSecModel = evg->CrossSectionAlg();
  if (fXSecModel->Id().Name() == "genie::EmpiricalMECPXSec2015") {
      this -> AddTargetRemnant      (event); /// shortly, this will be handled by the InitialStateAppender module
      this -> GenerateFermiMomentum(event);
      this -> SelectEmpiricalKinematics(event);
      // TODO: test removing `AddFinalStateLepton` and replacing it with
      //    PrimaryLeptonGenerator::ProcessEventRecord(evrec);
      this -> AddFinalStateLepton(event);
      // TODO: maybe put `RecoilNucleonCluster` in a `MECHadronicSystemGenerator` class,
      // name it `GenerateEmpiricalDiNucleonCluster` or something...
      this -> RecoilNucleonCluster(event);
      // TODO: `DecayNucleonCluster` should probably be in `MECHadronicSystemGenerator`,
      // if we make that...
      this -> DecayNucleonCluster(event);
  } else if (fXSecModel->Id().Name() == "genie::NievesSimoVacasMECPXSec2016") {
      this -> SelectNSVLeptonKinematics(event);
      this -> AddTargetRemnant(event);
      this -> GenerateNSVInitialHadrons(event);
      // Note: this method in `MECTensor/MECTensorGenerator.cxx` appeared to be a straight
      // copy of an earlier version of the `DecayNucleonCluster` method here - but, watch
      // for this...
      this -> DecayNucleonCluster(event);
  }  else if (fXSecModel->Id().Name() == "genie::SuSAv2MECPXSec") {
      this -> SelectSuSALeptonKinematics(event);
      this -> AddTargetRemnant(event);
      this -> GenerateNSVInitialHadrons(event);
      // Note: this method in `MECTensor/MECTensorGenerator.cxx` appeared to be a straight
      // copy of an earlier version of the `DecayNucleonCluster` method here - but, watch
      // for this...
      this -> DecayNucleonCluster(event);
  }
  else if (fXSecModel->Id().Name() == "genie::MartiniEricsonChanfrayMarteauMECPXSec2024") {
      this -> SelectMartiniLeptonKinematics(event);
      this -> AddTargetRemnant(event);
      this -> GenerateNSVInitialHadrons(event);
      // Note: this method in `MECTensor/MECTensorGenerator.cxx` appeared to be a straight
      // copy of an earlier version of the `DecayNucleonCluster` method here - but, watch
      // for this...
      this -> DecayNucleonCluster(event);
  } else if (fXSecModel->Id().Name() == "genie::Valencia2020MECPXSec") {
      if (!fValenciaVertexGenerator) LoadValencia2020Config();
      const Valencia2020Selection selection = this->SelectValencia2020LeptonKinematics(event);
      this->GenerateValencia2020Hadrons(event, selection);
      event->Summary()->ExclTagPtr()->SetValencia2020();
  }
  else {
      LOG("MECGenerator",pFATAL) <<
          "ProcessEventRecord >> Cannot calculate kinematics for " <<
          fXSecModel->Id().Name();
  }


}
//___________________________________________________________________________
void MECGenerator::AddTargetRemnant(GHepRecord * event) const
{
// Add the remnant nucleus (= initial nucleus - nucleon cluster) in the
// event record.

  GHepParticle * target  = event->TargetNucleus();
  GHepParticle * cluster = event->HitNucleon();

  int Z = target->Z();
  int A = target->A();

  if(cluster->Pdg() == kPdgClusterNN) { A-=2; ;     }
  if(cluster->Pdg() == kPdgClusterNP) { A-=2; Z-=1; }
  if(cluster->Pdg() == kPdgClusterPP) { A-=2; Z-=2; }

  int ipdgc = pdg::IonPdgCode(A, Z);

  const TLorentzVector & p4cluster = *(cluster->P4());
  const TLorentzVector & p4tgt     = *(target ->P4());

  const TLorentzVector p4 = p4tgt - p4cluster;
  const TLorentzVector v4(0.,0.,0., 0.);

  int momidx = event->TargetNucleusPosition();

  /*
  if( A == 2 && Z == 2){
    // residual nucleus was just two protons, not a nucleus we know.
    // this might not conserve energy...
    event->AddParticle(kPdgProton,kIStStableFinalState, momidx,-1,-1,-1, p4,v4);
    // v4,v4 because I'm lazy, give the four momentum to one of the protons, not the other
    event->AddParticle(kPdgProton,kIStStableFinalState, momidx,-1,-1,-1, v4,v4);
  } else if ( A == 2 && Z == 0){
    // residual nucleus was just two neutrons, not a nucleus we know.
    // this might not conserve energy...
    event->AddParticle(kPdgNeutron,kIStStableFinalState, momidx,-1,-1,-1, p4,v4);
    // v4,v4 because I'm lazy, give the four momentum to one of the protons, not the other
    event->AddParticle(kPdgNeutron,kIStStableFinalState, momidx,-1,-1,-1, v4,v4);
  } else {
    // regular nucleus, including deuterium
    event->AddParticle(ipdgc,kIStStableFinalState, momidx,-1,-1,-1, p4,v4);
  }
  */

  event->AddParticle(ipdgc,kIStStableFinalState, momidx,-1,-1,-1, p4,v4);

}
//___________________________________________________________________________
void MECGenerator::GenerateFermiMomentum(GHepRecord * event) const
{
// Generate the initial state di-nucleon cluster 4-momentum.
// Draw Fermi momenta for each of the two nucleons.
// Sum the two Fermi momenta to calculate the di-nucleon momentum.
// For simplicity, keep the di-nucleon cluster on the mass shell.
//
  GHepParticle * target_nucleus = event->TargetNucleus();
  assert(target_nucleus);
  GHepParticle * nucleon_cluster = event->HitNucleon();
  assert(nucleon_cluster);
  GHepParticle * remnant_nucleus = event->RemnantNucleus();
  assert(remnant_nucleus);

  // generate a Fermi momentum for each nucleon

  Target tgt(target_nucleus->Pdg());
  PDGCodeList pdgv = this->NucleonClusterConstituents(nucleon_cluster->Pdg());
  assert(pdgv.size()==2);
  tgt.SetHitNucPdg(pdgv[0]);
  fNuclModel->GenerateNucleon(tgt);
  TVector3 p3a = fNuclModel->Momentum3();
  tgt.SetHitNucPdg(pdgv[1]);
  fNuclModel->GenerateNucleon(tgt);
  TVector3 p3b = fNuclModel->Momentum3();

  LOG("FermiMover", pINFO)
     << "1st nucleon (code = " << pdgv[0] << ") generated momentum: ("
     << p3a.Px() << ", " << p3a.Py() << ", " << p3a.Pz() << "), "
     << "|p| = " << p3a.Mag();
  LOG("FermiMover", pINFO)
     << "2nd nucleon (code = " << pdgv[1] << ") generated momentum: ("
     << p3b.Px() << ", " << p3b.Py() << ", " << p3b.Pz() << "), "
     << "|p| = " << p3b.Mag();

  // calcute nucleon cluster momentum

  TVector3 p3 = p3a + p3b;

  LOG("FermiMover", pINFO)
     << "di-nucleon cluster momentum: ("
     << p3.Px() << ", " << p3.Py() << ", " << p3.Pz() << "), "
     << "|p| = " << p3.Mag();

  // target (initial) nucleus and nucleon cluster mass

  double Mi  = PDGLibrary::Instance()->Find(target_nucleus->Pdg() )-> Mass(); // initial nucleus mass
  double M2n = PDGLibrary::Instance()->Find(nucleon_cluster->Pdg())-> Mass(); // nucleon cluster mass

  // nucleon cluster energy

  double EN = TMath::Sqrt(p3.Mag2() + M2n*M2n);

  // set the remnant nucleus and nucleon cluster 4-momenta at GHEP record

  TLorentzVector p4nclust   (   p3.Px(),    p3.Py(),    p3.Pz(),  EN   );
  TLorentzVector p4remnant   (-1*p3.Px(), -1*p3.Py(), -1*p3.Pz(), Mi-EN);

  nucleon_cluster->SetMomentum(p4nclust);
  remnant_nucleus->SetMomentum(p4remnant);

  // set the nucleon cluster 4-momentum at the interaction summary

  event->Summary()->InitStatePtr()->TgtPtr()->SetHitNucP4(p4nclust);
}
//___________________________________________________________________________
void MECGenerator::SelectEmpiricalKinematics(GHepRecord * event) const
{
// Select interaction kinematics using the rejection method.
//

  // Access cross section algorithm for running thread
  RunningThreadInfo * rtinfo = RunningThreadInfo::Instance();
  const EventGeneratorI * evg = rtinfo->RunningThread();
  fXSecModel = evg->CrossSectionAlg();

  Interaction * interaction = event->Summary();
  double Ev = interaction->InitState().ProbeE(kRfHitNucRest);

  // **** NOTE / TODO:
  // **** Hardcode bogus limits for the time-being
  // **** Should be able to get limits via Interaction::KPhaseSpace
  double Q2min =  0.01;
  double Q2max =  8.00;
  double Wmin  =  1.88;
  double Wmax  =  3.00;

  // Scan phase-space for the maximum differential cross section
  // at the current neutrino energy
  const int nq=30;
  const int nw=20;
  double dQ2 = (Q2max-Q2min) / (nq-1);
  double dW  = (Wmax-Wmin )  / (nw-1);
  double xsec_max =  0;
  for(int iw=0; iw<nw; iw++) {
    for(int iq=0; iq<nq; iq++) {
      double Q2 = Q2min + iq*dQ2;
      double W  = Wmin  + iw*dW;
      interaction->KinePtr()->SetQ2(Q2);
      interaction->KinePtr()->SetW (W);
      double xsec = fXSecModel->XSec(interaction, kPSWQ2fE);
      xsec_max = TMath::Max(xsec, xsec_max);
    }
  }
  LOG("MEC", pNOTICE) << "xsec_max (E = " << Ev << " GeV) = " << xsec_max;

  // Select kinematics
  RandomGen * rnd = RandomGen::Instance();
  unsigned int iter = 0;
  bool accept = false;
  while(1) {
     iter++;
     if(iter > kRjMaxIterations) {
        LOG("MEC", pWARN)
           << "Couldn't select a valid W, Q^2 pair after "
           << iter << " iterations";
        event->EventFlags()->SetBitNumber(kKineGenErr, true);
        genie::exceptions::EVGThreadException exception;
        exception.SetReason("Couldn't select kinematics");
        exception.SwitchOnFastForward();
        throw exception;
     }

     // Generate next pair
     double gQ2 = Q2min + (Q2max-Q2min) * rnd->RndKine().Rndm();
     double gW  = Wmin  + (Wmax -Wmin ) * rnd->RndKine().Rndm();

     // Calculate d2sigma/dQ2dW
     interaction->KinePtr()->SetQ2(gQ2);
     interaction->KinePtr()->SetW (gW);
     double xsec = fXSecModel->XSec(interaction, kPSWQ2fE);

     // Decide whether to accept the current kinematics
     double t = xsec_max * rnd->RndKine().Rndm();
     double J = 1; // jacobean
     accept = (t < J*xsec);

     // If the generated kinematics are accepted, finish-up module's job
     if(accept) {
        LOG("MEC", pINFO) << "Selected: Q^2 = " << gQ2 << ", W = " << gW;
        double gx = 0;
        double gy = 0;
 	//  More accurate calculation of the mass of the cluster than 2*Mnucl
 	int nucleon_cluster_pdg = interaction->InitState().Tgt().HitNucPdg();
 	double M2n = PDGLibrary::Instance()->Find(nucleon_cluster_pdg)->Mass();
        //bool is_em = interaction->ProcInfo().IsEM();
        kinematics::WQ2toXY(Ev,M2n,gW,gQ2,gx,gy);

        LOG("MEC", pINFO) << "x = " << gx << ", y = " << gy;
        // lock selected kinematics & clear running values
        interaction->KinePtr()->SetQ2(gQ2, true);
        interaction->KinePtr()->SetW (gW,  true);
        interaction->KinePtr()->Setx (gx,  true);
        interaction->KinePtr()->Sety (gy,  true);
        interaction->KinePtr()->ClearRunningValues();

        return;
     }//accepted?
  }//iter
}
//___________________________________________________________________________
void MECGenerator::AddFinalStateLepton(GHepRecord * event) const
{
// Add the final-state primary lepton in the event record.
// Compute its 4-momentum based on the selected interaction kinematics.
//
  Interaction * interaction = event->Summary();

  // The boost back to the lab frame was missing, that is included now with the introduction of the beta factor
  const InitialState & init_state = interaction->InitState();
  const TLorentzVector & pnuc4 = init_state.Tgt().HitNucP4(); //[@LAB]
  TVector3 beta = pnuc4.BoostVector();

  // Boosting the incoming neutrino to the NN-cluster rest frame
  // Neutrino 4p
  // TLorentzVector * p4v = event->Probe()->GetP4(); // v 4p @ LAB
  auto p4v = std::unique_ptr<TLorentzVector>(event->Probe()->GetP4());
  p4v->Boost(-1.*beta);                           // v 4p @ NN-cluster rest frame

  // Look-up selected kinematics
  double Q2 = interaction->Kine().Q2(true);
  double y  = interaction->Kine().y(true);

  // Auxiliary params
  double Ev  = interaction->InitState().ProbeE(kRfHitNucRest);
  LOG("MEC", pNOTICE) << "neutrino energy = " << Ev;
  double ml  = interaction->FSPrimLepton()->Mass();
  double ml2 = TMath::Power(ml,2);

  // Compute the final state primary lepton energy and momentum components
  // along and perpendicular the neutrino direction
  double El  = (1-y)*Ev;
  double plp = El - 0.5*(Q2+ml2)/Ev;                          // p(//)
  double plt = TMath::Sqrt(TMath::Max(0.,El*El-plp*plp-ml2)); // p(-|)

  LOG("MEC", pNOTICE)
          << "fsl: E = " << El << ", |p//| = " << plp << ", |pT| = " << plt;

  // Randomize transverse components
  RandomGen * rnd = RandomGen::Instance();
  double phi  = 2*kPi * rnd->RndLep().Rndm();
  double pltx = plt * TMath::Cos(phi);
  double plty = plt * TMath::Sin(phi);

  // Take a unit vector along the neutrino direction
  // WE NEED THE UNIT VECTOR ALONG THE NEUTRINO DIRECTION IN THE NN-CLUSTER REST FRAME, NOT IN THE LAB FRAME
 TVector3 unit_nudir = p4v->Vect().Unit();      //We use this one, which is in the NN-cluster rest frame
  // Rotate lepton momentum vector from the reference frame (x'y'z') where
  // {z':(neutrino direction), z'x':(theta plane)} to the LAB
  TVector3 p3l(pltx,plty,plp);
  p3l.RotateUz(unit_nudir);

  // Lepton 4-momentum in LAB
  TLorentzVector p4l(p3l,El);

  // Boost final state primary lepton to the lab frame
  p4l.Boost(beta); // active Lorentz transform

  // Figure out the final-state primary lepton PDG code
  int pdgc = interaction->FSPrimLepton()->PdgCode();

  // Lepton 4-position (= interacton vtx)
  TLorentzVector v4(*event->Probe()->X4());

  // Add the final-state lepton to the event record
  int momidx = event->ProbePosition();
  event->AddParticle(
    pdgc, kIStStableFinalState, momidx, -1, -1, -1, p4l, v4);

  // Set its polarization
  utils::SetPrimaryLeptonPolarization( event );
}
//___________________________________________________________________________
void MECGenerator::RecoilNucleonCluster(GHepRecord * event) const
{
  // get di-nucleon cluster & its 4-momentum
  GHepParticle * nucleon_cluster = event->HitNucleon();
  assert(nucleon_cluster);
  TLorentzVector * tmp=nucleon_cluster->GetP4();
  TLorentzVector p4cluster(*tmp);
  delete tmp;

  // get neutrino & its 4-momentum
  GHepParticle * neutrino = event->Probe();
  assert(neutrino);
  TLorentzVector p4v(*neutrino->P4());

  // get final state primary lepton & its 4-momentum
  GHepParticle * fsl = event->FinalStatePrimaryLepton();
  assert(fsl);
  TLorentzVector p4l(*fsl->P4());

  // calculate 4-momentum transfer
  TLorentzVector q = p4v - p4l;

  // calculate recoil nucleon cluster 4-momentum
  TLorentzVector p4cluster_recoil = p4cluster + q;

  // work-out recoil nucleon cluster code
  LOG("MEC", pINFO) << "Interaction summary";
  LOG("MEC", pINFO) << *event->Summary();
  int recoil_nucleon_cluster_pdg = event->Summary()->RecoilNucleonPdg();

  // vtx position in nucleus coord system
  TLorentzVector v4(*neutrino->X4());

  // add to the event record
  event->AddParticle(
    recoil_nucleon_cluster_pdg, kIStDecayedState,
    2, -1, -1, -1, p4cluster_recoil, v4);
}
//___________________________________________________________________________
void MECGenerator::DecayNucleonCluster(GHepRecord * event) const
{
// Perform a phase-space decay of the nucleon cluster and add its decay
// products in the event record
//
  LOG("MEC", pINFO) << "Decaying nucleon cluster...";

  // get di-nucleon cluster
  int nucleon_cluster_id = 5;
  GHepParticle * nucleon_cluster = event->Particle(nucleon_cluster_id);
  assert(nucleon_cluster);

  // get decay products
  PDGCodeList pdgv = this->NucleonClusterConstituents(nucleon_cluster->Pdg());
  LOG("MEC", pINFO) << "Decay product IDs: " << pdgv;

  // Get the decay product masses
  vector<int>::const_iterator pdg_iter;
  int i = 0;
  double * mass = new double[pdgv.size()];
  double   sum  = 0;
  for(pdg_iter = pdgv.begin(); pdg_iter != pdgv.end(); ++pdg_iter) {
    int pdgc = *pdg_iter;
    double m = PDGLibrary::Instance()->Find(pdgc)->Mass();
    mass[i++] = m;
    sum += m;
  }

  LOG("MEC", pINFO)
    << "Performing a phase space decay to "
    << pdgv.size() << " particles / total mass = " << sum;

  TLorentzVector * p4d = nucleon_cluster->GetP4();
  TLorentzVector * v4d = nucleon_cluster->GetX4();

  LOG("MEC", pINFO)
    << "Decaying system p4 = " << utils::print::P4AsString(p4d);

  // Set the decay
  bool permitted = fPhaseSpaceGenerator.SetDecay(*p4d, pdgv.size(), mass);
  if(!permitted) {
     LOG("MEC", pERROR)
       << " *** Phase space decay is not permitted \n"
       << " Total particle mass = " << sum << "\n"
       << " Decaying system p4 = " << utils::print::P4AsString(p4d);
     // clean-up
     delete [] mass;
     delete p4d;
     delete v4d;
     // throw exception
     event->EventFlags()->SetBitNumber(kHadroSysGenErr, true);
     genie::exceptions::EVGThreadException exception;
     exception.SetReason("Decay not permitted kinematically");
     exception.SwitchOnStepBack();
     exception.SetReturnStep(0);
     throw exception;
  }

  // Get the maximum weight
  double wmax = -1;
  for(int idec=0; idec<200; idec++) {
     double w = fPhaseSpaceGenerator.Generate();
     wmax = TMath::Max(wmax,w);
  }
  assert(wmax>0);
  wmax *= 2;

  LOG("MEC", pNOTICE)
     << "Max phase space gen. weight = " << wmax;

  RandomGen * rnd = RandomGen::Instance();
  bool accept_decay=false;
  unsigned int itry=0;
  while(!accept_decay)
  {
     itry++;

     if(itry > controls::kMaxUnweightDecayIterations) {
       // report, clean-up and return
       LOG("MEC", pWARN)
           << "Couldn't generate an unweighted phase space decay after "
           << itry << " attempts";
       // clean up
       delete [] mass;
       delete p4d;
       delete v4d;
       // throw exception
       event->EventFlags()->SetBitNumber(kHadroSysGenErr, true);
       genie::exceptions::EVGThreadException exception;
       exception.SetReason("Couldn't select decay after N attempts");
       exception.SwitchOnStepBack();
       exception.SetReturnStep(0);
       throw exception;
     }
     double w  = fPhaseSpaceGenerator.Generate();
     if(w > wmax) {
        LOG("MEC", pWARN)
           << "Decay weight = " << w << " > max decay weight = " << wmax;
     }
     double gw = wmax * rnd->RndDec().Rndm();
     accept_decay = (gw<=w);

     LOG("MEC", pINFO)
        << "Decay weight = " << w << " / R = " << gw
        << " - accepted: " << accept_decay;

  } //!accept_decay

  // Insert the decay products in the event record
  TLorentzVector v4(*v4d);
  GHepStatus_t ist = kIStHadronInTheNucleus;
  int idp = 0;
  for(pdg_iter = pdgv.begin(); pdg_iter != pdgv.end(); ++pdg_iter) {
     int pdgc = *pdg_iter;
     TLorentzVector * p4fin = fPhaseSpaceGenerator.GetDecay(idp);
     event->AddParticle(pdgc, ist, nucleon_cluster_id,-1,-1,-1, *p4fin, v4);
     idp++;
  }

  // Clean-up
  delete [] mass;
  delete p4d;
  delete v4d;
}
//___________________________________________________________________________
PDGCodeList MECGenerator::NucleonClusterConstituents(int pdgc) const
{
  bool allowdup = true;
  PDGCodeList pdgv(allowdup);

  if(pdgc == kPdgClusterNN) {
     pdgv.push_back(kPdgNeutron);
     pdgv.push_back(kPdgNeutron);
  }
  else
  if(pdgc == kPdgClusterNP) {
     pdgv.push_back(kPdgNeutron);
     pdgv.push_back(kPdgProton);
  }
  else
  if(pdgc == kPdgClusterPP) {
     pdgv.push_back(kPdgProton);
     pdgv.push_back(kPdgProton);
  }
  else
  {
     LOG("MEC", pERROR)
        << "Unknown di-nucleon cluster PDG code (" << pdgc << ")";
  }

  return pdgv;
}
//___________________________________________________________________________
void MECGenerator::SelectNSVLeptonKinematics (GHepRecord * event) const
{
  // -- implementation -- //
  // The IFIC Valencia model can provide three different hadron tensors.
  // The user probably wants all CC QE-like 2p2h events
  // But could in principle get the no-delta component if they want (deactivated incode)
  int FullDeltaNodelta = 1;  // 1:  full, 2:  only delta, 3:  zero delta

  // -- Event Properties -----------------------------//
  Interaction * interaction = event->Summary();
  Kinematics * kinematics = interaction->KinePtr();

  double Enu = interaction->InitState().ProbeE(kRfHitNucRest);

  int NuPDG = interaction->InitState().ProbePdg();
  int TgtPDG = interaction->InitState().TgtPdg();
  // interacton vtx
  TLorentzVector v4(*event->Probe()->X4());
  TLorentzVector tempp4(0.,0.,0.,0.);

  // -- Lepton Kinematic Limits ----------------------------------------- //
  double Costh = 0.0; // lepton angle
  double CosthMax = 1.0;
  double CosthMin = -1.0;

  double T = 0.0;  // lepton kinetic energy
  double TMax = std::numeric_limits<double>::max();
  double TMin = 0.0;

  double Plep = 0.0; // lepton 3 momentum
  double Elep = 0.0; // lepton energy
  double LepMass = interaction->FSPrimLepton()->Mass();

  double Q0 = 0.0; // energy component of q four vector
  double Q3 = 0.0; // magnitude of transfered 3 momentum
  double Q2 = 0.0; // properly Q^2 (Q squared) - transfered 4 momentum.

  // Set lepton KE TMax for for throwing rndm in the accept/reject loop.
  // We can accidentally set it too high, because the xsec will return zero.
  // This way if someone reuses this code, they are not tripped up by it.
  TMax = Enu - LepMass;

  // Warn if fQ3Max value is suspect 
  // (i.e. above the Valencia model's rage of validity)
  // This is just to warn users who have swapped out a MEC model
  // without remembering to change fQ3Max.
  if(fQ3Max>1.21){
    LOG("MEC", pWARN)
        << "fQ3 max is larger than expected for Valencia MEC: "
        << fQ3Max << ". Are you sure this is correct?";
  }

  // Set Tmin for throwing rndm in the accept/reject loop
  // the hadron tensors we expect will be limited in q3
  // therefore also the outgoing lepton KE can't be too low or costheta too backward
  // make the accept/reject loop more efficient by using Min values.
  if(Enu < fQ3Max){
    TMin = 0 ;
    CosthMin = -1 ;
  } else {
    TMin = TMath::Sqrt(TMath::Power(LepMass, 2) + TMath::Power((Enu - fQ3Max), 2)) - LepMass;
    CosthMin = TMath::Sqrt(1 - TMath::Power((fQ3Max / Enu ), 2));
  }

  // Compute the maximum xsec value:
  Range1D_t Tl_range ( TMin, TMax ) ;
  Range1D_t ctl_range ( CosthMin, CosthMax ) ;
  double XSecMax = GetXSecMaxTlctl( *interaction, Tl_range, ctl_range ) ;

  // -- Generate and Test the Kinematics----------------------------------//

  RandomGen * rnd = RandomGen::Instance();
  bool accept = false;
  unsigned int iter = 0;

  // loop over different (randomly) selected T and Costh
  while (!accept) {
      iter++;
      if(iter > kRjMaxIterations) {
          // error if try too many times
          LOG("MEC", pWARN)
              << "Couldn't select a valid Tmu, CosTheta pair after "
              << iter << " iterations";
          event->EventFlags()->SetBitNumber(kKineGenErr, true);
          genie::exceptions::EVGThreadException exception;
          exception.SetReason("Couldn't select lepton kinematics");
          exception.SwitchOnFastForward();
          throw exception;
      }

      // generate random kinetic energy T and Costh
      T = TMin + (TMax-TMin)*rnd->RndKine().Rndm();
      Costh = CosthMin + (CosthMax-CosthMin)*rnd->RndKine().Rndm();

      // Calculate useful values for judging this choice
      genie::utils::mec::Getq0q3FromTlCostl(T, Costh, Enu, LepMass, Q0, Q3);

      // Don't bother doing hard work if the selected Q3 is greater than Q3Max
      if (Q3 > fQ3Max) continue ;

      Plep = TMath::Sqrt( T * (T + (2.0 * LepMass)));  // ok is sqrt(E2 - m2)
      kinematics->SetKV(kKVTl, T);
      kinematics->SetKV(kKVctl, Costh);
      kinematics->SetKV( kKVQ0, Q0 ) ;
      kinematics->SetKV( kKVQ3, Q3 ) ;

      // decide whether to accept or reject these kinematics
      // AND set the chosen two-nucleon system

      if (FullDeltaNodelta == 1){
	// this block for the user who wants all CC QE-like 2p2h events
	// We need four different cross sections. Right now, pursue the
	// inelegant method of calling XSec four times - there is
	// definitely some runtime inefficiency here, but it is not awful

	// first, get delta-less all
	if (NuPDG > 0) {
	  interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg(kPdgClusterNN);
	}
	else {
	  interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg(kPdgClusterPP);
	}
	double XSec = fXSecModel->XSec(interaction, kPSTlctl);
	// now get all with delta
	interaction->ExclTagPtr()->SetResonance(genie::kP33_1232);
	double XSecDelta = fXSecModel->XSec(interaction, kPSTlctl);
	// get PN with delta
	interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg(kPdgClusterNP);
	double XSecDeltaPN = fXSecModel->XSec(interaction, kPSTlctl);
	// now get delta-less PN
	interaction->ExclTagPtr()->SetResonance(genie::kNoResonance);
	double XSecPN = fXSecModel->XSec(interaction, kPSTlctl);

	if (XSec > XSecMax) {
	  LOG("MEC", pERROR) << "XSec is > XSecMax for nucleus " << TgtPDG << " "
			     << XSec << " > " << XSecMax
			     << " don't let this happen.";
	}
	assert(XSec <= XSecMax);
	accept = XSec > XSecMax*rnd->RndKine().Rndm();
	LOG("MEC", pINFO) << "Xsec, Max, Accept: " << XSec << ", "
			  << XSecMax << ", " << accept;

	if(accept){
	  // If it passes the All cross section we still need to do two things:
	  // * Was the initial state pn or not?
	  // * Do we assign the reaction to have had a Delta on the inside?

	  // PDD means from the part of the XSec with an internal Delta line
	  // that (at the diagram level) did not produce a pion in the final state.

	  bool isPDD = false;

	  // Find out if we should use a pn initial state
	  double myrand = rnd->RndKine().Rndm();
	  double pnFraction = XSecPN / XSec;
	  LOG("MEC", pDEBUG) << "Test for pn: xsec_pn = " << XSecPN
			     << "; xsec = " << XSec
			     << "; pn_fraction = " << pnFraction
			     << "; random number val = " << myrand;

	  if (myrand <= pnFraction) {
	    // yes it is, add a PN initial state to event record
	    event->AddParticle(kPdgClusterNP, kIStNucleonTarget,
			       1, -1, -1, -1, tempp4, v4);
	    interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg(kPdgClusterNP);

	    // Its a pn, so test for Delta by comparing DeltaPN/PN
	    if (rnd->RndKine().Rndm() <= XSecDeltaPN / XSecPN) {
	      isPDD = true;
	    }
	  }
	  else {
	    // no it is not a PN, add either NN or PP initial state to event record.
	    if (NuPDG > 0) {
	      event->AddParticle(kPdgClusterNN, kIStNucleonTarget,
				 1, -1, -1, -1, tempp4, v4);
	      interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg(kPdgClusterNN);
	    }
	    else {
	      event->AddParticle(kPdgClusterPP, kIStNucleonTarget,
				 1, -1, -1, -1, tempp4, v4);
	      interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg(kPdgClusterPP);
	      }
	    // its not pn, so test for Delta (XSecDelta-XSecDeltaPN)/(XSec-XSecPN)
	    // right, both numerator and denominator are total not pn.
	    if (rnd->RndKine().Rndm() <=
		(XSecDelta - XSecDeltaPN) / (XSec - XSecPN)) {
	      isPDD = true;
	    }
	  }

	  // now test whether we tagged this as a pion event
	  // and assign that fact to the Exclusive State tag
	  // later, we can query const XclsTag & xcls = interaction->ExclTag()
	  if (isPDD){
	    interaction->ExclTagPtr()->SetResonance(genie::kP33_1232);
	  }


	  } // end if accept
      } // end if delta == 1

	/* One can make simpler versions of the above for the
	   FullDeltaNodelta == 2 (only delta)
	   or
	   FullDeltaNodelta == 3 (set Delta FF = 1, lose interference effect).
	   but I (Rik) don't see what the use-case is for these, genratorly speaking.
	*/

  } // end while

  // -- finish lepton kinematics
  // If the code got here, then we accepted some kinematics
  // and we can proceed to generate the final state.

  // define coordinate system wrt neutrino: z along neutrino, xy perp

  // Cos theta gives us z, the rest in xy:
  double PlepZ = Plep * Costh;
  double PlepXY = Plep * TMath::Sqrt(1. - TMath::Power(Costh,2));

  // random rotation about unit vector for phi direction
  double phi= 2 * kPi * rnd->RndLep().Rndm();
  // now fill x and y from PlepXY
  double PlepX = PlepXY * TMath::Cos(phi);
  double PlepY = PlepXY * TMath::Sin(phi);

  // Rotate lepton momentum vector from the reference frame (x'y'z') where
  // {z':(neutrino direction), z'x':(theta plane)} to the LAB
  TVector3 unit_nudir = event->Probe()->P4()->Vect().Unit();
  TVector3 p3l(PlepX, PlepY, PlepZ);
  p3l.RotateUz(unit_nudir);

  // Lepton 4-momentum in LAB
  Elep = TMath::Sqrt(LepMass*LepMass + PlepX*PlepX + PlepY*PlepY + PlepZ*PlepZ);
  TLorentzVector p4l(p3l,Elep);

  // Figure out the final-state primary lepton PDG code
  int pdgc = interaction->FSPrimLepton()->PdgCode();
  int momidx = event->ProbePosition();

  // -- Store Values ------------------------------------------//
  // -- Interaction: Q2
  Q2 = Q3*Q3 - Q0*Q0;
  double gy = Q0 / Enu;
  double gx = kinematics::Q2YtoX(Enu, 2 * kNucleonMass, Q2, gy);
  double gW = kinematics::XYtoW(Enu, 2 * kNucleonMass, gx, gy);

  interaction->KinePtr()->SetQ2(Q2, true);
  interaction->KinePtr()->Sety(gy, true);
  interaction->KinePtr()->Setx(gx, true);
  interaction->KinePtr()->SetW(gW, true);
  interaction->KinePtr()->SetFSLeptonP4(p4l);
  // in later methods
  // will also set the four-momentum and W^2 of the hadron system.

  // -- Lepton
  event->AddParticle( pdgc, kIStStableFinalState, momidx, -1, -1, -1, p4l, v4);

  // Set the final-state lepton polarization
  utils::SetPrimaryLeptonPolarization( event );

  LOG("MEC",pDEBUG) << "~~~ LEPTON DONE ~~~";
}
//___________________________________________________________________________
void MECGenerator::SelectSuSALeptonKinematics(GHepRecord* event) const
{
  // Event Properties
  Interaction* interaction = event->Summary();
  Kinematics* kinematics = interaction->KinePtr();

  // Choose the appropriate minimum Q^2 value based on the interaction
  // mode (this is important for EM interactions since the differential
  // cross section blows up as Q^2 --> 0)
  double Q2min = genie::controls::kMinQ2Limit; // CC/NC limit
  if ( interaction->ProcInfo().IsEM() ) Q2min = genie::utils::kinematics
    ::electromagnetic::kMinQ2Limit; // EM limit

  LOG("MEC", pDEBUG) << "Q2min = " << Q2min;

  double Enu = interaction->InitState().ProbeE( kRfLab );

  int NuPDG = interaction->InitState().ProbePdg();
  int TgtPDG = interaction->InitState().TgtPdg();

  // Interacton vtx
  TLorentzVector v4( *event->Probe()->X4() );
  TLorentzVector tempp4( 0., 0., 0., 0. );

  // Lepton Kinematic Limits
  double Costh = 0.0; // lepton angle
  double CosthMax = 1.0;
  double CosthMin = -1.0;

  double T = 0.0;  // lepton kinetic energy
  double TMax = std::numeric_limits<double>::max();
  double TMin = 0.0;

  double Plep = 0.0; // lepton 3 momentum
  double Elep = 0.0; // lepton energy
  double LepMass = interaction->FSPrimLepton()->Mass();

  double Q0 = 0.0; // energy component of q four vector
  double Q3 = 0.0; // magnitude of transfered 3 momentum
  double Q2 = 0.0; // properly Q^2 (Q squared) - transfered 4 momentum.

  // Set lepton KE TMax for for throwing rndm in the accept/reject loop.
  // We can accidentally set it too high, because the xsec will return zero.
  // This way if someone reuses this code, they are not tripped up by it.
  TMax = Enu - LepMass;

  // Warn if fQ3Max value is suspect 
  // (i.e. below the SuSA model's rage of validity)
  // This is just to warn users who have swapped out a MEC model
  // without remembering to change fQ3Max.
  if(fQ3Max<1.99){
    LOG("MEC", pWARN)
        << "fQ3 max is smaller than expected for SuSAv2 MEC: "
        << fQ3Max << ". Are you sure this is correct?";
  }

  // TODO: double-check the limits below

  // Set Tmin for throwing rndm in the accept/reject loop
  // the hadron tensors we expect will be limited in q3
  // therefore also the outgoing lepton KE can't be too low or costheta too backward
  // make the accept/reject loop more efficient by using Min values.
  if ( Enu < fQ3Max ) {
    TMin = 0;
    CosthMin = -1;
  } else {
    TMin = TMath::Sqrt( TMath::Power(LepMass, 2) + TMath::Power(Enu - fQ3Max, 2) ) - LepMass;
    CosthMin = TMath::Sqrt( 1. - TMath::Power(fQ3Max / Enu, 2) );
  }

  // Generate and Test the Kinematics

  RandomGen* rnd = RandomGen::Instance();
  bool accept = false;
  unsigned int iter = 0;
  unsigned int maxIter = kRjMaxIterations;

  // TODO: revisit this
  // e-scat xsecs blow up close to theta=0, MC methods won't work ...
  if ( NuPDG == 11 ) maxIter *= 100000;

  // Scan the accessible phase space to find the maximum differential cross
  // section to throw against
  double XSecMax = utils::mec::GetMaxXSecTlctl( *fXSecModel, *interaction );

  // loop over different (randomly) selected T and Costh
  while ( !accept ) {
    ++iter;
    if ( iter > maxIter ) {
      // error if try too many times
      LOG("MEC", pWARN)
        << "Couldn't select a valid Tmu, CosTheta pair after "
        << iter << " iterations";
      event->EventFlags()->SetBitNumber( kKineGenErr, true );
      genie::exceptions::EVGThreadException exception;
      exception.SetReason( "Couldn't select lepton kinematics" );
      exception.SwitchOnFastForward();
      throw exception;
    }

    // generate random kinetic energy T and Costh
    T = TMin + (TMax-TMin)*rnd->RndKine().Rndm();
    Costh = CosthMin + (CosthMax-CosthMin)*rnd->RndKine().Rndm();

    // Calculate useful values for judging this choice
    Plep = TMath::Sqrt( T * (T + (2.0 * LepMass)));  // ok is sqrt(E2 - m2)
    Q3 = TMath::Sqrt(Plep*Plep + Enu*Enu - 2.0 * Plep * Enu * Costh);

    // TODO: implement this more cleanly (throw Costh from restricted range)
    Q0 = Enu - (T + LepMass);
    Q2 = Q3*Q3 - Q0*Q0;

    LOG("MEC", pDEBUG) << "T = " << T << ", Costh = " << Costh
      << ", Q2 = " << Q2;

    // Don't bother doing hard work if the selected Q3 is greater than Q3Max
    // or if Q2 falls below the minimum allowed Q^2 value
    if ( Q3 < fQ3Max && Q2 >= Q2min ) {

      kinematics->SetKV(kKVTl, T);
      kinematics->SetKV(kKVctl, Costh);

      // decide whether to accept or reject these kinematics
      // AND set the chosen two-nucleon system

      LOG("MEC", pDEBUG) << " T, Costh: " << T << ", " << Costh ;

      // Get total xsec (nn+np)
      double XSec = fXSecModel->XSec( interaction, kPSTlctl );

      if ( XSec > XSecMax ) {
        LOG("MEC", pERROR) << "XSec is > XSecMax for nucleus " << TgtPDG << " "
          << XSec << " > " << XSecMax << " don't let this happen.";

        double percent_deviation = 200. * ( XSec - XSecMax ) / ( XSecMax + XSec );

        if ( percent_deviation > fSuSAMaxXSecDiffTolerance ) {
          LOG( "Kinematics", pFATAL ) << "xsec: (curr) = " << XSec
            << " > (max) = " << XSecMax << "\n for " << *interaction;
          LOG( "Kinematics", pFATAL )
             << "*** Exceeding estimated maximum differential cross section";
          std::terminate();
        }
        else {
          LOG( "Kinematics", pWARN ) << "xsec: (curr) = " << XSec
            << " > (max) = " << XSecMax << "\n for " << *interaction;
          LOG("Kinematics", pWARN) << "*** The fractional deviation of "
            << percent_deviation << " % was allowed";
        }
      }

      accept = XSec > XSecMax*rnd->RndKine().Rndm();
      LOG("MEC", pINFO) << "Xsec, Max, Accept: " << XSec << ", "
        << XSecMax << ", " << accept;

      if ( accept ) {
        // Now that we've selected kinematics, we also need to choose the
        // isospin of the initial hit nucleon pair

        // Find out if we should use a pn initial state
        double myrand_pn = rnd->RndKine().Rndm();
        double pnFraction = dynamic_cast< const SuSAv2MECPXSec* >( fXSecModel )
          ->PairRatio( interaction );

        LOG("MEC", pINFO) << "Test for pn: "
          << "; xsec = " << XSec << "; pn_fraction = " << pnFraction
          << "; random number val = " << myrand_pn;

        double myrand_pp = rnd->RndKine().Rndm();
        double ppFraction = 0 ;

	if ( interaction->ProcInfo().IsEM() ) {
      // calculate ppFraction in the EM case
	  ppFraction = dynamic_cast< const SuSAv2MECPXSec* >( fXSecModel )
          ->PairRatio( interaction ,"ppFraction");

      LOG("MEC", pINFO) << "Test for pp: "
                        << "; xsec = " << XSec << "; pp_fraction = " << ppFraction
                        << "; random number val = " << myrand_pp;
	}

        if ( myrand_pn <= pnFraction ) {
          // yes it is, add a PN initial state to event record
          event->AddParticle(kPdgClusterNP, kIStNucleonTarget,
            1, -1, -1, -1, tempp4, v4);
          interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg( kPdgClusterNP );
        }
        else {
          // no it is not a PN, add either NN or PP initial state to event record (EM case).
          if ( interaction->ProcInfo().IsEM() ) {
            if ( myrand_pp <= ppFraction/(1. - pnFraction) ) {
              // record a PP pair:
              event->AddParticle(kPdgClusterPP, kIStNucleonTarget,
                                 1, -1, -1, -1, tempp4, v4);
              interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg( kPdgClusterPP );
            } else {
              // record a NN pair:
              event->AddParticle(kPdgClusterNN, kIStNucleonTarget,
                                 1, -1, -1, -1, tempp4, v4);
              interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg( kPdgClusterNN );
            }
          } else {
            // no it is not a PN, add either NN or PP initial state to event record (CC cases).
            if ( NuPDG > 0 ) {
              event->AddParticle(kPdgClusterNN, kIStNucleonTarget,
                                 1, -1, -1, -1, tempp4, v4);
              interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg( kPdgClusterNN );
            }
            else {
              event->AddParticle(kPdgClusterPP, kIStNucleonTarget,
                                 1, -1, -1, -1, tempp4, v4);
              interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg( kPdgClusterPP );
            }
          }
        }
      } // end if accept
    } // end if passes q3 test
  } // end while

  // -- finish lepton kinematics
  // If the code got here, then we accepted some kinematics
  // and we can proceed to generate the final state.

  // define coordinate system wrt neutrino: z along neutrino, xy perp

  // Cos theta gives us z, the rest in xy:
  double PlepZ = Plep * Costh;
  double PlepXY = Plep * TMath::Sqrt( 1. - TMath::Power(Costh,2) );

  // random rotation about unit vector for phi direction
  double phi = 2. * kPi * rnd->RndLep().Rndm();
  // now fill x and y from PlepXY
  double PlepX = PlepXY * TMath::Cos(phi);
  double PlepY = PlepXY * TMath::Sin(phi);

  // Rotate lepton momentum vector from the reference frame (x'y'z') where
  // {z':(neutrino direction), z'x':(theta plane)} to the LAB
  TVector3 unit_nudir = event->Probe()->P4()->Vect().Unit();
  TVector3 p3l( PlepX, PlepY, PlepZ );
  p3l.RotateUz( unit_nudir );

  // Lepton 4-momentum in LAB
  Elep = TMath::Sqrt( LepMass*LepMass + PlepX*PlepX + PlepY*PlepY + PlepZ*PlepZ );
  TLorentzVector p4l( p3l, Elep );

  // Figure out the final-state primary lepton PDG code
  int pdgc = interaction->FSPrimLepton()->PdgCode();
  int momidx = event->ProbePosition();

  // -- Store Values ------------------------------------------//
  // -- Interaction: Q2
  Q0 = Enu - Elep;
  Q2 = Q3*Q3 - Q0*Q0;
  double gy = Q0 / Enu;
  double gx = kinematics::Q2YtoX(Enu, 2 * kNucleonMass, Q2, gy);
  double gW = kinematics::XYtoW(Enu, 2 * kNucleonMass, gx, gy);

  interaction->KinePtr()->SetQ2(Q2, true);
  interaction->KinePtr()->Sety(gy, true);
  interaction->KinePtr()->Setx(gx, true);
  interaction->KinePtr()->SetW(gW, true);
  interaction->KinePtr()->SetFSLeptonP4(p4l);
  // in later methods
  // will also set the four-momentum and W^2 of the hadron system.

  // -- Lepton
  event->AddParticle( pdgc, kIStStableFinalState, momidx, -1, -1, -1, p4l, v4 );

  LOG("MEC", pDEBUG) << "~~~ LEPTON DONE ~~~";
}
//___________________________________________________________________________
void MECGenerator::SelectMartiniLeptonKinematics(GHepRecord* event) const
{
  // Event Properties
  Interaction* interaction = event->Summary();
  Kinematics* kinematics = interaction->KinePtr();

  // Choose the appropriate minimum Q^2 value based on the interaction
  // mode (this is important for EM interactions since the differential
  // cross section blows up as Q^2 --> 0)
  double Q2min = genie::controls::kMinQ2Limit; // CC/NC limit
  if ( interaction->ProcInfo().IsEM() )
    Q2min = genie::utils::kinematics::electromagnetic::kMinQ2Limit; // EM limit

  LOG("MEC", pDEBUG) << "Q2min = " << Q2min;

  double Enu = interaction->InitState().ProbeE( kRfLab );

  int NuPDG = interaction->InitState().ProbePdg();
  int TgtPDG = interaction->InitState().TgtPdg();

  // Interacton vtx
  TLorentzVector v4( *event->Probe()->X4() );
  TLorentzVector tempp4( 0., 0., 0., 0. );

  // Lepton Kinematic Limits
  double Costh = 0.0; // lepton angle
  double CosthMax = 1.0;
  double CosthMin = -1.0;

  double T = 0.0;  // lepton kinetic energy
  double TMax = std::numeric_limits<double>::max();
  double TMin = 0.0;

  double Plep = 0.0; // lepton 3 momentum
  double Elep = 0.0; // lepton energy
  double LepMass = interaction->FSPrimLepton()->Mass();

  double Q0 = 0.0; // energy component of q four vector
  double Q3 = 0.0; // magnitude of transfered 3 momentum
  double Q2 = 0.0; // properly Q^2 (Q squared) - transfered 4 momentum.

  // Set lepton KE TMax for for throwing rndm in the accept/reject loop.
  // We can accidentally set it too high, because the xsec will return zero.
  // This way if someone reuses this code, they are not tripped up by it.
  TMax = Enu - LepMass;

  // TODO: double-check the limits below

  // Set Tmin for throwing rndm in the accept/reject loop
  // the hadron tensors we expect will be limited in q3
  // therefore also the outgoing lepton KE can't be too low or costheta too backward
  // make the accept/reject loop more efficient by using Min values.
  if ( Enu < fQ3Max ) {
    TMin = 0;
    CosthMin = -1;
  } else {
    TMin = TMath::Sqrt( TMath::Power(LepMass, 2) + TMath::Power(Enu - fQ3Max, 2) ) - LepMass;
    CosthMin = TMath::Sqrt( 1. - TMath::Power(fQ3Max / Enu, 2) );
  }

  // Generate and Test the Kinematics

  RandomGen* rnd = RandomGen::Instance();
  bool accept = false;
  unsigned int iter = 0;
  unsigned int maxIter = kRjMaxIterations;

  // TODO: revisit this
  // e-scat xsecs blow up close to theta=0, MC methods won't work ...
  if ( NuPDG == 11 ) maxIter *= 100000;

  // Scan the accessible phase space to find the maximum differential cross
  // section to throw against
  double XSecMax = utils::mec::GetMaxXSecTlctl( *fXSecModel, *interaction );

  // loop over different (randomly) selected T and Costh
  while ( !accept ) {
    ++iter;
    if ( iter > maxIter ) {
      // error if try too many times
      LOG("MEC", pWARN)
        << "Couldn't select a valid Tmu, CosTheta pair after "
        << iter << " iterations";
      event->EventFlags()->SetBitNumber( kKineGenErr, true );
      genie::exceptions::EVGThreadException exception;
      exception.SetReason( "Couldn't select lepton kinematics" );
      exception.SwitchOnFastForward();
      throw exception;
    }

    // generate random kinetic energy T and Costh
    T = TMin + (TMax-TMin)*rnd->RndKine().Rndm();
    Costh = CosthMin + (CosthMax-CosthMin)*rnd->RndKine().Rndm();

    // Calculate useful values for judging this choice
    Plep = TMath::Sqrt( T * (T + (2.0 * LepMass)));  // ok is sqrt(E2 - m2)
    Q3 = TMath::Sqrt(Plep*Plep + Enu*Enu - 2.0 * Plep * Enu * Costh);

    // TODO: implement this more cleanly (throw Costh from restricted range)
    Q0 = Enu - (T + LepMass);
    Q2 = Q3*Q3 - Q0*Q0;

    LOG("MEC", pDEBUG) << "T = " << T << ", Costh = " << Costh
      << ", Q2 = " << Q2;

    // Don't bother doing hard work if the selected Q3 is greater than Q3Max
    // or if Q2 falls below the minimum allowed Q^2 value
    if ( Q3 < fQ3Max && Q2 >= Q2min ) {

      kinematics->SetKV(kKVTl, T);
      kinematics->SetKV(kKVctl, Costh);

      // decide whether to accept or reject these kinematics
      // AND set the chosen two-nucleon system

      LOG("MEC", pDEBUG) << " T, Costh: " << T << ", " << Costh ;

      // Get total xsec (nn+np)
      double XSec = fXSecModel->XSec( interaction, kPSTlctl );

      if ( XSec > XSecMax ) {
        LOG("MEC", pERROR) << "XSec is > XSecMax for nucleus " << TgtPDG << " "
          << XSec << " > " << XSecMax << " don't let this happen.";

        double percent_deviation = 200. * ( XSec - XSecMax ) / ( XSecMax + XSec );

        if ( percent_deviation > fSuSAMaxXSecDiffTolerance ) {
          LOG( "Kinematics", pFATAL ) << "xsec: (curr) = " << XSec
            << " > (max) = " << XSecMax << "\n for " << *interaction;
          LOG( "Kinematics", pFATAL )
             << "*** Exceeding estimated maximum differential cross section";
          std::terminate();
        }
        else {
          LOG( "Kinematics", pWARN ) << "xsec: (curr) = " << XSec
            << " > (max) = " << XSecMax << "\n for " << *interaction;
          LOG("Kinematics", pWARN) << "*** The fractional deviation of "
            << percent_deviation << " % was allowed";
        }
      }

      accept = XSec > XSecMax*rnd->RndKine().Rndm();
      LOG("MEC", pINFO) << "Xsec, Max, Accept: " << XSec << ", "
        << XSecMax << ", " << accept;

      if ( accept ) {
        // Now that we've selected kinematics, we also need to choose the
        // isospin of the initial hit nucleon pair

        // Find out if we should use a pn initial state
        double myrand_pn = rnd->RndKine().Rndm();
        double pnFraction = dynamic_cast< const MartiniEricsonChanfrayMarteauMECPXSec2024* >( fXSecModel )
          ->PairRatio( interaction );

        LOG("MEC", pINFO) << "Test for pn: "
          << "; xsec = " << XSec << "; pn_fraction = " << pnFraction
          << "; random number val = " << myrand_pn;

        double myrand_pp = rnd->RndKine().Rndm();
        double ppFraction = 0 ;

	      if ( interaction->ProcInfo().IsEM() ) {
          // calculate ppFraction in the EM case
	        ppFraction = dynamic_cast< const SuSAv2MECPXSec* >( fXSecModel )->PairRatio( interaction ,"ppFraction");

          LOG("MEC", pINFO) << "Test for pp: "
            << "; xsec = " << XSec << "; pp_fraction = " << ppFraction
            << "; random number val = " << myrand_pp;
	      }

        if ( myrand_pn <= pnFraction ) {
          // yes it is, add a PN initial state to event record
          event->AddParticle(kPdgClusterNP, kIStNucleonTarget,
            1, -1, -1, -1, tempp4, v4);
          interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg( kPdgClusterNP );
        }
        else {
          // no it is not a PN, add either NN or PP initial state to event record (EM case).
          if ( interaction->ProcInfo().IsEM() ) {
            if ( myrand_pp <= ppFraction/(1. - pnFraction) ) {
              // record a PP pair:
              event->AddParticle(kPdgClusterPP, kIStNucleonTarget,
                                 1, -1, -1, -1, tempp4, v4);
              interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg( kPdgClusterPP );
            } else {
              // record a NN pair:
              event->AddParticle(kPdgClusterNN, kIStNucleonTarget,
                                 1, -1, -1, -1, tempp4, v4);
              interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg( kPdgClusterNN );
            }
          } else {
            // no it is not a PN, add either NN or PP initial state to event record (CC cases).
            if ( NuPDG > 0 ) {
              event->AddParticle(kPdgClusterNN, kIStNucleonTarget,
                                 1, -1, -1, -1, tempp4, v4);
              interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg( kPdgClusterNN );
            }
            else {
              event->AddParticle(kPdgClusterPP, kIStNucleonTarget,
                                 1, -1, -1, -1, tempp4, v4);
              interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg( kPdgClusterPP );
            }
          }
        }
      } // end if accept
    } // end if passes q3 test
  } // end while

  // -- finish lepton kinematics
  // If the code got here, then we accepted some kinematics
  // and we can proceed to generate the final state.

  // define coordinate system wrt neutrino: z along neutrino, xy perp

  // Cos theta gives us z, the rest in xy:
  double PlepZ = Plep * Costh;
  double PlepXY = Plep * TMath::Sqrt( 1. - TMath::Power(Costh,2) );

  // random rotation about unit vector for phi direction
  double phi = 2. * kPi * rnd->RndLep().Rndm();
  // now fill x and y from PlepXY
  double PlepX = PlepXY * TMath::Cos(phi);
  double PlepY = PlepXY * TMath::Sin(phi);

  // Rotate lepton momentum vector from the reference frame (x'y'z') where
  // {z':(neutrino direction), z'x':(theta plane)} to the LAB
  TVector3 unit_nudir = event->Probe()->P4()->Vect().Unit();
  TVector3 p3l( PlepX, PlepY, PlepZ );
  p3l.RotateUz( unit_nudir );

  // Lepton 4-momentum in LAB
  Elep = TMath::Sqrt( LepMass*LepMass + PlepX*PlepX + PlepY*PlepY + PlepZ*PlepZ );
  TLorentzVector p4l( p3l, Elep );

  // Figure out the final-state primary lepton PDG code
  int pdgc = interaction->FSPrimLepton()->PdgCode();
  int momidx = event->ProbePosition();

  // -- Store Values ------------------------------------------//
  // -- Interaction: Q2
  Q0 = Enu - Elep;
  Q2 = Q3*Q3 - Q0*Q0;
  double gy = Q0 / Enu;
  double gx = kinematics::Q2YtoX(Enu, 2 * kNucleonMass, Q2, gy);
  double gW = kinematics::XYtoW(Enu, 2 * kNucleonMass, gx, gy);

  interaction->KinePtr()->SetQ2(Q2, true);
  interaction->KinePtr()->Sety(gy, true);
  interaction->KinePtr()->Setx(gx, true);
  interaction->KinePtr()->SetW(gW, true);
  interaction->KinePtr()->SetFSLeptonP4(p4l);
  // in later methods
  // will also set the four-momentum and W^2 of the hadron system.

  // -- Lepton
  event->AddParticle( pdgc, kIStStableFinalState, momidx, -1, -1, -1, p4l, v4 );

  LOG("MEC", pDEBUG) << "~~~ LEPTON DONE ~~~";
}
//___________________________________________________________________________
void MECGenerator::GenerateNSVInitialHadrons(GHepRecord * event) const
{
    // We need a kinematic limits accept/reject loop here, so generating the
    // initial hadrons is combined with generating the recoil hadrons...

    LOG("MEC",pDEBUG) << "Generate Initial Hadrons - Start";

    Interaction * interaction = event->Summary();
    GHepParticle * neutrino = event->Probe();
    assert(neutrino);
    TLorentzVector p4nu(*neutrino->P4());

    // get final state primary lepton & its 4-momentum
    GHepParticle * fsl = event->FinalStatePrimaryLepton();
    assert(fsl);
    TLorentzVector p4l(*fsl->P4());

    // calculate 4-momentum transfer from these
    TLorentzVector Q4 = p4nu - p4l;

    // get the target two-nucleon cluster and nucleus.
    // the remnant nucleus is apparently set, except for its momentum.
    GHepParticle * target_nucleus = event->TargetNucleus();
    assert(target_nucleus);
    GHepParticle * initial_nucleon_cluster = event->HitNucleon();
    assert(initial_nucleon_cluster);
    GHepParticle * remnant_nucleus = event->RemnantNucleus();
    assert(remnant_nucleus);

    // -- make a two-nucleon system, then give them some momenta.

    // instantiate an empty local target nucleus, so I can use existing methods
    // to get a momentum from the prevailing Fermi-motion distribution
    Target tgt(target_nucleus->Pdg());

    // NucleonClusterConstituents is an implementation within this class, called with this
    // It using the nucleon cluster from the earlier tests for a pn state,
    // the method returns a vector of pdgs, which hopefully will be of size two.

    PDGCodeList pdgv = this->NucleonClusterConstituents(initial_nucleon_cluster->Pdg());
    assert(pdgv.size()==2);

    // These things need to be saved through to the end of the accept loop.
    bool accept = false;
    TVector3 p31i;
    TVector3 p32i;
    unsigned int iter = 0;

    int initial_nucleon_cluster_pdg = initial_nucleon_cluster->Pdg();
    int final_nucleon_cluster_pdg = 0;

    //e-scat case:
    if (neutrino->Pdg() == 11) {
      final_nucleon_cluster_pdg = initial_nucleon_cluster->Pdg();
    }
    //neutrino case
    else if (neutrino->Pdg() > 0) {
        if (initial_nucleon_cluster->Pdg() == kPdgClusterNP) {
            final_nucleon_cluster_pdg = kPdgClusterPP;
        }
        else if (initial_nucleon_cluster->Pdg() == kPdgClusterNN) {
            final_nucleon_cluster_pdg = kPdgClusterNP;
        }
        else {
            LOG("MEC", pERROR) << "Wrong pdg for a CC neutrino MEC interaction"
                << initial_nucleon_cluster->Pdg();
        }
    }
    else if (neutrino->Pdg() < 0) {
        if (initial_nucleon_cluster->Pdg() == kPdgClusterNP) {
            final_nucleon_cluster_pdg = kPdgClusterNN;
        }
        else if (initial_nucleon_cluster->Pdg() == kPdgClusterPP) {
            final_nucleon_cluster_pdg = kPdgClusterNP;
        }
        else {
            LOG("MEC", pERROR) << "Wrong pdg for a CC anti-neutrino MEC interaction"
                << initial_nucleon_cluster->Pdg();
        }
    }

    TLorentzVector p4initial_cluster;
    TLorentzVector p4final_cluster;
    TLorentzVector p4remnant_nucleus;
    double removalenergy1;
    double removalenergy2;

    //===========================================================================
    // Choose two nucleons from the prevailing fermi-motion distribution.
    // Some produce kinematically unallowed combinations initial cluster and Q2
    // Find out, and if so choose them again with this accept/reject loop.
    // Some kinematics are especially tough
    while(!accept){
        iter++;
        if(iter > kRjMaxIterations*1000) {
            // error if try too many times
            LOG("MEC", pWARN)
                << "Couldn't select a valid W, Q^2 pair after "
                << iter << " iterations";
            event->EventFlags()->SetBitNumber(kKineGenErr, true);
            genie::exceptions::EVGThreadException exception;
            exception.SetReason("Couldn't select initial hadron kinematics");
            exception.SwitchOnFastForward();
            throw exception;
        }

        // generate nucleons
        // tgt is a Target object for local use, just waiting to be filled.
        // this sets the pdg of each nucleon and its momentum from a Fermi-gas
        // Nieves et al. would use a local Fermi gas here, not this, but ok.
        // so momentum from global Fermi gas, local Fermi gas, or spectral function
        // and removal energy ~0.025 GeV, correlated with density, or from SF distribution
        tgt.SetHitNucPdg(pdgv[0]);
        fNuclModel->GenerateNucleon(tgt);
        p31i = fNuclModel->Momentum3();
        removalenergy1 = fNuclModel->RemovalEnergy();
        tgt.SetHitNucPdg(pdgv[1]);
        fNuclModel->GenerateNucleon(tgt);
        p32i = fNuclModel->Momentum3();
        removalenergy2 = fNuclModel->RemovalEnergy();

        // not sure -- could give option to use Nieves q-value here.

        // Now write down the initial cluster four-vector for this choice
        TVector3 p3i = p31i + p32i;
        double mass2 = PDGLibrary::Instance()->Find( initial_nucleon_cluster_pdg )->Mass();
        mass2 *= mass2;
        double energy = TMath::Sqrt(p3i.Mag2() + mass2);
        p4initial_cluster.SetPxPyPzE(p3i.Px(),p3i.Py(),p3i.Pz(),energy);

        // cast the removal energy as the energy component of a 4-vector for later.
        TLorentzVector tLVebind(0., 0., 0., -1.0 * (removalenergy1 + removalenergy2));

        // RIK: You might ask why is this the right place to subtract ebind?
        // It is okay. Physically, I'm subtracting it from q. The energy
        // transfer to the nucleon is 50 MeV less. the energy cost to put this
        // cluster on-shell. What Jan says he does in PRC.86.015504 is this:
        //   The nucleons are assumed to be in a potential well
        //     V = Efermi + 8 MeV.
        //   The Fermi energy is subtracted from each initial-state nucleon
        //   (I guess he does it dynamically based on Ef = p2/2M or so which
        //   is what we are doing above, on average). Then after the reaction,
        // another 8 MeV is subtracted at that point; a small adjustment to the
        // momentum is needed to keep the nucleon on shell.

        // calculate recoil nucleon cluster 4-momentum (tLVebind is negative)
        p4final_cluster = p4initial_cluster + Q4 + tLVebind;

        // Test if the resulting four-vector corresponds to a high-enough invariant mass.
        // Fail the accept if we couldn't put this thing on-shell.
        if (p4final_cluster.M() <
                PDGLibrary::Instance()->Find(final_nucleon_cluster_pdg )->Mass()) {
            accept = false;
        } else {
            accept = true;
        }

    }  // end accept loop

    // we got here if we accepted the final state two-nucleon system
    // so now we need to write everything to ghep

    // First the initial state nucleons.
    initial_nucleon_cluster->SetMomentum(p4initial_cluster);

    // and the remnant nucleus
    double Mi  = PDGLibrary::Instance()->Find(target_nucleus->Pdg() )-> Mass();
    remnant_nucleus->SetMomentum(-1.0*p4initial_cluster.Px(),
            -1.0*p4initial_cluster.Py(),
            -1.0*p4initial_cluster.Pz(),
            Mi - p4initial_cluster.E() + removalenergy1 + removalenergy2);

    // Now the final nucleon cluster.

    // Getting this v4 is a position, i.e. a position within the nucleus (?)
    // possibly it takes on a non-trivial value only for local Fermi gas
    // or for sophisticated treatments of intranuclear rescattering.
    TLorentzVector v4(*neutrino->X4());

    // Now write the (undecayed) final two-nucleon system
    GHepParticle p1(final_nucleon_cluster_pdg, kIStDecayedState,
            2, -1, -1, -1, p4final_cluster, v4);

    //p1.SetRemovalEnergy(removalenergy1 + removalenergy2);
    // The "bound particle" concept applies only to p or n.
    // Instead, add this directly to the remnant nucleon a few lines above.

    // actually, this is not an status1 particle, so it is not picked up
    // by the aggregator. anyway, the aggregator does not run until the very end.

    event->AddParticle(p1);

    interaction->KinePtr()->SetHadSystP4(p4final_cluster);
}
//___________________________________________________________________________
MECGenerator::Valencia2020Selection
MECGenerator::SelectValencia2020LeptonKinematics(GHepRecord* event) const
{
  Valencia2020Selection selection;
  Interaction* interaction = event->Summary();
  Kinematics* kinematics = interaction->KinePtr();
  const auto vXSec = dynamic_cast<const Valencia2020MECPXSec*>(fXSecModel);
  const bool nuwro = vXSec && vXSec->NuWroCompatible();
  const bool nuwro_charge_and_energy = nuwro || fValenciaNuWroChargeAndEnergy;
  {
    // Valencia2020 chooses the nucleon cluster itself; an interaction that
    // already carries one comes from SetDiNucleonCode=true, whose per-cluster
    // splines drop 3p3h. Configuration error: stop at the first event.
    const int hit = interaction->InitState().Tgt().HitNucPdg();
    if (pdg::IsNucleonCluster(hit)) {
      LOG("MEC", pFATAL) << "Valencia2020 requires inclusive MEC interactions; got hit"
        " nucleon-cluster code " << hit << ". Set SetDiNucleonCode=false in"
        " MECInteractionListGenerator for this tune and regenerate splines.";
      exit(78);
    }
  }
  if (nuwro_charge_and_energy && fValenciaRemovalEnergy && !fValenciaRemovalIgnored) {
    fValenciaRemovalIgnored = true;
    LOG("MEC", pWARN) << "Valencia2020-RemovalEnergy=true is ignored with NuWro primary energy accounting.";
  }

  double Enu = interaction->InitState().ProbeE(kRfLab);
  int NuPDG = interaction->InitState().ProbePdg();

  TLorentzVector v4(*event->Probe()->X4());
  TLorentzVector tempp4(0., 0., 0., 0.);

  double Costh = 0.0;
  double CosthMax = 1.0;
  double CosthMin = -1.0;

  double T = 0.0;
  double LepMass = interaction->FSPrimLepton()->Mass();
  double TMax = Enu - LepMass;
  double TMin = 0.0;

  double Plep = 0.0;
  double Elep = 0.0;
  double Q0 = 0.0;
  double Q3 = 0.0;
  double Q2 = 0.0;

  double q3max = (fQ3Max > 0.0) ? fQ3Max : 1.2;

  if (Enu < q3max) {
    TMin = 0.;
    CosthMin = -1.;
  } else {
    TMin = TMath::Sqrt(TMath::Power(LepMass, 2) + TMath::Power(Enu - q3max, 2)) - LepMass;
    CosthMin = TMath::Sqrt(1. - TMath::Power(q3max / Enu, 2));
  }

  RandomGen* rnd = RandomGen::Instance();
  bool accept = false;
  unsigned int iter = 0;
  unsigned int maxIter = kRjMaxIterations;

  const auto key = std::make_tuple(interaction->InitState().Tgt().Pdg(), NuPDG, Enu, fXSecModel);
  auto found = fValenciaMaxima.find(key);
  double XSecMax;
  if (found != fValenciaMaxima.end()) XSecMax = found->second;
  else {
    // Inflation > 1 only after an underestimate was caught at some energy.
    const auto proposal = [&](const Interaction* i) {
      if (!vXSec) return fXSecModel->XSec(i,kPSTlctl);
      const auto w=vXSec->ProposalWeights(i);
      return std::accumulate(w.begin(),w.end(),0.);
    };
    XSecMax = fValenciaEnvelopeInflation *
      utils::mec::GetMaxXSecTlctl(proposal, *interaction, 0.001, 2.0);
    // The layered scan can miss the thin support just above the MEC onset.
    // Fall back to a dense scan of the exact box sampled below.
    if (!(XSecMax > 0.) || !std::isfinite(XSecMax)) {
      XSecMax = Valencia2020DenseEnvelope(*interaction, TMin, TMax, CosthMin, q3max);
      ++fValenciaDenseFallbacks;
      LOG("MEC", pWARN) << "Valencia2020: layered envelope scan found no support at E = "
        << Enu << " GeV; dense scan gives " << XSecMax;
    }
    // Bound the cache for continuous-energy beams; never approximate energy keys.
    if (fValenciaMaxima.size() >= 256) fValenciaMaxima.clear();
    fValenciaMaxima[key] = XSecMax;
  }
  if (!(XSecMax > 0.) || !std::isfinite(XSecMax))
    SkipValencia2020Event(event, kKineGenErr,
      "no Valencia2020 support in the sampled (Tl, cos) box at this energy");


  while (!accept) {
    ++iter;
    if (iter > maxIter) {
      LOG("MEC", pWARN) << "Valencia2020: Couldn't select valid (Tl, Costh) after " << iter << " iterations";
      SkipValencia2020Event(event, kKineGenErr,
        "couldn't select Valencia2020 lepton kinematics within the iteration limit");
    }

    T = TMin + (TMax - TMin) * rnd->RndKine().Rndm();
    Costh = CosthMin + (CosthMax - CosthMin) * rnd->RndKine().Rndm();

    Plep = TMath::Sqrt(T * (T + 2.0 * LepMass));
    Q3 = TMath::Sqrt(Plep * Plep + Enu * Enu - 2.0 * Plep * Enu * Costh);
    Q0 = Enu - (T + LepMass);
    Q2 = Q3 * Q3 - Q0 * Q0;

    if (Q3 < q3max && (nuwro || Q2 >= genie::controls::kMinQ2Limit)) {
      kinematics->SetKV(kKVTl, T);
      kinematics->SetKV(kKVctl, Costh);

      std::array<double,4> weights{};
      double x_tot=0.;
      if (vXSec) {
        weights=vXSec->ProposalWeights(interaction);
        x_tot=std::accumulate(weights.begin(),weights.end(),0.);
      } else {
        x_tot = fXSecModel->XSec(interaction, kPSTlctl);
      }

      if (x_tot > XSecMax) {
        // Envelope too small: rebuild it densely, never below 2x this point,
        // and restart the draw, so this event is sampled correctly. Raise the
        // inflation applied to all later new envelopes by the same ratio, so
        // continuous-energy beams (which never reuse a cache entry) are
        // protected too. Events accepted before this point used a bound that
        // was too small somewhere; the count is in the end-of-job summary.
        const double rebuilt = std::max(2.*x_tot,
          Valencia2020DenseEnvelope(*interaction, TMin, TMax, CosthMin, q3max));
        fValenciaEnvelopeInflation *= rebuilt/XSecMax;
        ++fValenciaEnvelopeRaises;
        LOG("MEC", pWARN) << "Valencia2020 rejection bound exceeded at E = " << Enu
          << " GeV: " << x_tot << " > " << XSecMax << "; envelope raised to " << rebuilt
          << ", envelope inflation for new energies now " << fValenciaEnvelopeInflation
          << ". Earlier events may have used a bound that was too small.";
        XSecMax = rebuilt;
        fValenciaMaxima[key] = XSecMax;
        continue;
      }

      accept = (x_tot > XSecMax * rnd->RndKine().Rndm());

      if (accept) {
        double pick = rnd->RndKine().Rndm()*x_tot;
        selection.channel = 3;
        for (int ch = 0; ch < 4; ++ch) {
          pick -= weights[ch];
          if (pick < 0.) { selection.channel = ch; break; }
        }
        const bool antinu = NuPDG < 0;
        if (vXSec && vXSec->NuWroNative()) {
          // Sample the finite trials directly for events, including in the
          // very narrow low-transfer tail. Reject only this MEC proposal.
          accept=utils::valencia2020::NuWroPassesTrials(interaction->InitState().Tgt(),
            antinu,selection.channel,Q0,Q3,49,rnd->RndHadro());
          if (!accept) continue;
          x_tot=vXSec->XSec(interaction,kPSTlctl);
        }
        const int proton = kPdgProton, neutron = kPdgNeutron;
        if (selection.channel == 0) {
          selection.initial = {neutron, proton};
          selection.final = {proton, proton};
        } else if (selection.channel < 3) {
          selection.initial = {neutron, neutron};
          selection.final = selection.channel == 1 ?
            std::vector<int>{neutron, proton} : std::vector<int>{proton, neutron};
        } else {
          const Target& target = interaction->InitState().Tgt();
          double charge_weights[4], total = 0.;
          for (int z = 0; z <= 3; ++z) {
            charge_weights[z] = nuwro_charge_and_energy ?
              utils::valencia2020::NuWroThreeBodyChargeWeight(target.Z(),target.N(),z,antinu) :
              utils::valencia2020::ThreeBodyChargeWeight(target.Z(),target.N(),z,antinu);
            total += charge_weights[z];
          }
          if (!(total > 0.)) throw std::runtime_error("Valencia2020: no allowed 3p3h charge state");
          double draw = rnd->RndKine().Rndm()*total;
          int finalZ = 0;
          for (; finalZ < 3; ++finalZ) {
            draw -= charge_weights[finalZ];
            if (draw < 0.) break;
          }
          const int initialZ = finalZ + (antinu ? 1 : -1);
          selection.initial.assign(3, neutron);
          selection.final.assign(3, neutron);
          for (int i = 0; i < initialZ; ++i) selection.initial[i] = proton;
          for (int i = 0; i < finalZ; ++i) selection.final[i] = proton;
          // NuWro labels the fixed n,p,p decay slots with neutrons first.
          if (nuwro && vXSec->NuWroNative()) std::reverse(selection.final.begin(), selection.final.end());
        }
        // Charge-conjugate the 2p2h labels, preserving forward/backward roles.
        if (antinu && selection.channel < 3) {
          for (int& pdgc : selection.initial) pdgc = pdg::SwitchProtonNeutron(pdgc);
          for (int& pdgc : selection.final) pdgc = pdg::SwitchProtonNeutron(pdgc);
        }
        // NuWro's first incoming member remains a neutron for nn production.
        // Its species sets the common kinetic Fermi threshold.
        if (nuwro && antinu && selection.channel == 0)
          selection.initial = {neutron,proton};
        const int initialZ = std::count(selection.initial.begin(), selection.initial.end(), proton);
        const int cluster = (selection.initial.size() == 2 ? kPdgClusterNN : kPdgClusterNNN) + initialZ;
        event->AddParticle(cluster, kIStNucleonTarget, event->TargetNucleusPosition(),
          -1, -1, -1, tempp4, v4);
        interaction->InitStatePtr()->TgtPtr()->SetHitNucPdg(cluster);
        const int finalZ = std::count(selection.final.begin(), selection.final.end(), proton);
        interaction->ExclTagPtr()->SetNNucleons(finalZ, selection.final.size()-finalZ);
        event->SetDiffXSec(x_tot, kPSTlctl);
      }
    }
  }

  double PlepZ = Plep * Costh;
  double PlepXY = Plep * TMath::Sqrt(std::max(0., 1. - Costh * Costh));
  double phi = 2. * kPi * rnd->RndLep().Rndm();
  double PlepX = PlepXY * TMath::Cos(phi);
  double PlepY = PlepXY * TMath::Sin(phi);

  TVector3 unit_nudir = event->Probe()->P4()->Vect().Unit();
  TVector3 p3l(PlepX, PlepY, PlepZ);
  p3l.RotateUz(unit_nudir);

  Elep = TMath::Sqrt(LepMass * LepMass + p3l.Mag2());
  TLorentzVector p4l(p3l, Elep);

  int pdgc = interaction->FSPrimLepton()->PdgCode();
  int momidx = event->ProbePosition();

  Q0 = Enu - Elep;
  Q2 = Q3 * Q3 - Q0 * Q0;
  double gy = Q0 / Enu;
  double gx = kinematics::Q2YtoX(Enu, 2 * kNucleonMass, Q2, gy);
  double gW = kinematics::XYtoW(Enu, 2 * kNucleonMass, gx, gy);

  interaction->KinePtr()->SetQ2(Q2, true);
  interaction->KinePtr()->Sety(gy, true);
  interaction->KinePtr()->Setx(gx, true);
  interaction->KinePtr()->SetW(gW, true);
  interaction->KinePtr()->SetFSLeptonP4(p4l);

  event->AddParticle(pdgc, kIStStableFinalState, momidx, -1, -1, -1, p4l, v4);
  // CC V-A helicity of the primary lepton, as in the NSV and Empirical branches.
  utils::SetPrimaryLeptonPolarization(event);
  return selection;
}
//___________________________________________________________________________
void MECGenerator::GenerateValencia2020Hadrons(
  GHepRecord* event, const Valencia2020Selection& selection) const
{
  using namespace utils::valencia2020;
  Interaction* interaction = event->Summary();
  GHepParticle* target_particle = event->TargetNucleus();
  Target target(target_particle->Pdg());
  const auto vXSec = dynamic_cast<const Valencia2020MECPXSec*>(fXSecModel);
  const bool nuwro = vXSec && vXSec->NuWroCompatible();
  const NuWroDensity* density = nuwro ? &NuWroDensityFor(target.Z(),target.N()) : nullptr;
  const bool nuwro_energy = nuwro || fValenciaNuWroChargeAndEnergy;
  if (!nuwro && fNuclModel->ModelType(target) != kNucmLocalFermiGas)
    throw std::runtime_error("Valencia2020 paper hadronizer requires LocalFGM");

  TLorentzVector vertex = *event->Probe()->X4();
  double radius = vertex.Vect().Mag(); // GENIE intranuclear coordinates: fm
  const TLorentzVector q = *event->Probe()->P4() - *event->FinalStatePrimaryLepton()->P4();
  const TLorentzVector target_p4 = *target_particle->P4();
  const int count = selection.final.size();
  const bool native_three = nuwro && vXSec->NuWroNative() && count == 3;
  const int initialZ = std::count(selection.initial.begin(), selection.initial.end(), kPdgProton);
  const int finalZ = std::count(selection.final.begin(), selection.final.end(), kPdgProton);
  const int remnant_pdg = pdg::IonPdgCode(target.A()-count, target.Z()-initialZ);
  if (!PDGLibrary::Instance()->Find(remnant_pdg, false))
    throw std::runtime_error("Valencia2020: residual nucleus missing from PDG catalogue");

  double masses[3] = {}, kf[3] = {}, ef[3] = {};
  double threshold = 0.;
  for (int i = 0; i < count; ++i) {
    const int decay_species = native_three ? (i == 0 ? kPdgNeutron : kPdgProton) : selection.final[i];
    masses[i] = PDGLibrary::Instance()->Find(decay_species)->Mass();
    threshold += masses[i];
  }

  RandomGen* random = RandomGen::Instance();
  TRandom& rng = random->RndHadro();
  // Native 3p3h inherits PB from an independent 2p2h lepton proposal. A
  // positive two-body response clears that flag after a successful hadronic
  // trial. Reproduce its marginal distribution explicitly, without global
  // mutable state or changing this event's accepted lepton/channel.
  bool nuwro_three_pauli = false;
  if (nuwro && count == 3) {
    nuwro_three_pauli = true;
    Interaction auxiliary(*interaction);
    const double E=interaction->InitState().ProbeE(kRfLab);
    const double ml=interaction->FSPrimLepton()->Mass();
    const double width=E-ml-vXSec->EnergyShift(interaction);
    if (width > 0.) {
      const double T=width*rng.Rndm(), p=std::sqrt(T*(T+2.*ml));
      const double cmin=p>0. ? std::max(-1.,(E*E+p*p-1.44)/(2.*E*p)) : 2.;
      if (cmin < 1.) {
        auxiliary.KinePtr()->SetKV(kKVTl,T);
        auxiliary.KinePtr()->SetKV(kKVctl,cmin+(1.-cmin)*rng.Rndm());
        double pp,np,pn,three,total;
        // Full tables: a channel-isolation overlay must not force the flag on.
        vXSec->GetUnmaskedRawChannelCrossSections(&auxiliary,pp,np,pn,three,total);
        nuwro_three_pauli = pp+np+pn <= 0.;
        if (vXSec->NuWroNative() && !nuwro_three_pauli) {
          const auto weights=NuWroChannelWeights({{pp,np,pn,0.}});
          double pick=rng.Rndm()*(pp+np+pn);
          int ch=0;
          for (; ch<2; ++ch) { pick-=weights[ch]; if (pick<0.) break; }
          const double c=auxiliary.Kine().GetKV(kKVctl);
          const double q3=std::sqrt(std::max(0.,E*E+p*p-2.*E*p*c));
          // A successful 50th proposal still clears the native Pauli flag.
          nuwro_three_pauli=!NuWroPassesTrials(target,auxiliary.InitState().ProbePdg()<0,
                                              ch,E-ml-T,q3,50,rng);
        }
      }
    }
    ++fValenciaNuWro3p3h;
    if (nuwro_three_pauli) ++fValenciaNuWro3p3hPauli;
  }
  TLorentzVector initial_p4, system_p4, remnant_p4;
  std::vector<TLorentzVector> daughters(count);
  bool accepted = false;
  // Keep the accepted lepton and channel fixed throughout hadronic retries.
  // The vertex and initial momenta form one joint proposal, as in NuWro.
  // A surface vertex can have no kinematically allowed initial configuration;
  // holding it fixed would exhaust retries even for a valid inclusive point.
  // The compatible Ar40 antineutrino tail can accept only about 2e-5 of
  // proposals. Allow more trials without discarding/reselecting the accepted
  // lepton/channel (which would bias its distribution).
  // Same budget in both prescriptions (Default was 1e5, which could exhaust
  // on low-acceptance Ar40 antineutrino points).
  const int max_hadronic_trials = 1000000;
  // Valencia2020-RemovalEnergy: the lepton point and channel come from the
  // Valencia response, which has support from q0 just above the target
  // Q-value, while paying the removal energies needs roughly q0 > sum(E_rm)
  // (~50-90 MeV). Below that no hadronic configuration exists. Rather than
  // burn the whole budget and drop the event (biasing the MEC rate and the
  // low-q0 edge), try a limited number of trials with the charge, then keep
  // the event with the uncharged Sect. III.2 construction and count it.
  const int removal_trials = 20000;
  bool charge_removal = !nuwro_energy && fValenciaRemovalEnergy;
  for (int attempt = 0; attempt < max_hadronic_trials && !accepted; ++attempt) {
    if (charge_removal && attempt == removal_trials) {
      charge_removal = false;
      ++fValenciaRemovalFallbacks;
      LOG("MEC", pWARN) << "Valencia2020: energy transfer q0=" << q.E()
        << " GeV cannot pay the nuclear removal energy for channel " << selection.channel
        << "; generating this event without the charge (fallback "
        << fValenciaRemovalFallbacks << ").";
    }
    if (nuwro) {
      vertex.SetVect(density->SampleVertex(rng));
      radius = vertex.Vect().Mag();
    } else if (attempt > 0) {
      vertex.SetVect(fValenciaVertexGenerator->GenerateVertex(interaction, target.A()));
      radius = vertex.Vect().Mag();
    }
    double fermi_threshold = 0.;
    for (int i = 0; i < count; ++i) {
      kf[i] = nuwro ? density->FermiMomentum(selection.final[i],radius) :
        fNuclModel->LocalFermiMomentum(target, selection.final[i], radius);
      ef[i] = std::sqrt(masses[i]*masses[i] + kf[i]*kf[i]);
      fermi_threshold += ef[i];
    }
    double common_kf=0., common_kinetic_fermi=0.;
    if (nuwro || (nuwro_energy && count == 2)) {
      // NuWro's first incoming nucleon is a neutron for both np and nn pairs.
      const int species=count==2 ? (initialZ == 2 ? kPdgProton : kPdgNeutron) :
        (rng.Rndm() < double(target.Z())/target.A() ? kPdgProton:kPdgNeutron);
      common_kf = nuwro ? density->FermiMomentum(species,radius) :
        fNuclModel->LocalFermiMomentum(target,species,radius);
      const double average_mass=.5*(PDGLibrary::Instance()->Find(kPdgProton)->Mass()
                                  +PDGLibrary::Instance()->Find(kPdgNeutron)->Mass());
      common_kinetic_fermi=std::sqrt(average_mass*average_mass+common_kf*common_kf)-average_mass;
      // Only the backward daughter has the native two-body kinetic cut.
      // Three-body blocking is applied in the CM, below.
      if (nuwro) fermi_threshold=threshold;
    }
    initial_p4.SetPxPyPzE(0.,0.,0.,0.);
    std::vector<TVector3> momenta(count);
    double removal_energy = 0.;
    for (int i=0; i<count; ++i) {
      const int pdgc=selection.initial[i];
      target.SetHitNucPdg(pdgc);
      if (nuwro) momenta[i]=NuWroFermiSphere(rng,count==3 ? common_kf : density->FermiMomentum(pdgc,radius));
      else {
        fNuclModel->GenerateNucleon(target, radius);
        momenta[i]=fNuclModel->Momentum3();
        removal_energy += fNuclModel->RemovalEnergy();
      }
    }
    if (nuwro && count==2) {
      if (momenta[0].Mag() > .246 && momenta[1].Mag() > .246) continue;
      if (momenta[0].Mag2() < momenta[1].Mag2()) std::swap(momenta[0],momenta[1]);
    }
    double initial_kinetic=0.;
    for (int i=0; i<count; ++i) {
      // Native 3p3h builds the incoming energy with MN (the proton mass)
      // for all three momenta before it samples n,p,p decay phase space.
      const int pdgc = native_three ? kPdgProton : selection.initial[i];
      const TVector3& momentum=momenta[i];
      const double mass = PDGLibrary::Instance()->Find(pdgc)->Mass();
      const double energy=std::sqrt(mass*mass+momentum.Mag2());
      initial_kinetic+=energy-mass;
      initial_p4 += TLorentzVector(momentum,energy);
    }
    // Native excess-energy cap (kaskada_w=7 MeV). Assign removed energy to
    // the remnant through the effective initial cluster, preserving closure.
    if (nuwro_energy && count==2)
      initial_p4.SetE(initial_p4.E()-std::max(0.,initial_kinetic-2.*common_kinetic_fermi-.007));
    // Optional GENIE-native bookkeeping (Default only): the effective initial
    // cluster pays the nuclear-model removal energies, so the hadronic system
    // has that much less energy and the residual nucleus that much more.
    // Four-momentum closure is unchanged.
    if (charge_removal)
      initial_p4.SetE(initial_p4.E()-removal_energy);
    // Sect. III.2: independent on-shell initial nucleons, without the legacy
    // fixed-mass pair or a second removal-energy subtraction.
    system_p4 = initial_p4 + q;
    remnant_p4 = target_p4 - initial_p4;
    if (system_p4.E() <= fermi_threshold || system_p4.M2() <= threshold*threshold ||
        remnant_p4.E() <= 0. || remnant_p4.M2() <= 0.) continue;
    const double W = system_p4.M();
    const TVector3 boost = system_p4.BoostVector();

    if (count == 2) {
      const double e1 = (W*W + masses[0]*masses[0] - masses[1]*masses[1])/(2.*W);
      const double e2 = W-e1;
      const double pstar = std::sqrt(std::max(0., e1*e1-masses[0]*masses[0]));
      double lower, upper;
      if (nuwro) {
        lower=0.; upper=1.;
        const double gamma=1./std::sqrt(1.-boost.Mag2());
        const double denom=gamma*boost.Mag()*pstar;
        if (gamma*e2 <= masses[1]+common_kinetic_fermi) continue;
        if (denom > 1.e-14) upper=std::min(1.,(gamma*e2-masses[1]-common_kinetic_fermi)/denom);
      } else if (!PauliAngularRange(boost.Mag(), pstar, e1, e2, ef[0], ef[1], lower, upper)) continue;
      const int angular_channel=nuwro ? NuWroAngularChannel(selection.channel,interaction->InitState().ProbePdg()<0) : selection.channel;
      const double c = SampleForwardCosine(rng, fValenciaP[angular_channel],
        fValenciaL[angular_channel], lower, upper);
      const double phi = 2.*kPi*rng.Rndm();
      const double sine = std::sqrt(std::max(0., 1.-c*c));
      TVector3 direction(sine*std::cos(phi), sine*std::sin(phi), c);
      // In the zero-boost limit all lab energies are angle independent.
      TVector3 axis = boost.Mag2() > 1.e-28 ? boost.Unit() : q.Vect().Unit();
      if (axis.Mag2() == 0.) axis.SetXYZ(0.,0.,1.);
      direction.RotateUz(axis);
      daughters[0] = TLorentzVector(pstar*direction, e1);
      daughters[1] = TLorentzVector(-pstar*direction, e2);
      daughters[0].Boost(boost);
      daughters[1].Boost(boost);
      accepted = nuwro ? daughters[1].E() > masses[1]+common_kinetic_fermi :
        daughters[0].E() > ef[0] && daughters[1].E() > ef[1];
    } else {
      if (!fPhaseSpaceGenerator.SetDecay(system_p4, count, masses)) continue;
      // ROOT's default (non-Fermi) Raubold-Lynch weight is normalised by a
      // rigorous product-of-maxima bound: Generate() returns a weight <= 1.
      // Unweight first, then condition on all three lab Pauli thresholds.
      int pauli_trials=0;
      for (int decay = 0; decay < 10000 && !accepted; ++decay) {
        const double weight = fPhaseSpaceGenerator.Generate();
        if (!(weight >= 0.) || weight > 1.+1.e-12)
          throw std::runtime_error("Valencia2020: invalid three-body phase-space weight");
        if (rng.Rndm() >= weight) continue;
        ++pauli_trials;
        accepted = true;
        for (int i = 0; i < count; ++i) {
          daughters[i] = *fPhaseSpaceGenerator.GetDecay(i);
          if (nuwro) {
            // Match native CM trials, including retaining the last decay
            // after mec_pb_trials=30. All daughters remain on shell here.
            if (nuwro_three_pauli && pauli_trials < 30) {
              TLorentzVector cm=daughters[i]; cm.Boost(-boost);
              if (cm.P() < common_kf) accepted=false;
            }
          } else if (daughters[i].E() <= ef[i]) accepted = false;
        }
      }
      if (accepted && native_three) {
        // NuWro preserves each lab three-momentum when it sets the final PDG
        // code. Give the corresponding change in energy to the GENIE remnant.
        system_p4.SetPxPyPzE(0.,0.,0.,0.);
        for (int i=0; i<count; ++i) {
          const double mass = PDGLibrary::Instance()->Find(selection.final[i])->Mass();
          daughters[i].SetVectM(daughters[i].Vect(), mass);
          system_p4 += daughters[i];
        }
        initial_p4 = system_p4 - q;
        remnant_p4 = target_p4 - initial_p4;
        accepted = remnant_p4.E() > 0. && remnant_p4.M2() > 0.;
      }
    }
  }
  if (!accepted) {
    std::ostringstream reason;
    reason << "exhausted " << max_hadronic_trials << " hadronic trials at fixed lepton/channel:"
      << " channel=" << selection.channel << " radius=" << radius
      << " q0=" << q.E() << " q3=" << q.P()
      << " kf0=" << kf[0] << " kf1=" << kf[1] << " kf2=" << kf[2]
      << " last_initial=" << initial_p4.E() << "," << initial_p4.P()
      << " last_system=" << system_p4.E() << "," << system_p4.P();
    ++fValenciaSkippedHadronic;
    SkipValencia2020Event(event, kHadroSysGenErr, reason.str());
  }
  ++fValenciaGenerated;
  if (charge_removal) ++fValenciaRemovalCharged;
  fValenciaConsecutiveSkips = 0;

  event->HitNucleon()->SetMomentum(initial_p4);
  event->Probe()->SetPosition(vertex);
  event->FinalStatePrimaryLepton()->SetPosition(vertex);
  event->HitNucleon()->SetPosition(vertex);
  interaction->InitStatePtr()->TgtPtr()->SetHitNucP4(initial_p4);
  event->AddParticle(remnant_pdg, kIStStableFinalState, event->TargetNucleusPosition(),
    -1, -1, -1, remnant_p4, vertex);
  const int recoil_pdg = (count == 2 ? kPdgClusterNN : kPdgClusterNNN) + finalZ;
  event->AddParticle(recoil_pdg, kIStDecayedState, event->HitNucleonPosition(),
    -1, -1, -1, system_p4, vertex);
  const int recoil_position = event->ParticlePosition(recoil_pdg, kIStDecayedState);
  for (int i = 0; i < count; ++i)
    event->AddParticle(selection.final[i], kIStHadronInTheNucleus, recoil_position,
      -1, -1, -1, daughters[i], vertex);
  interaction->KinePtr()->SetHadSystP4(system_p4);
}
//___________________________________________________________________________
double MECGenerator::Valencia2020DenseEnvelope(const Interaction & in,
  double TMin, double TMax, double CosthMin, double q3max) const
{
  // Brute-force maximum of the same function and box that
  // SelectValencia2020LeptonKinematics samples, followed by a local zoom
  // around the best grid point. Returns 2x the maximum found (same safety
  // factor as the layered scan), or 0 if the density vanishes everywhere.
  const auto vXSec = dynamic_cast<const Valencia2020MECPXSec*>(fXSecModel);
  const bool nuwro = vXSec && vXSec->NuWroCompatible();
  Interaction probe(in);
  const double Enu = in.InitState().ProbeE(kRfLab);
  const double LepMass = in.FSPrimLepton()->Mass();
  const auto density = [&](double T, double c) {
    if (T < TMin || T > TMax || c < CosthMin || c > 1.) return 0.;
    const double P = std::sqrt(T*(T+2.*LepMass));
    const double Q3 = std::sqrt(std::max(0., P*P + Enu*Enu - 2.*P*Enu*c));
    const double Q0 = Enu - (T + LepMass);
    if (!(Q3 < q3max && (nuwro || Q3*Q3-Q0*Q0 >= genie::controls::kMinQ2Limit))) return 0.;
    probe.KinePtr()->SetKV(kKVTl, T);
    probe.KinePtr()->SetKV(kKVctl, c);
    if (vXSec) {
      const auto w=vXSec->ProposalWeights(&probe);
      return std::accumulate(w.begin(),w.end(),0.);
    }
    return fXSecModel->XSec(&probe, kPSTlctl);
  };
  const int nT = 240, nc = 240;
  const double dT = (TMax-TMin)/nT, dc = (1.-CosthMin)/nc;
  double best = 0., bestT = TMin, bestc = 1.;
  const auto visit = [&](double T, double c) {
    const double value = density(T, c);
    if (std::isfinite(value) && value > best) { best = value; bestT = T; bestc = c; }
  };
  for (int i = 0; i <= nT; ++i)
    for (int j = 0; j <= nc; ++j) visit(TMin + i*dT, CosthMin + j*dc);
  // Forward peak and threshold edge are narrow: add dedicated lines.
  for (double eps : {1.e-3, 1.e-4, 1.e-5})
    for (int i = 0; i <= nT; ++i) visit(TMin + i*dT, 1.-eps);
  for (int k = 1; k <= 200; ++k)
    for (int j = 0; j <= nc; ++j) visit(TMax - k*1.e-4, CosthMin + j*dc);
  // Local zoom around the best point.
  for (int i = -40; i <= 40; ++i)
    for (int j = -40; j <= 40; ++j) visit(bestT + i*dT/40., bestc + j*dc/40.);
  return 2.*best;
}
//___________________________________________________________________________
void MECGenerator::SkipValencia2020Event(GHepRecord * event, int flag,
  const std::string & reason) const
{
  ++fValenciaSkipped;
  ++fValenciaConsecutiveSkips;
  event->EventFlags()->SetBitNumber(flag, true);
  LOG("MEC", pWARN) << "Valencia2020: skipping event (" << reason
    << "). Skipped " << fValenciaSkipped << ", generated " << fValenciaGenerated
    << " so far. Skipped events are regenerated from scratch, so a large"
       " skip fraction biases the MEC rate.";
  // Not subject to message thresholds, so "whisper" runs still see skips.
  if (fValenciaSkipped <= 20 || fValenciaSkipped % 1000 == 0)
    std::cerr << "[Valencia2020] skipped event #" << fValenciaSkipped << ": " << reason << std::endl;
  if (fValenciaConsecutiveSkips >= 100000) {
    // Last-resort backstop. gevgen at a fixed initial state stops gracefully
    // (and saves) long before this; GMCJDriver-based runs (flux or target
    // mix, gevgen_fnal, ...) keep throwing neutrinos and cannot stop
    // otherwise. Reaching this means MEC is impossible everywhere sampled.
    LOG("MEC", pFATAL) << "Valencia2020: " << fValenciaConsecutiveSkips
      << " consecutive events skipped without a success; stopping the job."
      " The output file of this run is not saved. Last reason: " << reason;
    std::cerr << "[Valencia2020] stopping after " << fValenciaConsecutiveSkips
      << " consecutive skipped events (no MEC event can be generated). Last reason: "
      << reason << std::endl;
    this->PrintValencia2020Summary();
    std::cerr << std::flush;
    // exit() would run GENIE's global algorithm-pool teardown while this
    // algorithm is on the stack (aborts); leave immediately with status 1.
    std::_Exit(1);
  }
  if (fValenciaConsecutiveSkips == 1000) {
    // Every attempt is failing (e.g. a fixed energy with no realizable
    // phase space). Do not exit() here: that would skip the application's
    // output Save(). gevgen at a fixed initial state stops gracefully after
    // 20 failed events (~2000 skips) and saves; the hard stop is at 1e5.
    LOG("MEC", pFATAL) << "Valencia2020: 1000 consecutive events skipped without a"
      " success. Last reason: " << reason;
    std::cerr << "[Valencia2020] 1000 consecutive events skipped without a success;"
      " MEC cannot be generated at these kinematics. Last reason: " << reason << std::endl;
  }
  genie::exceptions::EVGThreadException exception;
  exception.SetReason("Valencia2020: " + reason);
  exception.SwitchOnFastForward();
  throw exception;
}
//___________________________________________________________________________
void MECGenerator::Configure(const Registry & config)
{
    Algorithm::Configure(config);
    this->LoadConfig();
}
//___________________________________________________________________________
void MECGenerator::Configure(string config)
{
    Algorithm::Configure(config);
    this->LoadConfig();
}
//___________________________________________________________________________
void MECGenerator::LoadValencia2020Config() const
{
    const char* channels[] = {"pp", "np", "pn"};
    const double defaultP[] = {0.77, 0.70, 0.80};
    const int defaultL[] = {4, 3, 4};
    for (int i = 0; i < 3; ++i) {
      GetParamDef(std::string("Valencia2020-")+channels[i]+"-P", fValenciaP[i], defaultP[i]);
      GetParamDef(std::string("Valencia2020-")+channels[i]+"-l", fValenciaL[i], defaultL[i]);
      if (!std::isfinite(fValenciaP[i]) || std::abs(fValenciaP[i]) > 1. ||
          fValenciaL[i] < 1 || fValenciaL[i] > 10)
        throw std::invalid_argument("Valencia2020: require P in [-1,1], l in [1,10]");
    }
    GetParamDef("Valencia2020-RemovalEnergy", fValenciaRemovalEnergy, false);
    GetParamDef("Valencia2020-NuWroChargeAndEnergy", fValenciaNuWroChargeAndEnergy, false);
    fValenciaVertexGenerator = dynamic_cast<const VertexGenerator *>(
      this->SubAlg("Valencia2020-VertexGenerator"));
    assert(fValenciaVertexGenerator);
}
//___________________________________________________________________________
void MECGenerator::LoadConfig(void)
{
    fValenciaMaxima.clear();
    fValenciaVertexGenerator = nullptr;
    fNuclModel = 0;
    RgKey nuclkey = "NuclearModel";
    fNuclModel = dynamic_cast<const NuclearModelI *> (this->SubAlg(nuclkey));
    assert(fNuclModel);

    GetParamDef( "MaxXSec-SafetyFactor", fSafetyFactor, 1.6 ) ;
    GetParam( "MaxXSec-FunctionCalls", fFunctionCalls ) ;
    GetParam( "MaxXSec-RelativeTolerance", fRelTolerance ) ;
    GetParam( "MaxXSec-MinScanPointsTmu", fMinScanPointsTmu ) ;
    GetParam( "MaxXSec-MinScanPointsCosth", fMinScanPointsCosth ) ;

    GetParam( "NSV-Q3Max", fQ3Max ) ;

    // Maximum allowed percentage deviation from the maximum cross section used
    // in the accept/reject loop for selecting lepton kinematics for SuSAv2.
    // Similar to the tolerance used by QELEventGenerator.
    GetParamDef( "SuSA-MaxXSec-DiffTolerance", fSuSAMaxXSecDiffTolerance, 999999. );
}
//___________________________________________________________________________
double MECGenerator::GetXSecMaxTlctl( const Interaction & in,
				      const Range1D_t & Tl_range,
				      const Range1D_t & ctl_range ) const {

  auto min = std::unique_ptr<ROOT::Math::Minimizer>{
      ROOT::Math::Factory::CreateMinimizer("Minuit2")};

  double Enu = in.InitState().ProbeE(kRfHitNucRest);
  double LepMass = in.FSPrimLepton()->Mass();

  genie::utils::mec::gsl::d2Xsec_dTCosth f(fXSecModel,in, Enu, LepMass, -1.) ;

  std::array<string,2> names = { "Tl", "CosThetal" } ;
  std::array<Range1D_t,2> ranges = { Tl_range, ctl_range } ;

  std::array<double,2> start, steps, temp_point ;
  steps[0] = ( ranges[0].max - ranges[0].min ) / ( fMinScanPointsTmu + 1 ) ;
  steps[1] = ( ranges[1].max - ranges[1].min ) / ( fMinScanPointsCosth + 1 ) ;

  double xsec = 0 ;

  // preliimnary scan
  for ( unsigned int i = 1 ; i <= (unsigned int) fMinScanPointsTmu ; ++i ) {
    temp_point[0] = ranges[0].min + steps[0]*i ;

    for ( unsigned int j = 1 ; j <= (unsigned int) fMinScanPointsCosth ; ++j ) {
      temp_point[1] = ranges[1].min + steps[1]*j ;

      double temp_xsec = - f( temp_point.data() ) ;
      if ( temp_xsec > xsec ) {
	start = temp_point ;
	xsec = temp_xsec ;
      }
    }
  }

  // Set minimizer function and absolute tolerance :
  min->SetFunction( f );
  min->SetMaxFunctionCalls(fFunctionCalls);
  //  min->SetTolerance( fRelTolerance * xsec );

  for ( unsigned int i = 0 ; i < ranges.size() ; ++i ) {
    min -> SetLimitedVariable( i, names[i], start[i], steps[i], ranges[i].min, ranges[i].max ) ;
  }

  min->Minimize();

  double max_xsec = -min->MinValue(); //back to positive xsec

  // Apply safety factor, since value retrieved from the cache might
  // correspond to a slightly different energy.
  max_xsec *= fSafetyFactor;

  return max_xsec ;
}

//___________________________________________________________________________
