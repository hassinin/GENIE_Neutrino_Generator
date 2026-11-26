#include "Framework/Conventions/GBuild.h"
#ifdef __GENIE_GPU_ENABLED__
#include "Physics/QuasiElastic/XSection/QELGpuUtils.h"
#include "Physics/QuasiElastic/XSection/LwlynSmithQELCCPXSec.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/RefFrame.h"
#include "Framework/ParticleData/PDGUtils.h"
#include "Physics/NuclearState/PauliBlocker.h"
#include "Physics/NuclearState/NuclearUtils.h"
#include "Physics/QuasiElastic/XSection/NievesQELCCPXSec.h"
#include "Physics/QuasiElastic/XSection/ZExpAxialFormFactorModel.h"
#include "Physics/QuasiElastic/XSection/DipoleAxialFormFactorModel.h"
#include "Physics/QuasiElastic/XSection/MArunAxialFormFactorModel.h"
#include "Physics/QuasiElastic/XSection/ZExpELFormFactorModel.h"
#include "Physics/QuasiElastic/XSection/LwlynSmithFFCC.h"
#include "Physics/QuasiElastic/XSection/TransverseEnhancementFFModel.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <typeinfo>

namespace {
gpu_spline::QelVector pack(const TLorentzVector& v) { return {v.X(),v.Y(),v.Z(),v.E()}; }
gpu_spline::QelVector pack(const TVector3& v) { return {v.X(),v.Y(),v.Z(),0}; }
}
bool genie::utils::PrepareElasticGpuParameters(const Algorithm* model,const Target& target,
                                               gpu_spline::QelParameters& p) {
    if (!model) return false;
    using gpu_spline::SachsModel;
    p.sachs={};
    // Resolve the same per-target enhancement and underlying model used by GENIE.
    if (typeid(*model)==typeid(TransverseEnhancementFFModel)) {
        const auto* enhancement=static_cast<const TransverseEnhancementFFModel*>(model);
        model=enhancement->BaseModel();
        if (!model) return false;
        enhancement->GetTransEnhParams(target,&p.sachs.enhancement_a,&p.sachs.enhancement_b);
        if (!(p.sachs.enhancement_a>=0 && p.sachs.enhancement_b>0)) return false;
    }
    const auto& id=model->Id().Name();
    const auto& e=model->GetConfig();
    auto& fit=p.sachs;
    fit.mass=target.HitNucMass();
    if (!(fit.mass>0)) return false;
    if (id=="genie::ZExpELFormFactorModel") {
        const auto* z=dynamic_cast<const ZExpELFormFactorModel*>(model);
        if (!z) return false;
        fit.model=SachsModel::ZExpansion;
        fit.tcut=e.GetDouble("QEL-Tcut"); fit.t0=e.GetDouble("QEL-T0");
        if (!(fit.tcut>0 && fit.tcut>fit.t0)) return false;
        fit.terms=z->Coefficients(true,false).size();
        if (fit.terms<1 || fit.terms>gpu_spline::kQelMaxZCoefficients) return false;
        for (int i=0;i<4;++i) {
            const auto& row=z->Coefficients(i%2==0,i>=2);
            if (int(row.size())!=fit.terms) return false;
            std::copy(row.begin(),row.end(),fit.coefficients[i]);
        }
        return true;
    }
    if (id=="genie::DipoleELFormFactorsModel") fit.model=SachsModel::Dipole;
    else if (id=="genie::GalsterELFormFactorsModel") fit.model=SachsModel::Galster;
    else if (id=="genie::BBA03ELFormFactorsModel") fit.model=SachsModel::BBA03;
    else if (id=="genie::BBA05ELFormFactorsModel") fit.model=SachsModel::BBA05;
    else if (id=="genie::KellyELFormFactorsModel") fit.model=SachsModel::Kelly;
    else if (id=="genie::BBA07ELFormFactorsModel") fit.model=SachsModel::BBA07;
    else return false;

    p.proton_mass=constants::kProtonMass;
    p.neutron_mass=constants::kNeutronMass;
    p.mu_p=e.GetDouble("AnomMagnMoment-P"); p.mu_n=e.GetDouble("AnomMagnMoment-N");
    if (fit.model!=SachsModel::BBA07) {
        const char* channels[]{"Gep","Gen","Gmp","Gmn"};
        if (fit.model==SachsModel::BBA05 || fit.model==SachsModel::Kelly) {
            const std::string type=fit.model==SachsModel::Kelly ? "Kelly-" : "BBA05-";
            const char* keys[]{"a0","a1","a2","b1","b2","b3","b4"};
            for (int i=0;i<4;++i) for (int j=0;j<7;++j)
                fit.coefficients[i][j]=e.GetDouble(type+channels[i]+"-"+keys[j]);
            if (fit.model==SachsModel::BBA05) return true;
        }
        const bool el_mass=fit.model==SachsModel::BBA03 || fit.model==SachsModel::Galster;
        const double mv=e.GetDouble(el_mass ? "EL-Mv" : "QEL-Mv");
        fit.mv2=mv*mv;
        if (!(fit.mv2>0)) return false;
        if (fit.model==SachsModel::Galster) {
            if (e.Exists("isIsoscalarNucleon") && e.GetBool("isIsoscalarNucleon")) {
                auto* pdg=PDGLibrary::Instance();
                fit.mass=(pdg->Find(2212)->Mass()+pdg->Find(2112)->Mass())/2.;
            }
            fit.neutron_a=1.; fit.neutron_b=e.GetDouble("Galster-Gen-p");
        }
        if (fit.model==SachsModel::BBA03) {
            fit.neutron_a=e.GetDouble("BBA03-Gen-a"); fit.neutron_b=e.GetDouble("BBA03-Gen-b");
            fit.q2max=e.GetDouble("BBA03-Q2Max");
            if (!(fit.q2max>=0) || p.mu_p==0) return false;
            for (int i : {0,2,3}) for (int j=0;j<6;++j)
                fit.coefficients[i][j]=e.GetDouble(std::string("BBA03-")+channels[i]+"-a"+std::to_string(2*j+2));
        }
        return true;
    }
    const char* suffix[]{"a1","b1","b2","b3"};
    for(int i=0;i<4;++i) {
        p.gep_rational[i]=e.GetDouble(std::string("BBA07-Gep-")+suffix[i]);
        p.gmp_rational[i]=e.GetDouble(std::string("BBA07-Gmp-")+suffix[i]);
    }
    for(int i=0;i<7;++i) {
        auto s=std::to_string(i+1);
        p.gep_nodes[i]=e.GetDouble("BBA07-Gep-p"+s); p.gmp_nodes[i]=e.GetDouble("BBA07-Gmp-p"+s);
        p.gen_nodes[i]=e.GetDouble("BBA07-Gen-p"+s); p.gmn_nodes[i]=e.GetDouble("BBA07-Gmn-p"+s);
    }
    return p.mu_p!=0;
}
bool genie::utils::PrepareQelGpuParameters(const XSecAlgorithmI* model,const Interaction& in,
                                           gpu_spline::QelParameters& p,std::string& reason) {
    p={}; reason.clear();
    const auto* nieves=dynamic_cast<const NievesQELCCPXSec*>(model);
    const bool is_nieves=typeid(*model)==typeid(NievesQELCCPXSec);
    if((typeid(*model)!=typeid(LwlynSmithQELCCPXSec) && !is_nieves) || !in.ProcInfo().IsWeakCC() ||
       !in.ProcInfo().IsQuasiElastic() || in.ExclTag().IsCharmEvent() || in.ExclTag().IsStrangeEvent()) {
        reason="requires supported Llewellyn-Smith or Nieves CCQE"; return false;
    }
    if(is_nieves && !nieves->GetGpuEnergyShift(in,p.qvalue_scale)) {
        reason="Nieves GPU requires a positive target-dependent energy rescaling and ordinary tensor evaluation"; return false;
    }
    p.nieves=is_nieves;
    p.rpa=is_nieves && nieves->UsesRPA();
    if (p.rpa) p.hbarc=nieves->RPAHbarC();
    const auto* ff=dynamic_cast<const LwlynSmithFFCC*>(model->SubAlg("FormFactorsAlg"));
    if (!ff || typeid(*ff)!=typeid(LwlynSmithFFCC)) {
        reason="unsupported QEL form-factor model"; return false;
    }
    const auto* elastic=ff->ElasticModel();
    const auto* axial=ff->SubAlg("AxialFormFactorModel");
    const auto* zexp=dynamic_cast<const ZExpAxialFormFactorModel*>(axial);
    const bool running=typeid(*axial)==typeid(MArunAxialFormFactorModel);
    if (!PrepareElasticGpuParameters(elastic,in.InitState().Tgt(),p) ||
        !(typeid(*axial)==typeid(DipoleAxialFormFactorModel) ||
          typeid(*axial)==typeid(ZExpAxialFormFactorModel) || running)) {
        reason="unsupported elastic or axial form-factor configuration"; return false;
    }
    if(zexp) {
        const auto& coefficients=zexp->GpuCoefficients();
        if(coefficients.empty() || coefficients.size()>gpu_spline::kQelMaxZCoefficients ||
           !std::isfinite(zexp->GpuTcut()) || !std::isfinite(zexp->GpuT0()) ||
           !(zexp->GpuTcut()>0) || !(zexp->GpuTcut()>zexp->GpuT0())) {
            reason="unsupported Z-expansion parameters"; return false;
        }
        p.z_count=coefficients.size(); p.z_tcut=zexp->GpuTcut(); p.z_t0=zexp->GpuT0();
        for(int i=0;i<p.z_count;++i) {
            if(!std::isfinite(coefficients[i])) { reason="nonfinite Z-expansion coefficient"; return false; }
            p.z_coefficients[i]=coefficients[i];
        }
    }
    std::unique_ptr<TLorentzVector> probe(in.InitState().GetProbeP4(kRfLab));
    if(!(probe->E()>0) || std::abs(probe->M2())>1e-12*probe->E()*probe->E()) {
        reason="requires a massless incident neutrino"; return false;
    }
    p.probe=pack(*probe);
    p.initial_mass=in.InitState().Tgt().HitNucMass();
    p.final_mass=in.RecoilNucleon()->Mass(); p.lepton_mass=in.FSPrimLepton()->Mass();
    p.proton_mass=constants::kProtonMass; p.neutron_mass=constants::kNeutronMass; p.pion_mass=constants::kPionMass;
    p.antineutrino=pdg::IsAntiNeutrino(in.InitState().ProbePdg());
    const auto& cfg=model->GetConfig();
    double cabibbo=std::cos(cfg.GetDouble("CabibboAngle"));
    const auto& tgt=in.InitState().Tgt();
    int count=pdg::IsProton(tgt.HitNucPdg())?tgt.Z():tgt.N();
    p.normalization=constants::kGF2*cabibbo*cabibbo*cfg.GetDouble("QEL-CC-XSecScale")*count/(8*constants::kPi2);
    p.ma2=1.;
    if (!zexp) {
        double mass=axial->GetConfig().GetDouble("QEL-Ma");
        if (running && tgt.A()>2) mass*=1+axial->GetConfig().GetDouble("QEL-E0")/probe->E();
        p.ma2=mass*mass;
    }
    p.fa0=axial->GetConfig().GetDouble("QEL-FA0");
    if(!(p.ma2>0) || !std::isfinite(p.normalization) || p.normalization<0) {
        reason="unsupported form-factor or normalization parameters"; return false;
    }
    return true;
}
bool genie::utils::PrepareQelGpuSample(const XSecAlgorithmI* model,const Interaction& in,
                                      const gpu_spline::QelParameters& p,gpu_spline::QelSample& s) {
    s={};
    const auto& tgt=in.InitState().Tgt();
    const TLorentzVector initial=tgt.HitNucP4();
    // Match the native integrand before any struck-nucleon rest-frame call.
    // Rejected samples contribute zero; they are not resampled.
    if (!std::isfinite(initial.M2())) return false;
    if (initial.M() <= 0.) return true;
    TLorentzVector k(p.probe.x,p.probe.y,p.probe.z,p.probe.t), total=k+initial;
    if(!std::isfinite(total.M2()) || !std::isfinite(total.E())) return false;
    // Unsupported combined systems must use the unmodified native CPU path.
    if(!(total.E()>0) || !(total.M2()>0)) return false;
    s.initial=pack(initial);
    TLorentzVector on_shell(initial.Vect(),std::sqrt(p.initial_mass*p.initial_mass+initial.Vect().Mag2()));
    s.on_shell=pack(on_shell);
    s.root_s=std::sqrt(total.M2());
    if(s.root_s<=p.final_mass+p.lepton_mass) return true;
    if(!in.TestBit(kISkipKinematicChk) && !in.PhaseSpace().IsAboveThreshold()) return true;
    auto limits=in.PhaseSpace().Q2Lim();
    if(limits.max<=limits.min) return true;
    s.q2min=limits.min; s.q2max=limits.max;
    s.lepton_com=(total.M2()-p.final_mass*p.final_mass+p.lepton_mass*p.lepton_mass)/(2*s.root_s);
    double p2=s.lepton_com*s.lepton_com-p.lepton_mass*p.lepton_mass;
    if(!(p2>0)) return true;
    s.momentum=std::sqrt(p2); s.nucleon_com=std::sqrt(p2+p.final_mass*p.final_mass);
    TVector3 boost=total.BoostVector();
    s.beta=boost.Mag(); s.gamma=total.E()/s.root_s;
    TVector3 axis=s.beta>1e-15?boost.Unit():k.Vect().Unit();
    TVector3 transverse=k.Vect()-k.Vect().Dot(axis)*axis;
    if(transverse.Mag()<1e-12*k.E()) transverse=axis.Orthogonal();
    transverse=transverse.Unit();
    s.axis=pack(axis); s.transverse=pack(transverse); s.normal=pack(axis.Cross(transverse));
    s.bound=tgt.IsNucleus() && !in.TestBit(kIAssumeFreeNucleon);
    bool pauli=model->GetConfig().GetBool("DoPauliBlocking");
    if(s.bound && pauli) {
        const auto* blocker=dynamic_cast<const PauliBlocker*>(model->SubAlg("PauliBlockerAlg"));
        if(!blocker) return false;
        s.kf=blocker->GetFermiMomentum(tgt,in.RecoilNucleonPdg(),tgt.HitNucPosition());
    }
    if(p.nieves) {
        const auto* nieves=dynamic_cast<const NievesQELCCPXSec*>(model);
        if(!nieves) return false;
        double kf1,kf2;
        nieves->GpuNuclearInputs(tgt,s.coulomb,kf1,kf2);
        if(!std::isfinite(s.coulomb) || !std::isfinite(kf1) || !std::isfinite(kf2)) return false;
        if (p.rpa && s.bound) {
            const double rho0=tgt.A()*nuclear::Density(0,tgt.A());
            s.rpa_density=tgt.A()*nuclear::Density(tgt.HitNucPosition(),tgt.A());
            if (!(rho0>0 && s.rpa_density>0 && p.hbarc>0)) return false;
            const double fraction=s.rpa_density/rho0;
            s.rpa_fprime=(0.33*fraction+0.45*(1-fraction))*0.380/p.hbarc;
        }
        double mass=(p.initial_mass+p.final_mass)/2;
        s.fermi_energy1=std::sqrt(mass*mass+std::pow(p.antineutrino?kf2:kf1,2));
        s.fermi_energy2=std::sqrt(mass*mass+std::pow(p.antineutrino?kf1:kf2,2));
    }
    s.cos_min=-1;
    s.cos_max=1;
    double bp=s.beta*s.momentum;
    if(bp>0) {
        if(p.nieves) s.cos_min=std::max(-1.,((p.lepton_mass+std::abs(s.coulomb))/s.gamma-s.lepton_com)/bp);
        if(s.bound) s.cos_max=std::min(s.cos_max,((k.E()-on_shell.E()+initial.E())/s.gamma-s.lepton_com)/bp);
        if(s.kf>0) s.cos_max=std::min(s.cos_max,(s.nucleon_com-std::sqrt(p.final_mass*p.final_mass+s.kf*s.kf)/s.gamma)/bp);
    } else {
        if((s.bound && k.E()-s.lepton_com-on_shell.E()+initial.E()<=0) || s.momentum<s.kf) return true;
    }
    s.valid=s.cos_max>s.cos_min;
    return true;
}
#endif // __GENIE_GPU_ENABLED__
