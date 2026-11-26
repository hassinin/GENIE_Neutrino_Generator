#ifndef GPU_SPLINE_QEL_EMPTY_DOMAIN_H
#define GPU_SPLINE_QEL_EMPTY_DOMAIN_H
#include "gpu_spline/qel_integrand.h"
#include <algorithm>
#include <cmath>
#include <vector>
namespace gpu_spline {
// Conservative host-side geometry check for an identically rejected Nieves
// domain. This never infers zero from quadrature samples. The native Lindhard
// cut permits initial energy at most EF1 + epsilon*|q| (including its 1e-6
// imaginary-part allowance). Hence a necessary condition is
// q0 >= sqrt(M^2 + max(0, |q|-pF)^2) - EF, pF=sqrt(EF^2-M^2).
// The corresponding maximum transfer is sqrt(M^2+(|q|+pF)^2)-EF.
// Bound these necessary conditions over the entire azimuth and subdivide only the polar
// coordinate. Any unresolved interval leaves the original CPU fallback intact.
inline bool qel_nieves_empty_domain(const QelParameters& p,const QelSample& s) {
    if(!p.nieves || p.qvalue_scale!=1. || !s.bound || !s.valid || !std::isfinite(s.q2min) || !std::isfinite(s.q2max) || s.q2max<s.q2min || !std::isfinite(s.fermi_energy2)) return false;
    const long double m=(p.initial_mass+p.final_mass)/2, ml=p.lepton_mass;
    if(!(m>0 && ml>=0 && s.fermi_energy1>=m && s.beta>=0 && s.beta<1 && s.gamma>=1 && s.momentum>0 && s.cos_min>=-1 && s.cos_max<=1 && s.cos_min<s.cos_max)) return false;
    auto dot=[](QelVector a,QelVector b)->long double {return (long double)a.x*b.x+(long double)a.y*b.y+(long double)a.z*b.z;};
    const long double initial_mass=p.initial_mass;
    const long double momentum=std::sqrt(dot(s.on_shell,s.on_shell));
    if(!(initial_mass>0) || !std::isfinite(momentum)) return false;
    const long double k2=dot(p.probe,p.probe), k=std::sqrt(k2);
    const long double aa=dot(s.axis,s.axis),tt=dot(s.transverse,s.transverse),nn=dot(s.normal,s.normal),tn=dot(s.transverse,s.normal);
    const long double eig=std::hypot(tt-nn,2*tn),glo=(tt+nn-eig)/2,ghi=(tt+nn+eig)/2;
    const long double cross=std::hypot(dot(s.axis,s.transverse),dot(s.axis,s.normal));
    const long double ka=dot(p.probe,s.axis),kt=std::hypot(dot(p.probe,s.transverse),dot(p.probe,s.normal));
    const long double eps=6.28318530717958647692L*1e-6L/(m*m);
    if(!(k2>0 && aa>0 && glo>0) || !std::isfinite(k2+aa+ghi+cross+ka+kt+s.coulomb+s.on_shell.t+s.lepton_com+s.nucleon_com+s.fermi_energy1)) return false;
    struct Interval {double low,high;};std::vector<Interval> pending{{s.cos_min,s.cos_max}};
    for(unsigned work=0;!pending.empty() && work<8192;++work) {
        const auto r=pending.back();pending.pop_back();
        const long double lo=r.low,hi=r.high,bp=(long double)s.beta*s.momentum;
        const long double elo=s.gamma*(s.lepton_com+bp*lo),ehi=s.gamma*(s.lepton_com+bp*hi);
        const long double shift=(p.antineutrino?-1.L:1.L)*s.coulomb;
        const long double local_lo=elo-shift,local_hi=ehi-shift;
        // Deliberately generous rounding enclosure for double/CUDA arithmetic.
        const long double scale=1+k+std::abs(elo)+std::abs(ehi)+std::abs(s.on_shell.t)+m;
        if(!std::isfinite(static_cast<double>(scale*scale))) return false;
        const long double pad=1e-12L*scale,pad2=1e-12L*scale*scale;
        bool empty=false;
        const long double qmax=s.gamma*(s.nucleon_com-bp*lo)-s.on_shell.t+pad;
        if(qmax<0) empty=true;
        else if(local_lo>ml+pad) {
            const long double pl2lo=std::max(0.L,local_lo*local_lo-ml*ml-pad2),pl2hi=local_hi*local_hi-ml*ml+pad2;
            const long double zlo=s.gamma*(s.momentum*lo+s.beta*s.lepton_com),zhi=s.gamma*(s.momentum*hi+s.beta*s.lepton_com);
            const long double zabs=std::max(std::abs(zlo),std::abs(zhi)),zmin=zlo<=0 && zhi>=0?0:std::min(std::abs(zlo),std::abs(zhi));
            const long double cabs=std::max(std::abs(lo),std::abs(hi)),cmin=lo<=0 && hi>=0?0:std::min(std::abs(lo),std::abs(hi));
            const long double amin=s.momentum*std::sqrt(std::max(0.L,1-cabs*cabs)),amax=s.momentum*std::sqrt(std::max(0.L,1-cmin*cmin));
            // Gram-matrix bounds retain nonorthogonality from floating-point
            // input axes; no exact orthonormal/mass-shell assumption is used.
            const long double lablo=zmin*zmin*aa+amin*amin*glo-2*zabs*amax*cross-pad2;
            const long double labhi=zabs*zabs*aa+amax*amax*ghi+2*zabs*amax*cross+pad2;
            if(lablo>0 && labhi>0 && pl2hi>=pl2lo) {
                const long double ratio_lo=std::sqrt(pl2lo/labhi),ratio_hi=std::sqrt(pl2hi/lablo);
                // Q2 = |l|^2 + |k|^2 - 2 k.l - (k0-l0)^2 bounds
                // the azimuthal dot product before the Coulomb rescaling.
                const long double wlo=p.probe.t-ehi,whi=p.probe.t-elo;
                const long double wmax=std::max(std::abs(wlo),std::abs(whi)),wmin=wlo<=0 && whi>=0?0:std::min(std::abs(wlo),std::abs(whi));
                const long double dot_hi=std::min(std::max(ka*zlo,ka*zhi)+kt*amax+pad2,(labhi+k2-wmin*wmin-s.q2min)/2+pad2);
                const long double dot_lo=std::max(std::min(ka*zlo,ka*zhi)-kt*amax-pad2,(lablo+k2-wmax*wmax-s.q2max)/2-pad2);
                const long double d2lo=k2+pl2lo-2*dot_hi*(dot_hi>=0?ratio_hi:ratio_lo)-pad2;
                const long double d2hi=k2+pl2hi-2*dot_lo*(dot_lo>=0?ratio_lo:ratio_hi)+pad2;
                const long double dlow=std::sqrt(std::max(0.L,d2lo)),dhigh=std::min(k+std::sqrt(pl2hi)+pad,std::sqrt(std::max(0.L,d2hi))+pad);
                const long double qmin=s.gamma*(s.nucleon_com-bp*hi)-s.on_shell.t-pad;
                // GENIE applies the RPA Lindhard test in the nuclear rest frame
                // and the NoRPA test in the on-shell nucleon rest frame.
                const long double rest_lo=p.rpa ? qmin : (s.on_shell.t*qmin-momentum*dhigh)/initial_mass-pad;
                const long double rest_hi=p.rpa ? qmax : (s.on_shell.t*qmax+momentum*dhigh)/initial_mass+pad;
                const long double rest_abs=std::max(std::abs(rest_lo),std::abs(rest_hi));
                const long double qabs=std::max(std::abs(qmin),std::abs(qmax));
                const long double rest_dlo=p.rpa ? dlow : std::sqrt(std::max(0.L,dlow*dlow-qabs*qabs-pad2));
                const long double rest_dhi=p.rpa ? dhigh : std::sqrt(rest_abs*rest_abs+dhigh*dhigh+pad2)+pad;
                const long double ef=s.fermi_energy1+eps*rest_dhi+pad;
                const long double pf=std::sqrt(std::max(0.L,ef*ef-m*m))+pad;
                const long double recoil=std::max(0.L,rest_dlo-pf-pad);
                const long double minimum_transfer=std::sqrt(m*m+recoil*recoil)-ef-pad;
                const long double maximum_transfer=std::sqrt(m*m+(rest_dhi+pf)*(rest_dhi+pf))-ef+pad;
                empty=std::isfinite(minimum_transfer+maximum_transfer) && (rest_hi<minimum_transfer || rest_lo>maximum_transfer || (qmin>=0 && dhigh*dhigh-qmin*qmin<1e-6L-pad2));
            }
        }
        if(empty) continue;
        const double mid=(r.low+r.high)/2;
        if(!(mid>r.low && mid<r.high)) return false;
        pending.push_back({mid,r.high});pending.push_back({r.low,mid});
    }
    return pending.empty();
}
}
#endif
