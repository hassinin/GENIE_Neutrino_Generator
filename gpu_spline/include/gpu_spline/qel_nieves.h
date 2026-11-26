#ifndef GPU_SPLINE_QEL_NIEVES_H
#define GPU_SPLINE_QEL_NIEVES_H
// Included inside gpu_spline after the common QEL data and form-factor helpers.
// RPA and NoRPA tensor components from NievesQELCCPXSec::LmunuAnumu.
// Rotate spatial axes exactly as GENIE does before the RPA lab-frame
// contraction. The separate xx and yy hadronic entries depend on this choice.
GPU_HOST_DEVICE inline QelVector qel_rotate_to_transfer(QelVector v,QelVector q,double dq)
{
    const double transverse=hypot(q.x,q.y);
    if (transverse==0.) return q.z>=0 ? v : QelVector{-v.x,v.y,-v.z,v.t};
    const double nx=q.y/transverse, ny=-q.x/transverse, c=q.z/dq, sn=transverse/dq;
    const double axial=nx*v.x+ny*v.y;
    return {v.x*c+ny*v.z*sn+nx*axial*(1-c), v.y*c-nx*v.z*sn+ny*axial*(1-c),
            v.z*c+(nx*v.y-ny*v.x)*sn,v.t};
}
GPU_HOST_DEVICE inline double qel_rpa_contraction(const QelParameters& p,const QelSample& sample,
    QelVector l,QelVector qt,double M,double q2,double F1,double F2,double FA,double FP)
{
    const double q0=qt.t,dq=sqrt(qt.spatial2()),m2=M*M;
    double cn=1.,ct=1.,cl=1.;
    if (sample.bound) {
        const double a=(-q0+dq*sqrt(1-4*m2/q2))/2;
        const double lower=fmax(M,fmax(sample.fermi_energy2-q0,a));
        const double imaginary=-m2/(2*nieves_rpa::pi*dq)*(sample.fermi_energy1-lower);
        if (imaginary>1.e-6) return 0.;
        if (imaginary<0.) nieves_rpa::coefficients(q0,dq,q2,M,p.pion_mass*p.pion_mass,p.hbarc,
                                                   sample.rpa_density,sample.rpa_fprime,cn,ct,cl);
    }
    const auto n=qel_rotate_to_transfer(sample.on_shell,qt,dq);
    const auto k=qel_rotate_to_transfer(p.probe,qt,dq);
    const auto lp=qel_rotate_to_transfer(l,qt,dq);
    const double v=16*F1*F1,b=2*q2*F2*F2,h=4*FA*FA;
    const double ps=cl*(2*FP*FP*q2+8*FA*FP*M),cross=16*F1*F2, prop=4/q2+1/m2;
    const double a00=v*(2*n.t*n.t*cn+2*q0*n.t+q2/2)
        +b*(4-4*n.t*(n.t+q0)/m2-q0*q0*prop)
        +h*(2*n.t*(n.t+q0)+q2/2-2*m2)-ps*q0*q0-cross*(-q2+q0*q0)*cn;
    const double a03=v*((2*n.t*n.z+n.t*dq)*cn+n.z*q0)
        +b*(-4*n.t*n.z/m2-2*(dq*n.t+q0*n.z)/m2-dq*q0*prop)
        +h*((2*n.t*n.z+dq*n.t)*cl+q0*n.z)-ps*dq*q0-cross*dq*q0;
    const double a33=v*(2*n.z*(n.z+dq)-q2/2)
        +b*(-4-4*n.z*(n.z+dq)/m2-dq*dq*prop)
        +h*(2*n.z*(n.z+dq)-q2/2+2*cl*m2)-ps*dq*dq-cross*(q2+dq*dq);
    const double transverse=-v*q2/2-4*b*ct+h*(-q2/2+2*ct*m2)-cross*ct*q2;
    const double slope=2*v-4*b/m2+2*h;
    const double a11=transverse+slope*n.x*n.x, a22=transverse+slope*n.y*n.y;
    const double a12=(p.antineutrino?-1.:1.)*16*FA*(F2+F1)*(-dq*n.t*ct+q0*n.z);
    const double kl=p.probe.dot(l);
    return (2*lp.t*k.t-kl)*a00-2*(lp.t*k.z+lp.z*k.t)*a03
         +(2*lp.x*k.x+kl)*a11+(2*lp.y*k.y+kl)*a22
         +2*(lp.z*k.t-lp.t*k.z)*a12+(2*lp.z*k.z+kl)*a33;
}
GPU_HOST_DEVICE inline double qel_nieves_integrand(const QelParameters& p,const QelSample& s,double c,double phi) {
    QelVector l,n; qel_final_state(s,c,phi,l,n);
    if(n.spatial2()<s.kf*s.kf) return 0.;
    QelVector q=p.probe-l;
    double Q2=-q.dot(q), q0=p.qvalue_scale*(n.t-s.on_shell.t);
    if(Q2<s.q2min || Q2>s.q2max || (s.bound && q0<=0)) return 0.;
    double local=l.t-(p.antineutrino?-1.:1.)*s.coulomb;
    if(local<=p.lepton_mass || l.t-p.lepton_mass<=fabs(s.coulomb)) return 0.;
    double pl=sqrt(l.spatial2()), plocal=sqrt(local*local-p.lepton_mass*p.lepton_mass);
    double factor=plocal*local/(pl*l.t), ratio=plocal/pl;
    QelVector qt{p.probe.x-ratio*l.x,p.probe.y-ratio*l.y,p.probe.z-ratio*l.z,q0};
    const double q2=qt.dot(qt);
    if(-q2<=1e-6) return 0.;

    const double M=(p.initial_mass+p.final_mass)/2, M2=M*M;
    double F1,F2,FA,FP; qel_form_factors(p,-q2,F1,F2,FA,FP);
    F1*=.5; F2*=.5; FA=-FA; FP=-FP/M;
    const double scale=p.normalization*.25*factor*s.momentum/(s.root_s*s.on_shell.t*p.probe.t);
    if (p.rpa) return scale*qel_rpa_contraction(p,s,l,qt,M,q2,F1,F2,FA,FP);

    // GENIE's NoRPA tensor and Lindhard test use the on-shell nucleon rest
    // frame, with the effective transfer along +z. Scalar products give
    // the components in that frame without constructing rotations.
    const double mass=p.initial_mass;
    const double rest_q0=s.on_shell.dot(qt)/mass;
    const double dq=sqrt(rest_q0*rest_q0-q2);
    if(s.bound) {
        double a=(-rest_q0+dq*sqrt(1-4*M2/q2))/2;
        double eps=qel_max(M,qel_max(s.fermi_energy2-rest_q0,a));
        double imU=-M2/(6.28318530717958647692*dq)*(s.fermi_energy1-eps);
        if(imU>1e-6) return 0.;
    }
    const double k0=s.on_shell.dot(p.probe)/mass;
    const double l0=s.on_shell.dot(l)/mass;
    const double kz=(k0*rest_q0-p.probe.dot(qt))/dq;
    const double lz=(l0*rest_q0-l.dot(qt))/dq;
    double F12=F1*F1,F22=F2*F2,FA2=FA*FA;
    double pseudoscalar=2*FP*FP*q2+8*FA*FP*M;
    double mixed=16*F1*F2;
    const double mt2=mass*mass;
    const double A00=16*F12*(2*mt2+2*rest_q0*mass+q2/2)
        +2*q2*F22*(4-4*mt2/M2-4*rest_q0*mass/M2-rest_q0*rest_q0*(4/q2+1/M2))
        +4*FA2*(2*mt2+2*rest_q0*mass+q2/2-2*M2)
        -pseudoscalar*rest_q0*rest_q0-mixed*(-q2+rest_q0*rest_q0);
    const double A03=16*F12*mass*dq
        +2*q2*F22*(-2*dq*mass/M2-dq*rest_q0*(4/q2+1/M2))
        +4*FA2*dq*mass-pseudoscalar*dq*rest_q0-mixed*dq*rest_q0;
    const double A33=-8*F12*q2+2*q2*F22*(-4-dq*dq*(4/q2+1/M2))
        +4*FA2*(-q2/2+2*M2)-pseudoscalar*dq*dq-mixed*(q2+dq*dq);
    const double A11=-8*F12*q2-8*q2*F22+4*FA2*(-q2/2+2*M2)-mixed*q2;
    const double A12=(p.antineutrino?-1.:1.)*16*FA*(F2+F1)*(-dq*mass);
    const double kl=p.probe.dot(l);
    // A22 equals A11 in this frame.
    const double sum=(2*l0*k0-kl)*A00-2*(l0*kz+lz*k0)*A03
        +2*(l0*k0-lz*kz)*A11+2*(lz*k0-l0*kz)*A12+(2*lz*kz+kl)*A33;
    return scale*sum;
}
#endif
