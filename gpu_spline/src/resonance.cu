#include "gpu_spline/resonance.h"
#include "gpu_spline/portable_gpu.h"
#include "resonance_quadrature.cuh"

namespace gpu_spline {
namespace {
GPU_DEVICE double square(double x) { return x*x; }

GPU_DEVICE double amplitude2(const double* coeff, const double* terms, int begin, int end)
{
    double sum = 0.;
    for (int i = begin; i < end; ++i) sum += coeff[i]*terms[i];
    return sum*sum;
}

GPU_DEVICE double evaluate(const ResonanceResponse& model, const DeltaPoint& point)
{
    const auto& p = model.form;
    if (point.weight == 0. || p.coupling == 0.) return 0.;
    const double M = p.nucleon_mass, E = p.energy, W = point.W, t = point.Q2;
    const double M2 = M*M, W2 = W*W, d = square(W+M)+t;
    const double v = (W2-M2+t)/(2*M), q2 = v*v+t, q = sqrt(q2);
    const double vs = (M*v-t)/W, qs = sqrt(vs*vs+t);
    const double El = E-v, aM = M+(W2+t+M2)/(2*W);
    const int level = model.level;
    const double gvDip = 1./square(1.+t/p.mv2), gaDip = 1./square(1.+t/p.ma2);
    const double go = model.electromagnetic && !model.rein_sehgal ? pow(1+t/(4*W2),0.5*(1-level))
                                            : pow(1+t/(4*M2),0.5-level);
    double gv = go*gvDip, ga = go*gaDip;
    const double correction = pow(1+t/square(M+W),0.5-level);
    if (p.tuned_vector || model.schwinger_vector) {
        const double cv0 = 1/(1+t/(4*p.mv2));
        const double cv3 = p.cv3*cv0*gvDip, cv4 = -p.cv4*cv0*gvDip;
        const double cv5 = p.cv51*cv0/square(1+t/(p.mv2*p.cv52));
        const double common = (cv4*(W2-t-M2) + cv5*(W2+t-M2))/(2*M2);
        const double prefactor = !model.schwinger_vector ? correction : model.electromagnetic ?
            pow(1+t/square(M+W),-0.5*level) : pow(1+t/((M+W)*2*M),-level);
        gv = prefactor * sqrt(3*square(cv3*(W+M)/M+common)
                                 + square(cv3*(M2+t+M*W)/(W*M)+common))/(4*sqrt(3.));
    }
    if (p.tuned_axial) ga = 0.5*sqrt(3.)*correction*(1-(W2-t-M2)/(8*M2))*p.ca50*gaDip;
    if (model.schwinger_axial) {
        ga = 0.5*sqrt(3.)*sqrt(1+t/square(M+W))*pow(1+t/(4*M2),-level)
             *(1-(W2-t-M2)/(8*M2))*p.ca50*gaDip/(1+model.axial_correction*t);
    }
    if (model.electromagnetic) ga = 0.;
    double weight = point.weight;
    const double pf = model.fermi_momentum;
    if (pf>0.) {
        // The native formula uses |q_lab| squared in k0, including v^2.
        const double k0=(W2-M2-q2)/(2*W), k=sqrt(k0*k0+q2);
        const double pion0=(W2-M2+p.pion_mass2)/(2*W), qp=sqrt(pion0*pion0-p.pion_mass2);
        const double diff=k-qp;
        if (2*pf>=diff && 2*pf<=k+qp) {
            weight *= (square(k+qp)-0.8*pf*pf-diff*diff*diff/(2*pf)
                       +pow(diff,5)/(40*pf*pf*pf))/(4*qp*k);
        } else if (2*pf>=k+qp) {
            weight *= ((3*k*k+qp*qp)/(2*pf)-(5*square(k*k)+square(qp*qp)
                       +10*square(k*qp))/(40*pf*pf*pf))/(2*k);
        }
    }

    const double oscillator = sqrt(2./model.omega), nw = level*model.omega, mq = M*q/W;
    const double lambda = oscillator*mq;
    const double lr = level==2 ? lambda*lambda : (level==1 ? lambda : 1.);
    const double lt = level==2 ? lambda : 1.;
    const double rv = sqrt(2.)*mq*(W+M)*gv/d;
    const double ra = sqrt(2.)/6*p.zeta*ga/W*(W+M+2*nw*W/d);
    const double tv = gv/(3*W*oscillator), ta = 2./3*p.zeta/oscillator*mq*ga/d;
    double terms[TermCount] = {-(rv+ra)*lr, -(rv-ra)*lr, rv*lr,
                               -(tv+ta)*lt, -(tv-ta)*lt, tv*lt, 0., 0., 0.};
    const auto& h = model.amplitudes;
    const double left = W/M*(amplitude2(h[0],terms,0,Scalar)+amplitude2(h[1],terms,0,Scalar));
    const double right = W/M*(amplitude2(h[2],terms,0,Scalar)+amplitude2(h[3],terms,0,Scalar));
    double response = 0.;
    if (model.massive_current) {
        const double Pl = sqrt(El*El-square(p.lepton_mass));
        const double costh = (2*E*El-t-square(p.lepton_mass))/(2*E*Pl);
        for (int helicity = -1; helicity <= 1; helicity += 2) {
            const double lepton = sqrt(E*(El-helicity*Pl));
            const double ma = lepton*sqrt(1-helicity*costh), mb = lepton*sqrt(1+helicity*costh);
            const double j0 = ma/W*(M-El-helicity*Pl), jx = mb/q*(Pl-helicity*E);
            const double jy = (p.antineutrino ? -helicity : helicity)*mb;
            const double jz = ma/(W*q)*((E+helicity*Pl)*(M-El)+Pl*(helicity*E+2*E*costh-Pl));
            response += 0.5*(left*square(jx-jy) + right*square(jx+jy));
            // Contract cS into the longitudinal amplitudes before squaring.
            const double longitudinal = 2./3*W-t/aM+nw/(3*aM);
            const double pole = model.pion_pole ? (j0*vs-jz*qs)/(p.pion_mass2+t) : 0.;
            terms[Scalar] = lr*(jz*vs-j0*qs)*(M2+t-3*W*M)*gv/(6*M2*q2);
            terms[B] = lt*(p.zeta*ga/(3*W*oscillator*qs)*(j0+jz*qs/aM)
                         + p.zeta*ga/(2*W*qs)*pole*(2./(3*oscillator))*(vs+qs*qs/aM));
            terms[C] = lr*p.zeta*ga/(2*W*qs)*((j0*qs-jz*vs)*(1./3+vs/aM)
                                           + jz*longitudinal + pole*qs*longitudinal);
            response += M/W*q2*(amplitude2(h[4],terms,Scalar,TermCount)
                               + amplitude2(h[5],terms,Scalar,TermCount));
        }
        return p.coupling*W/M*response*weight/(2*E*E);
    }
    terms[Scalar] = lr*t/q2*(3*W*M-t-M2)*gv/(6*M2);
    terms[B] = lt*p.zeta*ga/(3*W*oscillator)*(1+(W2-M2-t)/d);
    terms[C] = lr*p.zeta*ga/(6*q*M)*(W2-M2+nw*(W2-M2-t)/d);
    const double scalar = M/W*q2/t*(amplitude2(h[4],terms,Scalar,TermCount)
                                   + amplitude2(h[5],terms,Scalar,TermCount));
    const double U = (E+El+q)/(2*E), V = (E+El-q)/(2*E);
    response = (p.antineutrino ? U*U*right+V*V*left : V*V*right+U*U*left) + 2*U*V*scalar;
    const double propagator = model.electromagnetic ? 1/(t*t) : 1.;
    return p.coupling*propagator*t/q2*W/M*fmax(0.,response)*weight;
}

struct ResonanceEvaluator {
    GPU_DEVICE double operator()(const ResonanceResponse& model, const DeltaPoint& point) const {
        return evaluate(model, point);
    }
};

GPU_GLOBAL void batch(ResonanceResponse model, const DeltaPoint* points, size_t count, double* result)
{
    const size_t i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < count) result[i] = evaluate(model,points[i]);
}
}

double ResonanceRowIntegral(const ResonanceResponse& model, const ResonanceRow* rows, std::size_t count,
                            const double* nodes, const double* weights, unsigned order, int device)
{
    return detail::integrate_resonance<ResonanceEvaluator>(model, rows, count, nodes, weights, order, device);
}

void ResonanceCrossSections(const ResonanceResponse& model, const DeltaPoint* points,
                            size_t count, double* result, int device)
{
    if (!count) return;
    GPU_CHECK(gpuSetDevice(device));
    DeviceBuffer<DeltaPoint> input(count);
    DeviceBuffer<double> output(count);
    GPU_CHECK(gpuMemcpy(input.get(),points,count*sizeof(*points),gpuMemcpyHostToDevice));
    batch<<<(count+127)/128,128>>>(model,input.get(),count,output.get());
    GPU_CHECK(gpuGetLastError());
    GPU_CHECK(gpuMemcpy(result,output.get(),count*sizeof(*result),gpuMemcpyDeviceToHost));
}
}
