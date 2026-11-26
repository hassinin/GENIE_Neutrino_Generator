// Device evaluation of the BY00 structure functions for a single hit flavor.
// Input grid knots and the interpolation used by GENIE are resolved on host.
namespace {
GPU_DEVICE int grv_bin(const double* grid,int n,double value)
{
    int lo=0, hi=n-1;
    while (hi-lo>1) {
        const int mid=(lo+hi)/2;
        if (grid[mid]<=value) lo=mid;
        else hi=mid;
    }
    return lo;
}
GPU_DEVICE void grv_pdfs(const GrvGrid& grid,double x,double q2,double* pdf)
{
    const double lx = fmin(grid.log_x[grid.NX-1],fmax(grid.log_x[0],log(x)));
    const double lq = fmin(grid.log_q[grid.NQ-1],fmax(grid.log_q[0],log(q2<=0.8 ? 0.80001 : q2)));
    const int ix=grv_bin(grid.log_x,grid.NX,lx), iq=grv_bin(grid.log_q,grid.NQ,lq);
    const double u=(lx-grid.log_x[ix])/(grid.log_x[ix+1]-grid.log_x[ix]);
    const double v=(lq-grid.log_q[iq])/(grid.log_q[iq+1]-grid.log_q[iq]);
    double field[5];
    for (int f=0; f<5; ++f) {
        const double a=grid.field[iq][ix][f], b=grid.field[iq][ix+1][f];
        const double c=grid.field[iq+1][ix][f], d=grid.field[iq+1][ix+1][f];
        const int dir=grid.diagonal[iq][ix][f];
        const double cross=dir==0 ? u*v : (dir>0 ? fmin(u,v) : fmax(0.,u+v-1.));
        field[f]=a+(b-a)*u+(c-a)*v+(a-b-c+d)*cross;
    }
    x=exp(lx);
    const double rem=1.-x, a3=rem*rem*rem, a4=rem*a3, a7=a3*a4;
    const double root=sqrt(x), sea=pow(x,-0.2);
    pdf[0]=field[0]*a3*root;
    pdf[1]=field[1]*a4*root;
    const double de=field[2]*a7*root, ud=field[3]*a7*sea;
    pdf[2]=(ud-de)/2;
    pdf[3]=(ud+de)/2;
    pdf[4]=field[4]*a7*sea;
}
GPU_DEVICE void by_structure(const GrvGrid& grid,const BodekYangDIS& p,DISPoint& s,double q2)
{
    const double x=s.x;
    const double xw=2*x*(q2+p.b)/(q2*(1+sqrt(1+4*p.proton2*x*x/q2))+2*p.a*x);
    double pdf[5];
    grv_pdfs(grid,xw,fmax(q2,p.qmin),pdf);
    pdf[0]-=2*p.up_scale*pdf[2];
    pdf[1]-=2*p.down_scale*pdf[3];
    pdf[2]*=1+p.up_scale;
    pdf[3]*=1+p.down_scale;
    const double delta=p.pdf_delta[0]+p.pdf_delta[1]*xw+p.pdf_delta[2]*xw*xw;
    for (int i=0; i<=2; i+=2) {
        const double total=pdf[i]+pdf[i+1], u=pdf[i];
        const double denom=1+delta*(total==0. ? 0. : u/total);
        pdf[i]/=denom;
        pdf[i+1]=(pdf[i+1]+u*delta)/denom;
    }
    const int flavor=p.flavor;
    const int ud=(flavor==0 || flavor==2) ? 0 : 1;
    const double gd=1./pow(1+q2/0.71,2);
    const double k=flavor<2 ? (1-gd*gd)*(q2+p.cv2[ud])/(q2+p.cv1[ud])
                             : q2/(q2+p.cs[ud]);
    const double parton=k*pdf[flavor];
    const double relx=p.bjorken_relations ? x : xw;
    double r=0.;
    if (p.use_r) {
        const double t=fmax(0.35,q2), c=0.125*0.125;
        r=fmax(0.,0.0635/log(t/0.04)*(1+12*t/(1+t)*c/(c+x*x))
                 +0.5747/t-0.3534/(t*t+0.09));
        if (q2<0.35) r*=3.207*q2/(q2*q2+1);
    }
    s.f2=p.f2_weight*parton;
    s.f3=p.xf3_weight*parton/relx;
    s.f5=0.5*s.f2/relx;
    s.f1=s.f5*(1+4*p.nucleon2*relx*relx/fmax(q2,p.low_q2))/(1+r);
    s.f4=0.;
}
}
