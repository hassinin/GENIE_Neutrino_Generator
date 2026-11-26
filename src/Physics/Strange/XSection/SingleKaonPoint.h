// Copyright (c) 2003-2026, The GENIE Collaboration
#ifndef GENIE_SINGLE_KAON_POINT_H
#define GENIE_SINGLE_KAON_POINT_H
#if defined(__CUDACC__) || defined(__HIPCC__)
#define GENIE_SK_FUNCTION __device__
#else
#define GENIE_SK_FUNCTION
#endif
namespace genie {
// Names follow the original Fortran matrix elements. The first two rows hold
// model and reaction constants, the third holds one quadrature point.
struct SingleKaonPoint {
    double amLam, amEta, Vus, fpi, d, f, g, Fm1, Fm2;
    double aml, amSig, amk, ampi, am, Enu;
    double Ekaon, pkvec, Elep, alepvec, aqvec, angkq, aq0;
    int reactionType, count;
    GENIE_SK_FUNCTION double Differential(double Tlep,double Tkaon,double cosine,double phi);
    GENIE_SK_FUNCTION double Amatrix_NN(double theta,double phi) const;
    GENIE_SK_FUNCTION double Amatrix_NP(double theta,double phi) const;
    GENIE_SK_FUNCTION double Amatrix_PP(double theta,double phi) const;
};
}
#endif
