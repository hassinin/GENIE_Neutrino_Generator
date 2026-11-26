#ifndef GPU_SPLINE_GRV98_H
#define GPU_SPLINE_GRV98_H
namespace gpu_spline {
struct GrvGrid {
    static constexpr int NX=68, NQ=27, NF=5;
    double log_x[NX], log_q[NQ];
    double field[NQ][NX][NF];
    // 0 for bilinear interpolation, +1 or -1 for the two possible ROOT
    // Delaunay diagonals on the same rectangular log-coordinate cell.
    signed char diagonal[NQ-1][NX-1][NF];
};
struct BodekYangDIS {
    double a,b,cs[2],cv1[2],cv2[2],qmin,low_q2,proton2,nucleon2;
    double pdf_delta[3], up_scale,down_scale, f2_weight, xf3_weight;
    int flavor; // 0=u valence, 1=d valence, 2=u sea, 3=d sea, 4=strange
    bool use_r, bjorken_relations;
};
}
#endif
