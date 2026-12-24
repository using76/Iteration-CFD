// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// The volume fraction and the momentum it carries, one direction at a time
// (THEORY.md 3 and 4).
//
// Written from:
//   G. D. Weymouth, D. K.-P. Yue, J. Comput. Phys. 229 (2010) 2853 - the
//     dilatation term with the fraction frozen over the sweeps
//   M. Rudman, Int. J. Numer. Meth. Fluids 28 (1998) 357 and T. Arrufat et
//     al., Computers & Fluids 215 (2021) 104785 - momentum by the mass flux
//   B. van Leer, J. Comput. Phys. 23 (1977) 276 - the limited slope
// No GPL-licensed source was consulted.
#pragma once
#include "plic.h"

// The mass through the low d-face of a cell over a substep, per unit cell.
FN float massFlux(const float *F, const float *U, int c, float lam) {
    return F[c] * (G.rho1 - G.rho2) + (U[c] * lam) * G.rho2;
}

FN float limited(float a, float b) {
    if (!(a * b > 0.f)) return 0.f;
    const float m = fminf(2.f * fminf(fabsf(a), fabsf(b)), 0.5f * fabsf(a + b));
    return a > 0.f ? m : -m;
}
