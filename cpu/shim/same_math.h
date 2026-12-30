// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// For a build of the CARD's kernels alone (OFGPU_SAME_MATH=1 in ultrafast-mode):
// the library functions of own_math.h in place of CUDA's, so that a run on the
// card and one on the processor may differ in nothing at all. Not for results.
#pragma once
#include "own_math.h"
#define sincos ownSincos
#define expm1 ownExpm1
#define log ownLog
#define pow ownPow
#define sinf ownSinf
#define asinf ownAsinf
#define cbrtf ownCbrtf
#define expf ownExpf
#define expm1f ownExpm1f
#define logf ownLogf
#define log1pf ownLog1pf
#define powf ownPowf
#define erff ownErff
