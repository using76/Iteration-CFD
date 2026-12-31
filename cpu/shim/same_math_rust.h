// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// As same_math.h, for a build of the CARD's kernels of rust/ alone
// (OFGPU_SAME_MATH=1 in rust/): the library functions of more_math.h in place of
// CUDA's. Not for results.
#pragma once
#include "more_math.h"
#define exp(x) anyExp(x)
#define expf(x) anyExp((float)(x))
#define expm1(x) anyExpm1(x)
#define log(x) anyLog(x)
#define logf(x) anyLog((float)(x))
#define log1p(x) anyLog1p(x)
#define log1pf(x) anyLog1p((float)(x))
#define sin(x) anySin(x)
#define sinf(x) anySin((float)(x))
#define cos(x) anyCos(x)
#define cosf(x) anyCos((float)(x))
#define asin(x) anyAsin(x)
#define acos(x) anyAcos(x)
#define acosf(x) anyAcos((float)(x))
#define tanh(x) anyTanh(x)
#define tanhf(x) anyTanh((float)(x))
#define atanh(x) anyAtanh(x)
#define cbrt(x) anyCbrt(x)
#define cbrtf(x) anyCbrt((float)(x))
#define erf(x) anyErf(x)
#define pow(x, y) anyPow(x, y)
#define powf(x, y) anyPow((float)(x), (float)(y))
