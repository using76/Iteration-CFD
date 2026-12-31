// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// Put before a unit of rust/cuda by `-include` in rust/build.rs, for the tests
// alone: CUDA's own headers first, whole, and then the names.
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cfloat>
#include "same_math_rust.h"
