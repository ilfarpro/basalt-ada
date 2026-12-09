// src/kernels/cpu/kq_avx2_vnni.cpp - kq_avx2_rows.inc built for AVX-VNNI: the same K-quant, Q5_0, Q5_1, and Q8_0
// multi-token rows with `vpdpwssd` (int16*int16+int32) and `vpdpbusd` (u8*s8->int32).  Only called behind
// cpu_avxvnni_ok().
#include "basalt/kernels/cpu/kq_avx2.hpp"

#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cstring>

#define BASALT_KQ_VNNI 1
#define BASALT_KQ_EXPORT(name) name##_vnni
#include "kq_avx2_rows.inc"
