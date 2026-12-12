/*
 * Compatibility shim for CUDA < 12.8 with glibc >= 2.41.
 *
 * glibc >= 2.41 declares C23 IEC 60559 functions (cospi, sinpi, rsqrt, and
 * float variants) with noexcept(true) under __GLIBC_USE(IEC_60559_FUNCS_EXT_C23),
 * which conflicts with CUDA 12.6 crt/math_functions.h declarations lacking
 * exception specifications. Temporarily disable that feature gate while
 * including the system <bits/mathcalls.h> under nvcc < 12.8.
 */
#if defined(__CUDACC__) && defined(__CUDACC_VER_MAJOR__) &&               \
    (__CUDACC_VER_MAJOR__ < 12 ||                                         \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ < 8)) &&         \
    defined(__GLIBC_USE_IEC_60559_FUNCS_EXT_C23) &&                       \
    __GLIBC_USE_IEC_60559_FUNCS_EXT_C23
#  undef __GLIBC_USE_IEC_60559_FUNCS_EXT_C23
#  define __GLIBC_USE_IEC_60559_FUNCS_EXT_C23 0
#  include_next <bits/mathcalls.h>
#  undef __GLIBC_USE_IEC_60559_FUNCS_EXT_C23
#  define __GLIBC_USE_IEC_60559_FUNCS_EXT_C23 1
#else
#  include_next <bits/mathcalls.h>
#endif
