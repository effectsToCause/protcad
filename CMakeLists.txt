cmake_minimum_required(VERSION 3.24)

# Backend selection: AUTO picks Metal on macOS (Apple Silicon / Apple GPUs) and CUDA elsewhere.
set(PROTCAD_BACKEND "AUTO" CACHE STRING "GPU backend: AUTO, CUDA, or METAL")
set_property(CACHE PROTCAD_BACKEND PROPERTY STRINGS AUTO CUDA METAL)

if(PROTCAD_BACKEND STREQUAL "AUTO")
  if(CMAKE_HOST_APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    set(PROTCAD_RESOLVED_BACKEND "METAL")
  else()
    set(PROTCAD_RESOLVED_BACKEND "CUDA")
  endif()
elseif(PROTCAD_BACKEND STREQUAL "METAL" OR PROTCAD_BACKEND STREQUAL "CUDA")
  set(PROTCAD_RESOLVED_BACKEND "${PROTCAD_BACKEND}")
else()
  message(FATAL_ERROR "Unsupported PROTCAD_BACKEND='${PROTCAD_BACKEND}' (expected AUTO, CUDA, or METAL)")
endif()

if(PROTCAD_RESOLVED_BACKEND STREQUAL "CUDA")
  # CUDA 12.6 supports GCC <= 13 as host compiler; default to g++-13 if available
  # and caller did not explicitly override CMAKE_CUDA_HOST_COMPILER.
  if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND EXISTS "/usr/bin/g++-13")
    set(CMAKE_CUDA_HOST_COMPILER "/usr/bin/g++-13" CACHE FILEPATH "CUDA host compiler")
  endif()

  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # Build native SASS for Pascal through Hopper plus PTX on sm_90 for forward-compatibility
    # (Blackwell and future GPUs). Override with -DCMAKE_CUDA_ARCHITECTURES=native for faster local builds.
    set(CMAKE_CUDA_ARCHITECTURES "61-real;70-real;75-real;80-real;86-real;89-real;90"
        CACHE STRING "Target CUDA SM architectures (override with 'native' for local GPU only)")
  endif()

  # Shim for CUDA < 12.8 with glibc >= 2.41 (C23 cospi/sinpi/rsqrt noexcept conflict).
  # Set via CMAKE_CUDA_FLAGS_INIT before project() so CMake's compiler-ID probe passes too.
  if(UNIX AND NOT CMAKE_HOST_APPLE)
    set(PROTCAD_CUDA_COMPAT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include/protcad/cuda_glibc_compat")
    string(APPEND CMAKE_CUDA_FLAGS_INIT " -I${PROTCAD_CUDA_COMPAT_DIR}")
  endif()

  project(protcad VERSION 4.0.0 LANGUAGES CXX CUDA)
else()
  project(protcad VERSION 4.0.0 LANGUAGES CXX OBJCXX)
endif()

message(STATUS "ProtCAD 4.0 GPU backend: ${PROTCAD_RESOLVED_BACKEND}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(PROTCAD_RESOLVED_BACKEND STREQUAL "CUDA")
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)

  find_package(CUDAToolkit REQUIRED)

  add_library(protcad STATIC
    src/forcefield.cpp
    src/structure.cpp
    kernels/energy_kernels.cu
    kernels/optimizer_kernels.cu
  )
  target_compile_definitions(protcad PUBLIC PROTCAD_USE_CUDA=1)
  target_include_directories(protcad PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(protcad PUBLIC CUDA::cudart)
  target_compile_options(protcad PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
  )
else()
  set(CMAKE_OBJCXX_STANDARD 20)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
  set(CMAKE_OBJCXX_EXTENSIONS OFF)

  find_library(METAL_FRAMEWORK Metal REQUIRED)
  find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)

  set(PROTCAD_METAL_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
  set(PROTCAD_METAL_EMBED_HDR "${PROTCAD_METAL_GEN_DIR}/metal_shaders_embed.hpp")
  set(PROTCAD_METAL_ENERGY_SRC "${CMAKE_CURRENT_SOURCE_DIR}/kernels/metal/energy_kernels.metal")
  set(PROTCAD_METAL_OPT_SRC "${CMAKE_CURRENT_SOURCE_DIR}/kernels/metal/optimizer_kernels.metal")

  add_custom_command(
    OUTPUT "${PROTCAD_METAL_EMBED_HDR}"
    COMMAND "${CMAKE_COMMAND}"
      -DENERGY_SRC="${PROTCAD_METAL_ENERGY_SRC}"
      -DOPT_SRC="${PROTCAD_METAL_OPT_SRC}"
      -DOUT_HEADER="${PROTCAD_METAL_EMBED_HDR}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal.cmake"
    DEPENDS
      "${PROTCAD_METAL_ENERGY_SRC}"
      "${PROTCAD_METAL_OPT_SRC}"
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal.cmake"
    COMMENT "Embedding Metal shader sources into metal_shaders_embed.hpp"
  )

  add_library(protcad STATIC
    src/forcefield.cpp
    src/structure.cpp
    kernels/metal/energy_metal.mm
    kernels/metal/optimizer_metal.mm
    "${PROTCAD_METAL_EMBED_HDR}"
  )
  target_compile_definitions(protcad PUBLIC PROTCAD_USE_METAL=1)
  target_include_directories(protcad
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROTCAD_METAL_GEN_DIR}
  )
  target_link_libraries(protcad PUBLIC ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
  target_compile_options(protcad PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wextra>
  )
endif()

target_compile_definitions(protcad PRIVATE PROTCAD_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")

# CLI tools
add_executable(protcad_energy tools/protcad_energy.cpp)
target_link_libraries(protcad_energy PRIVATE protcad)
target_compile_options(protcad_energy PRIVATE -O3 -Wall -Wextra)

add_executable(protcad_optimize tools/protcad_optimize.cpp)
target_link_libraries(protcad_optimize PRIVATE protcad)
target_compile_options(protcad_optimize PRIVATE -O3 -Wall -Wextra)

add_executable(protcad_batch_bench tools/protcad_batch_bench.cpp)
target_link_libraries(protcad_batch_bench PRIVATE protcad)
target_compile_options(protcad_batch_bench PRIVATE -O3 -Wall -Wextra)

add_executable(protcad_evolve tools/protcad_evolve.cpp)
target_link_libraries(protcad_evolve PRIVATE protcad)
target_compile_options(protcad_evolve PRIVATE -O3 -Wall -Wextra)

# Test executables
if(PROTCAD_RESOLVED_BACKEND STREQUAL "CUDA")
  add_executable(cuda_smoke tests/cuda_smoke.cu)
  target_include_directories(cuda_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_options(cuda_smoke PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
else()
  add_executable(metal_smoke tests/metal_smoke.mm)
  target_include_directories(metal_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(metal_smoke PRIVATE ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
  target_compile_options(metal_smoke PRIVATE
    $<$<COMPILE_LANGUAGE:OBJCXX>:-O2 -fobjc-arc -Wall -Wextra>
  )
endif()

add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core PRIVATE protcad)
target_compile_definitions(test_core PRIVATE PROTCAD_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
target_compile_options(test_core PRIVATE -O2 -Wall -Wextra)

add_executable(test_gpu_physics tests/test_gpu_physics.cpp)
target_link_libraries(test_gpu_physics PRIVATE protcad)
target_compile_definitions(test_gpu_physics PRIVATE PROTCAD_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
target_compile_options(test_gpu_physics PRIVATE -O2 -Wall -Wextra)

include(CTest)
if(PROTCAD_RESOLVED_BACKEND STREQUAL "CUDA")
  add_test(NAME cuda_smoke COMMAND cuda_smoke)
else()
  add_test(NAME metal_smoke COMMAND metal_smoke)
endif()
add_test(NAME test_core COMMAND test_core)
add_test(NAME test_gpu_physics COMMAND test_gpu_physics)
