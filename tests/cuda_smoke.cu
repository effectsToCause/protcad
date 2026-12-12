#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

#define CUDA_CHECK(expr)                                                     \
  do {                                                                       \
    cudaError_t err__ = (expr);                                              \
    if (err__ != cudaSuccess) {                                              \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,  \
                   __LINE__, cudaGetErrorString(err__));                     \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

__global__ void saxpy_smoke_kernel(const float* in, float* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = in[idx] * 2.0f + 1.0f;
  }
}

}  // namespace

int main() {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  std::printf("Visible CUDA devices: %d\n", device_count);
  if (device_count <= 0) {
    std::fprintf(stderr, "No CUDA devices visible.\n");
    return EXIT_FAILURE;
  }

  int runtime_ver = 0;
  int driver_ver = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));
  CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
  std::printf("CUDA runtime=%d.%d driver=%d.%d\n", runtime_ver / 1000,
              (runtime_ver % 1000) / 10, driver_ver / 1000,
              (driver_ver % 1000) / 10);

  for (int d = 0; d < device_count; ++d) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
    std::printf("Device %d: %s | SM %d.%d | SMs=%d | GlobalMem=%.1f MiB\n", d,
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0));
  }

  CUDA_CHECK(cudaSetDevice(0));

  constexpr int kN = 1024;
  std::vector<float> h_in(kN);
  std::vector<float> h_out(kN, 0.0f);
  for (int i = 0; i < kN; ++i) {
    h_in[i] = static_cast<float>(i) * 0.5f;
  }

  float* d_in = nullptr;
  float* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, kN * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, kN * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), kN * sizeof(float),
                        cudaMemcpyHostToDevice));

  constexpr int kBlock = 256;
  constexpr int kGrid = (kN + kBlock - 1) / kBlock;
  saxpy_smoke_kernel<<<kGrid, kBlock>>>(d_in, d_out, kN);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, kN * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));

  for (int i = 0; i < kN; ++i) {
    float expected = h_in[i] * 2.0f + 1.0f;
    if (std::fabs(h_out[i] - expected) > 1e-6f) {
      std::fprintf(stderr, "Mismatch at %d: got %f expected %f\n", i, h_out[i],
                   expected);
      return EXIT_FAILURE;
    }
  }

  std::printf("Kernel verification passed (%d elements).\n", kN);
  return EXIT_SUCCESS;
}
