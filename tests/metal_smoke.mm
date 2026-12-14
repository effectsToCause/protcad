#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      std::fprintf(stderr, "No Metal GPU device available.\n");
      return 1;
    }

    std::printf("Metal Device: %s\n", dev.name.UTF8String);
    std::printf("  Unified Memory:        %s\n", dev.hasUnifiedMemory ? "yes" : "no");
    std::printf("  Max Buffer Length:     %.2f GB\n",
                static_cast<double>(dev.maxBufferLength) / (1024.0 * 1024.0 * 1024.0));
    std::printf("  Max Threadgroup Mem:   %lu bytes\n",
                static_cast<unsigned long>(dev.maxThreadgroupMemoryLength));
    std::printf("  Max Threads/TG:        %lu\n",
                static_cast<unsigned long>(dev.maxThreadsPerThreadgroup.width));

    NSError* err = nil;
    NSString* src =
        @"#include <metal_stdlib>\n"
         "using namespace metal;\n"
         "kernel void k_square(device const float* in_buf [[buffer(0)]],\n"
         "                     device float* out_buf [[buffer(1)]],\n"
         "                     device atomic_uint* acc_i64 [[buffer(2)]],\n"
         "                     constant uint& n [[buffer(3)]],\n"
         "                     uint tid [[thread_position_in_grid]]) {\n"
         "  if (tid < n) {\n"
         "    float v = in_buf[tid];\n"
         "    out_buf[tid] = v * v;\n"
         "    ulong u = 1000000UL;\n"
         "    uint lo = uint(u & 0xffffffffUL);\n"
         "    uint hi = uint(u >> 32);\n"
         "    uint old_lo = atomic_fetch_add_explicit(&acc_i64[0], lo, memory_order_relaxed);\n"
         "    uint carry = (old_lo > (0xffffffffu - lo)) ? 1u : 0u;\n"
         "    atomic_fetch_add_explicit(&acc_i64[1], hi + carry, memory_order_relaxed);\n"
         "  }\n"
         "}\n";

    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion3_2;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
      std::fprintf(stderr, "Metal compile failed: %s\n", err.localizedDescription.UTF8String);
      return 2;
    }

    id<MTLFunction> fn = [lib newFunctionWithName:@"k_square"];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
      std::fprintf(stderr, "Metal PSO failed: %s\n", err.localizedDescription.UTF8String);
      return 3;
    }

    constexpr uint32_t kN = 4096;
    id<MTLBuffer> b_in  = [dev newBufferWithLength:kN * sizeof(float)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_out = [dev newBufferWithLength:kN * sizeof(float)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_acc = [dev newBufferWithLength:2 * sizeof(uint32_t)
                                           options:MTLResourceStorageModeShared];

    float* in_p = static_cast<float*>(b_in.contents);
    for (uint32_t i = 0; i < kN; ++i) in_p[i] = static_cast<float>(i) * 0.25f;
    static_cast<uint64_t*>(b_acc.contents)[0] = 0;

    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:b_in offset:0 atIndex:0];
    [enc setBuffer:b_out offset:0 atIndex:1];
    [enc setBuffer:b_acc offset:0 atIndex:2];
    [enc setBytes:&kN length:sizeof(kN) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((kN + 255) / 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    if (cb.status == MTLCommandBufferStatusError) {
      std::fprintf(stderr, "Metal command buffer error: %s\n",
                   cb.error.localizedDescription.UTF8String);
      return 4;
    }

    const float* out_p = static_cast<const float*>(b_out.contents);
    double max_err = 0.0;
    for (uint32_t i = 0; i < kN; ++i) {
      const double expected = static_cast<double>(in_p[i]) * static_cast<double>(in_p[i]);
      const double diff = std::fabs(static_cast<double>(out_p[i]) - expected);
      if (diff > max_err) max_err = diff;
    }

    const uint64_t acc = static_cast<const uint64_t*>(b_acc.contents)[0];
    const uint64_t expected_acc = static_cast<uint64_t>(kN) * 1000000ULL;

    std::printf("Metal smoke test PASSED (N=%u, SIMD=%lu, max_err=%.3e, i64_acc=%llu).\n",
                kN, static_cast<unsigned long>(pso.threadExecutionWidth),
                max_err, static_cast<unsigned long long>(acc));
    return (max_err < 1e-3 && acc == expected_acc) ? 0 : 5;
  }
}
