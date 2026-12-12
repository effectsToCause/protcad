#include "protcad/gpu_optimizer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace protcad {

namespace {

#define OPT_CUDA_CHECK(call)                                                               \
  do {                                                                                     \
    cudaError_t _err = (call);                                                             \
    if (_err != cudaSuccess) {                                                             \
      throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +            \
                               std::to_string(__LINE__) + " in " + #call + ": " +          \
                               cudaGetErrorString(_err));                                  \
    }                                                                                      \
  } while (0)

template <typename T>
struct DeviceBuf {
  T* ptr = nullptr;
  size_t count = 0;

  DeviceBuf() = default;
  explicit DeviceBuf(size_t n) { alloc(n); }
  ~DeviceBuf() { free(); }

  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;

  void alloc(size_t n) {
    if (n <= count && ptr != nullptr) return;
    free();
    if (n > 0) {
      OPT_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
      count = n;
    }
  }

  void free() {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
      count = 0;
    }
  }
};

constexpr int kMaxChis = 8;

struct ChiGroupList {
  int g[kMaxChis];
};

struct RigidTransformParams {
  float tx, ty, tz;
  float rx, ry, rz;
};

struct FireBatchState {
  float dt;
  float alpha;
  int   n_pos;
  int   converged;
  float rms_force;
  int   steps_taken;
};

struct SaProposal {
  int   mode;       // 0 = no-op, 1 = set multi-chi rotamer, 2 = single-group delta
  int   n_chis;     // for mode 1: 1..kMaxChis
  int   groups[kMaxChis];
  float values[kMaxChis];  // mode 1: target chi (rad); mode 2: values[0] = delta (rad)
};

// ============================================================================
// Device geometry helpers
// ============================================================================

__device__ __forceinline__ bool is_chain_active(int cid, uint64_t chain_mask) {
  if (chain_mask == 0ULL) return true;
  return (cid >= 0 && cid < 64) && ((chain_mask & (1ULL << cid)) != 0ULL);
}

__device__ __forceinline__ float device_dihedral_rad(
    float ix, float iy, float iz,
    float jx, float jy, float jz,
    float kx, float ky, float kz,
    float lx, float ly, float lz) {
  const float b1x = jx - ix;
  const float b1y = jy - iy;
  const float b1z = jz - iz;

  const float b2x = kx - jx;
  const float b2y = ky - jy;
  const float b2z = kz - jz;

  const float b3x = lx - kx;
  const float b3y = ly - ky;
  const float b3z = lz - kz;

  const float n1x = b1y * b2z - b1z * b2y;
  const float n1y = b1z * b2x - b1x * b2z;
  const float n1z = b1x * b2y - b1y * b2x;

  const float n2x = b2y * b3z - b2z * b3y;
  const float n2y = b2z * b3x - b2x * b3z;
  const float n2z = b2x * b3y - b2y * b3x;

  const float b2_len = sqrtf(b2x * b2x + b2y * b2y + b2z * b2z);
  const float sin_term = b2_len * (b1x * n2x + b1y * n2y + b1z * n2z);
  const float cos_term = n1x * n2x + n1y * n2y + n1z * n2z;
  return atan2f(sin_term, cos_term);
}

__device__ __forceinline__ float wrap_pi(float angle) {
  constexpr float kTwoPi = 2.0f * static_cast<float>(PI);
  return remainderf(angle, kTwoPi);
}

__device__ __forceinline__ void rodrigues_rotate(
    float& x, float& y, float& z,
    float px, float py, float pz,
    float ux, float uy, float uz,
    float c, float s, float omc) {
  const float vx = x - px;
  const float vy = y - py;
  const float vz = z - pz;

  const float dot = ux * vx + uy * vy + uz * vz;
  const float cx  = uy * vz - uz * vy;
  const float cy  = uz * vx - ux * vz;
  const float cz  = ux * vy - uy * vx;

  x = px + vx * c + cx * s + ux * dot * omc;
  y = py + vy * c + cy * s + uy * dot * omc;
  z = pz + vz * c + cz * s + uz * dot * omc;
}

// ============================================================================
// 1. Batched Dihedral & Rotamer Builder Kernels
// ============================================================================

__global__ void k_apply_dihedrals_batch(
    float* __restrict__ d_x,
    float* __restrict__ d_y,
    float* __restrict__ d_z,
    int stride,
    int n_atoms,
    const RotGroup* __restrict__ d_rot_groups,
    const int* __restrict__ d_rot_members,
    int n_rot_groups,
    const int* __restrict__ d_group_idx,
    const float* __restrict__ d_delta_rad) {
  const int b = blockIdx.x;
  __shared__ float s_px, s_py, s_pz;
  __shared__ float s_ux, s_uy, s_uz;
  __shared__ float s_c, s_s, s_omc;
  __shared__ int s_start, s_count, s_valid;

  const int base = b * stride;

  if (threadIdx.x == 0) {
    s_valid = 0;
    const int gidx = d_group_idx[b];
    const float delta = d_delta_rad[b];
    if (gidx >= 0 && gidx < n_rot_groups && isfinite(delta) && fabsf(delta) > 1e-7f) {
      const RotGroup g = d_rot_groups[gidx];
      if (g.member_count > 0 &&
          g.axis_a >= 0 && g.axis_a < n_atoms &&
          g.axis_b >= 0 && g.axis_b < n_atoms) {
        const float ax = d_x[base + g.axis_a];
        const float ay = d_y[base + g.axis_a];
        const float az = d_z[base + g.axis_a];
        const float bx = d_x[base + g.axis_b];
        const float by = d_y[base + g.axis_b];
        const float bz = d_z[base + g.axis_b];

        const float dx = bx - ax;
        const float dy = by - ay;
        const float dz = bz - az;
        const float len2 = dx * dx + dy * dy + dz * dz;
        if (len2 > 1e-12f) {
          const float inv_len = rsqrtf(len2);
          s_px = bx;
          s_py = by;
          s_pz = bz;
          s_ux = dx * inv_len;
          s_uy = dy * inv_len;
          s_uz = dz * inv_len;
          sincosf(delta, &s_s, &s_c);
          s_omc = 1.0f - s_c;
          s_start = g.member_start;
          s_count = g.member_count;
          s_valid = 1;
        }
      }
    }
  }
  __syncthreads();

  if (!s_valid) return;

  const float px = s_px, py = s_py, pz = s_pz;
  const float ux = s_ux, uy = s_uy, uz = s_uz;
  const float c = s_c, s = s_s, omc = s_omc;
  const int start = s_start;
  const int count = s_count;

  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    const int m = d_rot_members[start + i];
    if (m >= 0 && m < n_atoms) {
      float x = d_x[base + m];
      float y = d_y[base + m];
      float z = d_z[base + m];
      rodrigues_rotate(x, y, z, px, py, pz, ux, uy, uz, c, s, omc);
      d_x[base + m] = x;
      d_y[base + m] = y;
      d_z[base + m] = z;
    }
  }
}

__global__ void k_set_residue_rotamers_batch(
    float* __restrict__ d_x,
    float* __restrict__ d_y,
    float* __restrict__ d_z,
    int stride,
    int n_atoms,
    const RotGroup* __restrict__ d_rot_groups,
    const int* __restrict__ d_rot_members,
    int n_rot_groups,
    int slot_offset,
    int n_chis,
    ChiGroupList group_ids,
    const float* __restrict__ d_target_chi_rad) {
  const int cand = blockIdx.x;
  const int slot = slot_offset + cand;
  const int base = slot * stride;

  __shared__ float s_px, s_py, s_pz;
  __shared__ float s_ux, s_uy, s_uz;
  __shared__ float s_c, s_s, s_omc;
  __shared__ int s_start, s_count, s_valid;

  for (int chi = 0; chi < n_chis; ++chi) {
    if (threadIdx.x == 0) {
      s_valid = 0;
      const int gidx = group_ids.g[chi];
      const float target = d_target_chi_rad[cand * n_chis + chi];
      if (gidx >= 0 && gidx < n_rot_groups && isfinite(target)) {
        const RotGroup g = d_rot_groups[gidx];
        if (g.member_count > 0 &&
            g.atom_i >= 0 && g.atom_i < n_atoms &&
            g.axis_a >= 0 && g.axis_a < n_atoms &&
            g.axis_b >= 0 && g.axis_b < n_atoms &&
            g.atom_l >= 0 && g.atom_l < n_atoms) {
          const float ix = d_x[base + g.atom_i];
          const float iy = d_y[base + g.atom_i];
          const float iz = d_z[base + g.atom_i];
          const float ax = d_x[base + g.axis_a];
          const float ay = d_y[base + g.axis_a];
          const float az = d_z[base + g.axis_a];
          const float bx = d_x[base + g.axis_b];
          const float by = d_y[base + g.axis_b];
          const float bz = d_z[base + g.axis_b];
          const float lx = d_x[base + g.atom_l];
          const float ly = d_y[base + g.atom_l];
          const float lz = d_z[base + g.atom_l];

          const float dx = bx - ax;
          const float dy = by - ay;
          const float dz = bz - az;
          const float len2 = dx * dx + dy * dy + dz * dz;
          if (len2 > 1e-12f) {
            const float cur = device_dihedral_rad(ix, iy, iz, ax, ay, az, bx, by, bz, lx, ly, lz);
            const float delta = wrap_pi(target - cur);
            if (fabsf(delta) > 1e-7f) {
              const float inv_len = rsqrtf(len2);
              s_px = bx;
              s_py = by;
              s_pz = bz;
              s_ux = dx * inv_len;
              s_uy = dy * inv_len;
              s_uz = dz * inv_len;
              sincosf(delta, &s_s, &s_c);
              s_omc = 1.0f - s_c;
              s_start = g.member_start;
              s_count = g.member_count;
              s_valid = 1;
            }
          }
        }
      }
    }
    __syncthreads();

    if (s_valid) {
      const float px = s_px, py = s_py, pz = s_pz;
      const float ux = s_ux, uy = s_uy, uz = s_uz;
      const float c = s_c, s = s_s, omc = s_omc;
      const int start = s_start;
      const int count = s_count;
      for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int m = d_rot_members[start + i];
        if (m >= 0 && m < n_atoms) {
          float x = d_x[base + m];
          float y = d_y[base + m];
          float z = d_z[base + m];
          rodrigues_rotate(x, y, z, px, py, pz, ux, uy, uz, c, s, omc);
          d_x[base + m] = x;
          d_y[base + m] = y;
          d_z[base + m] = z;
        }
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// 2. Batched Rigid-Body Transform Kernel
// ============================================================================

__global__ void k_rigid_transform_batch(
    float* __restrict__ d_x,
    float* __restrict__ d_y,
    float* __restrict__ d_z,
    const int* __restrict__ d_chain_id,
    int stride,
    int n_atoms,
    int target_chain,
    const RigidTransformParams* __restrict__ d_params) {
  constexpr int kBlock = 256;
  const int b = blockIdx.x;
  const int base = b * stride;
  const int tid = threadIdx.x;

  __shared__ double s_sx[kBlock];
  __shared__ double s_sy[kBlock];
  __shared__ double s_sz[kBlock];
  __shared__ int    s_cnt[kBlock];

  double lx = 0.0, ly = 0.0, lz = 0.0;
  int lcnt = 0;

  for (int i = tid; i < n_atoms; i += kBlock) {
    if (d_chain_id[i] == target_chain) {
      lx += static_cast<double>(d_x[base + i]);
      ly += static_cast<double>(d_y[base + i]);
      lz += static_cast<double>(d_z[base + i]);
      ++lcnt;
    }
  }

  s_sx[tid]  = lx;
  s_sy[tid]  = ly;
  s_sz[tid]  = lz;
  s_cnt[tid] = lcnt;
  __syncthreads();

  for (int off = kBlock / 2; off > 0; off >>= 1) {
    if (tid < off) {
      s_sx[tid]  += s_sx[tid + off];
      s_sy[tid]  += s_sy[tid + off];
      s_sz[tid]  += s_sz[tid + off];
      s_cnt[tid] += s_cnt[tid + off];
    }
    __syncthreads();
  }

  __shared__ float s_cx, s_cy, s_cz;
  __shared__ float s_ux, s_uy, s_uz;
  __shared__ float s_c, s_s, s_omc;
  __shared__ float s_tx, s_ty, s_tz;
  __shared__ int   s_valid;

  if (tid == 0) {
    const int total = s_cnt[0];
    if (total > 0) {
      const double inv_n = 1.0 / static_cast<double>(total);
      s_cx = static_cast<float>(s_sx[0] * inv_n);
      s_cy = static_cast<float>(s_sy[0] * inv_n);
      s_cz = static_cast<float>(s_sz[0] * inv_n);

      const RigidTransformParams p = d_params[b];
      s_tx = p.tx;
      s_ty = p.ty;
      s_tz = p.tz;

      const float theta2 = p.rx * p.rx + p.ry * p.ry + p.rz * p.rz;
      if (theta2 > 1e-14f) {
        const float theta = sqrtf(theta2);
        const float inv_t = 1.0f / theta;
        s_ux = p.rx * inv_t;
        s_uy = p.ry * inv_t;
        s_uz = p.rz * inv_t;
        sincosf(theta, &s_s, &s_c);
        s_omc = 1.0f - s_c;
      } else {
        s_ux = 0.0f;
        s_uy = 0.0f;
        s_uz = 0.0f;
        s_c  = 1.0f;
        s_s  = 0.0f;
        s_omc = 0.0f;
      }
      s_valid = 1;
    } else {
      s_valid = 0;
    }
  }
  __syncthreads();

  if (!s_valid) return;

  const float cx = s_cx, cy = s_cy, cz = s_cz;
  const float ux = s_ux, uy = s_uy, uz = s_uz;
  const float c = s_c, s = s_s, omc = s_omc;
  const float tx = s_tx, ty = s_ty, tz = s_tz;

  for (int i = tid; i < n_atoms; i += kBlock) {
    if (d_chain_id[i] == target_chain) {
      float x = d_x[base + i];
      float y = d_y[base + i];
      float z = d_z[base + i];
      rodrigues_rotate(x, y, z, cx, cy, cz, ux, uy, uz, c, s, omc);
      d_x[base + i] = x + tx;
      d_y[base + i] = y + ty;
      d_z[base + i] = z + tz;
    }
  }
}

// ============================================================================
// 3. Batched GPU FIRE Minimization Kernel
// ============================================================================

__global__ void k_fire_step(
    float* __restrict__ d_x,
    float* __restrict__ d_y,
    float* __restrict__ d_z,
    float* __restrict__ d_vx,
    float* __restrict__ d_vy,
    float* __restrict__ d_vz,
    const float* __restrict__ d_fx,
    const float* __restrict__ d_fy,
    const float* __restrict__ d_fz,
    const uint8_t* __restrict__ d_is_backbone,
    const int* __restrict__ d_chain_id,
    int stride,
    int n_atoms,
    int freeze_backbone,
    uint64_t chain_mask,
    float dt_min,
    float dt_max,
    float max_displacement,
    float f_tol,
    FireBatchState* __restrict__ d_state) {
  constexpr int kBlock = 256;
  constexpr int kNMin = 5;
  constexpr float kFInc = 1.1f;
  constexpr float kFDec = 0.5f;
  constexpr float kAlphaStart = 0.1f;
  constexpr float kFAlpha = 0.99f;

  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t base = static_cast<size_t>(b) * static_cast<size_t>(stride);

  __shared__ FireBatchState s_st;
  if (tid == 0) {
    s_st = d_state[b];
  }
  __syncthreads();

  if (s_st.converged) return;

  __shared__ double s_P[kBlock];
  __shared__ double s_f2[kBlock];
  __shared__ double s_v2[kBlock];
  __shared__ int    s_nfree[kBlock];
  __shared__ int    s_nonfinite[kBlock];

  double lP = 0.0, lf2 = 0.0, lv2 = 0.0;
  int lfree = 0;
  int l_nonfinite = 0;

  for (int i = tid; i < n_atoms; i += kBlock) {
    if (!is_chain_active(d_chain_id[i], chain_mask)) continue;
    if (freeze_backbone && d_is_backbone[i]) continue;
    float fx = d_fx[base + i];
    float fy = d_fy[base + i];
    float fz = d_fz[base + i];
    if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) {
      l_nonfinite = 1;
      fx = 0.0f;
      fy = 0.0f;
      fz = 0.0f;
    }
    float vx = d_vx[base + i];
    float vy = d_vy[base + i];
    float vz = d_vz[base + i];
    if (!isfinite(vx) || !isfinite(vy) || !isfinite(vz)) {
      l_nonfinite = 1;
      vx = 0.0f;
      vy = 0.0f;
      vz = 0.0f;
    }

    lP  += static_cast<double>(fx) * vx + static_cast<double>(fy) * vy + static_cast<double>(fz) * vz;
    lf2 += static_cast<double>(fx) * fx + static_cast<double>(fy) * fy + static_cast<double>(fz) * fz;
    lv2 += static_cast<double>(vx) * vx + static_cast<double>(vy) * vy + static_cast<double>(vz) * vz;
    ++lfree;
  }

  s_P[tid]         = lP;
  s_f2[tid]        = lf2;
  s_v2[tid]        = lv2;
  s_nfree[tid]     = lfree;
  s_nonfinite[tid] = l_nonfinite;
  __syncthreads();

  for (int off = kBlock / 2; off > 0; off >>= 1) {
    if (tid < off) {
      s_P[tid]         += s_P[tid + off];
      s_f2[tid]        += s_f2[tid + off];
      s_v2[tid]        += s_v2[tid + off];
      s_nfree[tid]     += s_nfree[tid + off];
      s_nonfinite[tid] |= s_nonfinite[tid + off];
    }
    __syncthreads();
  }

  __shared__ float s_cv, s_cf, s_dt;
  __shared__ int s_stop;

  if (tid == 0) {
    const double P  = s_P[0];
    const double f2 = s_f2[0];
    const double v2 = s_v2[0];
    const int nfree_raw = s_nfree[0];
    const int has_nonfinite =
        (s_nonfinite[0] != 0 || !isfinite(P) || !isfinite(f2) || !isfinite(v2)) ? 1 : 0;

    const float rms_f = (nfree_raw > 0)
        ? static_cast<float>(sqrt(f2 / static_cast<double>(nfree_raw)))
        : 0.0f;
    s_st.rms_force = has_nonfinite ? INFINITY : rms_f;

    if (nfree_raw == 0) {
      s_st.converged = 1;
      d_state[b] = s_st;
      s_stop = 1;
    } else if (!has_nonfinite && isfinite(rms_f) && rms_f <= f_tol) {
      s_st.converged = 1;
      d_state[b] = s_st;
      s_stop = 1;
    } else {
      s_stop = 0;
      if (!has_nonfinite && v2 > 0.0 && P > 0.0) {
        s_st.n_pos += 1;
        if (s_st.n_pos > kNMin) {
          s_st.dt = fminf(s_st.dt * kFInc, dt_max);
          s_st.alpha *= kFAlpha;
        }
        s_cv = 1.0f - s_st.alpha;
        const double ratio = (f2 > 1e-30) ? sqrt(v2 / f2) : 0.0;
        const float cf_val = s_st.alpha * static_cast<float>(ratio);
        s_cf = isfinite(cf_val) ? cf_val : 0.0f;
      } else if (has_nonfinite || v2 > 0.0) {
        s_st.n_pos = 0;
        s_st.dt = fmaxf(s_st.dt * kFDec, dt_min);
        s_st.alpha = kAlphaStart;
        s_cv = 0.0f;
        s_cf = 0.0f;
      } else {
        s_cv = 0.0f;
        s_cf = 0.0f;
      }
      s_dt = s_st.dt;
      s_st.steps_taken += 1;
      d_state[b] = s_st;
    }
  }
  __syncthreads();

  if (s_stop) return;

  const float cv = s_cv;
  const float cf = s_cf;
  const float dt = s_dt;
  const float max_d2 = max_displacement * max_displacement;

  for (int i = tid; i < n_atoms; i += kBlock) {
    if (!is_chain_active(d_chain_id[i], chain_mask)) continue;
    if (freeze_backbone && d_is_backbone[i]) {
      d_vx[base + i] = 0.0f;
      d_vy[base + i] = 0.0f;
      d_vz[base + i] = 0.0f;
      continue;
    }

    float fx = d_fx[base + i];
    float fy = d_fy[base + i];
    float fz = d_fz[base + i];
    if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) {
      fx = 0.0f;
      fy = 0.0f;
      fz = 0.0f;
    }

    float vx, vy, vz;
    if (cv == 0.0f) {
      vx = cf * fx + dt * fx;
      vy = cf * fy + dt * fy;
      vz = cf * fz + dt * fz;
    } else {
      const float vx_old = d_vx[base + i];
      const float vy_old = d_vy[base + i];
      const float vz_old = d_vz[base + i];
      if (isfinite(vx_old) && isfinite(vy_old) && isfinite(vz_old)) {
        vx = cv * vx_old + cf * fx + dt * fx;
        vy = cv * vy_old + cf * fy + dt * fy;
        vz = cv * vz_old + cf * fz + dt * fz;
      } else {
        vx = cf * fx + dt * fx;
        vy = cf * fy + dt * fy;
        vz = cf * fz + dt * fz;
      }
    }

    float dx = dt * vx;
    float dy = dt * vy;
    float dz = dt * vz;

    const float disp2 = dx * dx + dy * dy + dz * dz;
    if (!isfinite(disp2) || !isfinite(dx) || !isfinite(dy) || !isfinite(dz) ||
        !isfinite(vx) || !isfinite(vy) || !isfinite(vz)) {
      dx = 0.0f;
      dy = 0.0f;
      dz = 0.0f;
      vx = 0.0f;
      vy = 0.0f;
      vz = 0.0f;
    } else if (disp2 > max_d2 && disp2 > 0.0f) {
      const float scale = max_displacement * rsqrtf(disp2);
      dx *= scale;
      dy *= scale;
      dz *= scale;
      vx *= scale;
      vy *= scale;
      vz *= scale;
    }

    d_vx[base + i] = vx;
    d_vy[base + i] = vy;
    d_vz[base + i] = vz;

    d_x[base + i] += dx;
    d_y[base + i] += dy;
    d_z[base + i] += dz;
  }
}

// ============================================================================
// 4. Torsion-Space Torque Projection & Group Application Kernels
// ============================================================================

__global__ void k_project_torques(
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_z,
    const float* __restrict__ d_fx,
    const float* __restrict__ d_fy,
    const float* __restrict__ d_fz,
    int stride,
    int n_atoms,
    int slot_idx,
    const RotGroup* __restrict__ d_rot_groups,
    const int* __restrict__ d_rot_members,
    const int* __restrict__ d_active_groups,
    float* __restrict__ d_torques) {
  constexpr int kBlock = 64;
  const int idx = blockIdx.x;
  const int tid = threadIdx.x;
  const int base = slot_idx * stride;

  __shared__ float s_px, s_py, s_pz;
  __shared__ float s_ux, s_uy, s_uz;
  __shared__ int s_start, s_count, s_valid;
  __shared__ double s_tau[kBlock];

  if (tid == 0) {
    s_valid = 0;
    const int gidx = d_active_groups[idx];
    const RotGroup g = d_rot_groups[gidx];
    if (g.member_count > 0 &&
        g.axis_a >= 0 && g.axis_a < n_atoms &&
        g.axis_b >= 0 && g.axis_b < n_atoms) {
      const float ax = d_x[base + g.axis_a];
      const float ay = d_y[base + g.axis_a];
      const float az = d_z[base + g.axis_a];
      const float bx = d_x[base + g.axis_b];
      const float by = d_y[base + g.axis_b];
      const float bz = d_z[base + g.axis_b];
      const float dx = bx - ax;
      const float dy = by - ay;
      const float dz = bz - az;
      const float len2 = dx * dx + dy * dy + dz * dz;
      if (len2 > 1e-12f) {
        const float inv_len = rsqrtf(len2);
        s_px = bx;
        s_py = by;
        s_pz = bz;
        s_ux = dx * inv_len;
        s_uy = dy * inv_len;
        s_uz = dz * inv_len;
        s_start = g.member_start;
        s_count = g.member_count;
        s_valid = 1;
      }
    }
  }
  __syncthreads();

  if (!s_valid) {
    if (tid == 0) d_torques[idx] = 0.0f;
    return;
  }

  const float px = s_px, py = s_py, pz = s_pz;
  const float ux = s_ux, uy = s_uy, uz = s_uz;
  const int start = s_start;
  const int count = s_count;

  double ltau = 0.0;
  for (int i = tid; i < count; i += kBlock) {
    const int m = d_rot_members[start + i];
    if (m >= 0 && m < n_atoms) {
      const float rx = d_x[base + m] - px;
      const float ry = d_y[base + m] - py;
      const float rz = d_z[base + m] - pz;
      const float fx = d_fx[base + m];
      const float fy = d_fy[base + m];
      const float fz = d_fz[base + m];
      if (isfinite(fx) && isfinite(fy) && isfinite(fz)) {
        const double cx = static_cast<double>(ry) * fz - static_cast<double>(rz) * fy;
        const double cy = static_cast<double>(rz) * fx - static_cast<double>(rx) * fz;
        const double cz = static_cast<double>(rx) * fy - static_cast<double>(ry) * fx;
        ltau += static_cast<double>(ux) * cx + static_cast<double>(uy) * cy +
                static_cast<double>(uz) * cz;
      }
    }
  }

  s_tau[tid] = ltau;
  __syncthreads();

  for (int off = kBlock / 2; off > 0; off >>= 1) {
    if (tid < off) s_tau[tid] += s_tau[tid + off];
    __syncthreads();
  }

  if (tid == 0) {
    const float tau = static_cast<float>(s_tau[0]);
    d_torques[idx] = isfinite(tau) ? tau : 0.0f;
  }
}

// Apply a wave of mutually disjoint RotGroups to a single slot in parallel (1 block per group).
__global__ void k_apply_group_wave_slot(
    float* __restrict__ d_x,
    float* __restrict__ d_y,
    float* __restrict__ d_z,
    int stride,
    int n_atoms,
    int slot_idx,
    const RotGroup* __restrict__ d_rot_groups,
    const int* __restrict__ d_rot_members,
    const int* __restrict__ d_wave_groups,
    const float* __restrict__ d_wave_deltas) {
  const int idx = blockIdx.x;
  const int base = slot_idx * stride;

  __shared__ float s_px, s_py, s_pz;
  __shared__ float s_ux, s_uy, s_uz;
  __shared__ float s_c, s_s, s_omc;
  __shared__ int s_start, s_count, s_valid;

  if (threadIdx.x == 0) {
    s_valid = 0;
    const float delta = d_wave_deltas[idx];
    if (isfinite(delta) && fabsf(delta) > 1e-7f) {
      const RotGroup g = d_rot_groups[d_wave_groups[idx]];
      if (g.member_count > 0 &&
          g.axis_a >= 0 && g.axis_a < n_atoms &&
          g.axis_b >= 0 && g.axis_b < n_atoms) {
        const float ax = d_x[base + g.axis_a];
        const float ay = d_y[base + g.axis_a];
        const float az = d_z[base + g.axis_a];
        const float bx = d_x[base + g.axis_b];
        const float by = d_y[base + g.axis_b];
        const float bz = d_z[base + g.axis_b];
        const float dx = bx - ax;
        const float dy = by - ay;
        const float dz = bz - az;
        const float len2 = dx * dx + dy * dy + dz * dz;
        if (len2 > 1e-12f) {
          const float inv_len = rsqrtf(len2);
          s_px = bx;
          s_py = by;
          s_pz = bz;
          s_ux = dx * inv_len;
          s_uy = dy * inv_len;
          s_uz = dz * inv_len;
          sincosf(delta, &s_s, &s_c);
          s_omc = 1.0f - s_c;
          s_start = g.member_start;
          s_count = g.member_count;
          s_valid = 1;
        }
      }
    }
  }
  __syncthreads();

  if (!s_valid) return;

  const float px = s_px, py = s_py, pz = s_pz;
  const float ux = s_ux, uy = s_uy, uz = s_uz;
  const float c = s_c, s = s_s, omc = s_omc;
  const int start = s_start;
  const int count = s_count;

  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    const int m = d_rot_members[start + i];
    if (m >= 0 && m < n_atoms) {
      float x = d_x[base + m];
      float y = d_y[base + m];
      float z = d_z[base + m];
      rodrigues_rotate(x, y, z, px, py, pz, ux, uy, uz, c, s, omc);
      d_x[base + m] = x;
      d_y[base + m] = y;
      d_z[base + m] = z;
    }
  }
}

// Apply potentially overlapping RotGroups (e.g. backbone phi/psi) sequentially in 1 block.
__global__ void k_apply_group_list_sequential(
    float* __restrict__ d_x,
    float* __restrict__ d_y,
    float* __restrict__ d_z,
    int stride,
    int n_atoms,
    int slot_idx,
    const RotGroup* __restrict__ d_rot_groups,
    const int* __restrict__ d_rot_members,
    const int* __restrict__ d_seq_groups,
    const float* __restrict__ d_seq_deltas,
    int n_seq) {
  const int base = slot_idx * stride;

  __shared__ float s_px, s_py, s_pz;
  __shared__ float s_ux, s_uy, s_uz;
  __shared__ float s_c, s_s, s_omc;
  __shared__ int s_start, s_count, s_valid;

  for (int idx = 0; idx < n_seq; ++idx) {
    if (threadIdx.x == 0) {
      s_valid = 0;
      const float delta = d_seq_deltas[idx];
      if (isfinite(delta) && fabsf(delta) > 1e-7f) {
        const RotGroup g = d_rot_groups[d_seq_groups[idx]];
        if (g.member_count > 0 &&
            g.axis_a >= 0 && g.axis_a < n_atoms &&
            g.axis_b >= 0 && g.axis_b < n_atoms) {
          const float ax = d_x[base + g.axis_a];
          const float ay = d_y[base + g.axis_a];
          const float az = d_z[base + g.axis_a];
          const float bx = d_x[base + g.axis_b];
          const float by = d_y[base + g.axis_b];
          const float bz = d_z[base + g.axis_b];
          const float dx = bx - ax;
          const float dy = by - ay;
          const float dz = bz - az;
          const float len2 = dx * dx + dy * dy + dz * dz;
          if (len2 > 1e-12f) {
            const float inv_len = rsqrtf(len2);
            s_px = bx;
            s_py = by;
            s_pz = bz;
            s_ux = dx * inv_len;
            s_uy = dy * inv_len;
            s_uz = dz * inv_len;
            sincosf(delta, &s_s, &s_c);
            s_omc = 1.0f - s_c;
            s_start = g.member_start;
            s_count = g.member_count;
            s_valid = 1;
          }
        }
      }
    }
    __syncthreads();

    if (s_valid) {
      const float px = s_px, py = s_py, pz = s_pz;
      const float ux = s_ux, uy = s_uy, uz = s_uz;
      const float c = s_c, s = s_s, omc = s_omc;
      const int start = s_start;
      const int count = s_count;
      for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int m = d_rot_members[start + i];
        if (m >= 0 && m < n_atoms) {
          float x = d_x[base + m];
          float y = d_y[base + m];
          float z = d_z[base + m];
          rodrigues_rotate(x, y, z, px, py, pz, ux, uy, uz, c, s, omc);
          d_x[base + m] = x;
          d_y[base + m] = y;
          d_z[base + m] = z;
        }
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// 5. Batched Simulated Annealing Proposal & Slot Management Kernels
// ============================================================================

__global__ void k_copy_slots_range(
    float* __restrict__ d_x,
    float* __restrict__ d_y,
    float* __restrict__ d_z,
    int stride,
    int n_atoms,
    int src_offset,
    int dst_offset) {
  const int k = blockIdx.x;
  const int src_base = (src_offset + k) * stride;
  const int dst_base = (dst_offset + k) * stride;
  for (int i = threadIdx.x; i < n_atoms; i += blockDim.x) {
    d_x[dst_base + i] = d_x[src_base + i];
    d_y[dst_base + i] = d_y[src_base + i];
    d_z[dst_base + i] = d_z[src_base + i];
  }
}

__global__ void k_commit_accepted_slots(
    float* __restrict__ d_x,
    float* __restrict__ d_y,
    float* __restrict__ d_z,
    int stride,
    int n_atoms,
    const uint8_t* __restrict__ d_accept,
    int src_offset,
    int dst_offset) {
  const int k = blockIdx.x;
  if (!d_accept[k]) return;
  const int src_base = (src_offset + k) * stride;
  const int dst_base = (dst_offset + k) * stride;
  for (int i = threadIdx.x; i < n_atoms; i += blockDim.x) {
    d_x[dst_base + i] = d_x[src_base + i];
    d_y[dst_base + i] = d_y[src_base + i];
    d_z[dst_base + i] = d_z[src_base + i];
  }
}

__global__ void k_apply_sa_proposals(
    float* __restrict__ d_x,
    float* __restrict__ d_y,
    float* __restrict__ d_z,
    int stride,
    int n_atoms,
    const RotGroup* __restrict__ d_rot_groups,
    const int* __restrict__ d_rot_members,
    int n_rot_groups,
    const SaProposal* __restrict__ d_proposals) {
  const int b = blockIdx.x;
  const int base = b * stride;

  __shared__ SaProposal s_prop;
  __shared__ float s_px, s_py, s_pz;
  __shared__ float s_ux, s_uy, s_uz;
  __shared__ float s_c, s_s, s_omc;
  __shared__ int s_start, s_count, s_valid;

  if (threadIdx.x == 0) {
    s_prop = d_proposals[b];
  }
  __syncthreads();

  if (s_prop.mode == 0) return;

  const int n_steps = (s_prop.mode == 1) ? s_prop.n_chis : 1;
  for (int step = 0; step < n_steps; ++step) {
    if (threadIdx.x == 0) {
      s_valid = 0;
      const int gidx = s_prop.groups[step];
      const float val = s_prop.values[step];
      if (gidx >= 0 && gidx < n_rot_groups && isfinite(val)) {
        const RotGroup g = d_rot_groups[gidx];
        if (g.member_count > 0 &&
            g.axis_a >= 0 && g.axis_a < n_atoms &&
            g.axis_b >= 0 && g.axis_b < n_atoms) {
          const float ax = d_x[base + g.axis_a];
          const float ay = d_y[base + g.axis_a];
          const float az = d_z[base + g.axis_a];
          const float bx = d_x[base + g.axis_b];
          const float by = d_y[base + g.axis_b];
          const float bz = d_z[base + g.axis_b];
          const float dx = bx - ax;
          const float dy = by - ay;
          const float dz = bz - az;
          const float len2 = dx * dx + dy * dy + dz * dz;
          if (len2 > 1e-12f) {
            float delta = val;
            bool ok = true;
            if (s_prop.mode == 1) {
              if (g.atom_i >= 0 && g.atom_i < n_atoms &&
                  g.atom_l >= 0 && g.atom_l < n_atoms) {
                const float cur = device_dihedral_rad(
                    d_x[base + g.atom_i], d_y[base + g.atom_i], d_z[base + g.atom_i],
                    ax, ay, az, bx, by, bz,
                    d_x[base + g.atom_l], d_y[base + g.atom_l], d_z[base + g.atom_l]);
                delta = wrap_pi(val - cur);
              } else {
                ok = false;
              }
            }
            if (ok && fabsf(delta) > 1e-7f) {
              const float inv_len = rsqrtf(len2);
              s_px = bx;
              s_py = by;
              s_pz = bz;
              s_ux = dx * inv_len;
              s_uy = dy * inv_len;
              s_uz = dz * inv_len;
              sincosf(delta, &s_s, &s_c);
              s_omc = 1.0f - s_c;
              s_start = g.member_start;
              s_count = g.member_count;
              s_valid = 1;
            }
          }
        }
      }
    }
    __syncthreads();

    if (s_valid) {
      const float px = s_px, py = s_py, pz = s_pz;
      const float ux = s_ux, uy = s_uy, uz = s_uz;
      const float c = s_c, s = s_s, omc = s_omc;
      const int start = s_start;
      const int count = s_count;
      for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int m = d_rot_members[start + i];
        if (m >= 0 && m < n_atoms) {
          float x = d_x[base + m];
          float y = d_y[base + m];
          float z = d_z[base + m];
          rodrigues_rotate(x, y, z, px, py, pz, ux, uy, uz, c, s, omc);
          d_x[base + m] = x;
          d_y[base + m] = y;
          d_z[base + m] = z;
        }
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// Host helper utilities
// ============================================================================

const std::vector<RotamerEntry>& lookup_rotamers_for_residue(
    const ForceField& ff, const ResidueInfo& res) {
  const auto& direct = ff.rotamers_for(res.res_name);
  if (!direct.empty()) return direct;
  return ff.rotamers_for(ForceField::canonical_name(res.res_name));
}

std::vector<int> collect_sorted_chi_groups(const SystemTopology& sys, const ResidueInfo& res) {
  std::vector<std::pair<int, int>> chi_pairs;
  const int g_end = std::min(res.rot_group_start + res.rot_group_count,
                             static_cast<int>(sys.rot_groups.size()));
  for (int g = std::max(0, res.rot_group_start); g < g_end; ++g) {
    if (sys.rot_groups[g].chi_idx >= 0) {
      chi_pairs.emplace_back(sys.rot_groups[g].chi_idx, g);
    }
  }
  std::sort(chi_pairs.begin(), chi_pairs.end());
  std::vector<int> out;
  out.reserve(chi_pairs.size());
  for (const auto& p : chi_pairs) out.push_back(p.second);
  return out;
}

float rotamer_prior_energy(const RotamerEntry& rot, size_t n_rots) {
  if (rot.energy != 0.0f) return rot.energy;
  if (rot.probability > 0.0f) {
    return -std::log(std::max(rot.probability, 1e-6f)) -
           std::log(static_cast<float>(std::max<size_t>(n_rots, 1)));
  }
  return 0.0f;
}

double elapsed_ms_since(std::chrono::steady_clock::time_point t0) {
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void accumulate_weighted_breakdown(EnergyBreakdown& dst,
                                   double& clash_acc,
                                   const EnergyBreakdown& src,
                                   double w) {
  dst.bond          += w * src.bond;
  dst.angle         += w * src.angle;
  dst.dihedral      += w * src.dihedral;
  dst.improper      += w * src.improper;
  dst.vdw           += w * src.vdw;
  dst.elec          += w * src.elec;
  dst.solv_polar    += w * src.solv_polar;
  dst.solv_nonpolar += w * src.solv_nonpolar;
  dst.solv_entropy  += w * src.solv_entropy;
  dst.hbond         += w * src.hbond;
  dst.tether        += w * src.tether;
  clash_acc         += w * static_cast<double>(src.clashes);
}

void finalize_weighted_breakdown(EnergyBreakdown& dst, double clash_acc, double w_sum) {
  if (w_sum <= 0.0) return;
  const double inv_w = 1.0 / w_sum;
  dst.bond          *= inv_w;
  dst.angle         *= inv_w;
  dst.dihedral      *= inv_w;
  dst.improper      *= inv_w;
  dst.vdw           *= inv_w;
  dst.elec          *= inv_w;
  dst.solv_polar    *= inv_w;
  dst.solv_nonpolar *= inv_w;
  dst.solv_entropy  *= inv_w;
  dst.hbond         *= inv_w;
  dst.tether        *= inv_w;
  dst.clashes        = static_cast<int>(std::lround(clash_acc * inv_w));
  dst.compute_total();
}

}  // namespace

// ============================================================================
// GpuOptimizer Implementation
// ============================================================================

void GpuOptimizer::apply_dihedrals_batch(GpuEnergyEngine& engine,
                                         int batch_size,
                                         const int* d_group_idx,
                                         const float* d_delta_rad) {
  if (batch_size <= 0 || engine.n_atoms() <= 0 || engine.n_rot_groups() <= 0 ||
      d_group_idx == nullptr || d_delta_rad == nullptr) {
    return;
  }
  if (batch_size > engine.max_batch()) {
    throw std::runtime_error("apply_dihedrals_batch: batch_size exceeds engine.max_batch()");
  }

  k_apply_dihedrals_batch<<<batch_size, 64, 0, engine.stream()>>>(
      engine.d_x(), engine.d_y(), engine.d_z(),
      engine.stride(), engine.n_atoms(),
      engine.d_rot_groups(), engine.d_rot_members(),
      engine.n_rot_groups(),
      d_group_idx, d_delta_rad);
  OPT_CUDA_CHECK(cudaGetLastError());
}

void GpuOptimizer::apply_rigid_transform_batch(GpuEnergyEngine& engine,
                                               int batch_size,
                                               int target_chain,
                                               const float* h_tx, const float* h_ty, const float* h_tz,
                                               const float* h_rx, const float* h_ry, const float* h_rz) {
  if (batch_size <= 0 || engine.n_atoms() <= 0) return;
  if (batch_size > engine.max_batch()) {
    throw std::runtime_error("apply_rigid_transform_batch: batch_size exceeds engine.max_batch()");
  }

  std::vector<RigidTransformParams> h_params(static_cast<size_t>(batch_size));
  for (int b = 0; b < batch_size; ++b) {
    h_params[b].tx = h_tx ? h_tx[b] : 0.0f;
    h_params[b].ty = h_ty ? h_ty[b] : 0.0f;
    h_params[b].tz = h_tz ? h_tz[b] : 0.0f;
    h_params[b].rx = h_rx ? h_rx[b] : 0.0f;
    h_params[b].ry = h_ry ? h_ry[b] : 0.0f;
    h_params[b].rz = h_rz ? h_rz[b] : 0.0f;
  }

  DeviceBuf<RigidTransformParams> d_params(static_cast<size_t>(batch_size));
  OPT_CUDA_CHECK(cudaMemcpyAsync(
      d_params.ptr, h_params.data(),
      static_cast<size_t>(batch_size) * sizeof(RigidTransformParams),
      cudaMemcpyHostToDevice, engine.stream()));

  k_rigid_transform_batch<<<batch_size, 256, 0, engine.stream()>>>(
      engine.d_x(), engine.d_y(), engine.d_z(),
      engine.d_chain_id(),
      engine.stride(), engine.n_atoms(),
      target_chain, d_params.ptr);
  OPT_CUDA_CHECK(cudaGetLastError());
  OPT_CUDA_CHECK(cudaStreamSynchronize(engine.stream()));
}

OptimizeSummary GpuOptimizer::pack_rotamers(GpuEnergyEngine& engine,
                                            const SystemTopology& sys,
                                            const ForceField& ff,
                                            const std::vector<int>& pack_residues,
                                            const EnergyConfig& base_cfg,
                                            const PackConfig& pack_cfg) {
  const auto t0 = std::chrono::steady_clock::now();
  OptimizeSummary summary;

  EnergyConfig exact_cfg = base_cfg;
  exact_cfg.frozen_dielectric = 0;
  summary.initial_energy = engine.evaluate(exact_cfg, 0);

  if (pack_residues.empty() || pack_cfg.n_sweeps <= 0) {
    summary.final_energy = summary.initial_energy;
    summary.elapsed_ms = elapsed_ms_since(t0);
    return summary;
  }

  struct PackResPlan {
    int n_chis = 0;
    int slot_offset = 0;
    int n_lib_cand = 0;
    ChiGroupList group_ids{};
    std::vector<float> target_chi_rad;  // size = n_lib_cand * n_chis
    std::vector<float> priors;          // size = slot_offset + n_lib_cand
  };

  std::vector<PackResPlan> plans;
  plans.reserve(pack_residues.size());
  int max_cand = 1;
  size_t max_chi_floats = 1;

  for (int res_idx : pack_residues) {
    if (res_idx < 0 || res_idx >= sys.n_residues) continue;
    const ResidueInfo& res = sys.residues[res_idx];
    if (res.rot_group_count <= 0) continue;

    auto chi_groups = collect_sorted_chi_groups(sys, res);
    if (chi_groups.empty()) continue;

    const auto& rots = lookup_rotamers_for_residue(ff, res);
    if (rots.empty() || rots[0].chi_deg.empty()) continue;

    const int n_chis = std::min({static_cast<int>(chi_groups.size()),
                                 static_cast<int>(rots[0].chi_deg.size()),
                                 kMaxChis});
    if (n_chis <= 0) continue;

    PackResPlan plan;
    plan.n_chis = n_chis;
    plan.slot_offset = pack_cfg.include_current ? 1 : 0;
    for (int c = 0; c < kMaxChis; ++c) {
      plan.group_ids.g[c] = (c < n_chis) ? chi_groups[c] : -1;
    }

    if (pack_cfg.include_current) {
      plan.priors.push_back(0.0f);
    }

    const int mult = pack_cfg.expand_subrotamers ? 3 : 1;
    plan.target_chi_rad.reserve(rots.size() * static_cast<size_t>(mult) * static_cast<size_t>(n_chis));
    plan.priors.reserve(static_cast<size_t>(plan.slot_offset) + rots.size() * static_cast<size_t>(mult));

    const float deg2rad = static_cast<float>(DEG2RAD);
    const float sub_rad = pack_cfg.subrotamer_deg * deg2rad;

    for (const RotamerEntry& rot : rots) {
      if (static_cast<int>(rot.chi_deg.size()) < n_chis) continue;
      const float prior = rotamer_prior_energy(rot, rots.size());

      auto append_candidate = [&](float chi1_offset_rad) {
        for (int c = 0; c < n_chis; ++c) {
          float ang = rot.chi_deg[c] * deg2rad;
          if (c == 0) ang += chi1_offset_rad;
          plan.target_chi_rad.push_back(ang);
        }
        plan.priors.push_back(prior);
        ++plan.n_lib_cand;
      };

      append_candidate(0.0f);
      if (pack_cfg.expand_subrotamers) {
        append_candidate(+sub_rad);
        append_candidate(-sub_rad);
      }
    }

    if (plan.n_lib_cand <= 0) continue;

    const int n_cand = plan.slot_offset + plan.n_lib_cand;
    max_cand = std::max(max_cand, n_cand);
    max_chi_floats = std::max(max_chi_floats, plan.target_chi_rad.size());
    plans.push_back(std::move(plan));
  }

  if (plans.empty()) {
    summary.final_energy = summary.initial_energy;
    summary.elapsed_ms = elapsed_ms_since(t0);
    return summary;
  }

  engine.ensure_batch_capacity(max_cand);
  DeviceBuf<float> d_target_chi(max_chi_floats);
  cudaStream_t stream = engine.stream();

  for (int sweep = 0; sweep < pack_cfg.n_sweeps; ++sweep) {
    EnergyConfig step_cfg = base_cfg;
    if (sweep == 0 && pack_cfg.use_soft_rep_first) {
      step_cfg.vdw_mode = VdwMode::SOFT_REP;
    }
    if (pack_cfg.frozen_dielectric) {
      // Refresh slot 0's local dielectric/occlusion once per sweep; broadcast_slot0()
      // propagates d_eps_local_ and d_free_frac_ from slot 0 to all candidate slots.
      EnergyConfig refresh_cfg = step_cfg;
      refresh_cfg.frozen_dielectric = 0;
      engine.launch_energy(1, refresh_cfg, false);
    }
    step_cfg.frozen_dielectric = pack_cfg.frozen_dielectric ? 1 : 0;

    for (const PackResPlan& plan : plans) {
      const int n_cand = plan.slot_offset + plan.n_lib_cand;
      engine.broadcast_slot0(n_cand);

      OPT_CUDA_CHECK(cudaMemcpyAsync(
          d_target_chi.ptr, plan.target_chi_rad.data(),
          plan.target_chi_rad.size() * sizeof(float),
          cudaMemcpyHostToDevice, stream));

      k_set_residue_rotamers_batch<<<plan.n_lib_cand, 64, 0, stream>>>(
          engine.d_x(), engine.d_y(), engine.d_z(),
          engine.stride(), engine.n_atoms(),
          engine.d_rot_groups(), engine.d_rot_members(),
          engine.n_rot_groups(),
          plan.slot_offset, plan.n_chis, plan.group_ids,
          d_target_chi.ptr);
      OPT_CUDA_CHECK(cudaGetLastError());

      auto energies = engine.evaluate_batch(n_cand, step_cfg);

      int best_idx = 0;
      double best_score = std::numeric_limits<double>::infinity();
      for (int c = 0; c < n_cand; ++c) {
        const double score = energies[c].total +
                             static_cast<double>(pack_cfg.rotamer_prior_w) *
                                 static_cast<double>(plan.priors[c]);
        if (std::isfinite(score) && score < best_score) {
          best_score = score;
          best_idx = c;
        }
      }

      if (best_idx != 0) {
        engine.copy_slot(best_idx, 0);
      }
      ++summary.steps_taken;
    }
  }

  summary.final_energy = engine.evaluate(exact_cfg, 0);
  summary.elapsed_ms = elapsed_ms_since(t0);
  return summary;
}

std::vector<OptimizeSummary> GpuOptimizer::minimize_fire(GpuEnergyEngine& engine,
                                                         int batch_size,
                                                         const EnergyConfig& base_cfg,
                                                         const FireConfig& fire_cfg) {
  const auto t0 = std::chrono::steady_clock::now();
  if (batch_size <= 0) return {};
  if (batch_size > engine.max_batch()) {
    throw std::runtime_error("minimize_fire: batch_size exceeds engine.max_batch()");
  }

  EnergyConfig exact_cfg = base_cfg;
  exact_cfg.frozen_dielectric = 0;
  auto init_energies = engine.evaluate_batch(batch_size, exact_cfg);

  std::vector<OptimizeSummary> summaries(static_cast<size_t>(batch_size));
  for (int b = 0; b < batch_size; ++b) {
    summaries[b].initial_energy = init_energies[b];
  }

  if (fire_cfg.max_steps <= 0 || engine.n_atoms() <= 0) {
    const double ms = elapsed_ms_since(t0);
    for (int b = 0; b < batch_size; ++b) {
      summaries[b].final_energy = init_energies[b];
      summaries[b].steps_taken = 0;
      summaries[b].elapsed_ms = ms;
    }
    return summaries;
  }

  const size_t vel_elems = static_cast<size_t>(batch_size) * static_cast<size_t>(engine.stride());
  DeviceBuf<float> d_vx(vel_elems);
  DeviceBuf<float> d_vy(vel_elems);
  DeviceBuf<float> d_vz(vel_elems);
  DeviceBuf<FireBatchState> d_state(static_cast<size_t>(batch_size));

  cudaStream_t stream = engine.stream();
  OPT_CUDA_CHECK(cudaMemsetAsync(d_vx.ptr, 0, vel_elems * sizeof(float), stream));
  OPT_CUDA_CHECK(cudaMemsetAsync(d_vy.ptr, 0, vel_elems * sizeof(float), stream));
  OPT_CUDA_CHECK(cudaMemsetAsync(d_vz.ptr, 0, vel_elems * sizeof(float), stream));

  std::vector<FireBatchState> h_state(static_cast<size_t>(batch_size));
  for (int b = 0; b < batch_size; ++b) {
    h_state[b].dt          = fire_cfg.dt_init;
    h_state[b].alpha       = 0.1f;
    h_state[b].n_pos       = 0;
    h_state[b].converged   = 0;
    h_state[b].rms_force   = 0.0f;
    h_state[b].steps_taken = 0;
  }
  OPT_CUDA_CHECK(cudaMemcpyAsync(
      d_state.ptr, h_state.data(),
      static_cast<size_t>(batch_size) * sizeof(FireBatchState),
      cudaMemcpyHostToDevice, stream));

  EnergyConfig step_cfg = base_cfg;
  step_cfg.tether_k = fire_cfg.backbone_tether_k;
  step_cfg.tether_backbone_only = 1;
  step_cfg.vdw_mode = fire_cfg.use_soft_rep ? VdwMode::SOFT_REP : base_cfg.vdw_mode;

  const int refresh = std::max(1, fire_cfg.dielectric_refresh);
  const int freeze_bb = fire_cfg.freeze_backbone ? 1 : 0;

  for (int s = 0; s < fire_cfg.max_steps; ++s) {
    step_cfg.frozen_dielectric = (s % refresh == 0) ? 0 : 1;
    engine.launch_energy(batch_size, step_cfg, /*compute_forces=*/true);

    k_fire_step<<<batch_size, 256, 0, stream>>>(
        engine.d_x(), engine.d_y(), engine.d_z(),
        d_vx.ptr, d_vy.ptr, d_vz.ptr,
        engine.d_fx(), engine.d_fy(), engine.d_fz(),
        engine.d_is_backbone(),
        engine.d_chain_id(),
        engine.stride(), engine.n_atoms(),
        freeze_bb, base_cfg.chain_mask,
        fire_cfg.dt_min, fire_cfg.dt_max,
        fire_cfg.max_displacement, fire_cfg.f_tol,
        d_state.ptr);
    OPT_CUDA_CHECK(cudaGetLastError());

    if (((s + 1) % 25 == 0) && ((s + 1) < fire_cfg.max_steps)) {
      OPT_CUDA_CHECK(cudaMemcpyAsync(
          h_state.data(), d_state.ptr,
          static_cast<size_t>(batch_size) * sizeof(FireBatchState),
          cudaMemcpyDeviceToHost, stream));
      OPT_CUDA_CHECK(cudaStreamSynchronize(stream));

      bool all_done = true;
      for (int b = 0; b < batch_size; ++b) {
        if (!h_state[b].converged) {
          all_done = false;
          break;
        }
      }
      if (all_done) break;
    }
  }

  OPT_CUDA_CHECK(cudaMemcpyAsync(
      h_state.data(), d_state.ptr,
      static_cast<size_t>(batch_size) * sizeof(FireBatchState),
      cudaMemcpyDeviceToHost, stream));
  OPT_CUDA_CHECK(cudaStreamSynchronize(stream));

  auto final_energies = engine.evaluate_batch(batch_size, exact_cfg);
  const double ms = elapsed_ms_since(t0);
  for (int b = 0; b < batch_size; ++b) {
    summaries[b].final_energy = final_energies[b];
    summaries[b].steps_taken  = h_state[b].steps_taken;
    summaries[b].elapsed_ms   = ms;
  }
  return summaries;
}

OptimizeSummary GpuOptimizer::minimize_torsion(GpuEnergyEngine& engine,
                                               const SystemTopology& sys,
                                               const std::vector<int>& active_rot_groups,
                                               const EnergyConfig& base_cfg,
                                               const TorsionMinConfig& tcfg) {
  const auto t0 = std::chrono::steady_clock::now();
  OptimizeSummary summary;

  EnergyConfig exact_cfg = base_cfg;
  exact_cfg.frozen_dielectric = 0;
  summary.initial_energy = engine.evaluate(exact_cfg, 0);

  std::vector<int> groups;
  const int n_rg = std::min(engine.n_rot_groups(), static_cast<int>(sys.rot_groups.size()));
  if (!active_rot_groups.empty()) {
    groups.reserve(active_rot_groups.size());
    for (int g : active_rot_groups) {
      if (g >= 0 && g < n_rg) groups.push_back(g);
    }
  } else {
    for (int g = 0; g < n_rg; ++g) {
      if (sys.rot_groups[g].chi_idx >= 0) groups.push_back(g);
    }
  }

  if (groups.empty() || tcfg.max_steps <= 0) {
    summary.final_energy = summary.initial_energy;
    summary.elapsed_ms = elapsed_ms_since(t0);
    return summary;
  }

  // Partition active groups into conflict-free sidechain chi waves + sequential fallback for
  // backbone (phi/psi), higher-order, or duplicate (res_idx, chi_idx) groups.
  struct WaveEntry {
    int active_pos;  // index in `groups` / `h_torques`
    int group_idx;   // index in `sys.rot_groups`
  };
  std::vector<WaveEntry> chi_waves[kMaxChis];
  std::vector<WaveEntry> seq_entries;
  std::vector<std::vector<uint8_t>> seen_res_chi(
      kMaxChis, std::vector<uint8_t>(static_cast<size_t>(std::max(sys.n_residues, 1)), 0));

  for (int pos = 0; pos < static_cast<int>(groups.size()); ++pos) {
    const int gidx = groups[pos];
    const RotGroup& rg = sys.rot_groups[gidx];
    const int cidx = rg.chi_idx;
    if (cidx >= 0 && cidx < kMaxChis &&
        rg.res_idx >= 0 && rg.res_idx < sys.n_residues &&
        !seen_res_chi[cidx][rg.res_idx]) {
      seen_res_chi[cidx][rg.res_idx] = 1;
      chi_waves[cidx].push_back({pos, gidx});
    } else {
      seq_entries.push_back({pos, gidx});
    }
  }

  // Pack all waves + sequential groups into a single contiguous layout (1 H2D copy per trial).
  const int n_active = static_cast<int>(groups.size());
  std::vector<int> packed_active_pos;
  std::vector<int> packed_groups;
  packed_active_pos.reserve(static_cast<size_t>(n_active));
  packed_groups.reserve(static_cast<size_t>(n_active));

  int wave_offset[kMaxChis];
  int wave_count[kMaxChis];
  for (int c = 0; c < kMaxChis; ++c) {
    wave_offset[c] = static_cast<int>(packed_groups.size());
    wave_count[c]  = static_cast<int>(chi_waves[c].size());
    for (const WaveEntry& e : chi_waves[c]) {
      packed_active_pos.push_back(e.active_pos);
      packed_groups.push_back(e.group_idx);
    }
  }
  const int seq_offset = static_cast<int>(packed_groups.size());
  const int seq_count  = static_cast<int>(seq_entries.size());
  for (const WaveEntry& e : seq_entries) {
    packed_active_pos.push_back(e.active_pos);
    packed_groups.push_back(e.group_idx);
  }

  // Reserve slot 1 on GPU as backup for backtracking (zero host coordinate copies).
  engine.ensure_batch_capacity(2);
  cudaStream_t stream = engine.stream();

  DeviceBuf<int> d_active_groups(static_cast<size_t>(n_active));
  DeviceBuf<float> d_torques(static_cast<size_t>(n_active));
  DeviceBuf<int> d_packed_groups(static_cast<size_t>(n_active));
  DeviceBuf<float> d_packed_deltas(static_cast<size_t>(n_active));

  OPT_CUDA_CHECK(cudaMemcpyAsync(
      d_active_groups.ptr, groups.data(),
      static_cast<size_t>(n_active) * sizeof(int),
      cudaMemcpyHostToDevice, stream));
  OPT_CUDA_CHECK(cudaMemcpyAsync(
      d_packed_groups.ptr, packed_groups.data(),
      static_cast<size_t>(n_active) * sizeof(int),
      cudaMemcpyHostToDevice, stream));

  std::vector<float> h_torques(static_cast<size_t>(n_active));
  std::vector<float> h_packed_deltas(static_cast<size_t>(n_active));

  const int refresh = std::max(1, tcfg.dielectric_refresh);
  float step_rad = tcfg.step_rad;
  const float max_step = std::max(1e-4f, tcfg.max_step_rad);

  for (int s = 0; s < tcfg.max_steps; ++s) {
    EnergyConfig step_cfg = base_cfg;
    step_cfg.frozen_dielectric = (s % refresh == 0) ? 0 : 1;

    engine.launch_energy(1, step_cfg, /*compute_forces=*/true);
    k_project_torques<<<n_active, 64, 0, stream>>>(
        engine.d_x(), engine.d_y(), engine.d_z(),
        engine.d_fx(), engine.d_fy(), engine.d_fz(),
        engine.stride(), engine.n_atoms(), 0,
        engine.d_rot_groups(), engine.d_rot_members(),
        d_active_groups.ptr, d_torques.ptr);
    OPT_CUDA_CHECK(cudaGetLastError());

    OPT_CUDA_CHECK(cudaMemcpyAsync(
        h_torques.data(), d_torques.ptr,
        static_cast<size_t>(n_active) * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    auto cur_e_vec = engine.fetch_energies(1);
    OPT_CUDA_CHECK(cudaStreamSynchronize(stream));
    const double cur_E = cur_e_vec[0].total;

    double tau2_sum = 0.0;
    float max_abs_tau = 0.0f;
    for (int i = 0; i < n_active; ++i) {
      const float tau = h_torques[i];
      tau2_sum += static_cast<double>(tau) * static_cast<double>(tau);
      max_abs_tau = std::max(max_abs_tau, std::fabs(tau));
    }
    if (max_abs_tau < 1e-4f) break;

    const float rms_tau = static_cast<float>(std::sqrt(tau2_sum / static_cast<double>(n_active)));
    const float scale = std::max(1.0f, rms_tau);

    // Backup current accepted slot 0 -> slot 1 on GPU.
    engine.copy_slot(0, 1);

    EnergyConfig trial_cfg = base_cfg;
    trial_cfg.frozen_dielectric = 1;  // match dielectric state of cur_E on slot 0

    bool accepted = false;
    for (int bt = 0; bt < 6; ++bt) {
      for (int i = 0; i < n_active; ++i) {
        const float raw = step_rad * (h_torques[packed_active_pos[i]] / scale);
        h_packed_deltas[i] = std::clamp(raw, -max_step, max_step);
      }
      OPT_CUDA_CHECK(cudaMemcpyAsync(
          d_packed_deltas.ptr, h_packed_deltas.data(),
          static_cast<size_t>(n_active) * sizeof(float),
          cudaMemcpyHostToDevice, stream));

      // Apply conflict-free sidechain chi waves (chi1 -> chi2 -> chi3 -> chi4)
      for (int c = 0; c < kMaxChis; ++c) {
        if (wave_count[c] <= 0) continue;
        k_apply_group_wave_slot<<<wave_count[c], 64, 0, stream>>>(
            engine.d_x(), engine.d_y(), engine.d_z(),
            engine.stride(), engine.n_atoms(), 0,
            engine.d_rot_groups(), engine.d_rot_members(),
            d_packed_groups.ptr + wave_offset[c],
            d_packed_deltas.ptr + wave_offset[c]);
        OPT_CUDA_CHECK(cudaGetLastError());
      }

      // Apply any overlapping (e.g. backbone phi/psi) groups sequentially
      if (seq_count > 0) {
        k_apply_group_list_sequential<<<1, 128, 0, stream>>>(
            engine.d_x(), engine.d_y(), engine.d_z(),
            engine.stride(), engine.n_atoms(), 0,
            engine.d_rot_groups(), engine.d_rot_members(),
            d_packed_groups.ptr + seq_offset,
            d_packed_deltas.ptr + seq_offset, seq_count);
        OPT_CUDA_CHECK(cudaGetLastError());
      }

      const double trial_E = engine.evaluate(trial_cfg, 0).total;
      if (std::isfinite(trial_E) && trial_E < cur_E) {
        accepted = true;
        step_rad = std::min(step_rad * 1.15f, max_step * 4.0f);
        ++summary.steps_taken;
        break;
      } else {
        engine.copy_slot(1, 0);
        step_rad *= 0.5f;
        if (step_rad < 1e-5f) break;
      }
    }

    if (!accepted && step_rad < 1e-5f) break;
  }

  summary.final_energy = engine.evaluate(exact_cfg, 0);
  summary.elapsed_ms = elapsed_ms_since(t0);
  return summary;
}

OptimizeSummary GpuOptimizer::sample_sa_replicas(GpuEnergyEngine& engine,
                                                 const SystemTopology& sys,
                                                 const ForceField& ff,
                                                 const std::vector<int>& pack_residues,
                                                 const EnergyConfig& base_cfg,
                                                 const SaReplicaConfig& sa_cfg) {
  const auto t0 = std::chrono::steady_clock::now();
  OptimizeSummary summary;

  EnergyConfig exact_cfg = base_cfg;
  exact_cfg.frozen_dielectric = 0;
  summary.initial_energy = engine.evaluate(exact_cfg, 0);

  const int K = std::max(1, sa_cfg.n_replicas);
  if (pack_residues.empty() || sa_cfg.n_sweeps <= 0) {
    summary.final_energy = summary.initial_energy;
    summary.elapsed_ms = elapsed_ms_since(t0);
    return summary;
  }

  struct SaResInfo {
    std::vector<int> chi_groups;
    const std::vector<RotamerEntry>* rotamers = nullptr;
    int n_rot_chis = 0;
  };

  std::vector<SaResInfo> movable;
  movable.reserve(pack_residues.size());
  for (int res_idx : pack_residues) {
    if (res_idx < 0 || res_idx >= sys.n_residues) continue;
    const ResidueInfo& res = sys.residues[res_idx];
    if (res.rot_group_count <= 0) continue;

    auto chi_groups = collect_sorted_chi_groups(sys, res);
    if (chi_groups.empty()) continue;

    SaResInfo info;
    info.chi_groups = std::move(chi_groups);
    const auto& rots = lookup_rotamers_for_residue(ff, res);
    if (!rots.empty() && !rots[0].chi_deg.empty()) {
      info.rotamers = &rots;
      info.n_rot_chis = std::min({static_cast<int>(info.chi_groups.size()),
                                  static_cast<int>(rots[0].chi_deg.size()),
                                  kMaxChis});
    }
    movable.push_back(std::move(info));
  }

  if (movable.empty()) {
    summary.final_energy = summary.initial_energy;
    summary.elapsed_ms = elapsed_ms_since(t0);
    return summary;
  }

  // Slot layout on GPU:
  //   [0 .. K-1]     : proposals evaluated in one batched GPU launch
  //   [K .. 2K-1]    : current accepted conformations of the K replicas
  //   [2K]           : global best-ever conformation
  const int total_slots = 2 * K + 1;
  const int best_slot = 2 * K;
  engine.ensure_batch_capacity(total_slots);
  engine.broadcast_slot0(total_slots);

  // Geometric temperature ladder
  std::vector<double> temps(static_cast<size_t>(K));
  const double tmin = std::max(1.0, static_cast<double>(sa_cfg.temp_min));
  const double tmax = std::max(tmin, static_cast<double>(sa_cfg.temp_max));
  if (K == 1) {
    temps[0] = tmin;
  } else {
    const double ratio = tmax / tmin;
    for (int k = 0; k < K; ++k) {
      const double frac = static_cast<double>(k) / static_cast<double>(K - 1);
      temps[k] = tmin * std::pow(ratio, frac);
    }
  }

  std::vector<double> cur_E(static_cast<size_t>(K), summary.initial_energy.total);
  double best_E = summary.initial_energy.total;

  std::mt19937_64 rng(sa_cfg.seed);
  std::uniform_int_distribution<size_t> res_dist(0, movable.size() - 1);
  std::uniform_real_distribution<double> uni01(0.0, 1.0);
  std::normal_distribution<float> gauss_chi(0.0f,
                                            sa_cfg.chi_perturb_deg * static_cast<float>(DEG2RAD));
  const float deg2rad = static_cast<float>(DEG2RAD);

  std::vector<SaProposal> h_props(static_cast<size_t>(K));
  std::vector<uint8_t>    h_accept(static_cast<size_t>(K));
  DeviceBuf<SaProposal> d_props(static_cast<size_t>(K));
  DeviceBuf<uint8_t>    d_accept(static_cast<size_t>(K));

  cudaStream_t stream = engine.stream();
  EnergyConfig step_cfg = base_cfg;
  // Use exact per-slot dielectric across the K independent replicas so no slot reads stale eps_i.
  step_cfg.frozen_dielectric = 0;

  for (int sw = 0; sw < sa_cfg.n_sweeps; ++sw) {
    // 1. Copy accepted states [K .. 2K-1] -> proposal slots [0 .. K-1] in one GPU launch.
    k_copy_slots_range<<<K, 256, 0, stream>>>(
        engine.d_x(), engine.d_y(), engine.d_z(),
        engine.stride(), engine.n_atoms(), K, 0);
    OPT_CUDA_CHECK(cudaGetLastError());

    // 2. Build one proposal per replica (rotamer jump or Gaussian chi perturbation).
    for (int k = 0; k < K; ++k) {
      const SaResInfo& info = movable[res_dist(rng)];
      SaProposal prop{};
      const bool do_rotamer = (info.rotamers != nullptr && info.n_rot_chis > 0 && uni01(rng) < 0.5);
      if (do_rotamer) {
        std::uniform_int_distribution<size_t> rot_dist(0, info.rotamers->size() - 1);
        const RotamerEntry& rot = (*info.rotamers)[rot_dist(rng)];
        const int nc = std::min(info.n_rot_chis, static_cast<int>(rot.chi_deg.size()));
        prop.mode = 1;
        prop.n_chis = nc;
        for (int c = 0; c < nc; ++c) {
          prop.groups[c] = info.chi_groups[c];
          prop.values[c] = rot.chi_deg[c] * deg2rad + 0.25f * gauss_chi(rng);
        }
      } else {
        std::uniform_int_distribution<size_t> chi_dist(0, info.chi_groups.size() - 1);
        prop.mode = 2;
        prop.n_chis = 1;
        prop.groups[0] = info.chi_groups[chi_dist(rng)];
        prop.values[0] = gauss_chi(rng);
      }
      h_props[k] = prop;
    }

    OPT_CUDA_CHECK(cudaMemcpyAsync(
        d_props.ptr, h_props.data(),
        static_cast<size_t>(K) * sizeof(SaProposal),
        cudaMemcpyHostToDevice, stream));

    k_apply_sa_proposals<<<K, 64, 0, stream>>>(
        engine.d_x(), engine.d_y(), engine.d_z(),
        engine.stride(), engine.n_atoms(),
        engine.d_rot_groups(), engine.d_rot_members(),
        engine.n_rot_groups(), d_props.ptr);
    OPT_CUDA_CHECK(cudaGetLastError());

    // 3. Evaluate all K proposals in ONE batched GPU launch.
    auto prop_energies = engine.evaluate_batch(K, step_cfg);

    // 4. Metropolis accept/reject per replica.
    int best_src = -1;
    for (int k = 0; k < K; ++k) {
      const double pe = prop_energies[k].total;
      const double dE = pe - cur_E[k];
      const bool accept = std::isfinite(pe) &&
                          (dE <= 0.0 || uni01(rng) < std::exp(-dE / (K_BOLTZMANN * temps[k])));
      h_accept[k] = accept ? 1 : 0;
      if (accept) {
        cur_E[k] = pe;
        if (pe < best_E) {
          best_E = pe;
          best_src = k;
        }
      }
    }

    // Commit accepted proposals [0..K-1] -> [K..2K-1] in one GPU launch.
    OPT_CUDA_CHECK(cudaMemcpyAsync(
        d_accept.ptr, h_accept.data(),
        static_cast<size_t>(K) * sizeof(uint8_t),
        cudaMemcpyHostToDevice, stream));
    k_commit_accepted_slots<<<K, 256, 0, stream>>>(
        engine.d_x(), engine.d_y(), engine.d_z(),
        engine.stride(), engine.n_atoms(),
        d_accept.ptr, 0, K);
    OPT_CUDA_CHECK(cudaGetLastError());

    if (best_src >= 0) {
      engine.copy_slot(best_src, best_slot);
    }

    // 5. Periodic adjacent replica-exchange (parallel tempering) swaps.
    if (K >= 2 && ((sw + 1) % 5 == 0)) {
      const int start_k = ((sw / 5) % 2 == 0) ? 0 : 1;
      for (int k = start_k; k + 1 < K; k += 2) {
        const double beta_k = 1.0 / (K_BOLTZMANN * temps[k]);
        const double beta_n = 1.0 / (K_BOLTZMANN * temps[k + 1]);
        const double log_acc = (beta_k - beta_n) * (cur_E[k] - cur_E[k + 1]);
        if (log_acc >= 0.0 || uni01(rng) < std::exp(log_acc)) {
          // Slot 0 is scratch (overwritten at start of next sweep).
          engine.copy_slot(K + k, 0);
          engine.copy_slot(K + k + 1, K + k);
          engine.copy_slot(0, K + k + 1);
          std::swap(cur_E[k], cur_E[k + 1]);
        }
      }
    }

    ++summary.steps_taken;
  }

  // Copy best-ever lowest-energy replica into slot 0 and evaluate exact final energy.
  engine.copy_slot(best_slot, 0);
  summary.final_energy = engine.evaluate(exact_cfg, 0);
  summary.elapsed_ms = elapsed_ms_since(t0);
  return summary;
}

OptimizeSummary GpuOptimizer::relax_complex(GpuEnergyEngine& engine,
                                            const SystemTopology& sys,
                                            const ForceField& ff,
                                            const std::vector<int>& pack_residues,
                                            const EnergyConfig& base_cfg,
                                            const PackConfig& pack_cfg,
                                            const FireConfig& fire_cfg) {
  const auto t0 = std::chrono::steady_clock::now();
  OptimizeSummary summary;

  EnergyConfig exact_cfg = base_cfg;
  exact_cfg.frozen_dielectric = 0;
  summary.initial_energy = engine.evaluate(exact_cfg, 0);

  int current_clashes = summary.initial_energy.clashes;

  // Stage 1: GPU ICM rotamer packing on pack_residues.
  if (!pack_residues.empty() && pack_cfg.n_sweeps > 0) {
    auto pack_res = pack_rotamers(engine, sys, ff, pack_residues, base_cfg, pack_cfg);
    summary.steps_taken += pack_res.steps_taken;
    current_clashes = pack_res.final_energy.clashes;
  }

  // Stage 2: Optional short 40-step soft-rep FIRE clash relief if clashes remain.
  if (current_clashes > 0 && fire_cfg.max_steps > 0) {
    FireConfig soft_cfg = fire_cfg;
    soft_cfg.max_steps = std::min(40, fire_cfg.max_steps);
    soft_cfg.use_soft_rep = true;
    auto soft_res = minimize_fire(engine, 1, base_cfg, soft_cfg);
    if (!soft_res.empty()) {
      summary.steps_taken += soft_res[0].steps_taken;
    }
  }

  // Stage 3: Full-physics backbone-tethered FIRE minimization.
  if (fire_cfg.max_steps > 0) {
    FireConfig full_cfg = fire_cfg;
    full_cfg.use_soft_rep = false;
    auto fire_res = minimize_fire(engine, 1, base_cfg, full_cfg);
    if (!fire_res.empty()) {
      summary.steps_taken += fire_res[0].steps_taken;
      summary.final_energy = fire_res[0].final_energy;
    } else {
      summary.final_energy = engine.evaluate(exact_cfg, 0);
    }
  } else {
    summary.final_energy = engine.evaluate(exact_cfg, 0);
  }

  summary.elapsed_ms = elapsed_ms_since(t0);
  return summary;
}

EnsembleBindingResult GpuOptimizer::compute_ensemble_binding(
    GpuEnergyEngine& engine,
    const SystemTopology& sys,
    const ForceField& ff,
    const std::vector<int>& pack_residues,
    uint64_t receptor_mask,
    uint64_t ligand_mask,
    const EnergyConfig& base_cfg,
    const EnsembleConfig& ens_cfg) {
  const auto t0 = std::chrono::steady_clock::now();

  if (receptor_mask == 0ULL || ligand_mask == 0ULL || (receptor_mask & ligand_mask) != 0ULL) {
    throw std::invalid_argument(
        "GpuOptimizer::compute_ensemble_binding: receptor_mask and ligand_mask must be "
        "non-zero and disjoint");
  }

  EnsembleBindingResult result;
  if (engine.n_atoms() <= 0) {
    result.elapsed_ms = elapsed_ms_since(t0);
    return result;
  }

  const int K = std::max(1, ens_cfg.n_replicas);
  const uint64_t cx_mask = receptor_mask | ligand_mask;
  const int anchor_slot = 2 * K;
  const int total_slots = 2 * K + 1;

  engine.ensure_batch_capacity(total_slots);
  engine.copy_slot(0, anchor_slot);
  engine.copy_slot_to_reference(0);

  cudaStream_t stream = engine.stream();

  // Collect rotatable residues from `pack_residues` belonging to the active complex.
  struct EnsResInfo {
    std::vector<int> chi_groups;
    const std::vector<RotamerEntry>* rotamers = nullptr;
    int n_rot_chis = 0;
  };

  std::vector<EnsResInfo> movable;
  movable.reserve(pack_residues.size());
  for (int res_idx : pack_residues) {
    if (res_idx < 0 || res_idx >= sys.n_residues) continue;
    const ResidueInfo& res = sys.residues[res_idx];
    if (res.chain_id < 0 || res.chain_id >= 64) continue;
    if (((cx_mask >> res.chain_id) & 1ULL) == 0ULL) continue;
    if (res.rot_group_count <= 0) continue;

    auto chi_groups = collect_sorted_chi_groups(sys, res);
    if (chi_groups.empty()) continue;

    EnsResInfo info;
    info.chi_groups = std::move(chi_groups);
    const auto& rots = lookup_rotamers_for_residue(ff, res);
    if (!rots.empty() && !rots[0].chi_deg.empty()) {
      info.rotamers = &rots;
      info.n_rot_chis = std::min({static_cast<int>(info.chi_groups.size()),
                                  static_cast<int>(rots[0].chi_deg.size()),
                                  kMaxChis});
    }
    movable.push_back(std::move(info));
  }

  // --------------------------------------------------------------------------
  // Step A: Parallel Thermal Replica Generation on GPU
  //   Slots [0 .. K-1]   : trial proposals evaluated in one batched GPU launch
  //   Slots [K .. 2K-1]  : accepted states of the K replicas
  //   Slot  [2K]         : preserved relaxed anchor (always restored to slot 0)
  // --------------------------------------------------------------------------
  if (K > 1 && ens_cfg.mc_sweeps > 0 && !movable.empty()) {
    engine.broadcast_slot0(2 * K);

    EnergyConfig step_cfg = base_cfg;
    step_cfg.chain_mask = cx_mask;
    step_cfg.frozen_dielectric = 0;

    const EnergyBreakdown init_cx = engine.evaluate(step_cfg, 0);
    std::vector<double> cur_E(static_cast<size_t>(K), init_cx.total);

    std::mt19937_64 rng(ens_cfg.seed);
    std::uniform_int_distribution<size_t> res_dist(0, movable.size() - 1);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);
    std::normal_distribution<float> gauss_chi(
        0.0f, ens_cfg.chi_perturb_deg * static_cast<float>(DEG2RAD));
    const float deg2rad = static_cast<float>(DEG2RAD);

    std::vector<SaProposal> h_props(static_cast<size_t>(K));
    std::vector<uint8_t>    h_accept(static_cast<size_t>(K), 0);
    DeviceBuf<SaProposal> d_props(static_cast<size_t>(K));
    DeviceBuf<uint8_t>    d_accept(static_cast<size_t>(K));

    const double t_start = std::max(1.0, static_cast<double>(ens_cfg.temp_start));
    const double t_end   = std::max(1.0, static_cast<double>(ens_cfg.temp_end));

    for (int sw = 0; sw < ens_cfg.mc_sweeps; ++sw) {
      const double temp = (ens_cfg.mc_sweeps > 1)
          ? (t_start * std::pow(t_end / t_start,
                                static_cast<double>(sw) / static_cast<double>(ens_cfg.mc_sweeps - 1)))
          : t_end;
      const double inv_kbt = 1.0 / (K_BOLTZMANN * temp);

      // Copy accepted states [K .. 2K-1] -> proposal slots [0 .. K-1].
      k_copy_slots_range<<<K, 256, 0, stream>>>(
          engine.d_x(), engine.d_y(), engine.d_z(),
          engine.stride(), engine.n_atoms(), K, 0);
      OPT_CUDA_CHECK(cudaGetLastError());

      // Keep replica 0 unperturbed as anchor; sample replicas 1 .. K-1.
      h_props[0] = SaProposal{};
      h_props[0].mode = 0;

      for (int k = 1; k < K; ++k) {
        const EnsResInfo& info = movable[res_dist(rng)];
        SaProposal prop{};
        const bool do_rotamer =
            (info.rotamers != nullptr && info.n_rot_chis > 0 && uni01(rng) < 0.35);
        if (do_rotamer) {
          std::uniform_int_distribution<size_t> rot_dist(0, info.rotamers->size() - 1);
          const RotamerEntry& rot = (*info.rotamers)[rot_dist(rng)];
          const int nc = std::min(info.n_rot_chis, static_cast<int>(rot.chi_deg.size()));
          prop.mode = 1;
          prop.n_chis = nc;
          for (int c = 0; c < nc; ++c) {
            prop.groups[c] = info.chi_groups[c];
            prop.values[c] = rot.chi_deg[c] * deg2rad + 0.25f * gauss_chi(rng);
          }
        } else {
          std::uniform_int_distribution<size_t> chi_dist(0, info.chi_groups.size() - 1);
          prop.mode = 2;
          prop.n_chis = 1;
          prop.groups[0] = info.chi_groups[chi_dist(rng)];
          prop.values[0] = gauss_chi(rng);
        }
        h_props[k] = prop;
      }

      OPT_CUDA_CHECK(cudaMemcpyAsync(
          d_props.ptr, h_props.data(),
          static_cast<size_t>(K) * sizeof(SaProposal),
          cudaMemcpyHostToDevice, stream));

      k_apply_sa_proposals<<<K, 64, 0, stream>>>(
          engine.d_x(), engine.d_y(), engine.d_z(),
          engine.stride(), engine.n_atoms(),
          engine.d_rot_groups(), engine.d_rot_members(),
          engine.n_rot_groups(), d_props.ptr);
      OPT_CUDA_CHECK(cudaGetLastError());

      auto prop_energies = engine.evaluate_batch(K, step_cfg);

      h_accept[0] = 0;
      for (int k = 1; k < K; ++k) {
        const double pe = prop_energies[k].total;
        const double dE = pe - cur_E[k];
        const bool accept = std::isfinite(pe) &&
                            (dE <= 0.0 || uni01(rng) < std::exp(-dE * inv_kbt));
        h_accept[k] = accept ? 1 : 0;
        if (accept) {
          cur_E[k] = pe;
        }
      }

      OPT_CUDA_CHECK(cudaMemcpyAsync(
          d_accept.ptr, h_accept.data(),
          static_cast<size_t>(K) * sizeof(uint8_t),
          cudaMemcpyHostToDevice, stream));
      k_commit_accepted_slots<<<K, 256, 0, stream>>>(
          engine.d_x(), engine.d_y(), engine.d_z(),
          engine.stride(), engine.n_atoms(),
          d_accept.ptr, 0, K);
      OPT_CUDA_CHECK(cudaGetLastError());
    }

    // Move accepted states [K .. 2K-1] into [0 .. K-1] and restore anchor into slot 0.
    k_copy_slots_range<<<K, 256, 0, stream>>>(
        engine.d_x(), engine.d_y(), engine.d_z(),
        engine.stride(), engine.n_atoms(), K, 0);
    OPT_CUDA_CHECK(cudaGetLastError());
    engine.copy_slot(anchor_slot, 0);
  } else if (K > 1) {
    engine.broadcast_slot0(K);
  }

  // --------------------------------------------------------------------------
  // Step B: Batched GPU FIRE Refinement Across All K Replicas Simultaneously
  // --------------------------------------------------------------------------
  if (ens_cfg.fire_steps > 0) {
    FireConfig fcfg;
    fcfg.max_steps = ens_cfg.fire_steps;
    fcfg.backbone_tether_k = ens_cfg.backbone_tether_k;
    fcfg.dielectric_refresh = 15;
    fcfg.use_soft_rep = false;

    EnergyConfig fire_base = base_cfg;
    fire_base.chain_mask = cx_mask;
    minimize_fire(engine, K, fire_base, fcfg);
  }

  // --------------------------------------------------------------------------
  // Step C: Batched Binding Energy Evaluation Across All K Replicas
  // --------------------------------------------------------------------------
  EnergyConfig score_cfg = base_cfg;
  score_cfg.tether_k = 0.0f;
  score_cfg.frozen_dielectric = 0;
  score_cfg.vdw_mode = VdwMode::LJ_12_6;

  auto binds = engine.evaluate_binding_batch(K, receptor_mask, ligand_mask, score_cfg);

  int min_cx_idx = 0;
  double min_cx_e = std::numeric_limits<double>::infinity();
  for (int k = 0; k < K; ++k) {
    const double ecx = binds[k].complex_e.total;
    if (std::isfinite(ecx) && ecx < min_cx_e) {
      min_cx_e = ecx;
      min_cx_idx = k;
    }
  }
  if (!std::isfinite(min_cx_e)) {
    min_cx_e = binds[0].complex_e.total;
    min_cx_idx = 0;
  }

  result.min_cx_binding = binds[min_cx_idx].binding;
  result.dg_min_cx = result.min_cx_binding.total;

  // Unweighted mean across K replicas.
  EnergyBreakdown mean_acc;
  double mean_clash_acc = 0.0;
  int n_valid = 0;
  for (int k = 0; k < K; ++k) {
    if (!std::isfinite(binds[k].binding.total)) continue;
    accumulate_weighted_breakdown(mean_acc, mean_clash_acc, binds[k].binding, 1.0);
    ++n_valid;
  }
  if (n_valid > 0) {
    finalize_weighted_breakdown(mean_acc, mean_clash_acc, static_cast<double>(n_valid));
  } else {
    mean_acc = binds[min_cx_idx].binding;
  }
  result.mean_binding = mean_acc;
  result.dg_mean = result.mean_binding.total;

  // Sample standard deviation of dG_total across replicas.
  if (n_valid > 1) {
    double ss = 0.0;
    for (int k = 0; k < K; ++k) {
      if (!std::isfinite(binds[k].binding.total)) continue;
      const double diff = binds[k].binding.total - result.dg_mean;
      ss += diff * diff;
    }
    result.dg_sd = std::sqrt(ss / static_cast<double>(n_valid - 1));
  } else {
    result.dg_sd = 0.0;
  }

  // Boltzmann-weighted binding breakdown and Kish effective sample size N_eff.
  const double boltz_T = (ens_cfg.boltzmann_temp > 0.0f)
      ? std::max(1.0, static_cast<double>(ens_cfg.boltzmann_temp))
      : DEFAULT_TEMP;
  const double inv_kbt_boltz = 1.0 / (K_BOLTZMANN * boltz_T);

  EnergyBreakdown boltz_acc;
  double boltz_clash_acc = 0.0;
  double sum_w = 0.0;
  double sum_w2 = 0.0;
  for (int k = 0; k < K; ++k) {
    const double ecx = binds[k].complex_e.total;
    if (!std::isfinite(ecx) || !std::isfinite(binds[k].binding.total)) continue;
    const double dE = ecx - min_cx_e;
    const double w = std::exp(-dE * inv_kbt_boltz);
    accumulate_weighted_breakdown(boltz_acc, boltz_clash_acc, binds[k].binding, w);
    sum_w += w;
    sum_w2 += w * w;
  }
  if (sum_w > 0.0) {
    finalize_weighted_breakdown(boltz_acc, boltz_clash_acc, sum_w);
    result.eff_samples = (sum_w2 > 0.0) ? ((sum_w * sum_w) / sum_w2) : 1.0;
  } else {
    boltz_acc = result.min_cx_binding;
    result.eff_samples = 1.0;
  }
  result.boltz_binding = boltz_acc;
  result.dg_boltz = result.boltz_binding.total;

  // Backup lowest-E_complex replica into dedicated device buffers so subsequent
  // pack_rotamers calls (which may broadcast/reallocate batch slots) never overwrite it.
  const int stride = engine.stride();
  const size_t slot_bytes = static_cast<size_t>(stride) * sizeof(float);
  DeviceBuf<float> d_best_x(static_cast<size_t>(stride));
  DeviceBuf<float> d_best_y(static_cast<size_t>(stride));
  DeviceBuf<float> d_best_z(static_cast<size_t>(stride));

  {
    const size_t off = static_cast<size_t>(min_cx_idx) * static_cast<size_t>(stride);
    OPT_CUDA_CHECK(cudaMemcpyAsync(d_best_x.ptr, engine.d_x() + off, slot_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    OPT_CUDA_CHECK(cudaMemcpyAsync(d_best_y.ptr, engine.d_y() + off, slot_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    OPT_CUDA_CHECK(cudaMemcpyAsync(d_best_z.ptr, engine.d_z() + off, slot_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
  }

  auto restore_best_to_slot0 = [&]() {
    OPT_CUDA_CHECK(cudaMemcpyAsync(engine.d_x(), d_best_x.ptr, slot_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    OPT_CUDA_CHECK(cudaMemcpyAsync(engine.d_y(), d_best_y.ptr, slot_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    OPT_CUDA_CHECK(cudaMemcpyAsync(engine.d_z(), d_best_z.ptr, slot_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
  };

  // --------------------------------------------------------------------------
  // Step D: Unbound Ligand Relaxation (reorganization strain)
  // --------------------------------------------------------------------------
  if (ens_cfg.relax_unbound_lig) {
    restore_best_to_slot0();

    std::vector<int> lig_residues;
    lig_residues.reserve(static_cast<size_t>(sys.n_residues));
    for (int r = 0; r < sys.n_residues; ++r) {
      const ResidueInfo& res = sys.residues[r];
      if (res.chain_id >= 0 && res.chain_id < 64 &&
          ((ligand_mask >> res.chain_id) & 1ULL) != 0ULL &&
          !res.is_het) {
        lig_residues.push_back(r);
      }
    }

    EnergyConfig lig_cfg = score_cfg;
    lig_cfg.chain_mask = ligand_mask;

    if (!lig_residues.empty()) {
      PackConfig lig_pcfg;
      lig_pcfg.n_sweeps = 1;
      lig_pcfg.include_current = true;
      lig_pcfg.use_soft_rep_first = false;
      lig_pcfg.rotamer_prior_w = 0.0f;
      lig_pcfg.frozen_dielectric = false;
      pack_rotamers(engine, sys, ff, lig_residues, lig_cfg, lig_pcfg);
    }

    if (ens_cfg.unbound_fire_steps > 0) {
      FireConfig lig_fcfg;
      lig_fcfg.max_steps = ens_cfg.unbound_fire_steps;
      lig_fcfg.backbone_tether_k = 0.0f;  // completely free unbound ligand
      lig_fcfg.dielectric_refresh = 15;
      lig_fcfg.use_soft_rep = false;
      minimize_fire(engine, 1, lig_cfg, lig_fcfg);
    }

    const EnergyBreakdown e_lig_free = engine.evaluate(lig_cfg, 0);

    double sum_e_lig_bound = 0.0;
    int n_lig_valid = 0;
    for (int k = 0; k < K; ++k) {
      if (std::isfinite(binds[k].ligand_e.total)) {
        sum_e_lig_bound += binds[k].ligand_e.total;
        ++n_lig_valid;
      }
    }
    const double mean_e_lig_bound = (n_lig_valid > 0)
        ? (sum_e_lig_bound / static_cast<double>(n_lig_valid))
        : binds[min_cx_idx].ligand_e.total;
    result.lig_strain = mean_e_lig_bound - e_lig_free.total;
  }

  // --------------------------------------------------------------------------
  // Step E: Optional Unbound Receptor Relaxation (receptor reorganization strain)
  // --------------------------------------------------------------------------
  if (ens_cfg.relax_unbound_rec) {
    restore_best_to_slot0();
    engine.copy_slot_to_reference(0);

    EnergyConfig rec_cfg = score_cfg;
    rec_cfg.chain_mask = receptor_mask;

    if (ens_cfg.unbound_fire_steps > 0) {
      FireConfig rec_fcfg;
      rec_fcfg.max_steps = ens_cfg.unbound_fire_steps;
      rec_fcfg.backbone_tether_k = ens_cfg.backbone_tether_k;
      rec_fcfg.dielectric_refresh = 15;
      rec_fcfg.use_soft_rep = false;
      minimize_fire(engine, 1, rec_cfg, rec_fcfg);
    }

    const EnergyBreakdown e_rec_free = engine.evaluate(rec_cfg, 0);
    result.rec_strain = binds[min_cx_idx].receptor_e.total - e_rec_free.total;
  }

  // Restore lowest-E_complex conformation into slot 0 and align reference coords.
  restore_best_to_slot0();
  engine.copy_slot_to_reference(0);
  OPT_CUDA_CHECK(cudaStreamSynchronize(stream));

  result.dg_flex_lig  = result.dg_mean + result.lig_strain;
  result.dg_flex_both = result.dg_mean + result.lig_strain + result.rec_strain;
  result.elapsed_ms   = elapsed_ms_since(t0);
  return result;
}

}  // namespace protcad
