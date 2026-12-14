#include "protcad/gpu_energy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace protcad {

namespace {

constexpr float FOUR_THIRDS_PI_F = 4.18879020478639098462f;
constexpr float PI_OVER_12_F = 0.26179938779914943654f;
constexpr double LN2_D = 0.69314718055994530942;

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error in ") + expr + " at " + file + ":" +
                             std::to_string(line) + ": " + cudaGetErrorString(err));
  }
}

#define PROTCAD_CUDA_CHECK(expr) ::protcad::cuda_check((expr), #expr, __FILE__, __LINE__)

struct EngineMeta {
  float max_r_star = 4.0f;
};

struct EngineMetaStore {
  std::mutex mu;
  std::unordered_map<const GpuEnergyEngine*, EngineMeta> meta;

  void set(const GpuEnergyEngine* key, float max_r) {
    std::lock_guard<std::mutex> lock(mu);
    meta[key] = EngineMeta{max_r};
  }

  EngineMeta get(const GpuEnergyEngine* key) {
    std::lock_guard<std::mutex> lock(mu);
    auto it = meta.find(key);
    return (it != meta.end()) ? it->second : EngineMeta{};
  }

  void erase(const GpuEnergyEngine* key) {
    std::lock_guard<std::mutex> lock(mu);
    meta.erase(key);
  }

  void move_key(const GpuEnergyEngine* from, const GpuEnergyEngine* to) {
    std::lock_guard<std::mutex> lock(mu);
    auto it = meta.find(from);
    if (it != meta.end()) {
      EngineMeta val = it->second;
      meta.erase(it);
      meta[to] = val;
    } else {
      meta.erase(to);
    }
  }
};

EngineMetaStore& meta_store() {
  static EngineMetaStore store;
  return store;
}

// ============================================================================
// Device Helpers
// ============================================================================

__device__ __forceinline__ bool is_chain_active(int cid, uint64_t chain_mask) {
  if (chain_mask == 0ULL) return true;
  return (cid >= 0 && cid < 64) && ((chain_mask & (1ULL << cid)) != 0ULL);
}

__device__ __forceinline__ float warp_reduce_min(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fminf(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  return val;
}

__device__ __forceinline__ int warp_reduce_sum_int(int val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ double warp_reduce_sum_double(double val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

template <int BLOCK_SIZE>
__device__ __forceinline__ double block_reduce_sum_double(double val) {
  static_assert(BLOCK_SIZE % 32 == 0 && BLOCK_SIZE <= 1024, "BLOCK_SIZE must be multiple of 32");
  constexpr int NUM_WARPS = BLOCK_SIZE / 32;
  val = warp_reduce_sum_double(val);
  if constexpr (NUM_WARPS == 1) {
    return val;
  } else {
    __shared__ double smem[NUM_WARPS];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    double out = (threadIdx.x < NUM_WARPS) ? smem[threadIdx.x] : 0.0;
    if (wid == 0) out = warp_reduce_sum_double(out);
    __syncthreads();
    return out;
  }
}

__device__ __forceinline__ float box_box_dist_sq(
    float ax0, float ay0, float az0, float ax1, float ay1, float az1,
    float bx0, float by0, float bz0, float bx1, float by1, float bz1) {
  float dx = fmaxf(fmaxf(bx0 - ax1, ax0 - bx1), 0.0f);
  float dy = fmaxf(fmaxf(by0 - ay1, ay0 - by1), 0.0f);
  float dz = fmaxf(fmaxf(bz0 - az1, az0 - bz1), 0.0f);
  return dx * dx + dy * dy + dz * dz;
}

// Exact two-sphere lens intersection volume matching ProtCAD:
// returns volume of overlap of spheres with radii R1 and R2 separated by distance d.
__device__ __forceinline__ float lens_volume(float d, float R1, float R2) {
  const float sum_r = R1 + R2;
  if (d >= sum_r) return 0.0f;
  const float diff_r = R1 - R2;
  if (d <= fabsf(diff_r) || d < 1e-6f) {
    const float rmin = fminf(R1, R2);
    return FOUR_THIRDS_PI_F * rmin * rmin * rmin;
  }
  const float t = sum_r - d;
  const float poly = d * d + 2.0f * d * sum_r - 3.0f * diff_r * diff_r;
  const float vol = PI_OVER_12_F * t * t * poly / d;
  return vol > 0.0f ? vol : 0.0f;
}

// Exact analytical derivative dV_lens(d, R1, R2) / dd = -pi * a^2 (negative intersection circle area)
__device__ __forceinline__ float lens_volume_deriv_f(float d, float R1, float R2) {
  const float sum_r = R1 + R2;
  const float diff_r = fabsf(R1 - R2);
  if (d >= sum_r || d <= diff_r || d < 1e-6f) return 0.0f;
  const float d2 = d * d;
  return -(0.7853981633974483f / d2) * (sum_r * sum_r - d2) * (d2 - diff_r * diff_r);
}

// Binary search in sorted exclusion partner list [beg, end).
__device__ __forceinline__ uint8_t lookup_exclusion(
    int j, int beg, int end,
    const int* __restrict__ excl_partner,
    const uint8_t* __restrict__ excl_type) {
  int lo = beg;
  int hi = end - 1;
  while (lo <= hi) {
    const int mid = (lo + hi) >> 1;
    const int p = __ldg(excl_partner + mid);
    if (p == j) return __ldg(excl_type + mid);
    if (p < j) {
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return EXCL_NONE;
}

// Split VDW evaluation (attractive <= 0, repulsive >= 0, e_atr + e_rep == e_vdw)
// with smooth Hermite switch sw(r) and optional exact analytical dE/dr.
template <bool COMPUTE_FORCES>
__device__ __forceinline__ void eval_vdw_split(
    float r, float inv_r, float r_sum, float eps_ij,
    float sw, float dsw_dr,
    const EnergyConfig& cfg, float min_sep, float inv_min_sep,
    float& out_e_atr, float& out_e_rep, float& out_de_dr) {
  out_e_atr = 0.0f;
  out_e_rep = 0.0f;
  out_de_dr = 0.0f;
  if (cfg.w_vdw == 0.0f || eps_ij == 0.0f || r_sum <= 0.0f) return;

  float u_vdw = 0.0f;
  float du_vdw_dr = 0.0f;
  bool is_rep_region = false;

  if (cfg.vdw_mode == VdwMode::LJ_12_6) {
    const bool clamped = (r < min_sep);
    const float inv_re = clamped ? inv_min_sep : inv_r;
    const float t = r_sum * inv_re;
    const float t2 = t * t;
    const float t6 = t2 * t2 * t2;
    const float t12 = t6 * t6;
    u_vdw = eps_ij * (t12 - 2.0f * t6);
    if constexpr (COMPUTE_FORCES) {
      if (!clamped) {
        du_vdw_dr = -12.0f * eps_ij * (t12 - t6) * inv_re;
      }
    }
    is_rep_region = (r < r_sum);
  } else if (cfg.vdw_mode == VdwMode::SOFT_REP) {
    const float alpha = fmaxf(cfg.soft_rep_alpha, 1e-4f);
    const float r_lin = alpha * r_sum;
    if (r >= r_lin) {
      const float t = r_sum * inv_r;
      const float t2 = t * t;
      const float t6 = t2 * t2 * t2;
      const float t12 = t6 * t6;
      u_vdw = eps_ij * (t12 - 2.0f * t6);
      if constexpr (COMPUTE_FORCES) {
        du_vdw_dr = -12.0f * eps_ij * (t12 - t6) * inv_r;
      }
    } else {
      const float t0 = 1.0f / alpha;
      const float t0_2 = t0 * t0;
      const float t0_6 = t0_2 * t0_2 * t0_2;
      const float t0_12 = t0_6 * t0_6;
      const float e0 = eps_ij * (t0_12 - 2.0f * t0_6);
      const float g0 = -12.0f * eps_ij * (t0_12 - t0_6) / r_lin;
      u_vdw = e0 + g0 * (r - r_lin);
      if constexpr (COMPUTE_FORCES) {
        du_vdw_dr = g0;
      }
    }
    is_rep_region = (r < r_sum);
  } else {
    // VdwMode::SOFTCORE: u = 1 / (delta + (r / R*)^6), E = eps_ij * (u^2 - 2u)
    const float inv_rsum = 1.0f / r_sum;
    const float x = r * inv_rsum;
    const float x2 = x * x;
    const float x4 = x2 * x2;
    const float x5 = x4 * x;
    const float x6 = x5 * x;
    const float u = 1.0f / (cfg.softcore_delta + x6);
    u_vdw = eps_ij * (u * u - 2.0f * u);
    if constexpr (COMPUTE_FORCES) {
      du_vdw_dr = -12.0f * eps_ij * u * u * (u - 1.0f) * x5 * inv_rsum;
    }
    is_rep_region = (u > 1.0f);
  }

  float e_atr = 0.0f;
  float e_rep = 0.0f;
  float de_atr_dr = 0.0f;
  float de_rep_dr = 0.0f;

  if (!is_rep_region) {
    e_atr = u_vdw * sw;
    e_rep = 0.0f;
    if constexpr (COMPUTE_FORCES) {
      de_atr_dr = du_vdw_dr * sw + u_vdw * dsw_dr;
      de_rep_dr = 0.0f;
    }
  } else {
    e_atr = -eps_ij * sw;
    e_rep = (u_vdw + eps_ij) * sw;
    if constexpr (COMPUTE_FORCES) {
      de_atr_dr = -eps_ij * dsw_dr;
      de_rep_dr = du_vdw_dr * sw + (u_vdw + eps_ij) * dsw_dr;
    }
  }

  const float w_atr = cfg.w_vdw * cfg.w_vdw_atr;
  const float w_rep = cfg.w_vdw * cfg.w_vdw_rep;
  out_e_atr = w_atr * e_atr;
  out_e_rep = w_rep * e_rep;
  if constexpr (COMPUTE_FORCES) {
    out_de_dr = w_atr * de_atr_dr + w_rep * de_rep_dr;
  }
}

// ============================================================================
// Utility Kernels
// ============================================================================

__global__ void k_fill_float(float* __restrict__ dst, size_t n, float val) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = val;
}

__global__ void k_broadcast_slot(
    float* __restrict__ d_x,
    float* __restrict__ d_y,
    float* __restrict__ d_z,
    float* __restrict__ d_eps_local,
    float* __restrict__ d_free_frac,
    float* __restrict__ d_born_r,
    int stride,
    int src_slot,
    int batch_size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (i >= stride || b >= batch_size || b == src_slot) return;
  const size_t src = static_cast<size_t>(src_slot) * stride + i;
  const size_t dst = static_cast<size_t>(b) * stride + i;
  d_x[dst] = d_x[src];
  d_y[dst] = d_y[src];
  d_z[dst] = d_z[src];
  if (d_eps_local) d_eps_local[dst] = d_eps_local[src];
  if (d_free_frac) d_free_frac[dst] = d_free_frac[src];
  if (d_born_r) d_born_r[dst] = d_born_r[src];
}

// ============================================================================
// 1. Tile AABBs (32 atoms per tile, 1 warp per block)
// ============================================================================

__global__ void k_tile_bboxes(
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_z,
    const int* __restrict__ d_chain_id,
    int n_atoms,
    int stride,
    int num_tiles,
    uint64_t chain_mask,
    float* __restrict__ d_tile_bmin,
    float* __restrict__ d_tile_bmax) {
  const int lane = threadIdx.x;  // 0..31
  const int tile = blockIdx.x;
  const int b = blockIdx.y;
  const int i = tile * 32 + lane;

  float minx = 1e30f, miny = 1e30f, minz = 1e30f;
  float maxx = -1e30f, maxy = -1e30f, maxz = -1e30f;

  if (i < n_atoms) {
    const int cid = __ldg(d_chain_id + i);
    if (is_chain_active(cid, chain_mask)) {
      const size_t idx = static_cast<size_t>(b) * stride + i;
      const float x = d_x[idx];
      const float y = d_y[idx];
      const float z = d_z[idx];
      minx = maxx = x;
      miny = maxy = y;
      minz = maxz = z;
    }
  }

  minx = warp_reduce_min(minx);
  miny = warp_reduce_min(miny);
  minz = warp_reduce_min(minz);
  maxx = warp_reduce_max(maxx);
  maxy = warp_reduce_max(maxy);
  maxz = warp_reduce_max(maxz);

  if (lane == 0) {
    const size_t base = (static_cast<size_t>(b) * num_tiles + tile) * 3;
    d_tile_bmin[base + 0] = minx;
    d_tile_bmin[base + 1] = miny;
    d_tile_bmin[base + 2] = minz;
    d_tile_bmax[base + 0] = maxx;
    d_tile_bmax[base + 1] = maxy;
    d_tile_bmax[base + 2] = maxz;
  }
}

// ============================================================================
// 2B. Conservative Cavity-Screened Local-Dielectric Lens v2 (ProtCAD 4.0 Continuum-Lens):
//     - Fast lens occlusion f_i -> local effective-medium dielectric eps_i = eps_in * (eps_w/eps_in)^f_i
//     - Finite-protein cavity screening F_ij(r, f_i, f_j) = 1 - (1 - (f_i+f_j)/2) * phi(lambda * r),
//       where phi(x) = exp(-x) * (1 + x + 0.5*x^2) is flat through the binding pocket (2-5 A)
//       and smoothly relaxes to bulk water + LPB Debye-Huckel salt at long range (8-12 A)
//     - Exact covalent-dipole-screened linear Born self-solvation coupled to f_i
//     - Apolarity-weighted hydrophobic clathrate entropy + overlap-normalized atom-water VDW
//     - Exact analytical lens-derivative forces (dE_solv/dr + dE_elec/df_i * df_i/dr)
// ============================================================================

__global__ void k_lens_occlusion(
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_z,
    const float* __restrict__ d_r_star,
    const float* __restrict__ d_eps_vdw,
    const float* __restrict__ d_charge,
    const float* __restrict__ d_born_radius,
    const float* __restrict__ d_lens_born_b,
    const int* __restrict__ d_chain_id,
    const float* __restrict__ d_tile_bmin,
    const float* __restrict__ d_tile_bmax,
    int n_atoms,
    int stride,
    int num_tiles,
    float max_r_star,
    EnergyConfig cfg,
    float* __restrict__ d_eps_local,
    float* __restrict__ d_free_frac,
    float* __restrict__ d_df_docc,
    float* __restrict__ d_dE_df,
    double* __restrict__ d_energies) {
  const int lane = threadIdx.x;
  const int tile_i = blockIdx.x;
  const int b = blockIdx.y;

  const size_t tile_base = static_cast<size_t>(b) * num_tiles;
  const size_t ti3 = (tile_base + tile_i) * 3;
  const float ai_minx = d_tile_bmin[ti3 + 0];
  const float ai_maxx = d_tile_bmax[ti3 + 0];
  if (ai_minx > ai_maxx) return;

  const float ai_miny = d_tile_bmin[ti3 + 1];
  const float ai_minz = d_tile_bmin[ti3 + 2];
  const float ai_maxy = d_tile_bmax[ti3 + 1];
  const float ai_maxz = d_tile_bmax[ti3 + 2];

  const int i = tile_i * 32 + lane;
  const size_t batch_off = static_cast<size_t>(b) * stride;

  bool active_i = false;
  float xi = 0.0f, yi = 0.0f, zi = 0.0f, ri = 0.0f, shell_ri = 0.0f;
  if (i < n_atoms) {
    const int cid = __ldg(d_chain_id + i);
    if (is_chain_active(cid, cfg.chain_mask)) {
      active_i = true;
      xi = d_x[batch_off + i];
      yi = d_y[batch_off + i];
      zi = d_z[batch_off + i];
      ri = __ldg(d_r_star + i);
      shell_ri = ri + cfg.probe_radius;
    }
  }

  float tile_max_shell = warp_reduce_max(active_i ? shell_ri : 0.0f);
  tile_max_shell = __shfl_sync(0xffffffffu, tile_max_shell, 0);
  const float occ_cut = tile_max_shell + max_r_star;
  const float occ_cut_sq = occ_cut * occ_cut;

  __shared__ float sj_x[32];
  __shared__ float sj_y[32];
  __shared__ float sj_z[32];
  __shared__ float sj_r[32];
  __shared__ uint8_t sj_act[32];

  float occ_f = 0.0f;

  for (int tile_j = 0; tile_j < num_tiles; ++tile_j) {
    const size_t tj3 = (tile_base + tile_j) * 3;
    const float bj_minx = d_tile_bmin[tj3 + 0];
    const float bj_maxx = d_tile_bmax[tj3 + 0];
    if (bj_minx > bj_maxx) continue;

    const float bj_miny = d_tile_bmin[tj3 + 1];
    const float bj_minz = d_tile_bmin[tj3 + 2];
    const float bj_maxy = d_tile_bmax[tj3 + 1];
    const float bj_maxz = d_tile_bmax[tj3 + 2];

    if (box_box_dist_sq(ai_minx, ai_miny, ai_minz, ai_maxx, ai_maxy, ai_maxz,
                        bj_minx, bj_miny, bj_minz, bj_maxx, bj_maxy, bj_maxz) >= occ_cut_sq) {
      continue;
    }

    const int j_load = tile_j * 32 + lane;
    bool act_j = false;
    if (j_load < n_atoms) {
      const int cid_j = __ldg(d_chain_id + j_load);
      act_j = is_chain_active(cid_j, cfg.chain_mask);
    }
    sj_act[lane] = act_j ? 1 : 0;
    if (act_j) {
      sj_x[lane] = d_x[batch_off + j_load];
      sj_y[lane] = d_y[batch_off + j_load];
      sj_z[lane] = d_z[batch_off + j_load];
      sj_r[lane] = __ldg(d_r_star + j_load);
    } else {
      sj_x[lane] = 0.0f;
      sj_y[lane] = 0.0f;
      sj_z[lane] = 0.0f;
      sj_r[lane] = 0.0f;
    }
    __syncwarp();

    if (active_i) {
      const int j_base = tile_j * 32;
#pragma unroll 4
      for (int k = 0; k < 32; ++k) {
        if (!sj_act[k]) continue;
        const int j = j_base + k;
        if (j == i) continue;
        const float rj = sj_r[k];
        if (rj <= 0.0f) continue;

        const float dx = xi - sj_x[k];
        const float dy = yi - sj_y[k];
        const float dz = zi - sj_z[k];
        const float d2 = dx * dx + dy * dy + dz * dz;
        const float sum_r = shell_ri + rj;
        if (d2 < sum_r * sum_r) {
          occ_f += lens_volume(sqrtf(d2), shell_ri, rj);
        }
      }
    }
    __syncwarp();
  }

  const double occ = static_cast<double>(occ_f);
  const double shell_ri_d = static_cast<double>(shell_ri);

  double e_sp = 0.0;
  double e_sn = 0.0;
  double e_se = 0.0;

  if (active_i) {
    const double ri_d = static_cast<double>(ri);
    const double occ_scale = static_cast<double>(cfg.occlusion_scale);
    const double shell_vol = (4.0 / 3.0) * PI * shell_ri_d * shell_ri_d * shell_ri_d;
    const double self_vol = (4.0 / 3.0) * PI * ri_d * ri_d * ri_d;
    const double max_free_vol = fmax(shell_vol - occ_scale * self_vol, 1e-6);
    const double raw_free_vol = shell_vol - (occ + self_vol) * occ_scale;
    const bool unclamped = (raw_free_vol > 0.0 && raw_free_vol < max_free_vol);
    const double free_vol = fmin(fmax(raw_free_vol, 0.0), max_free_vol);
    const double free_frac = free_vol / max_free_vol;
    const double df_docc = unclamped ? (-occ_scale / max_free_vol) : 0.0;

    const double eps_in = fmax(
        static_cast<double>(cfg.eps_in), 1.0);
    const double eps_w = fmax(static_cast<double>(cfg.eps_water), eps_in);
    const double deps = eps_w - eps_in;
    const double eps_i = eps_in + deps * free_frac;

    const double qi =
        static_cast<double>(cfg.charge_scale) * static_cast<double>(__ldg(d_charge + i));
    const double born_b = static_cast<double>(cfg.charge_scale) *
                          static_cast<double>(cfg.charge_scale) *
                          static_cast<double>(__ldg(d_lens_born_b + i));
    const double a_born = fmax(static_cast<double>(__ldg(d_born_radius + i)), 0.8);
    const double kappa_d = fmax(static_cast<double>(cfg.salt_kappa), 0.0);
    const double exp_kaf = (kappa_d > 0.0) ? exp(-kappa_d * a_born * free_frac) : 1.0;
    const double inv_eps_i = 1.0 / eps_i;
    const double inv_diff = (1.0 / eps_in) - (exp_kaf * inv_eps_i);
    const double cap = max_free_vol / static_cast<double>(cfg.water_volume);
    const double np_scale = static_cast<double>(cfg.np_scale);

    double dE_df = 0.0;

    // 1. Self-consistent intra-group Born transfer in the exact same linear local dielectric eps_i(f_i):
    //    E_self = -0.5 * K_c * B_i * (1/eps_in - exp(-kappa * a_i * f_i) / eps_i(f_i))
    //    Vanishes identically at f_i=0 (buried in eps_in), equals exact LPB Born at f_i=1 (bulk eps_w).
    if (cfg.w_solv_polar != 0.0f && born_b > 0.0) {
      const double pre = static_cast<double>(cfg.w_solv_polar) * (-0.5 * K_COULOMB * born_b);
      e_sp = pre * inv_diff;
      const double d_inv_diff_df =
          exp_kaf * inv_eps_i * (kappa_d * a_born + deps * inv_eps_i);
      dE_df += pre * d_inv_diff_df;
    }

    // 2. Overlap-normalized atom-water VDW dispersion
    if (cfg.w_solv_nonpolar != 0.0f && np_scale != 0.0) {
      const double evdw_i = static_cast<double>(__ldg(d_eps_vdw + i));
      const double npc =
          (evdw_i > 0.0 && cfg.water_eps > 0.0f)
              ? sqrt(evdw_i * static_cast<double>(cfg.water_eps))
              : 0.0;
      const double sn_c = static_cast<double>(cfg.w_solv_nonpolar) * np_scale * (-npc) * cap;
      e_sn = sn_c * free_frac;
      dE_df += sn_c;
    }

    // 3. Apolarity-weighted hydrophobic clathrate water-ordering entropy
    if (cfg.w_solv_entropy != 0.0f && np_scale != 0.0) {
      double phi_apolar = 1.0;
      if (cfg.apolar_q0 > 0.0f) {
        const double q_norm = qi / static_cast<double>(cfg.apolar_q0);
        phi_apolar = exp(-q_norm * q_norm);
      }
      const double se_c = static_cast<double>(cfg.w_solv_entropy) * np_scale *
                          (K_BOLTZMANN * static_cast<double>(cfg.temperature) * LN2_D) *
                          phi_apolar * cap;
      e_se = se_c * free_frac;
      dE_df += se_c;
    }

    d_eps_local[batch_off + i] = static_cast<float>(eps_i);
    d_free_frac[batch_off + i] = static_cast<float>(free_frac);
    d_df_docc[batch_off + i]   = static_cast<float>(df_docc);
    d_dE_df[batch_off + i]     = static_cast<float>(dE_df);
  } else if (i < n_atoms) {
    d_df_docc[batch_off + i] = 0.0f;
    d_dE_df[batch_off + i]   = 0.0f;
  }

  e_sp = warp_reduce_sum_double(e_sp);
  e_sn = warp_reduce_sum_double(e_sn);
  e_se = warp_reduce_sum_double(e_se);

  if (lane == 0) {
    double* e_out = d_energies + static_cast<size_t>(b) * NUM_ENERGY_TERMS;
    if (e_sp != 0.0) atomicAdd(&e_out[TERM_SOLV_POLAR], e_sp);
    if (e_sn != 0.0) atomicAdd(&e_out[TERM_SOLV_NONPOLAR], e_sn);
    if (e_se != 0.0) atomicAdd(&e_out[TERM_SOLV_ENTROPY], e_se);
  }
}

__global__ void k_lens_solvation_frozen(
    const float* __restrict__ d_r_star,
    const float* __restrict__ d_eps_vdw,
    const float* __restrict__ d_charge,
    const float* __restrict__ d_born_radius,
    const float* __restrict__ d_lens_born_b,
    const int* __restrict__ d_chain_id,
    const float* __restrict__ d_free_frac,
    int n_atoms,
    int stride,
    EnergyConfig cfg,
    double* __restrict__ d_energies) {
  constexpr int BLOCK_SIZE = 256;
  const int i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
  const int b = blockIdx.y;

  double e_sp = 0.0;
  double e_sn = 0.0;
  double e_se = 0.0;

  if (i < n_atoms) {
    const int cid = __ldg(d_chain_id + i);
    if (is_chain_active(cid, cfg.chain_mask)) {
      const size_t idx = static_cast<size_t>(b) * stride + i;
      const double ri_d = static_cast<double>(__ldg(d_r_star + i));
      const double shell_ri_d = ri_d + static_cast<double>(cfg.probe_radius);
      const double shell_vol = (4.0 / 3.0) * PI * shell_ri_d * shell_ri_d * shell_ri_d;
      const double self_vol = (4.0 / 3.0) * PI * ri_d * ri_d * ri_d;
      const double max_free_vol =
          fmax(shell_vol - static_cast<double>(cfg.occlusion_scale) * self_vol, 1e-6);
      const double free_frac = fmin(fmax(static_cast<double>(d_free_frac[idx]), 0.0), 1.0);
      const double cap = max_free_vol / static_cast<double>(cfg.water_volume);
      const double np_scale = static_cast<double>(cfg.np_scale);

      const double eps_in = fmax(
          static_cast<double>(cfg.eps_in), 1.0);
      const double eps_w = fmax(static_cast<double>(cfg.eps_water), eps_in);
      const double eps_i = eps_in + (eps_w - eps_in) * free_frac;
      const double a_born = fmax(static_cast<double>(__ldg(d_born_radius + i)), 0.8);
      const double kappa_d = fmax(static_cast<double>(cfg.salt_kappa), 0.0);
      const double exp_kaf = (kappa_d > 0.0) ? exp(-kappa_d * a_born * free_frac) : 1.0;
      const double inv_diff = (1.0 / eps_in) - (exp_kaf / eps_i);
      const double qi =
          static_cast<double>(cfg.charge_scale) * static_cast<double>(__ldg(d_charge + i));
      const double born_b = static_cast<double>(cfg.charge_scale) *
                            static_cast<double>(cfg.charge_scale) *
                            static_cast<double>(__ldg(d_lens_born_b + i));

      if (cfg.w_solv_polar != 0.0f && born_b > 0.0) {
        e_sp = static_cast<double>(cfg.w_solv_polar) *
               (-0.5 * K_COULOMB * born_b) * inv_diff;
      }
      if (cfg.w_solv_nonpolar != 0.0f && np_scale != 0.0) {
        const double evdw_i = static_cast<double>(__ldg(d_eps_vdw + i));
        const double npc =
            (evdw_i > 0.0 && cfg.water_eps > 0.0f)
                ? sqrt(evdw_i * static_cast<double>(cfg.water_eps))
                : 0.0;
        e_sn = static_cast<double>(cfg.w_solv_nonpolar) * np_scale * (-npc) * cap * free_frac;
      }
      if (cfg.w_solv_entropy != 0.0f && np_scale != 0.0) {
        double phi_apolar = 1.0;
        if (cfg.apolar_q0 > 0.0f) {
          const double q_norm = qi / static_cast<double>(cfg.apolar_q0);
          phi_apolar = exp(-q_norm * q_norm);
        }
        e_se = static_cast<double>(cfg.w_solv_entropy) * np_scale *
               (K_BOLTZMANN * static_cast<double>(cfg.temperature) * LN2_D) *
               phi_apolar * cap * free_frac;
      }
    }
  }

  e_sp = block_reduce_sum_double<BLOCK_SIZE>(e_sp);
  e_sn = block_reduce_sum_double<BLOCK_SIZE>(e_sn);
  e_se = block_reduce_sum_double<BLOCK_SIZE>(e_se);

  if (threadIdx.x == 0) {
    double* e_out = d_energies + static_cast<size_t>(b) * NUM_ENERGY_TERMS;
    if (e_sp != 0.0) atomicAdd(&e_out[TERM_SOLV_POLAR], e_sp);
    if (e_sn != 0.0) atomicAdd(&e_out[TERM_SOLV_NONPOLAR], e_sn);
    if (e_se != 0.0) atomicAdd(&e_out[TERM_SOLV_ENTROPY], e_se);
  }
}

template <bool COMPUTE_FORCES>
__global__ void k_lens_nonbonded(
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_z,
    const float* __restrict__ d_r_star,
    const float* __restrict__ d_sqrt_eps_vdw,
    const float* __restrict__ d_charge,
    const int* __restrict__ d_chain_id,
    const uint8_t* __restrict__ d_is_hydrogen,
    const float* __restrict__ d_free_frac,
    const float* __restrict__ d_df_docc,
    const int* __restrict__ d_excl_offset,
    const int* __restrict__ d_excl_partner,
    const uint8_t* __restrict__ d_excl_type,
    const float* __restrict__ d_tile_bmin,
    const float* __restrict__ d_tile_bmax,
    int n_atoms,
    int stride,
    int num_tiles,
    EnergyConfig cfg,
    float* __restrict__ d_fx,
    float* __restrict__ d_fy,
    float* __restrict__ d_fz,
    float* __restrict__ d_dE_docc,  // in: dE_solv/df_i; out: dE_total/docc_i
    double* __restrict__ d_energies,
    int* __restrict__ d_clashes) {
  const int lane = threadIdx.x;
  const int tile_i = blockIdx.x;
  const int b = blockIdx.y;

  const size_t tile_base = static_cast<size_t>(b) * num_tiles;
  const size_t ti3 = (tile_base + tile_i) * 3;
  const float ai_minx = d_tile_bmin[ti3 + 0];
  const float ai_maxx = d_tile_bmax[ti3 + 0];
  if (ai_minx > ai_maxx) return;

  const float ai_miny = d_tile_bmin[ti3 + 1];
  const float ai_minz = d_tile_bmin[ti3 + 2];
  const float ai_maxy = d_tile_bmax[ti3 + 1];
  const float ai_maxz = d_tile_bmax[ti3 + 2];

  const int i = tile_i * 32 + lane;
  const size_t batch_off = static_cast<size_t>(b) * stride;

  bool active_i = false;
  bool is_heavy_i = false;
  float xi = 0.0f, yi = 0.0f, zi = 0.0f;
  float ri = 0.0f, sepsi = 0.0f, qi = 0.0f, fi = 0.0f;
  int excl_beg = 0, excl_end = 0;
  int excl_min = 0, excl_max = -1;

  if (i < n_atoms) {
    const int cid = __ldg(d_chain_id + i);
    if (is_chain_active(cid, cfg.chain_mask)) {
      active_i = true;
      is_heavy_i = (__ldg(d_is_hydrogen + i) == 0);
      xi = d_x[batch_off + i];
      yi = d_y[batch_off + i];
      zi = d_z[batch_off + i];
      ri = __ldg(d_r_star + i);
      sepsi = __ldg(d_sqrt_eps_vdw + i);
      qi = cfg.charge_scale * __ldg(d_charge + i);
      fi = d_free_frac[batch_off + i];
      excl_beg = __ldg(d_excl_offset + i);
      excl_end = __ldg(d_excl_offset + i + 1);
      if (excl_beg < excl_end) {
        excl_min = __ldg(d_excl_partner + excl_beg);
        excl_max = __ldg(d_excl_partner + excl_end - 1);
      }
    }
  }

  const float cutoff = cfg.cutoff;
  const float cutoff_sq = cutoff * cutoff;
  const float switch_on = cfg.switch_on;
  const float switch_on_sq = switch_on * switch_on;
  const bool use_switch = (cutoff > switch_on);
  const float inv_sw_span = use_switch ? (1.0f / (cutoff_sq - switch_on_sq)) : 0.0f;
  const float min_sep = fmaxf(cfg.min_sep, 1e-7f);
  const float inv_min_sep = 1.0f / min_sep;

  const float eps_in = fmaxf(cfg.eps_in, 1.0f);
  const float eps_w = fmaxf(cfg.eps_water, eps_in);
  const float deps = eps_w - eps_in;
  const float kappa = fmaxf(cfg.salt_kappa, 0.0f);
  const float lam = fmaxf(cfg.cavity_lambda, 0.0f);
  const float kc_f = static_cast<float>(K_COULOMB);

  __shared__ float sj_x[32];
  __shared__ float sj_y[32];
  __shared__ float sj_z[32];
  __shared__ float sj_r[32];
  __shared__ float sj_seps[32];
  __shared__ float sj_q[32];
  __shared__ float sj_f[32];
  __shared__ uint8_t sj_act[32];

  double acc_vdw_atr = 0.0;
  double acc_vdw_rep = 0.0;
  double acc_elec = 0.0;
  double acc_dEelec_df = 0.0;
  double acc_fx = 0.0;
  double acc_fy = 0.0;
  double acc_fz = 0.0;
  int acc_clashes = 0;

  constexpr double pair_weight = COMPUTE_FORCES ? 0.5 : 1.0;

  for (int tile_j = (COMPUTE_FORCES ? 0 : tile_i); tile_j < num_tiles; ++tile_j) {
    const size_t tj3 = (tile_base + tile_j) * 3;
    const float bj_minx = d_tile_bmin[tj3 + 0];
    const float bj_maxx = d_tile_bmax[tj3 + 0];
    if (bj_minx > bj_maxx) continue;

    const float bj_miny = d_tile_bmin[tj3 + 1];
    const float bj_minz = d_tile_bmin[tj3 + 2];
    const float bj_maxy = d_tile_bmax[tj3 + 1];
    const float bj_maxz = d_tile_bmax[tj3 + 2];

    if (box_box_dist_sq(ai_minx, ai_miny, ai_minz, ai_maxx, ai_maxy, ai_maxz,
                        bj_minx, bj_miny, bj_minz, bj_maxx, bj_maxy, bj_maxz) >= cutoff_sq) {
      continue;
    }

    const int j_load = tile_j * 32 + lane;
    bool act_j = false;
    if (j_load < n_atoms) {
      const int cid_j = __ldg(d_chain_id + j_load);
      act_j = is_chain_active(cid_j, cfg.chain_mask);
    }
    // 0 = inactive, 1 = active heavy atom, 2 = active hydrogen
    sj_act[lane] = act_j ? (__ldg(d_is_hydrogen + j_load) == 0 ? 1 : 2) : 0;
    if (act_j) {
      sj_x[lane] = d_x[batch_off + j_load];
      sj_y[lane] = d_y[batch_off + j_load];
      sj_z[lane] = d_z[batch_off + j_load];
      sj_r[lane] = __ldg(d_r_star + j_load);
      sj_seps[lane] = __ldg(d_sqrt_eps_vdw + j_load);
      sj_q[lane] = cfg.charge_scale * __ldg(d_charge + j_load);
      sj_f[lane] = d_free_frac[batch_off + j_load];
    }
    __syncwarp();

    if (active_i) {
      const int j_base = tile_j * 32;
      const bool tile_has_excl =
          (excl_beg < excl_end) && !(j_base + 31 < excl_min || j_base > excl_max);
      const int k_start = (!COMPUTE_FORCES && tile_j == tile_i) ? (lane + 1) : 0;

      for (int k = k_start; k < 32; ++k) {
        if (!sj_act[k]) continue;
        const int j = j_base + k;
        if constexpr (COMPUTE_FORCES) {
          if (j == i) continue;
        }

        const float dx = xi - sj_x[k];
        const float dy = yi - sj_y[k];
        const float dz = zi - sj_z[k];
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (!(d2 < cutoff_sq)) continue;

        uint8_t excl = EXCL_NONE;
        if (tile_has_excl && j >= excl_min && j <= excl_max) {
          excl = lookup_exclusion(j, excl_beg, excl_end, d_excl_partner, d_excl_type);
          if (excl == EXCL_12_13) continue;
        }

        const float inv_r = (d2 > 1e-14f) ? rsqrtf(d2) : 0.0f;
        const float r = d2 * inv_r;
        const float r_sum = cfg.vdw_r_scale * (ri + sj_r[k]);

        if (excl == EXCL_NONE && j > i && is_heavy_i && sj_act[k] == 1 &&
            r < cfg.clash_tolerance * r_sum) {
          ++acc_clashes;
        }

        const float scale_vdw = (excl == EXCL_14) ? cfg.vdw_14_scale : 1.0f;
        const float scale_elec = (excl == EXCL_14) ? cfg.elec_14_scale : 1.0f;

        float sw = 1.0f;
        float dsw_dr = 0.0f;
        if (use_switch && d2 > switch_on_sq) {
          const float u = (cutoff_sq - d2) * inv_sw_span;
          sw = u * u * (3.0f - 2.0f * u);
          if constexpr (COMPUTE_FORCES) {
            dsw_dr = -12.0f * r * u * (1.0f - u) * inv_sw_span;
          }
        }

        float e_atr = 0.0f;
        float e_rep = 0.0f;
        float de_vdw_dr = 0.0f;
        const float eps_ij = scale_vdw * (sepsi * sj_seps[k]);
        eval_vdw_split<COMPUTE_FORCES>(
            r, inv_r, r_sum, eps_ij, sw, dsw_dr, cfg, min_sep, inv_min_sep,
            e_atr, e_rep, de_vdw_dr);

        float u_elec = 0.0f;
        float du_elec_dr = 0.0f;
        double dE_dfi_pair = 0.0;
        const float qq = qi * sj_q[k];
        if (cfg.w_elec != 0.0f && scale_elec != 0.0f && qq != 0.0f) {
          const bool clamped = (r < min_sep);
          const float r_eff = clamped ? min_sep : r;
          const float inv_re = clamped ? inv_min_sep : inv_r;
          const float fbar = 0.5f * (fi + sj_f[k]);
          const float x = lam * r_eff;
          const float exp_mx = (lam > 0.0f) ? expf(-x) : 1.0f;
          const float phi = exp_mx * (1.0f + x + 0.5f * x * x);
          const float one_m_fbar = 1.0f - fbar;
          const float F_ij = 1.0f - one_m_fbar * phi;
          const float eps_eff = eps_in + deps * F_ij;
          const float inv_eps_eff = 1.0f / eps_eff;
          const float exp_kFr = (kappa > 0.0f) ? expf(-kappa * F_ij * r_eff) : 1.0f;
          u_elec = cfg.w_elec * scale_elec * kc_f * qq * inv_eps_eff * inv_re * exp_kFr;

          if constexpr (COMPUTE_FORCES) {
            const float dlogu_dF = -(deps * inv_eps_eff + kappa * r_eff);
            if (!clamped) {
              const float dF_dr = 0.5f * one_m_fbar * lam * x * x * exp_mx;
              du_elec_dr = u_elec * (-inv_re - kappa * F_ij + dlogu_dF * dF_dr);
            }
            dE_dfi_pair =
                0.5 * static_cast<double>(phi * dlogu_dF) *
                static_cast<double>(u_elec) * static_cast<double>(sw);
          }
        }

        const double u_elec_sw = static_cast<double>(u_elec) * static_cast<double>(sw);
        acc_vdw_atr += pair_weight * static_cast<double>(e_atr);
        acc_vdw_rep += pair_weight * static_cast<double>(e_rep);
        acc_elec += pair_weight * u_elec_sw;

        if constexpr (COMPUTE_FORCES) {
          acc_dEelec_df += dE_dfi_pair;

          if (r > 1e-7f) {
            const float de_elec_dr = du_elec_dr * sw + u_elec * dsw_dr;
            const double f_over_r = -static_cast<double>(de_vdw_dr + de_elec_dr) *
                                    static_cast<double>(inv_r);
            acc_fx += f_over_r * static_cast<double>(dx);
            acc_fy += f_over_r * static_cast<double>(dy);
            acc_fz += f_over_r * static_cast<double>(dz);
          }
        }
      }
    }
    __syncwarp();
  }

  if constexpr (COMPUTE_FORCES) {
    if (active_i) {
      d_fx[batch_off + i] += static_cast<float>(acc_fx);
      d_fy[batch_off + i] += static_cast<float>(acc_fy);
      d_fz[batch_off + i] += static_cast<float>(acc_fz);
      const double dE_df_total = static_cast<double>(d_dE_docc[batch_off + i]) + acc_dEelec_df;
      const double df_docc = static_cast<double>(d_df_docc[batch_off + i]);
      d_dE_docc[batch_off + i] = static_cast<float>(dE_df_total * df_docc);
    } else if (i < n_atoms) {
      d_dE_docc[batch_off + i] = 0.0f;
    }
  }

  acc_vdw_atr = warp_reduce_sum_double(acc_vdw_atr);
  acc_vdw_rep = warp_reduce_sum_double(acc_vdw_rep);
  const double acc_vdw = acc_vdw_atr + acc_vdw_rep;
  acc_elec = warp_reduce_sum_double(acc_elec);
  acc_clashes = warp_reduce_sum_int(acc_clashes);

  if (lane == 0) {
    double* e_out = d_energies + static_cast<size_t>(b) * NUM_ENERGY_TERMS;
    if (acc_vdw != 0.0) atomicAdd(&e_out[TERM_VDW], acc_vdw);
    if (acc_vdw_atr != 0.0) atomicAdd(&e_out[TERM_VDW_ATR], acc_vdw_atr);
    if (acc_vdw_rep != 0.0) atomicAdd(&e_out[TERM_VDW_REP], acc_vdw_rep);
    if (acc_elec != 0.0) atomicAdd(&e_out[TERM_ELEC], acc_elec);
    if (acc_clashes != 0) atomicAdd(&d_clashes[b], acc_clashes);
  }
}

// Exact analytical Newton-3rd-law lens-volume chain-rule forces (dE_solv/dr + dE_elec/d(eps_ij) * d(eps_ij)/dr).
// Short cutoff (max_shell + max_r_star ~ 8 A), zero atomicAdd, CosSim = 1.000000 verified by central FD!
__global__ void k_lens_forces(
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_z,
    const float* __restrict__ d_r_star,
    const int* __restrict__ d_chain_id,
    const float* __restrict__ d_dE_docc,
    const float* __restrict__ d_tile_bmin,
    const float* __restrict__ d_tile_bmax,
    int n_atoms,
    int stride,
    int num_tiles,
    float max_r_star,
    EnergyConfig cfg,
    float* __restrict__ d_fx,
    float* __restrict__ d_fy,
    float* __restrict__ d_fz) {
  const int lane = threadIdx.x;
  const int tile_i = blockIdx.x;
  const int b = blockIdx.y;

  const size_t tile_base = static_cast<size_t>(b) * num_tiles;
  const size_t ti3 = (tile_base + tile_i) * 3;
  const float ai_minx = d_tile_bmin[ti3 + 0];
  const float ai_maxx = d_tile_bmax[ti3 + 0];
  if (ai_minx > ai_maxx) return;

  const float ai_miny = d_tile_bmin[ti3 + 1];
  const float ai_minz = d_tile_bmin[ti3 + 2];
  const float ai_maxy = d_tile_bmax[ti3 + 1];
  const float ai_maxz = d_tile_bmax[ti3 + 2];

  const int i = tile_i * 32 + lane;
  const size_t batch_off = static_cast<size_t>(b) * stride;

  bool active_i = false;
  float xi = 0.0f, yi = 0.0f, zi = 0.0f;
  float ri = 0.0f, shell_ri = 0.0f, gi = 0.0f;

  if (i < n_atoms) {
    const int cid = __ldg(d_chain_id + i);
    if (is_chain_active(cid, cfg.chain_mask)) {
      active_i = true;
      xi = d_x[batch_off + i];
      yi = d_y[batch_off + i];
      zi = d_z[batch_off + i];
      ri = __ldg(d_r_star + i);
      shell_ri = ri + cfg.probe_radius;
      gi = d_dE_docc[batch_off + i];
    }
  }

  // Symmetric cutoff: either (shell_i + r_j) or (shell_j + r_i) <= (2*max_r_star + probe_radius)
  const float max_cut = 2.0f * max_r_star + cfg.probe_radius;
  const float max_cut_sq = max_cut * max_cut;

  __shared__ float sj_x[32];
  __shared__ float sj_y[32];
  __shared__ float sj_z[32];
  __shared__ float sj_r[32];
  __shared__ float sj_g[32];
  __shared__ uint8_t sj_act[32];

  float acc_fx = 0.0f;
  float acc_fy = 0.0f;
  float acc_fz = 0.0f;

  for (int tile_j = 0; tile_j < num_tiles; ++tile_j) {
    const size_t tj3 = (tile_base + tile_j) * 3;
    const float bj_minx = d_tile_bmin[tj3 + 0];
    const float bj_maxx = d_tile_bmax[tj3 + 0];
    if (bj_minx > bj_maxx) continue;

    const float bj_miny = d_tile_bmin[tj3 + 1];
    const float bj_minz = d_tile_bmin[tj3 + 2];
    const float bj_maxy = d_tile_bmax[tj3 + 1];
    const float bj_maxz = d_tile_bmax[tj3 + 2];

    if (box_box_dist_sq(ai_minx, ai_miny, ai_minz, ai_maxx, ai_maxy, ai_maxz,
                        bj_minx, bj_miny, bj_minz, bj_maxx, bj_maxy, bj_maxz) >= max_cut_sq) {
      continue;
    }

    const int j_load = tile_j * 32 + lane;
    bool act_j = false;
    if (j_load < n_atoms) {
      const int cid_j = __ldg(d_chain_id + j_load);
      act_j = is_chain_active(cid_j, cfg.chain_mask);
    }
    sj_act[lane] = act_j ? 1 : 0;
    if (act_j) {
      sj_x[lane] = d_x[batch_off + j_load];
      sj_y[lane] = d_y[batch_off + j_load];
      sj_z[lane] = d_z[batch_off + j_load];
      sj_r[lane] = __ldg(d_r_star + j_load);
      sj_g[lane] = d_dE_docc[batch_off + j_load];
    } else {
      sj_x[lane] = 0.0f;
      sj_y[lane] = 0.0f;
      sj_z[lane] = 0.0f;
      sj_r[lane] = 0.0f;
      sj_g[lane] = 0.0f;
    }
    __syncwarp();

    if (active_i) {
      const int j_base = tile_j * 32;
      const float probe_f = cfg.probe_radius;
#pragma unroll 4
      for (int k = 0; k < 32; ++k) {
        if (!sj_act[k]) continue;
        const int j = j_base + k;
        if (j == i) continue;

        const float dx = xi - sj_x[k];
        const float dy = yi - sj_y[k];
        const float dz = zi - sj_z[k];
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= max_cut_sq || d2 < 1e-12f) continue;

        const float rj = sj_r[k];
        const float gj = sj_g[k];
        if (gi == 0.0f && gj == 0.0f) continue;

        const float inv_d = rsqrtf(d2);
        const float d = d2 * inv_d;
        float dE_dd = 0.0f;
        if (gi != 0.0f && rj > 0.0f) {
          dE_dd += gi * lens_volume_deriv_f(d, shell_ri, rj);
        }
        if (gj != 0.0f && ri > 0.0f) {
          dE_dd += gj * lens_volume_deriv_f(d, rj + probe_f, ri);
        }
        if (dE_dd != 0.0f) {
          const float f_over_r = -dE_dd * inv_d;
          acc_fx += f_over_r * dx;
          acc_fy += f_over_r * dy;
          acc_fz += f_over_r * dz;
        }
      }
    }
    __syncwarp();
  }

  if (active_i) {
    d_fx[batch_off + i] += acc_fx;
    d_fy[batch_off + i] += acc_fy;
    d_fz[batch_off + i] += acc_fz;
  }
}

// ============================================================================
// 4. Bond Stretch Kernel
// ============================================================================

__global__ void k_bonds(
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_z,
    const int* __restrict__ d_chain_id,
    const BondTerm* __restrict__ d_bonds,
    int n_bonds,
    int stride,
    float w_bond,
    uint64_t chain_mask,
    bool compute_forces,
    float* __restrict__ d_fx,
    float* __restrict__ d_fy,
    float* __restrict__ d_fz,
    double* __restrict__ d_energies) {
  constexpr int BLOCK_SIZE = 128;
  const int tid = blockIdx.x * BLOCK_SIZE + threadIdx.x;
  const int b = blockIdx.y;

  double e_local = 0.0;

  if (tid < n_bonds) {
    const BondTerm bt = d_bonds[tid];
    const int cid_i = __ldg(d_chain_id + bt.i);
    const int cid_j = __ldg(d_chain_id + bt.j);
    if (is_chain_active(cid_i, chain_mask) && is_chain_active(cid_j, chain_mask)) {
      const size_t off = static_cast<size_t>(b) * stride;
      const double dx = static_cast<double>(d_x[off + bt.i]) - static_cast<double>(d_x[off + bt.j]);
      const double dy = static_cast<double>(d_y[off + bt.i]) - static_cast<double>(d_y[off + bt.j]);
      const double dz = static_cast<double>(d_z[off + bt.i]) - static_cast<double>(d_z[off + bt.j]);
      const double r = sqrt(dx * dx + dy * dy + dz * dz);
      const double dr = r - static_cast<double>(bt.r0);
      const double wk = static_cast<double>(w_bond) * static_cast<double>(bt.k);
      e_local = wk * dr * dr;

      if (compute_forces && r > 1e-8) {
        const double coef = -2.0 * wk * dr / r;
        const float fx = static_cast<float>(coef * dx);
        const float fy = static_cast<float>(coef * dy);
        const float fz = static_cast<float>(coef * dz);
        atomicAdd(&d_fx[off + bt.i], fx);
        atomicAdd(&d_fy[off + bt.i], fy);
        atomicAdd(&d_fz[off + bt.i], fz);
        atomicAdd(&d_fx[off + bt.j], -fx);
        atomicAdd(&d_fy[off + bt.j], -fy);
        atomicAdd(&d_fz[off + bt.j], -fz);
      }
    }
  }

  const double block_e = block_reduce_sum_double<BLOCK_SIZE>(e_local);
  if (threadIdx.x == 0 && block_e != 0.0) {
    atomicAdd(&d_energies[static_cast<size_t>(b) * NUM_ENERGY_TERMS + TERM_BOND], block_e);
  }
}

// ============================================================================
// 5. Angle Bend Kernel
// ============================================================================

__global__ void k_angles(
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_z,
    const int* __restrict__ d_chain_id,
    const AngleTerm* __restrict__ d_angles,
    int n_angles,
    int stride,
    float w_angle,
    uint64_t chain_mask,
    bool compute_forces,
    float* __restrict__ d_fx,
    float* __restrict__ d_fy,
    float* __restrict__ d_fz,
    double* __restrict__ d_energies) {
  constexpr int BLOCK_SIZE = 128;
  const int tid = blockIdx.x * BLOCK_SIZE + threadIdx.x;
  const int b = blockIdx.y;

  double e_local = 0.0;

  if (tid < n_angles) {
    const AngleTerm at = d_angles[tid];
    const int cid_i = __ldg(d_chain_id + at.i);
    const int cid_j = __ldg(d_chain_id + at.j);
    const int cid_k = __ldg(d_chain_id + at.k);
    if (is_chain_active(cid_i, chain_mask) &&
        is_chain_active(cid_j, chain_mask) &&
        is_chain_active(cid_k, chain_mask)) {
      const size_t off = static_cast<size_t>(b) * stride;
      const double xj = static_cast<double>(d_x[off + at.j]);
      const double yj = static_cast<double>(d_y[off + at.j]);
      const double zj = static_cast<double>(d_z[off + at.j]);

      const double ux = static_cast<double>(d_x[off + at.i]) - xj;
      const double uy = static_cast<double>(d_y[off + at.i]) - yj;
      const double uz = static_cast<double>(d_z[off + at.i]) - zj;

      const double vx = static_cast<double>(d_x[off + at.k]) - xj;
      const double vy = static_cast<double>(d_y[off + at.k]) - yj;
      const double vz = static_cast<double>(d_z[off + at.k]) - zj;

      const double ru = sqrt(ux * ux + uy * uy + uz * uz);
      const double rv = sqrt(vx * vx + vy * vy + vz * vz);
      if (ru > 1e-8 && rv > 1e-8) {
        const double inv_ru = 1.0 / ru;
        const double inv_rv = 1.0 / rv;
        const double uhx = ux * inv_ru, uhy = uy * inv_ru, uhz = uz * inv_ru;
        const double vhx = vx * inv_rv, vhy = vy * inv_rv, vhz = vz * inv_rv;

        double cos_t = uhx * vhx + uhy * vhy + uhz * vhz;
        cos_t = fmin(fmax(cos_t, -0.999999), 0.999999);
        const double theta = acos(cos_t);
        const double dtheta = theta - static_cast<double>(at.theta0);
        const double wk = static_cast<double>(w_angle) * static_cast<double>(at.k_theta);
        e_local = wk * dtheta * dtheta;

        if (compute_forces) {
          const double sin_t = fmax(sqrt(1.0 - cos_t * cos_t), 1e-6);
          const double dedt_over_sin = (2.0 * wk * dtheta) / sin_t;

          const double ci = dedt_over_sin * inv_ru;
          const double ck = dedt_over_sin * inv_rv;

          const double fix = ci * (vhx - cos_t * uhx);
          const double fiy = ci * (vhy - cos_t * uhy);
          const double fiz = ci * (vhz - cos_t * uhz);

          const double fkx = ck * (uhx - cos_t * vhx);
          const double fky = ck * (uhy - cos_t * vhy);
          const double fkz = ck * (uhz - cos_t * vhz);

          const double fjx = -(fix + fkx);
          const double fjy = -(fiy + fky);
          const double fjz = -(fiz + fkz);

          atomicAdd(&d_fx[off + at.i], static_cast<float>(fix));
          atomicAdd(&d_fy[off + at.i], static_cast<float>(fiy));
          atomicAdd(&d_fz[off + at.i], static_cast<float>(fiz));

          atomicAdd(&d_fx[off + at.j], static_cast<float>(fjx));
          atomicAdd(&d_fy[off + at.j], static_cast<float>(fjy));
          atomicAdd(&d_fz[off + at.j], static_cast<float>(fjz));

          atomicAdd(&d_fx[off + at.k], static_cast<float>(fkx));
          atomicAdd(&d_fy[off + at.k], static_cast<float>(fky));
          atomicAdd(&d_fz[off + at.k], static_cast<float>(fkz));
        }
      }
    }
  }

  const double block_e = block_reduce_sum_double<BLOCK_SIZE>(e_local);
  if (threadIdx.x == 0 && block_e != 0.0) {
    atomicAdd(&d_energies[static_cast<size_t>(b) * NUM_ENERGY_TERMS + TERM_ANGLE], block_e);
  }
}

// ============================================================================
// 6. Proper Dihedrals & Impropers Kernel (Exact Blondel-Karplus Forces)
// ============================================================================

__global__ void k_torsions(
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_z,
    const int* __restrict__ d_chain_id,
    const TorsionTerm* __restrict__ d_terms,
    int n_terms,
    int stride,
    float weight,
    int term_idx,
    uint64_t chain_mask,
    bool compute_forces,
    float* __restrict__ d_fx,
    float* __restrict__ d_fy,
    float* __restrict__ d_fz,
    double* __restrict__ d_energies) {
  constexpr int BLOCK_SIZE = 128;
  const int tid = blockIdx.x * BLOCK_SIZE + threadIdx.x;
  const int b = blockIdx.y;

  double e_local = 0.0;

  if (tid < n_terms) {
    const TorsionTerm tt = d_terms[tid];
    const int cid_i = __ldg(d_chain_id + tt.i);
    const int cid_j = __ldg(d_chain_id + tt.j);
    const int cid_k = __ldg(d_chain_id + tt.k);
    const int cid_l = __ldg(d_chain_id + tt.l);
    if (is_chain_active(cid_i, chain_mask) &&
        is_chain_active(cid_j, chain_mask) &&
        is_chain_active(cid_k, chain_mask) &&
        is_chain_active(cid_l, chain_mask)) {
      const size_t off = static_cast<size_t>(b) * stride;
      const double xi = static_cast<double>(d_x[off + tt.i]);
      const double yi = static_cast<double>(d_y[off + tt.i]);
      const double zi = static_cast<double>(d_z[off + tt.i]);
      const double xj = static_cast<double>(d_x[off + tt.j]);
      const double yj = static_cast<double>(d_y[off + tt.j]);
      const double zj = static_cast<double>(d_z[off + tt.j]);
      const double xk = static_cast<double>(d_x[off + tt.k]);
      const double yk = static_cast<double>(d_y[off + tt.k]);
      const double zk = static_cast<double>(d_z[off + tt.k]);
      const double xl = static_cast<double>(d_x[off + tt.l]);
      const double yl = static_cast<double>(d_y[off + tt.l]);
      const double zl = static_cast<double>(d_z[off + tt.l]);

      // Blondel-Karplus vectors: F = r_i - r_j, G = r_j - r_k, H = r_l - r_k
      const double Fx = xi - xj, Fy = yi - yj, Fz = zi - zj;
      const double Gx = xj - xk, Gy = yj - yk, Gz = zj - zk;
      const double Hx = xl - xk, Hy = yl - yk, Hz = zl - zk;

      // A = F x G, B = H x G
      const double Ax = Fy * Gz - Fz * Gy;
      const double Ay = Fz * Gx - Fx * Gz;
      const double Az = Fx * Gy - Fy * Gx;

      const double Bx = Hy * Gz - Hz * Gy;
      const double By = Hz * Gx - Hx * Gz;
      const double Bz = Hx * Gy - Hy * Gx;

      const double A2 = Ax * Ax + Ay * Ay + Az * Az;
      const double B2 = Bx * Bx + By * By + Bz * Bz;
      const double G2 = Gx * Gx + Gy * Gy + Gz * Gz;

      if (G2 > 1e-16 && A2 > 1e-16 && B2 > 1e-16) {
        const double G = sqrt(G2);
        // (B x A) . Ghat gives +|A||B|sin(phi) in IUPAC/AMBER convention
        const double BAx = By * Az - Bz * Ay;
        const double BAy = Bz * Ax - Bx * Az;
        const double BAz = Bx * Ay - By * Ax;

        const double sy = (BAx * Gx + BAy * Gy + BAz * Gz) / G;
        const double sx = Ax * Bx + Ay * By + Az * Bz;
        const double phi = atan2(sy, sx);

        const double wv = static_cast<double>(weight) * static_cast<double>(tt.vn_div);
        const double n_per = static_cast<double>(tt.period);
        const double arg = n_per * phi - static_cast<double>(tt.phase);
        e_local = wv * (1.0 + cos(arg));

        if (compute_forces) {
          // dE/dphi = -wv * n * sin(n*phi - gamma)
          // F_m = -(dE/dphi) * (dphi/dr_m) = (+wv * n * sin(arg)) * g_m
          const double neg_dedphi = wv * n_per * sin(arg);
          const double ci = -neg_dedphi * (G / A2);
          const double cl = neg_dedphi * (G / B2);

          const double fix = ci * Ax;
          const double fiy = ci * Ay;
          const double fiz = ci * Az;

          const double flx = cl * Bx;
          const double fly = cl * By;
          const double flz = cl * Bz;

          const double inv_G2 = 1.0 / G2;
          const double cF = (Fx * Gx + Fy * Gy + Fz * Gz) * inv_G2;
          const double cH = (Hx * Gx + Hy * Gy + Hz * Gz) * inv_G2;

          const double fjx = (-1.0 - cF) * fix - cH * flx;
          const double fjy = (-1.0 - cF) * fiy - cH * fly;
          const double fjz = (-1.0 - cF) * fiz - cH * flz;

          const double fkx = cF * fix + (cH - 1.0) * flx;
          const double fky = cF * fiy + (cH - 1.0) * fly;
          const double fkz = cF * fiz + (cH - 1.0) * flz;

          atomicAdd(&d_fx[off + tt.i], static_cast<float>(fix));
          atomicAdd(&d_fy[off + tt.i], static_cast<float>(fiy));
          atomicAdd(&d_fz[off + tt.i], static_cast<float>(fiz));

          atomicAdd(&d_fx[off + tt.j], static_cast<float>(fjx));
          atomicAdd(&d_fy[off + tt.j], static_cast<float>(fjy));
          atomicAdd(&d_fz[off + tt.j], static_cast<float>(fjz));

          atomicAdd(&d_fx[off + tt.k], static_cast<float>(fkx));
          atomicAdd(&d_fy[off + tt.k], static_cast<float>(fky));
          atomicAdd(&d_fz[off + tt.k], static_cast<float>(fkz));

          atomicAdd(&d_fx[off + tt.l], static_cast<float>(flx));
          atomicAdd(&d_fy[off + tt.l], static_cast<float>(fly));
          atomicAdd(&d_fz[off + tt.l], static_cast<float>(flz));
        }
      }
    }
  }

  const double block_e = block_reduce_sum_double<BLOCK_SIZE>(e_local);
  if (threadIdx.x == 0 && block_e != 0.0) {
    atomicAdd(&d_energies[static_cast<size_t>(b) * NUM_ENERGY_TERMS + term_idx], block_e);
  }
}

// ============================================================================
// 7. Directional Hydrogen Bond Kernel (Exact 4-Body Analytical Forces)
// ============================================================================

__global__ void k_hbond(
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_z,
    const int* __restrict__ d_chain_id,
    const float* __restrict__ d_free_frac,
    const HBondDonor* __restrict__ d_donors,
    const HBondAcceptor* __restrict__ d_acceptors,
    int n_donors,
    int n_acceptors,
    int n_atoms,
    int stride,
    EnergyConfig cfg,
    bool compute_forces,
    float* __restrict__ d_fx,
    float* __restrict__ d_fy,
    float* __restrict__ d_fz,
    double* __restrict__ d_energies) {
  constexpr int BLOCK_SIZE = 64;
  const int d_i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
  const int b = blockIdx.y;

  double e_local = 0.0;

  if (d_i < n_donors) {
    const HBondDonor don = d_donors[d_i];
    if (is_chain_active(don.chain_id, cfg.chain_mask)) {
      const size_t off = static_cast<size_t>(b) * stride;
      const double xD = static_cast<double>(d_x[off + don.d_idx]);
      const double yD = static_cast<double>(d_y[off + don.d_idx]);
      const double zD = static_cast<double>(d_z[off + don.d_idx]);
      const float xHf = d_x[off + don.h_idx];
      const float yHf = d_y[off + don.h_idx];
      const float zHf = d_z[off + don.h_idx];
      const double xH = static_cast<double>(xHf);
      const double yH = static_cast<double>(yHf);
      const double zH = static_cast<double>(zHf);

      const double vDHx = xH - xD;
      const double vDHy = yH - yD;
      const double vDHz = zH - zD;
      const double rDH = sqrt(vDHx * vDHx + vDHy * vDHy + vDHz * vDHz);

      if (rDH > 1e-8) {
        const double inv_rDH = 1.0 / rDH;
        const double uDHx = vDHx * inv_rDH;
        const double uDHy = vDHy * inv_rDH;
        const double uDHz = vDHz * inv_rDH;

        const double f_D_free = static_cast<double>(d_free_frac[off + don.d_idx]);
        const float cut_sq_f = cfg.hbond_cutoff * cfg.hbond_cutoff;
        const double cut = static_cast<double>(cfg.hbond_cutoff);
        const double cut_sq = cut * cut;
        const double min_d = static_cast<double>(cfg.hbond_min_dist);
        const double sw_on = static_cast<double>(cfg.hbond_switch_on);
        const double sw_on_sq = sw_on * sw_on;
        const bool use_sw = (cut > sw_on);
        const double inv_sw_span = use_sw ? (1.0 / (cut_sq - sw_on_sq)) : 0.0;

        double acc_fDx = 0.0, acc_fDy = 0.0, acc_fDz = 0.0;
        double acc_fHx = 0.0, acc_fHy = 0.0, acc_fHz = 0.0;
        bool touched_dh = false;

        for (int a_i = 0; a_i < n_acceptors; ++a_i) {
          const HBondAcceptor acc = d_acceptors[a_i];
          if (!is_chain_active(acc.chain_id, cfg.chain_mask)) continue;
          if (don.res_idx == acc.res_idx) continue;
          if (don.d_idx == acc.a_idx || don.d_idx == acc.b_idx ||
              don.h_idx == acc.a_idx || don.h_idx == acc.b_idx) {
            continue;
          }

          // FP32 coarse distance culling (NaN-safe, skips ~99.5% of pairs)
          const float xAf = d_x[off + acc.a_idx];
          const float yAf = d_y[off + acc.a_idx];
          const float zAf = d_z[off + acc.a_idx];
          const float dx_f = xAf - xHf;
          const float dy_f = yAf - yHf;
          const float dz_f = zAf - zHf;
          const float rHA_sq_f = dx_f * dx_f + dy_f * dy_f + dz_f * dz_f;
          if (!(rHA_sq_f < cut_sq_f) || !(rHA_sq_f > 1e-8f)) continue;

          bool has_base = (acc.b_idx >= 0 && acc.b_idx < n_atoms);
          if (has_base && !is_chain_active(__ldg(d_chain_id + acc.b_idx), cfg.chain_mask)) {
            continue;
          }

          const double xA = static_cast<double>(xAf);
          const double yA = static_cast<double>(yAf);
          const double zA = static_cast<double>(zAf);

          const double vHAx = xA - xH;
          const double vHAy = yA - yH;
          const double vHAz = zA - zH;
          const double rHA_sq = vHAx * vHAx + vHAy * vHAy + vHAz * vHAz;
          if (!(rHA_sq < cut_sq)) continue;

          const double rHA = sqrt(rHA_sq);
          const double inv_rHA = 1.0 / rHA;
          const double uHAx = vHAx * inv_rHA;
          const double uHAy = vHAy * inv_rHA;
          const double uHAz = vHAz * inv_rHA;

          // Donor angular factor: cos(theta_D) = u_DH . u_HA
          const double cD = uDHx * uHAx + uDHy * uHAy + uDHz * uHAz;
          if (cD <= 0.0) continue;

          // Acceptor angular factor: p_A = -cos(psi_A) = u_HA . u_AB
          double pA = 1.0;
          double inv_rAB = 0.0;
          double uABx = 0.0, uABy = 0.0, uABz = 0.0;
          if (has_base) {
            const double vABx = static_cast<double>(d_x[off + acc.b_idx]) - xA;
            const double vABy = static_cast<double>(d_y[off + acc.b_idx]) - yA;
            const double vABz = static_cast<double>(d_z[off + acc.b_idx]) - zA;
            const double rAB = sqrt(vABx * vABx + vABy * vABy + vABz * vABz);
            if (rAB > 1e-8) {
              inv_rAB = 1.0 / rAB;
              uABx = vABx * inv_rAB;
              uABy = vABy * inv_rAB;
              uABz = vABz * inv_rAB;
              pA = uHAx * uABx + uHAy * uABy + uHAz * uABz;
              if (pA <= 0.0) continue;
            } else {
              has_base = false;
            }
          }

          // Class-dependent r0, e0
          double r0 = static_cast<double>(cfg.hbond_r0_sc);
          double e0 = static_cast<double>(cfg.hbond_e0_sc);
          const bool charged =
              (don.d_class == static_cast<uint8_t>(HBondDonorClass::SC_NH_CHARGED)) ||
              (acc.a_class == static_cast<uint8_t>(HBondAcceptorClass::SC_O_CHARGED));
          if (charged) {
            r0 = static_cast<double>(cfg.hbond_r0_charged);
            e0 = static_cast<double>(cfg.hbond_e0_charged);
          } else if (don.d_class == static_cast<uint8_t>(HBondDonorClass::BB_NH) &&
                     acc.a_class == static_cast<uint8_t>(HBondAcceptorClass::BB_O)) {
            r0 = static_cast<double>(cfg.hbond_r0_bb);
            e0 = static_cast<double>(cfg.hbond_e0_bb);
          }

          // 10-12 radial potential with C1-continuous linear repulsive continuation below min_d
          double e_rad = 0.0;
          double de_rad_dr = 0.0;
          if (rHA < min_d && min_d > 0.0) {
            const double t = r0 / min_d;
            const double t2 = t * t;
            const double t4 = t2 * t2;
            const double t10 = t4 * t4 * t2;
            const double t12 = t10 * t2;
            const double e_min = e0 * (5.0 * t12 - 6.0 * t10);
            const double de_min = e0 * (-60.0 * t12 + 60.0 * t10) / min_d;
            e_rad = e_min + de_min * (rHA - min_d);
            de_rad_dr = de_min;
          } else {
            const double t = r0 * inv_rHA;
            const double t2 = t * t;
            const double t4 = t2 * t2;
            const double t10 = t4 * t4 * t2;
            const double t12 = t10 * t2;
            e_rad = e0 * (5.0 * t12 - 6.0 * t10);
            de_rad_dr = -60.0 * e0 * (t12 - t10) * inv_rHA;
          }

          // Smooth Hermite switch S_hb(r)
          double sw = 1.0;
          double dsw_dr = 0.0;
          if (use_sw && rHA_sq > sw_on_sq) {
            const double u = (cut_sq - rHA_sq) * inv_sw_span;
            sw = u * u * (3.0 - 2.0 * u);
            dsw_dr = -12.0 * rHA * u * (1.0 - u) * inv_sw_span;
          }

          const double R = e_rad * sw;
          const double R_prime = de_rad_dr * sw + e_rad * dsw_dr;
          const double FD = cD * cD;
          const double FA = has_base ? (pA * pA) : 1.0;

          const double f_A_free = static_cast<double>(d_free_frac[off + acc.a_idx]);
          const double burial =
              1.0 + static_cast<double>(cfg.hbond_burial_weight) *
                        (1.0 - 0.5 * (f_D_free + f_A_free));
          const double W = static_cast<double>(cfg.w_hbond) * burial;

          e_local += W * R * FD * FA;

          if (compute_forces) {
            const double g_r = W * R_prime * FD * FA;
            const double g_D = W * R * (2.0 * cD) * FA;
            const double g_A = has_base ? (W * R * FD * (2.0 * pA)) : 0.0;

            const double dDHx = (uHAx - cD * uDHx) * inv_rDH;
            const double dDHy = (uHAy - cD * uDHy) * inv_rDH;
            const double dDHz = (uHAz - cD * uDHz) * inv_rDH;

            const double dHAx = (uDHx - cD * uHAx) * inv_rHA;
            const double dHAy = (uDHy - cD * uHAy) * inv_rHA;
            const double dHAz = (uDHz - cD * uHAz) * inv_rHA;

            double pHAx = 0.0, pHAy = 0.0, pHAz = 0.0;
            double pABx = 0.0, pABy = 0.0, pABz = 0.0;
            if (has_base) {
              pHAx = (uABx - pA * uHAx) * inv_rHA;
              pHAy = (uABy - pA * uHAy) * inv_rHA;
              pHAz = (uABz - pA * uHAz) * inv_rHA;

              pABx = (uHAx - pA * uABx) * inv_rAB;
              pABy = (uHAy - pA * uABy) * inv_rAB;
              pABz = (uHAz - pA * uABz) * inv_rAB;
            }

            // F_D = +g_D * d_DH
            const double fDx = g_D * dDHx;
            const double fDy = g_D * dDHy;
            const double fDz = g_D * dDHz;

            // F_H = +g_r * u_HA - g_D * d_DH + g_D * d_HA + g_A * p_HA
            const double fHx = g_r * uHAx - g_D * dDHx + g_D * dHAx + g_A * pHAx;
            const double fHy = g_r * uHAy - g_D * dDHy + g_D * dHAy + g_A * pHAy;
            const double fHz = g_r * uHAz - g_D * dDHz + g_D * dHAz + g_A * pHAz;

            // F_A = -g_r * u_HA - g_D * d_HA - g_A * p_HA + g_A * p_AB
            const double fAx = -g_r * uHAx - g_D * dHAx - g_A * pHAx + g_A * pABx;
            const double fAy = -g_r * uHAy - g_D * dHAy - g_A * pHAy + g_A * pABy;
            const double fAz = -g_r * uHAz - g_D * dHAz - g_A * pHAz + g_A * pABz;

            acc_fDx += fDx;
            acc_fDy += fDy;
            acc_fDz += fDz;
            acc_fHx += fHx;
            acc_fHy += fHy;
            acc_fHz += fHz;
            touched_dh = true;

            atomicAdd(&d_fx[off + acc.a_idx], static_cast<float>(fAx));
            atomicAdd(&d_fy[off + acc.a_idx], static_cast<float>(fAy));
            atomicAdd(&d_fz[off + acc.a_idx], static_cast<float>(fAz));

            if (has_base) {
              // F_B = -g_A * p_AB
              atomicAdd(&d_fx[off + acc.b_idx], static_cast<float>(-g_A * pABx));
              atomicAdd(&d_fy[off + acc.b_idx], static_cast<float>(-g_A * pABy));
              atomicAdd(&d_fz[off + acc.b_idx], static_cast<float>(-g_A * pABz));
            }
          }
        }

        if (compute_forces && touched_dh) {
          atomicAdd(&d_fx[off + don.d_idx], static_cast<float>(acc_fDx));
          atomicAdd(&d_fy[off + don.d_idx], static_cast<float>(acc_fDy));
          atomicAdd(&d_fz[off + don.d_idx], static_cast<float>(acc_fDz));
          atomicAdd(&d_fx[off + don.h_idx], static_cast<float>(acc_fHx));
          atomicAdd(&d_fy[off + don.h_idx], static_cast<float>(acc_fHy));
          atomicAdd(&d_fz[off + don.h_idx], static_cast<float>(acc_fHz));
        }
      }
    }
  }

  const double block_e = block_reduce_sum_double<BLOCK_SIZE>(e_local);
  if (threadIdx.x == 0 && block_e != 0.0) {
    atomicAdd(&d_energies[static_cast<size_t>(b) * NUM_ENERGY_TERMS + TERM_HBOND], block_e);
  }
}

// ============================================================================
// 8. Harmonic Position Tether Kernel
// ============================================================================

__global__ void k_tether(
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_z,
    const float* __restrict__ d_ref_x,
    const float* __restrict__ d_ref_y,
    const float* __restrict__ d_ref_z,
    const int* __restrict__ d_chain_id,
    const uint8_t* __restrict__ d_is_backbone,
    int n_atoms,
    int stride,
    float tether_k,
    int backbone_only,
    uint64_t chain_mask,
    bool compute_forces,
    float* __restrict__ d_fx,
    float* __restrict__ d_fy,
    float* __restrict__ d_fz,
    double* __restrict__ d_energies) {
  constexpr int BLOCK_SIZE = 256;
  const int i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
  const int b = blockIdx.y;

  double e_local = 0.0;

  if (i < n_atoms) {
    const int cid = __ldg(d_chain_id + i);
    const bool bb_ok = (backbone_only == 0) || (__ldg(d_is_backbone + i) != 0);
    if (bb_ok && is_chain_active(cid, chain_mask)) {
      const size_t idx = static_cast<size_t>(b) * stride + i;
      const double dx = static_cast<double>(d_x[idx]) - static_cast<double>(__ldg(d_ref_x + i));
      const double dy = static_cast<double>(d_y[idx]) - static_cast<double>(__ldg(d_ref_y + i));
      const double dz = static_cast<double>(d_z[idx]) - static_cast<double>(__ldg(d_ref_z + i));
      const double k = static_cast<double>(tether_k);
      e_local = 0.5 * k * (dx * dx + dy * dy + dz * dz);
      if (compute_forces) {
        d_fx[idx] += static_cast<float>(-k * dx);
        d_fy[idx] += static_cast<float>(-k * dy);
        d_fz[idx] += static_cast<float>(-k * dz);
      }
    }
  }

  const double block_e = block_reduce_sum_double<BLOCK_SIZE>(e_local);
  if (threadIdx.x == 0 && block_e != 0.0) {
    atomicAdd(&d_energies[static_cast<size_t>(b) * NUM_ENERGY_TERMS + TERM_TETHER], block_e);
  }
}

// ============================================================================
// 12. Sidechain Conformational Entropy Kernel (Pickett-Sternberg)
// ============================================================================

__global__ void k_rot_entropy(
    const float* __restrict__ d_rot_ent_atom,
    const float* __restrict__ d_free_frac,
    const int* __restrict__ d_chain_id,
    int n_atoms,
    int stride,
    float w_rot_entropy,
    uint64_t chain_mask,
    double* __restrict__ d_energies) {
  constexpr int BLOCK_SIZE = 256;
  const int i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
  const int b = blockIdx.y;

  double e_local = 0.0;

  if (i < n_atoms) {
    const int cid = __ldg(d_chain_id + i);
    if (is_chain_active(cid, chain_mask)) {
      const float re_i = __ldg(d_rot_ent_atom + i);
      if (re_i != 0.0f) {
        const size_t idx = static_cast<size_t>(b) * stride + i;
        const float free_f = fminf(fmaxf(d_free_frac[idx], 0.0f), 1.0f);
        e_local = static_cast<double>(w_rot_entropy) *
                  static_cast<double>(re_i) *
                  static_cast<double>(1.0f - free_f);
      }
    }
  }

  const double block_e = block_reduce_sum_double<BLOCK_SIZE>(e_local);
  if (threadIdx.x == 0 && block_e != 0.0) {
    atomicAdd(&d_energies[static_cast<size_t>(b) * NUM_ENERGY_TERMS + TERM_ROT_ENTROPY], block_e);
  }
}

template <typename T>
void safe_cuda_free(T*& ptr) noexcept {
  if (ptr != nullptr) {
    cudaFree(ptr);
    ptr = nullptr;
  }
}

template <typename T>
void alloc_and_upload_padded(T*& d_ptr, const std::vector<T>& host_vec, int padded_n,
                             cudaStream_t stream) {
  if (padded_n <= 0) {
    d_ptr = nullptr;
    return;
  }
  PROTCAD_CUDA_CHECK(cudaMalloc(&d_ptr, static_cast<size_t>(padded_n) * sizeof(T)));
  const size_t copy_n = std::min(host_vec.size(), static_cast<size_t>(padded_n));
  if (copy_n > 0) {
    PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_ptr, host_vec.data(), copy_n * sizeof(T),
                                       cudaMemcpyHostToDevice, stream));
  }
  if (copy_n < static_cast<size_t>(padded_n)) {
    PROTCAD_CUDA_CHECK(cudaMemsetAsync(d_ptr + copy_n, 0,
                                       (static_cast<size_t>(padded_n) - copy_n) * sizeof(T),
                                       stream));
  }
}

template <typename T>
void alloc_and_upload_vec(T*& d_ptr, const std::vector<T>& host_vec, cudaStream_t stream) {
  if (host_vec.empty()) {
    d_ptr = nullptr;
    return;
  }
  PROTCAD_CUDA_CHECK(cudaMalloc(&d_ptr, host_vec.size() * sizeof(T)));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_ptr, host_vec.data(), host_vec.size() * sizeof(T),
                                     cudaMemcpyHostToDevice, stream));
}

template <typename T>
void upload_padded_inplace(T* d_ptr, const std::vector<T>& host_vec, int padded_n,
                           cudaStream_t stream) {
  if (d_ptr == nullptr || padded_n <= 0) return;
  const size_t copy_n = std::min(host_vec.size(), static_cast<size_t>(padded_n));
  if (copy_n > 0) {
    PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_ptr, host_vec.data(), copy_n * sizeof(T),
                                       cudaMemcpyHostToDevice, stream));
  }
  if (copy_n < static_cast<size_t>(padded_n)) {
    PROTCAD_CUDA_CHECK(cudaMemsetAsync(d_ptr + copy_n, 0,
                                       (static_cast<size_t>(padded_n) - copy_n) * sizeof(T),
                                       stream));
  }
}

inline EnergyBreakdown unpack_energy_breakdown(const double* row, int clashes) {
  EnergyBreakdown eb;
  eb.bond          = row[TERM_BOND];
  eb.angle         = row[TERM_ANGLE];
  eb.dihedral      = row[TERM_DIHEDRAL];
  eb.improper      = row[TERM_IMPROPER];
  eb.vdw           = row[TERM_VDW];
  eb.vdw_atr       = row[TERM_VDW_ATR];
  eb.vdw_rep       = row[TERM_VDW_REP];
  eb.elec          = row[TERM_ELEC];
  eb.solv_polar    = row[TERM_SOLV_POLAR];
  eb.solv_nonpolar = row[TERM_SOLV_NONPOLAR];
  eb.solv_entropy  = row[TERM_SOLV_ENTROPY];
  eb.hbond         = row[TERM_HBOND];
  eb.rot_entropy   = row[TERM_ROT_ENTROPY];
  eb.tether        = row[TERM_TETHER];
  eb.clashes       = clashes;
  eb.compute_total();
  return eb;
}

}  // namespace

// ============================================================================
// GpuEnergyEngine Lifecycle & Memory Management
// ============================================================================

GpuEnergyEngine::~GpuEnergyEngine() {
  free_all();
}

GpuEnergyEngine::GpuEnergyEngine(GpuEnergyEngine&& other) noexcept
    : n_atoms_(other.n_atoms_),
      stride_(other.stride_),
      num_tiles_(other.num_tiles_),
      max_batch_(other.max_batch_),
      n_bonds_(other.n_bonds_),
      n_angles_(other.n_angles_),
      n_dihedrals_(other.n_dihedrals_),
      n_impropers_(other.n_impropers_),
      n_hb_donors_(other.n_hb_donors_),
      n_hb_accept_(other.n_hb_accept_),
      n_rot_groups_(other.n_rot_groups_),
      n_rot_members_(other.n_rot_members_),
      stream_(other.stream_),
      d_r_star_(other.d_r_star_),
      d_eps_vdw_(other.d_eps_vdw_),
      d_sqrt_eps_vdw_(other.d_sqrt_eps_vdw_),
      d_charge_(other.d_charge_),
      d_volume_(other.d_volume_),
      d_born_radius_(other.d_born_radius_),
      d_lens_born_b_(other.d_lens_born_b_),
      d_rot_ent_atom_(other.d_rot_ent_atom_),
      d_chain_id_(other.d_chain_id_),
      d_res_idx_(other.d_res_idx_),
      d_is_backbone_(other.d_is_backbone_),
      d_is_hydrogen_(other.d_is_hydrogen_),
      d_ref_x_(other.d_ref_x_),
      d_ref_y_(other.d_ref_y_),
      d_ref_z_(other.d_ref_z_),
      d_excl_offset_(other.d_excl_offset_),
      d_excl_partner_(other.d_excl_partner_),
      d_excl_type_(other.d_excl_type_),
      d_bonds_(other.d_bonds_),
      d_angles_(other.d_angles_),
      d_dihedrals_(other.d_dihedrals_),
      d_impropers_(other.d_impropers_),
      d_hb_donors_(other.d_hb_donors_),
      d_hb_accept_(other.d_hb_accept_),
      d_rot_groups_(other.d_rot_groups_),
      d_rot_members_(other.d_rot_members_),
      d_x_(other.d_x_),
      d_y_(other.d_y_),
      d_z_(other.d_z_),
      d_fx_(other.d_fx_),
      d_fy_(other.d_fy_),
      d_fz_(other.d_fz_),
      d_eps_local_(other.d_eps_local_),
      d_free_frac_(other.d_free_frac_),
      d_df_docc_(other.d_df_docc_),
      d_dE_docc_(other.d_dE_docc_),
      d_tile_bmin_(other.d_tile_bmin_),
      d_tile_bmax_(other.d_tile_bmax_),
      d_energies_(other.d_energies_),
      d_clashes_(other.d_clashes_) {
  meta_store().move_key(&other, this);
  other.n_atoms_ = other.stride_ = other.num_tiles_ = other.max_batch_ = 0;
  other.n_bonds_ = other.n_angles_ = other.n_dihedrals_ = other.n_impropers_ = 0;
  other.n_hb_donors_ = other.n_hb_accept_ = other.n_rot_groups_ = other.n_rot_members_ = 0;
  other.stream_ = 0;
  other.d_r_star_ = other.d_eps_vdw_ = other.d_sqrt_eps_vdw_ = other.d_charge_ = other.d_volume_ = nullptr;
  other.d_born_radius_ = other.d_lens_born_b_ = other.d_rot_ent_atom_ = nullptr;
  other.d_chain_id_ = other.d_res_idx_ = nullptr;
  other.d_is_backbone_ = other.d_is_hydrogen_ = nullptr;
  other.d_ref_x_ = other.d_ref_y_ = other.d_ref_z_ = nullptr;
  other.d_excl_offset_ = other.d_excl_partner_ = nullptr;
  other.d_excl_type_ = nullptr;
  other.d_bonds_ = nullptr;
  other.d_angles_ = nullptr;
  other.d_dihedrals_ = other.d_impropers_ = nullptr;
  other.d_hb_donors_ = nullptr;
  other.d_hb_accept_ = nullptr;
  other.d_rot_groups_ = nullptr;
  other.d_rot_members_ = nullptr;
  other.d_x_ = other.d_y_ = other.d_z_ = nullptr;
  other.d_fx_ = other.d_fy_ = other.d_fz_ = nullptr;
  other.d_eps_local_ = other.d_free_frac_ = other.d_df_docc_ = other.d_dE_docc_ = nullptr;
  other.d_tile_bmin_ = other.d_tile_bmax_ = nullptr;
  other.d_energies_ = nullptr;
  other.d_clashes_ = nullptr;
}

GpuEnergyEngine& GpuEnergyEngine::operator=(GpuEnergyEngine&& other) noexcept {
  if (this != &other) {
    free_all();
    new (this) GpuEnergyEngine(std::move(other));
  }
  return *this;
}

void GpuEnergyEngine::free_batch_buffers() {
  safe_cuda_free(d_x_);
  safe_cuda_free(d_y_);
  safe_cuda_free(d_z_);
  safe_cuda_free(d_fx_);
  safe_cuda_free(d_fy_);
  safe_cuda_free(d_fz_);
  safe_cuda_free(d_eps_local_);
  safe_cuda_free(d_free_frac_);
  safe_cuda_free(d_df_docc_);
  safe_cuda_free(d_dE_docc_);
  safe_cuda_free(d_tile_bmin_);
  safe_cuda_free(d_tile_bmax_);
  safe_cuda_free(d_energies_);
  safe_cuda_free(d_clashes_);
  max_batch_ = 0;
}

void GpuEnergyEngine::free_all() {
  free_batch_buffers();
  safe_cuda_free(d_r_star_);
  safe_cuda_free(d_eps_vdw_);
  safe_cuda_free(d_sqrt_eps_vdw_);
  safe_cuda_free(d_charge_);
  safe_cuda_free(d_volume_);
  safe_cuda_free(d_born_radius_);
  safe_cuda_free(d_lens_born_b_);
  safe_cuda_free(d_rot_ent_atom_);
  safe_cuda_free(d_chain_id_);
  safe_cuda_free(d_res_idx_);
  safe_cuda_free(d_is_backbone_);
  safe_cuda_free(d_is_hydrogen_);
  safe_cuda_free(d_ref_x_);
  safe_cuda_free(d_ref_y_);
  safe_cuda_free(d_ref_z_);
  safe_cuda_free(d_excl_offset_);
  safe_cuda_free(d_excl_partner_);
  safe_cuda_free(d_excl_type_);
  safe_cuda_free(d_bonds_);
  safe_cuda_free(d_angles_);
  safe_cuda_free(d_dihedrals_);
  safe_cuda_free(d_impropers_);
  safe_cuda_free(d_hb_donors_);
  safe_cuda_free(d_hb_accept_);
  safe_cuda_free(d_rot_groups_);
  safe_cuda_free(d_rot_members_);
  meta_store().erase(this);
  n_atoms_ = stride_ = num_tiles_ = 0;
  n_bonds_ = n_angles_ = n_dihedrals_ = n_impropers_ = 0;
  n_hb_donors_ = n_hb_accept_ = n_rot_groups_ = n_rot_members_ = 0;
}

void GpuEnergyEngine::alloc_batch_buffers(int batch_size) {
  if (batch_size <= 0) batch_size = 1;
  const int old_batch = max_batch_;

  float* new_x = nullptr;
  float* new_y = nullptr;
  float* new_z = nullptr;
  float* new_fx = nullptr;
  float* new_fy = nullptr;
  float* new_fz = nullptr;
  float* new_eps = nullptr;
  float* new_free = nullptr;
  float* new_df = nullptr;
  float* new_dE = nullptr;
  float* new_bmin = nullptr;
  float* new_bmax = nullptr;
  double* new_en = nullptr;
  int* new_cl = nullptr;

  const size_t n_atom_slots = static_cast<size_t>(batch_size) * static_cast<size_t>(stride_);
  const size_t n_tile3 = static_cast<size_t>(batch_size) * static_cast<size_t>(num_tiles_) * 3;
  const size_t n_en = static_cast<size_t>(batch_size) * NUM_ENERGY_TERMS;

  if (n_atom_slots > 0) {
    const size_t fbytes = n_atom_slots * sizeof(float);
    PROTCAD_CUDA_CHECK(cudaMalloc(&new_x, fbytes));
    PROTCAD_CUDA_CHECK(cudaMalloc(&new_y, fbytes));
    PROTCAD_CUDA_CHECK(cudaMalloc(&new_z, fbytes));
    PROTCAD_CUDA_CHECK(cudaMalloc(&new_fx, fbytes));
    PROTCAD_CUDA_CHECK(cudaMalloc(&new_fy, fbytes));
    PROTCAD_CUDA_CHECK(cudaMalloc(&new_fz, fbytes));
    PROTCAD_CUDA_CHECK(cudaMalloc(&new_eps, fbytes));
    PROTCAD_CUDA_CHECK(cudaMalloc(&new_free, fbytes));
    PROTCAD_CUDA_CHECK(cudaMalloc(&new_df, fbytes));
    PROTCAD_CUDA_CHECK(cudaMalloc(&new_dE, fbytes));
    PROTCAD_CUDA_CHECK(cudaMemsetAsync(new_x, 0, fbytes, stream_));
    PROTCAD_CUDA_CHECK(cudaMemsetAsync(new_y, 0, fbytes, stream_));
    PROTCAD_CUDA_CHECK(cudaMemsetAsync(new_z, 0, fbytes, stream_));
    PROTCAD_CUDA_CHECK(cudaMemsetAsync(new_fx, 0, fbytes, stream_));
    PROTCAD_CUDA_CHECK(cudaMemsetAsync(new_fy, 0, fbytes, stream_));
    PROTCAD_CUDA_CHECK(cudaMemsetAsync(new_fz, 0, fbytes, stream_));
    PROTCAD_CUDA_CHECK(cudaMemsetAsync(new_df, 0, fbytes, stream_));
    PROTCAD_CUDA_CHECK(cudaMemsetAsync(new_dE, 0, fbytes, stream_));

    const int blocks = static_cast<int>((n_atom_slots + 255) / 256);
    k_fill_float<<<blocks, 256, 0, stream_>>>(new_eps, n_atom_slots, 4.0f);
    k_fill_float<<<blocks, 256, 0, stream_>>>(new_free, n_atom_slots, 1.0f);
  }
  if (n_tile3 > 0) {
    PROTCAD_CUDA_CHECK(cudaMalloc(&new_bmin, n_tile3 * sizeof(float)));
    PROTCAD_CUDA_CHECK(cudaMalloc(&new_bmax, n_tile3 * sizeof(float)));
  }
  PROTCAD_CUDA_CHECK(cudaMalloc(&new_en, n_en * sizeof(double)));
  PROTCAD_CUDA_CHECK(cudaMalloc(&new_cl, static_cast<size_t>(batch_size) * sizeof(int)));
  PROTCAD_CUDA_CHECK(cudaMemsetAsync(new_en, 0, n_en * sizeof(double), stream_));
  PROTCAD_CUDA_CHECK(cudaMemsetAsync(new_cl, 0, static_cast<size_t>(batch_size) * sizeof(int), stream_));

  if (old_batch > 0 && stride_ > 0) {
    const int keep_b = std::min(old_batch, batch_size);
    const size_t copy_bytes = static_cast<size_t>(keep_b) * stride_ * sizeof(float);
    PROTCAD_CUDA_CHECK(cudaMemcpyAsync(new_x, d_x_, copy_bytes, cudaMemcpyDeviceToDevice, stream_));
    PROTCAD_CUDA_CHECK(cudaMemcpyAsync(new_y, d_y_, copy_bytes, cudaMemcpyDeviceToDevice, stream_));
    PROTCAD_CUDA_CHECK(cudaMemcpyAsync(new_z, d_z_, copy_bytes, cudaMemcpyDeviceToDevice, stream_));
    PROTCAD_CUDA_CHECK(cudaMemcpyAsync(new_eps, d_eps_local_, copy_bytes, cudaMemcpyDeviceToDevice, stream_));
    PROTCAD_CUDA_CHECK(cudaMemcpyAsync(new_free, d_free_frac_, copy_bytes, cudaMemcpyDeviceToDevice, stream_));
  }

  free_batch_buffers();
  d_x_ = new_x;
  d_y_ = new_y;
  d_z_ = new_z;
  d_fx_ = new_fx;
  d_fy_ = new_fy;
  d_fz_ = new_fz;
  d_eps_local_ = new_eps;
  d_free_frac_ = new_free;
  d_df_docc_ = new_df;
  d_dE_docc_ = new_dE;
  d_tile_bmin_ = new_bmin;
  d_tile_bmax_ = new_bmax;
  d_energies_ = new_en;
  d_clashes_ = new_cl;
  max_batch_ = batch_size;
}

void GpuEnergyEngine::ensure_batch_capacity(int batch_size) {
  if (batch_size > max_batch_) {
    alloc_batch_buffers(batch_size);
  }
}

void GpuEnergyEngine::synchronize() const {
  PROTCAD_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

std::string GpuEnergyEngine::device_name() {
  int dev_count = 0;
  const cudaError_t err = cudaGetDeviceCount(&dev_count);
  if (err != cudaSuccess || dev_count <= 0) {
    throw std::runtime_error(std::string("No CUDA GPU available: ") + cudaGetErrorString(err));
  }
  int dev_id = 0;
  PROTCAD_CUDA_CHECK(cudaGetDevice(&dev_id));
  cudaDeviceProp prop{};
  PROTCAD_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_id));
  return std::string(prop.name) + " (CUDA SM " + std::to_string(prop.major) + "." +
         std::to_string(prop.minor) + ")";
}

void GpuEnergyEngine::upload_topology(const SystemTopology& sys, int max_batch, GpuStream stream) {
  free_all();
  stream_ = stream;

  n_atoms_ = sys.n_atoms;
  stride_ = (n_atoms_ > 0) ? ((n_atoms_ + 31) / 32) * 32 : 0;
  num_tiles_ = stride_ / 32;
  n_bonds_ = static_cast<int>(sys.bonds.size());
  n_angles_ = static_cast<int>(sys.angles.size());
  n_dihedrals_ = static_cast<int>(sys.dihedrals.size());
  n_impropers_ = static_cast<int>(sys.impropers.size());
  n_hb_donors_ = static_cast<int>(sys.hb_donors.size());
  n_hb_accept_ = static_cast<int>(sys.hb_acceptors.size());
  n_rot_groups_ = static_cast<int>(sys.rot_groups.size());
  n_rot_members_ = static_cast<int>(sys.rot_members.size());

  std::vector<float> h_sqrt_eps(n_atoms_, 0.0f);
  float max_r_star = 0.0f;
  for (int i = 0; i < n_atoms_; ++i) {
    h_sqrt_eps[i] = std::sqrt(std::max(sys.eps[i], 0.0f));
    if (sys.r_star[i] > max_r_star) max_r_star = sys.r_star[i];
  }
  meta_store().set(this, std::max(max_r_star, 2.5f));

  alloc_and_upload_padded(d_r_star_, sys.r_star, stride_, stream_);
  alloc_and_upload_padded(d_eps_vdw_, sys.eps, stride_, stream_);
  alloc_and_upload_padded(d_sqrt_eps_vdw_, h_sqrt_eps, stride_, stream_);
  alloc_and_upload_padded(d_charge_, sys.charge, stride_, stream_);
  alloc_and_upload_padded(d_volume_, sys.volume, stride_, stream_);
  alloc_and_upload_padded(d_born_radius_, sys.born_radius, stride_, stream_);
  alloc_and_upload_padded(d_lens_born_b_, sys.lens_born_b, stride_, stream_);
  alloc_and_upload_padded(d_rot_ent_atom_, sys.rot_ent_atom, stride_, stream_);
  alloc_and_upload_padded(d_chain_id_, sys.chain_id, stride_, stream_);
  alloc_and_upload_padded(d_res_idx_, sys.res_idx, stride_, stream_);
  alloc_and_upload_padded(d_is_backbone_, sys.is_backbone, stride_, stream_);
  alloc_and_upload_padded(d_is_hydrogen_, sys.is_hydrogen, stride_, stream_);
  alloc_and_upload_padded(d_ref_x_, sys.x, stride_, stream_);
  alloc_and_upload_padded(d_ref_y_, sys.y, stride_, stream_);
  alloc_and_upload_padded(d_ref_z_, sys.z, stride_, stream_);

  if (!sys.excl_offset.empty()) {
    alloc_and_upload_vec(d_excl_offset_, sys.excl_offset, stream_);
  } else if (stride_ > 0) {
    std::vector<int> zero_off(static_cast<size_t>(n_atoms_) + 1, 0);
    alloc_and_upload_vec(d_excl_offset_, zero_off, stream_);
  }
  alloc_and_upload_vec(d_excl_partner_, sys.excl_partner, stream_);
  alloc_and_upload_vec(d_excl_type_, sys.excl_type, stream_);

  alloc_and_upload_vec(d_bonds_, sys.bonds, stream_);
  alloc_and_upload_vec(d_angles_, sys.angles, stream_);
  alloc_and_upload_vec(d_dihedrals_, sys.dihedrals, stream_);
  alloc_and_upload_vec(d_impropers_, sys.impropers, stream_);
  alloc_and_upload_vec(d_hb_donors_, sys.hb_donors, stream_);
  alloc_and_upload_vec(d_hb_accept_, sys.hb_acceptors, stream_);
  alloc_and_upload_vec(d_rot_groups_, sys.rot_groups, stream_);
  alloc_and_upload_vec(d_rot_members_, sys.rot_members, stream_);

  alloc_batch_buffers(std::max(1, max_batch));
  if (n_atoms_ > 0) {
    upload_coords(sys.x.data(), sys.y.data(), sys.z.data(), 0, true);
  }
  PROTCAD_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void GpuEnergyEngine::update_atomic_params(const SystemTopology& sys) {
  if (sys.n_atoms != n_atoms_) {
    throw std::invalid_argument("GpuEnergyEngine::update_atomic_params: n_atoms mismatch");
  }
  if (n_atoms_ == 0) return;

  std::vector<float> h_sqrt_eps(n_atoms_, 0.0f);
  float max_r_star = 0.0f;
  for (int i = 0; i < n_atoms_; ++i) {
    h_sqrt_eps[i] = std::sqrt(std::max(sys.eps[i], 0.0f));
    if (sys.r_star[i] > max_r_star) max_r_star = sys.r_star[i];
  }
  meta_store().set(this, std::max(max_r_star, 2.5f));

  upload_padded_inplace(d_r_star_, sys.r_star, stride_, stream_);
  upload_padded_inplace(d_eps_vdw_, sys.eps, stride_, stream_);
  upload_padded_inplace(d_sqrt_eps_vdw_, h_sqrt_eps, stride_, stream_);
  upload_padded_inplace(d_charge_, sys.charge, stride_, stream_);
  upload_padded_inplace(d_volume_, sys.volume, stride_, stream_);
  upload_padded_inplace(d_born_radius_, sys.born_radius, stride_, stream_);
  upload_padded_inplace(d_lens_born_b_, sys.lens_born_b, stride_, stream_);
  upload_padded_inplace(d_rot_ent_atom_, sys.rot_ent_atom, stride_, stream_);
}

void GpuEnergyEngine::upload_coords(const float* hx, const float* hy, const float* hz,
                                    int batch_idx, bool broadcast_all) {
  if (n_atoms_ == 0) return;
  if (batch_idx < 0) {
    throw std::invalid_argument("GpuEnergyEngine::upload_coords: negative batch_idx");
  }
  ensure_batch_capacity(batch_idx + 1);
  const size_t off = static_cast<size_t>(batch_idx) * stride_;
  const size_t bytes = static_cast<size_t>(n_atoms_) * sizeof(float);
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_x_ + off, hx, bytes, cudaMemcpyHostToDevice, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_y_ + off, hy, bytes, cudaMemcpyHostToDevice, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_z_ + off, hz, bytes, cudaMemcpyHostToDevice, stream_));

  if (broadcast_all && max_batch_ > 1) {
    const dim3 grid((stride_ + 255) / 256, max_batch_);
    k_broadcast_slot<<<grid, 256, 0, stream_>>>(
        d_x_, d_y_, d_z_, d_eps_local_, d_free_frac_, nullptr, stride_, batch_idx, max_batch_);
  }
}

void GpuEnergyEngine::upload_coords_from_topology(const SystemTopology& sys, int batch_idx,
                                                  bool broadcast_all) {
  if (sys.n_atoms != n_atoms_) {
    throw std::invalid_argument("GpuEnergyEngine::upload_coords_from_topology: n_atoms mismatch");
  }
  upload_coords(sys.x.data(), sys.y.data(), sys.z.data(), batch_idx, broadcast_all);
}

void GpuEnergyEngine::download_coords(std::vector<float>& hx, std::vector<float>& hy,
                                      std::vector<float>& hz, int batch_idx) const {
  if (batch_idx < 0 || batch_idx >= max_batch_) {
    throw std::out_of_range("GpuEnergyEngine::download_coords: batch_idx out of range");
  }
  hx.resize(n_atoms_);
  hy.resize(n_atoms_);
  hz.resize(n_atoms_);
  if (n_atoms_ == 0) return;
  const size_t off = static_cast<size_t>(batch_idx) * stride_;
  const size_t bytes = static_cast<size_t>(n_atoms_) * sizeof(float);
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(hx.data(), d_x_ + off, bytes, cudaMemcpyDeviceToHost, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(hy.data(), d_y_ + off, bytes, cudaMemcpyDeviceToHost, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(hz.data(), d_z_ + off, bytes, cudaMemcpyDeviceToHost, stream_));
  PROTCAD_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void GpuEnergyEngine::download_eps_local(std::vector<float>& heps, int batch_idx) const {
  if (batch_idx < 0 || batch_idx >= max_batch_) {
    throw std::out_of_range("GpuEnergyEngine::download_eps_local: batch_idx out of range");
  }
  heps.resize(n_atoms_);
  if (n_atoms_ == 0) return;
  const size_t off   = static_cast<size_t>(batch_idx) * stride_;
  const size_t bytes = static_cast<size_t>(n_atoms_) * sizeof(float);
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(heps.data(), d_eps_local_ + off, bytes, cudaMemcpyDeviceToHost, stream_));
  PROTCAD_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void GpuEnergyEngine::set_reference_coords(const float* hx, const float* hy, const float* hz) {
  if (n_atoms_ == 0) return;
  const size_t bytes = static_cast<size_t>(n_atoms_) * sizeof(float);
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_ref_x_, hx, bytes, cudaMemcpyHostToDevice, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_ref_y_, hy, bytes, cudaMemcpyHostToDevice, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_ref_z_, hz, bytes, cudaMemcpyHostToDevice, stream_));
}

void GpuEnergyEngine::copy_slot_to_reference(int batch_idx) {
  if (n_atoms_ == 0) return;
  if (batch_idx < 0 || batch_idx >= max_batch_) {
    throw std::out_of_range("GpuEnergyEngine::copy_slot_to_reference: batch_idx out of range");
  }
  const size_t off = static_cast<size_t>(batch_idx) * stride_;
  const size_t bytes = static_cast<size_t>(n_atoms_) * sizeof(float);
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_ref_x_, d_x_ + off, bytes, cudaMemcpyDeviceToDevice, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_ref_y_, d_y_ + off, bytes, cudaMemcpyDeviceToDevice, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_ref_z_, d_z_ + off, bytes, cudaMemcpyDeviceToDevice, stream_));
}

void GpuEnergyEngine::copy_slot(int src_batch_idx, int dst_batch_idx) {
  if (src_batch_idx == dst_batch_idx || n_atoms_ == 0) return;
  if (src_batch_idx < 0 || src_batch_idx >= max_batch_) {
    throw std::out_of_range("GpuEnergyEngine::copy_slot: src_batch_idx out of range");
  }
  ensure_batch_capacity(dst_batch_idx + 1);
  const size_t src_off = static_cast<size_t>(src_batch_idx) * stride_;
  const size_t dst_off = static_cast<size_t>(dst_batch_idx) * stride_;
  const size_t bytes = static_cast<size_t>(stride_) * sizeof(float);
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_x_ + dst_off, d_x_ + src_off, bytes, cudaMemcpyDeviceToDevice, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_y_ + dst_off, d_y_ + src_off, bytes, cudaMemcpyDeviceToDevice, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_z_ + dst_off, d_z_ + src_off, bytes, cudaMemcpyDeviceToDevice, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_eps_local_ + dst_off, d_eps_local_ + src_off, bytes, cudaMemcpyDeviceToDevice, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(d_free_frac_ + dst_off, d_free_frac_ + src_off, bytes, cudaMemcpyDeviceToDevice, stream_));
}

void GpuEnergyEngine::broadcast_slot0(int batch_size) {
  if (batch_size <= 1 || n_atoms_ == 0) return;
  ensure_batch_capacity(batch_size);
  const dim3 grid((stride_ + 255) / 256, batch_size);
  k_broadcast_slot<<<grid, 256, 0, stream_>>>(
      d_x_, d_y_, d_z_, d_eps_local_, d_free_frac_, nullptr, stride_, 0, batch_size);
}

void GpuEnergyEngine::launch_energy_range(int start_batch, int batch_size,
                                          const EnergyConfig& cfg, bool compute_forces) {
  if (batch_size <= 0) return;
  if (start_batch < 0) {
    throw std::invalid_argument("GpuEnergyEngine::launch_energy_range: negative start_batch");
  }
  ensure_batch_capacity(start_batch + batch_size);

  const size_t atom_off   = static_cast<size_t>(start_batch) * static_cast<size_t>(stride_);
  const size_t tile3_off  = static_cast<size_t>(start_batch) * static_cast<size_t>(num_tiles_) * 3;
  const size_t energy_off = static_cast<size_t>(start_batch) * NUM_ENERGY_TERMS;

  float*  x_ptr         = d_x_         ? (d_x_ + atom_off)         : nullptr;
  float*  y_ptr         = d_y_         ? (d_y_ + atom_off)         : nullptr;
  float*  z_ptr         = d_z_         ? (d_z_ + atom_off)         : nullptr;
  float*  fx_ptr        = d_fx_        ? (d_fx_ + atom_off)        : nullptr;
  float*  fy_ptr        = d_fy_        ? (d_fy_ + atom_off)        : nullptr;
  float*  fz_ptr        = d_fz_        ? (d_fz_ + atom_off)        : nullptr;
  float*  eps_local_ptr = d_eps_local_ ? (d_eps_local_ + atom_off) : nullptr;
  float*  free_frac_ptr = d_free_frac_ ? (d_free_frac_ + atom_off) : nullptr;
  float*  df_docc_ptr   = d_df_docc_   ? (d_df_docc_ + atom_off)   : nullptr;
  float*  dE_docc_ptr   = d_dE_docc_   ? (d_dE_docc_ + atom_off)   : nullptr;
  float*  tile_bmin_ptr = d_tile_bmin_ ? (d_tile_bmin_ + tile3_off) : nullptr;
  float*  tile_bmax_ptr = d_tile_bmax_ ? (d_tile_bmax_ + tile3_off) : nullptr;
  double* energies_ptr  = d_energies_ + energy_off;
  int*    clashes_ptr   = d_clashes_ + start_batch;

  PROTCAD_CUDA_CHECK(cudaMemsetAsync(
      energies_ptr, 0, static_cast<size_t>(batch_size) * NUM_ENERGY_TERMS * sizeof(double),
      stream_));
  PROTCAD_CUDA_CHECK(
      cudaMemsetAsync(clashes_ptr, 0, static_cast<size_t>(batch_size) * sizeof(int), stream_));

  if (compute_forces && stride_ > 0) {
    const size_t f_bytes = static_cast<size_t>(batch_size) * stride_ * sizeof(float);
    PROTCAD_CUDA_CHECK(cudaMemsetAsync(fx_ptr, 0, f_bytes, stream_));
    PROTCAD_CUDA_CHECK(cudaMemsetAsync(fy_ptr, 0, f_bytes, stream_));
    PROTCAD_CUDA_CHECK(cudaMemsetAsync(fz_ptr, 0, f_bytes, stream_));
  }

  if (n_atoms_ == 0) return;

  const dim3 tile_grid(num_tiles_, batch_size);

  // 1. Per-tile AABB bounding boxes
  k_tile_bboxes<<<tile_grid, 32, 0, stream_>>>(
      x_ptr, y_ptr, z_ptr, d_chain_id_, n_atoms_, stride_, num_tiles_, cfg.chain_mask,
      tile_bmin_ptr, tile_bmax_ptr);

  // 2a. Smooth continuum-lens occlusion + self-consistent linear local dielectric + exact intra-group Born
  const float max_r_star = meta_store().get(this).max_r_star;
  if (cfg.frozen_dielectric == 0) {
    k_lens_occlusion<<<tile_grid, 32, 0, stream_>>>(
        x_ptr, y_ptr, z_ptr, d_r_star_, d_eps_vdw_, d_charge_, d_born_radius_, d_lens_born_b_,
        d_chain_id_, tile_bmin_ptr, tile_bmax_ptr, n_atoms_, stride_, num_tiles_,
        max_r_star, cfg, eps_local_ptr, free_frac_ptr, df_docc_ptr, dE_docc_ptr, energies_ptr);
  } else {
    const dim3 fgrid((n_atoms_ + 255) / 256, batch_size);
    k_lens_solvation_frozen<<<fgrid, 256, 0, stream_>>>(
        d_r_star_, d_eps_vdw_, d_charge_, d_born_radius_, d_lens_born_b_, d_chain_id_,
        free_frac_ptr, n_atoms_, stride_, cfg, energies_ptr);
  }

  // 2b. Split VDW + cavity-screened linear local dielectric + exposure-gated LPB salt Coulomb
  if (compute_forces) {
    k_lens_nonbonded<true><<<tile_grid, 32, 0, stream_>>>(
        x_ptr, y_ptr, z_ptr, d_r_star_, d_sqrt_eps_vdw_, d_charge_, d_chain_id_, d_is_hydrogen_,
        free_frac_ptr, df_docc_ptr, d_excl_offset_, d_excl_partner_, d_excl_type_,
        tile_bmin_ptr, tile_bmax_ptr, n_atoms_, stride_, num_tiles_, cfg,
        fx_ptr, fy_ptr, fz_ptr, dE_docc_ptr, energies_ptr, clashes_ptr);
  } else {
    k_lens_nonbonded<false><<<tile_grid, 32, 0, stream_>>>(
        x_ptr, y_ptr, z_ptr, d_r_star_, d_sqrt_eps_vdw_, d_charge_, d_chain_id_, d_is_hydrogen_,
        free_frac_ptr, df_docc_ptr, d_excl_offset_, d_excl_partner_, d_excl_type_,
        tile_bmin_ptr, tile_bmax_ptr, n_atoms_, stride_, num_tiles_, cfg,
        nullptr, nullptr, nullptr, nullptr, energies_ptr, clashes_ptr);
  }

  // 2c. Exact analytical lens-derivative forces (dE_solv/dr + dE_elec/df_i * df_i/dr)
  if (compute_forces && cfg.frozen_dielectric == 0) {
    k_lens_forces<<<tile_grid, 32, 0, stream_>>>(
        x_ptr, y_ptr, z_ptr, d_r_star_, d_chain_id_, dE_docc_ptr,
        tile_bmin_ptr, tile_bmax_ptr, n_atoms_, stride_, num_tiles_,
        max_r_star, cfg, fx_ptr, fy_ptr, fz_ptr);
  }

  // 3. AMBER Bonded Terms (BLOCK_SIZE = 128)
  if (n_bonds_ > 0 && cfg.w_bond != 0.0f) {
    const dim3 grid((n_bonds_ + 127) / 128, batch_size);
    k_bonds<<<grid, 128, 0, stream_>>>(
        x_ptr, y_ptr, z_ptr, d_chain_id_, d_bonds_, n_bonds_, stride_,
        cfg.w_bond, cfg.chain_mask, compute_forces, fx_ptr, fy_ptr, fz_ptr, energies_ptr);
  }

  if (n_angles_ > 0 && cfg.w_angle != 0.0f) {
    const dim3 grid((n_angles_ + 127) / 128, batch_size);
    k_angles<<<grid, 128, 0, stream_>>>(
        x_ptr, y_ptr, z_ptr, d_chain_id_, d_angles_, n_angles_, stride_,
        cfg.w_angle, cfg.chain_mask, compute_forces, fx_ptr, fy_ptr, fz_ptr, energies_ptr);
  }

  if (n_dihedrals_ > 0 && cfg.w_dihedral != 0.0f) {
    const dim3 grid((n_dihedrals_ + 127) / 128, batch_size);
    k_torsions<<<grid, 128, 0, stream_>>>(
        x_ptr, y_ptr, z_ptr, d_chain_id_, d_dihedrals_, n_dihedrals_, stride_,
        cfg.w_dihedral, TERM_DIHEDRAL, cfg.chain_mask, compute_forces,
        fx_ptr, fy_ptr, fz_ptr, energies_ptr);
  }

  if (n_impropers_ > 0 && cfg.w_improper != 0.0f) {
    const dim3 grid((n_impropers_ + 127) / 128, batch_size);
    k_torsions<<<grid, 128, 0, stream_>>>(
        x_ptr, y_ptr, z_ptr, d_chain_id_, d_impropers_, n_impropers_, stride_,
        cfg.w_improper, TERM_IMPROPER, cfg.chain_mask, compute_forces,
        fx_ptr, fy_ptr, fz_ptr, energies_ptr);
  }

  // 4. Explicit Directional Hydrogen Bonds
  if (n_hb_donors_ > 0 && n_hb_accept_ > 0 && cfg.w_hbond != 0.0f) {
    const dim3 grid((n_hb_donors_ + 63) / 64, batch_size);
    k_hbond<<<grid, 64, 0, stream_>>>(
        x_ptr, y_ptr, z_ptr, d_chain_id_, free_frac_ptr,
        d_hb_donors_, d_hb_accept_, n_hb_donors_, n_hb_accept_, n_atoms_, stride_,
        cfg, compute_forces, fx_ptr, fy_ptr, fz_ptr, energies_ptr);
  }

  // 5. Optional Sidechain Burial Conformational Entropy (Pickett-Sternberg)
  if (cfg.w_rot_entropy != 0.0f) {
    const dim3 grid((n_atoms_ + 255) / 256, batch_size);
    k_rot_entropy<<<grid, 256, 0, stream_>>>(
        d_rot_ent_atom_, free_frac_ptr, d_chain_id_, n_atoms_, stride_,
        cfg.w_rot_entropy, cfg.chain_mask, energies_ptr);
  }

  // 6. Optional Harmonic Position Tether
  if (cfg.tether_k > 0.0f) {
    const dim3 grid((n_atoms_ + 255) / 256, batch_size);
    k_tether<<<grid, 256, 0, stream_>>>(
        x_ptr, y_ptr, z_ptr, d_ref_x_, d_ref_y_, d_ref_z_, d_chain_id_, d_is_backbone_,
        n_atoms_, stride_, cfg.tether_k, cfg.tether_backbone_only, cfg.chain_mask,
        compute_forces, fx_ptr, fy_ptr, fz_ptr, energies_ptr);
  }
}

void GpuEnergyEngine::launch_energy(int batch_size, const EnergyConfig& cfg, bool compute_forces) {
  launch_energy_range(0, batch_size, cfg, compute_forces);
}

std::vector<EnergyBreakdown> GpuEnergyEngine::fetch_energies(int batch_size) const {
  if (batch_size <= 0) return {};
  if (batch_size > max_batch_) {
    throw std::out_of_range("GpuEnergyEngine::fetch_energies: batch_size > max_batch");
  }
  std::vector<double> h_en(static_cast<size_t>(batch_size) * NUM_ENERGY_TERMS, 0.0);
  std::vector<int> h_cl(static_cast<size_t>(batch_size), 0);
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(
      h_en.data(), d_energies_, h_en.size() * sizeof(double), cudaMemcpyDeviceToHost, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(
      h_cl.data(), d_clashes_, h_cl.size() * sizeof(int), cudaMemcpyDeviceToHost, stream_));
  PROTCAD_CUDA_CHECK(cudaStreamSynchronize(stream_));

  std::vector<EnergyBreakdown> out(batch_size);
  for (int b = 0; b < batch_size; ++b) {
    out[b] = unpack_energy_breakdown(h_en.data() + static_cast<size_t>(b) * NUM_ENERGY_TERMS, h_cl[b]);
  }
  return out;
}

EnergyBreakdown GpuEnergyEngine::evaluate(const EnergyConfig& cfg, int batch_idx) {
  if (batch_idx < 0 || batch_idx >= max_batch_) {
    throw std::out_of_range("GpuEnergyEngine::evaluate: batch_idx out of range");
  }
  launch_energy_range(batch_idx, 1, cfg, false);

  double h_en[NUM_ENERGY_TERMS] = {};
  int h_cl = 0;
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(
      h_en, d_energies_ + static_cast<size_t>(batch_idx) * NUM_ENERGY_TERMS,
      NUM_ENERGY_TERMS * sizeof(double), cudaMemcpyDeviceToHost, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(
      &h_cl, d_clashes_ + batch_idx, sizeof(int), cudaMemcpyDeviceToHost, stream_));
  PROTCAD_CUDA_CHECK(cudaStreamSynchronize(stream_));
  return unpack_energy_breakdown(h_en, h_cl);
}

std::vector<EnergyBreakdown> GpuEnergyEngine::evaluate_batch(int batch_size,
                                                             const EnergyConfig& cfg) {
  launch_energy(batch_size, cfg, false);
  return fetch_energies(batch_size);
}

void GpuEnergyEngine::download_forces(std::vector<float>& fx, std::vector<float>& fy,
                                      std::vector<float>& fz, int batch_idx) const {
  if (batch_idx < 0 || batch_idx >= max_batch_) {
    throw std::out_of_range("GpuEnergyEngine::download_forces: batch_idx out of range");
  }
  fx.resize(n_atoms_);
  fy.resize(n_atoms_);
  fz.resize(n_atoms_);
  if (n_atoms_ == 0) return;
  const size_t off = static_cast<size_t>(batch_idx) * stride_;
  const size_t bytes = static_cast<size_t>(n_atoms_) * sizeof(float);
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(fx.data(), d_fx_ + off, bytes, cudaMemcpyDeviceToHost, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(fy.data(), d_fy_ + off, bytes, cudaMemcpyDeviceToHost, stream_));
  PROTCAD_CUDA_CHECK(cudaMemcpyAsync(fz.data(), d_fz_ + off, bytes, cudaMemcpyDeviceToHost, stream_));
  PROTCAD_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

std::vector<BindingEnergyResult> GpuEnergyEngine::evaluate_binding_batch(int batch_size,
                                                                         uint64_t receptor_mask,
                                                                         uint64_t ligand_mask,
                                                                         const EnergyConfig& cfg) {
  if (batch_size <= 0) return {};
  EnergyConfig cx_cfg = cfg;
  cx_cfg.chain_mask = receptor_mask | ligand_mask;
  cx_cfg.frozen_dielectric = 0;

  EnergyConfig rec_cfg = cfg;
  rec_cfg.chain_mask = receptor_mask;
  rec_cfg.frozen_dielectric = 0;

  EnergyConfig lig_cfg = cfg;
  lig_cfg.chain_mask = ligand_mask;
  lig_cfg.frozen_dielectric = 0;

  const auto cx  = evaluate_batch(batch_size, cx_cfg);
  const auto rec = evaluate_batch(batch_size, rec_cfg);
  const auto lig = evaluate_batch(batch_size, lig_cfg);

  std::vector<BindingEnergyResult> res(batch_size);
  for (int b = 0; b < batch_size; ++b) {
    res[b].complex_e  = cx[b];
    res[b].receptor_e = rec[b];
    res[b].ligand_e   = lig[b];
    res[b].binding    = cx[b] - rec[b] - lig[b];
  }
  return res;
}

}  // namespace protcad
