#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Constants & Double-Float (df64) Arithmetic (~48-bit mantissa precision)
// Compiled with MTLMathModeSafe so Knuth TwoSum is never contracted away.
// ============================================================================

struct df64 {
  float hi;
  float lo;
};

constant float FOUR_THIRDS_PI_F = 4.18879020478639098462f;
constant float PI_OVER_12_F     = 0.26179938779914943654f;
constant float K_COULOMB_F      = 332.0636f;

constant df64 DF_PI            = {3.141592741e+00f, -8.742277657e-08f};
constant df64 DF_FOUR_THIRDS_PI = {4.188790321e+00f, -1.165637045e-07f};
constant df64 DF_K_COULOMB     = {3.320635986e+02f,  1.367187451e-06f};
constant df64 DF_K_BOLTZMANN   = {1.987204188e-03f, -8.848097255e-11f};
constant df64 DF_LN2           = {6.931471825e-01f, -1.904654212e-09f};

constant uint8_t EXCL_NONE  = 0;
constant uint8_t EXCL_12_13 = 1;
constant uint8_t EXCL_14    = 2;

constant int VDW_LJ_12_6  = 0;
constant int VDW_SOFT_REP = 1;
constant int VDW_SOFTCORE = 2;

constant int TERM_BOND          = 0;
constant int TERM_ANGLE         = 1;
constant int TERM_DIHEDRAL      = 2;
constant int TERM_IMPROPER      = 3;
constant int TERM_VDW           = 4;
constant int TERM_ELEC          = 5;
constant int TERM_SOLV_POLAR    = 6;
constant int TERM_SOLV_NONPOLAR = 7;
constant int TERM_SOLV_ENTROPY  = 8;
constant int TERM_HBOND         = 9;
constant int TERM_TETHER        = 10;
constant int TERM_VDW_ATR       = 11;
constant int TERM_VDW_REP       = 12;
constant int TERM_ROT_ENTROPY   = 13;
constant int NUM_ENERGY_TERMS   = 14;

constant uint8_t HB_DON_BB_NH         = 0;
constant uint8_t HB_DON_SC_NH_CHARGED = 2;
constant uint8_t HB_ACC_BB_O          = 0;
constant uint8_t HB_ACC_SC_O_CHARGED  = 2;

// 2^24 fixed-point scale for wait-free 64-bit energy accumulation
constant float ENERGY_SCALE_F = 16777216.0f;

inline df64 df_make(float a) {
  return df64{a, 0.0f};
}

inline df64 df_quick_two_sum(float a, float b) {
  float s = a + b;
  float e = b - (s - a);
  return df64{s, e};
}

inline df64 df_two_sum(float a, float b) {
  float s = a + b;
  float v = s - a;
  float e = (a - (s - v)) + (b - v);
  return df64{s, e};
}

inline df64 df_two_prod(float a, float b) {
  float p = a * b;
  float e = fma(a, b, -p);
  return df64{p, e};
}

inline df64 df_add(df64 a, df64 b) {
  df64 s = df_two_sum(a.hi, b.hi);
  df64 t = df_two_sum(a.lo, b.lo);
  s.lo += t.hi;
  s = df_quick_two_sum(s.hi, s.lo);
  s.lo += t.lo;
  return df_quick_two_sum(s.hi, s.lo);
}

inline df64 df_add_f(df64 a, float b) {
  df64 s = df_two_sum(a.hi, b);
  s.lo += a.lo;
  return df_quick_two_sum(s.hi, s.lo);
}

inline df64 df_sub(df64 a, df64 b) {
  return df_add(a, df64{-b.hi, -b.lo});
}

inline df64 df_sub_ff(float a, float b) {
  return df_two_sum(a, -b);
}

inline df64 df_mul(df64 a, df64 b) {
  df64 p = df_two_prod(a.hi, b.hi);
  p.lo += fma(a.hi, b.lo, a.lo * b.hi);
  return df_quick_two_sum(p.hi, p.lo);
}

inline df64 df_mul_f(df64 a, float b) {
  df64 p = df_two_prod(a.hi, b);
  p.lo = fma(a.lo, b, p.lo);
  return df_quick_two_sum(p.hi, p.lo);
}

inline df64 df_div(df64 a, df64 b) {
  float q1 = a.hi / b.hi;
  df64 r = df_sub(a, df_mul_f(b, q1));
  float q2 = r.hi / b.hi;
  return df_quick_two_sum(q1, q2);
}

inline df64 df_sqrt(df64 a) {
  if (a.hi <= 0.0f) return df64{0.0f, 0.0f};
  float x = sqrt(a.hi);
  df64 x2 = df_two_prod(x, x);
  df64 diff = df_sub(a, x2);
  float dx = diff.hi / (2.0f * x);
  return df_quick_two_sum(x, dx);
}

inline float df_to_float(df64 a) {
  return a.hi + a.lo;
}

inline df64 df_simd_sum(df64 val) {
  for (ushort offset = 16; offset > 0; offset >>= 1) {
    df64 other;
    other.hi = simd_shuffle_down(val.hi, offset);
    other.lo = simd_shuffle_down(val.lo, offset);
    val = df_add(val, other);
  }
  return val;
}

inline df64 df_tg_sum(df64 val, threadgroup df64* smem, uint tid, uint num_warps) {
  uint lane = tid & 31u;
  uint wid  = tid >> 5u;
  val = df_simd_sum(val);
  if (num_warps == 1u) return val;
  if (lane == 0u) smem[wid] = val;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  df64 out = (tid < num_warps) ? smem[tid] : df64{0.0f, 0.0f};
  if (wid == 0u) out = df_simd_sum(out);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return out;
}

inline void atomic_add_energy(device atomic_uint* energies_u32,
                              device atomic_uint* nonfinite_u32,
                              int batch_idx,
                              int term_idx,
                              df64 val) {
  if (val.hi == 0.0f && val.lo == 0.0f) return;
  if (!isfinite(val.hi) || !isfinite(val.lo)) {
    atomic_store_explicit(&nonfinite_u32[batch_idx], 1u, memory_order_relaxed);
    return;
  }
  // Clamp to +/- 5e11 kcal/mol so 2^24 scaling never overflows signed 64-bit integer.
  float hi = clamp(val.hi, -5.0e11f, 5.0e11f);
  float lo = (hi == val.hi) ? val.lo : 0.0f;
  long q_hi = long(rint(hi * ENERGY_SCALE_F));
  long q_lo = long(rint(lo * ENERGY_SCALE_F));
  long delta = q_hi + q_lo;
  if (delta == 0L) return;

  ulong u = as_type<ulong>(delta);
  uint w_lo = uint(u & 0xffffffffUL);
  uint w_hi = uint(u >> 32);

  size_t base = (size_t(batch_idx) * NUM_ENERGY_TERMS + size_t(term_idx)) * 2;
  uint old_lo = atomic_fetch_add_explicit(&energies_u32[base + 0], w_lo, memory_order_relaxed);
  uint carry  = (old_lo > (0xffffffffu - w_lo)) ? 1u : 0u;
  atomic_fetch_add_explicit(&energies_u32[base + 1], w_hi + carry, memory_order_relaxed);
}

// ============================================================================
// Shared Struct Definitions (byte-for-byte identical to C++ host structs)
// ============================================================================

struct BondTerm {
  int   i;
  int   j;
  float k;
  float r0;
};

struct AngleTerm {
  int   i;
  int   j;
  int   k;
  float k_theta;
  float theta0;
};

struct TorsionTerm {
  int   i;
  int   j;
  int   k;
  int   l;
  float vn_div;
  float period;
  float phase;
};

struct HBondDonor {
  int     d_idx;
  int     h_idx;
  int     chain_id;
  int     res_idx;
  uint8_t d_class;
  uint8_t pad[3];
};

struct HBondAcceptor {
  int     a_idx;
  int     b_idx;
  int     chain_id;
  int     res_idx;
  uint8_t a_class;
  uint8_t hyb;
  uint8_t pad[2];
};

struct MetalEnergyConfig {
  float    cutoff;
  float    switch_on;
  float    min_sep;
  float    vdw_14_scale;
  float    elec_14_scale;
  float    vdw_r_scale;
  float    charge_scale;
  int      vdw_mode;
  float    soft_rep_alpha;
  float    softcore_delta;

  float    probe_radius;
  float    water_volume;
  float    occlusion_scale;
  float    eps_in;
  float    eps_water;
  float    salt_kappa;
  float    cavity_lambda;
  float    np_scale;
  float    apolar_q0;
  float    water_eps;
  float    temperature;

  float    hbond_cutoff;
  float    hbond_switch_on;
  float    hbond_min_dist;
  float    hbond_r0_bb;
  float    hbond_r0_sc;
  float    hbond_r0_charged;
  float    hbond_e0_bb;
  float    hbond_e0_sc;
  float    hbond_e0_charged;
  float    hbond_burial_weight;

  float    w_bond;
  float    w_angle;
  float    w_dihedral;
  float    w_improper;
  float    w_vdw;
  float    w_vdw_atr;
  float    w_vdw_rep;
  float    w_elec;
  float    w_solv_polar;
  float    w_solv_nonpolar;
  float    w_solv_entropy;
  float    w_hbond;
  float    w_rot_entropy;

  float    tether_k;
  int      tether_backbone_only;
  float    clash_tolerance;
  int      frozen_dielectric;

  uint     chain_mask_lo;
  uint     chain_mask_hi;
};

struct EnergyLaunchParams {
  int   n_atoms;
  int   stride;
  int   num_tiles;
  int   start_batch;
  int   batch_size;
  int   n_items;       // n_bonds / n_angles / n_terms / n_donors
  int   n_acceptors;
  int   term_idx;
  int   compute_forces;
  float max_r_star;
  float weight;
  int   flag;          // backbone_only / src_slot / dst_slot
  MetalEnergyConfig cfg;
};

// ============================================================================
// Geometry & Forcefield Helpers
// ============================================================================

inline ulong get_chain_mask(constant MetalEnergyConfig& cfg) {
  return ulong(cfg.chain_mask_lo) | (ulong(cfg.chain_mask_hi) << 32);
}

inline bool is_chain_active(int cid, ulong chain_mask) {
  if (chain_mask == 0UL) return true;
  return (cid >= 0 && cid < 64) && ((chain_mask & (1UL << cid)) != 0UL);
}

inline float box_box_dist_sq(
    float ax0, float ay0, float az0, float ax1, float ay1, float az1,
    float bx0, float by0, float bz0, float bx1, float by1, float bz1) {
  float dx = fmax(fmax(bx0 - ax1, ax0 - bx1), 0.0f);
  float dy = fmax(fmax(by0 - ay1, ay0 - by1), 0.0f);
  float dz = fmax(fmax(bz0 - az1, az0 - bz1), 0.0f);
  return dx * dx + dy * dy + dz * dz;
}

inline float lens_volume(float d, float R1, float R2) {
  float sum_r = R1 + R2;
  if (d >= sum_r) return 0.0f;
  float diff_r = R1 - R2;
  if (d <= fabs(diff_r) || d < 1e-6f) {
    float rmin = fmin(R1, R2);
    return FOUR_THIRDS_PI_F * rmin * rmin * rmin;
  }
  float t = sum_r - d;
  float poly = d * d + 2.0f * d * sum_r - 3.0f * diff_r * diff_r;
  float vol = PI_OVER_12_F * t * t * poly / d;
  return vol > 0.0f ? vol : 0.0f;
}

inline float lens_volume_deriv_f(float d, float R1, float R2) {
  float sum_r = R1 + R2;
  float diff_r = fabs(R1 - R2);
  if (d >= sum_r || d <= diff_r || d < 1e-6f) return 0.0f;
  float d2 = d * d;
  return -(0.7853981633974483f / d2) * (sum_r * sum_r - d2) * (d2 - diff_r * diff_r);
}

inline uint8_t lookup_exclusion(
    int j, int beg, int end,
    device const int* excl_partner,
    device const uint8_t* excl_type) {
  int lo = beg;
  int hi = end - 1;
  while (lo <= hi) {
    int mid = (lo + hi) >> 1;
    int p = excl_partner[mid];
    if (p == j) return excl_type[mid];
    if (p < j) {
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return EXCL_NONE;
}

inline void eval_vdw_split(
    bool compute_forces,
    float r, float inv_r, float r_sum, float eps_ij,
    float sw, float dsw_dr,
    constant MetalEnergyConfig& cfg, float min_sep, float inv_min_sep,
    thread float& out_e_atr, thread float& out_e_rep, thread float& out_de_dr) {
  out_e_atr = 0.0f;
  out_e_rep = 0.0f;
  out_de_dr = 0.0f;
  if (cfg.w_vdw == 0.0f || eps_ij == 0.0f || r_sum <= 0.0f) return;

  float u_vdw = 0.0f;
  float du_vdw_dr = 0.0f;
  bool is_rep_region = false;

  if (cfg.vdw_mode == VDW_LJ_12_6) {
    bool clamped = (r < min_sep);
    float inv_re = clamped ? inv_min_sep : inv_r;
    float t = r_sum * inv_re;
    float t2 = t * t;
    float t6 = t2 * t2 * t2;
    float t12 = t6 * t6;
    u_vdw = eps_ij * (t12 - 2.0f * t6);
    if (compute_forces && !clamped) {
      du_vdw_dr = -12.0f * eps_ij * (t12 - t6) * inv_re;
    }
    is_rep_region = (r < r_sum);
  } else if (cfg.vdw_mode == VDW_SOFT_REP) {
    float alpha = fmax(cfg.soft_rep_alpha, 1e-4f);
    float r_lin = alpha * r_sum;
    if (r >= r_lin) {
      float t = r_sum * inv_r;
      float t2 = t * t;
      float t6 = t2 * t2 * t2;
      float t12 = t6 * t6;
      u_vdw = eps_ij * (t12 - 2.0f * t6);
      if (compute_forces) {
        du_vdw_dr = -12.0f * eps_ij * (t12 - t6) * inv_r;
      }
    } else {
      float t0 = 1.0f / alpha;
      float t0_2 = t0 * t0;
      float t0_6 = t0_2 * t0_2 * t0_2;
      float t0_12 = t0_6 * t0_6;
      float e0 = eps_ij * (t0_12 - 2.0f * t0_6);
      float g0 = -12.0f * eps_ij * (t0_12 - t0_6) / r_lin;
      u_vdw = e0 + g0 * (r - r_lin);
      if (compute_forces) {
        du_vdw_dr = g0;
      }
    }
    is_rep_region = (r < r_sum);
  } else {
    float inv_rsum = 1.0f / r_sum;
    float x = r * inv_rsum;
    float x2 = x * x;
    float x4 = x2 * x2;
    float x5 = x4 * x;
    float x6 = x5 * x;
    float u = 1.0f / (cfg.softcore_delta + x6);
    u_vdw = eps_ij * (u * u - 2.0f * u);
    if (compute_forces) {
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
    if (compute_forces) {
      de_atr_dr = du_vdw_dr * sw + u_vdw * dsw_dr;
      de_rep_dr = 0.0f;
    }
  } else {
    e_atr = -eps_ij * sw;
    e_rep = (u_vdw + eps_ij) * sw;
    if (compute_forces) {
      de_atr_dr = -eps_ij * dsw_dr;
      de_rep_dr = du_vdw_dr * sw + (u_vdw + eps_ij) * dsw_dr;
    }
  }

  float w_atr = cfg.w_vdw * cfg.w_vdw_atr;
  float w_rep = cfg.w_vdw * cfg.w_vdw_rep;
  out_e_atr = w_atr * e_atr;
  out_e_rep = w_rep * e_rep;
  if (compute_forces) {
    out_de_dr = w_atr * de_atr_dr + w_rep * de_rep_dr;
  }
}

// ============================================================================
// Utility Kernels
// ============================================================================

struct FillFloatParams {
  uint  n;
  float val;
};

kernel void k_fill_float(
    device float* dst [[buffer(0)]],
    constant FillFloatParams& p [[buffer(1)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx < p.n) dst[idx] = p.val;
}

struct ZeroBatchParams {
  int start_batch;
  int batch_size;
  int stride;
  int compute_forces;
};

kernel void k_zero_batch_outputs(
    device uint*  d_energies_u32 [[buffer(0)]],
    device uint*  d_nonfinite    [[buffer(1)]],
    device int*   d_clashes      [[buffer(2)]],
    device float* d_fx           [[buffer(3)]],
    device float* d_fy           [[buffer(4)]],
    device float* d_fz           [[buffer(5)]],
    constant ZeroBatchParams& p  [[buffer(6)]],
    uint2 gid                    [[thread_position_in_grid]]) {
  int b_local = int(gid.y);
  if (b_local >= p.batch_size) return;
  int b = p.start_batch + b_local;
  int i = int(gid.x);

  if (i == 0) {
    d_nonfinite[b] = 0u;
    d_clashes[b]   = 0;
  }
  if (i < NUM_ENERGY_TERMS * 2) {
    d_energies_u32[size_t(b) * (NUM_ENERGY_TERMS * 2) + size_t(i)] = 0u;
  }
  if (p.compute_forces != 0 && i < p.stride) {
    size_t idx = size_t(b) * size_t(p.stride) + size_t(i);
    d_fx[idx] = 0.0f;
    d_fy[idx] = 0.0f;
    d_fz[idx] = 0.0f;
  }
}

struct BroadcastParams {
  int stride;
  int src_slot;
  int dst_slot;   // used by k_copy_slot
  int batch_size;
};

kernel void k_broadcast_slot(
    device float* d_x         [[buffer(0)]],
    device float* d_y         [[buffer(1)]],
    device float* d_z         [[buffer(2)]],
    device float* d_eps_local [[buffer(3)]],
    device float* d_free_frac [[buffer(4)]],
    constant BroadcastParams& p [[buffer(5)]],
    uint2 gid                 [[thread_position_in_grid]]) {
  int i = int(gid.x);
  int b = int(gid.y);
  if (i >= p.stride || b >= p.batch_size || b == p.src_slot) return;
  size_t src = size_t(p.src_slot) * size_t(p.stride) + size_t(i);
  size_t dst = size_t(b) * size_t(p.stride) + size_t(i);
  d_x[dst] = d_x[src];
  d_y[dst] = d_y[src];
  d_z[dst] = d_z[src];
  d_eps_local[dst] = d_eps_local[src];
  d_free_frac[dst] = d_free_frac[src];
}

kernel void k_copy_slot(
    device float* d_x         [[buffer(0)]],
    device float* d_y         [[buffer(1)]],
    device float* d_z         [[buffer(2)]],
    device float* d_eps_local [[buffer(3)]],
    device float* d_free_frac [[buffer(4)]],
    constant BroadcastParams& p [[buffer(5)]],
    uint gid                  [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= p.stride) return;
  size_t src = size_t(p.src_slot) * size_t(p.stride) + size_t(i);
  size_t dst = size_t(p.dst_slot) * size_t(p.stride) + size_t(i);
  d_x[dst] = d_x[src];
  d_y[dst] = d_y[src];
  d_z[dst] = d_z[src];
  d_eps_local[dst] = d_eps_local[src];
  d_free_frac[dst] = d_free_frac[src];
}

kernel void k_copy_slot_to_ref(
    device const float* d_x   [[buffer(0)]],
    device const float* d_y   [[buffer(1)]],
    device const float* d_z   [[buffer(2)]],
    device float* d_ref_x     [[buffer(3)]],
    device float* d_ref_y     [[buffer(4)]],
    device float* d_ref_z     [[buffer(5)]],
    constant BroadcastParams& p [[buffer(6)]],
    uint gid                  [[thread_position_in_grid]]) {
  int i = int(gid);
  if (i >= p.batch_size) return;  // batch_size carries n_atoms here
  size_t src = size_t(p.src_slot) * size_t(p.stride) + size_t(i);
  d_ref_x[i] = d_x[src];
  d_ref_y[i] = d_y[src];
  d_ref_z[i] = d_z[src];
}

// ============================================================================
// 1. Tile AABBs (32 atoms per tile, 1 SIMD-group per threadgroup)
// ============================================================================

kernel void k_tile_bboxes(
    device const float* d_x         [[buffer(0)]],
    device const float* d_y         [[buffer(1)]],
    device const float* d_z         [[buffer(2)]],
    device const int*   d_chain_id  [[buffer(3)]],
    device float*       d_tile_bmin [[buffer(4)]],
    device float*       d_tile_bmax [[buffer(5)]],
    constant EnergyLaunchParams& p  [[buffer(6)]],
    uint  lane                      [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]) {
  int tile = int(tgid.x);
  int b    = p.start_batch + int(tgid.y);
  int i    = tile * 32 + int(lane);
  ulong chain_mask = get_chain_mask(p.cfg);

  float minx =  1e30f, miny =  1e30f, minz =  1e30f;
  float maxx = -1e30f, maxy = -1e30f, maxz = -1e30f;

  if (i < p.n_atoms) {
    int cid = d_chain_id[i];
    if (is_chain_active(cid, chain_mask)) {
      size_t idx = size_t(b) * size_t(p.stride) + size_t(i);
      float x = d_x[idx];
      float y = d_y[idx];
      float z = d_z[idx];
      minx = maxx = x;
      miny = maxy = y;
      minz = maxz = z;
    }
  }

  minx = simd_min(minx);
  miny = simd_min(miny);
  minz = simd_min(minz);
  maxx = simd_max(maxx);
  maxy = simd_max(maxy);
  maxz = simd_max(maxz);

  if (lane == 0u) {
    size_t base = (size_t(b) * size_t(p.num_tiles) + size_t(tile)) * 3;
    d_tile_bmin[base + 0] = minx;
    d_tile_bmin[base + 1] = miny;
    d_tile_bmin[base + 2] = minz;
    d_tile_bmax[base + 0] = maxx;
    d_tile_bmax[base + 1] = maxy;
    d_tile_bmax[base + 2] = maxz;
  }
}

// ============================================================================
// 2A. Continuum-Lens Occlusion + Local Dielectric + Self-Solvation
// ============================================================================

kernel void k_lens_occlusion(
    device const float* d_x           [[buffer(0)]],
    device const float* d_y           [[buffer(1)]],
    device const float* d_z           [[buffer(2)]],
    device const float* d_r_star      [[buffer(3)]],
    device const float* d_eps_vdw     [[buffer(4)]],
    device const float* d_charge      [[buffer(5)]],
    device const float* d_born_radius [[buffer(6)]],
    device const float* d_lens_born_b [[buffer(7)]],
    device const int*   d_chain_id    [[buffer(8)]],
    device const float* d_tile_bmin   [[buffer(9)]],
    device const float* d_tile_bmax   [[buffer(10)]],
    device float*       d_eps_local   [[buffer(11)]],
    device float*       d_free_frac   [[buffer(12)]],
    device float*       d_df_docc     [[buffer(13)]],
    device float*       d_dE_df       [[buffer(14)]],
    device atomic_uint* d_energies    [[buffer(15)]],
    device atomic_uint* d_nonfinite   [[buffer(16)]],
    constant EnergyLaunchParams& p    [[buffer(17)]],
    uint  lane                        [[thread_index_in_threadgroup]],
    uint2 tgid                        [[threadgroup_position_in_grid]]) {
  int tile_i = int(tgid.x);
  int b      = p.start_batch + int(tgid.y);
  ulong chain_mask = get_chain_mask(p.cfg);

  size_t tile_base = size_t(b) * size_t(p.num_tiles);
  size_t ti3 = (tile_base + size_t(tile_i)) * 3;
  float ai_minx = d_tile_bmin[ti3 + 0];
  float ai_maxx = d_tile_bmax[ti3 + 0];
  if (ai_minx > ai_maxx) return;

  float ai_miny = d_tile_bmin[ti3 + 1];
  float ai_minz = d_tile_bmin[ti3 + 2];
  float ai_maxy = d_tile_bmax[ti3 + 1];
  float ai_maxz = d_tile_bmax[ti3 + 2];

  int i = tile_i * 32 + int(lane);
  size_t batch_off = size_t(b) * size_t(p.stride);

  bool active_i = false;
  float xi = 0.0f, yi = 0.0f, zi = 0.0f, ri = 0.0f, shell_ri = 0.0f;
  if (i < p.n_atoms) {
    int cid = d_chain_id[i];
    if (is_chain_active(cid, chain_mask)) {
      active_i = true;
      xi = d_x[batch_off + i];
      yi = d_y[batch_off + i];
      zi = d_z[batch_off + i];
      ri = d_r_star[i];
      shell_ri = ri + p.cfg.probe_radius;
    }
  }

  float tile_max_shell = simd_max(active_i ? shell_ri : 0.0f);
  float occ_cut = tile_max_shell + p.max_r_star;
  float occ_cut_sq = occ_cut * occ_cut;

  threadgroup float   sj_x[32];
  threadgroup float   sj_y[32];
  threadgroup float   sj_z[32];
  threadgroup float   sj_r[32];
  threadgroup uint8_t sj_act[32];

  float occ_f = 0.0f;

  for (int tile_j = 0; tile_j < p.num_tiles; ++tile_j) {
    size_t tj3 = (tile_base + size_t(tile_j)) * 3;
    float bj_minx = d_tile_bmin[tj3 + 0];
    float bj_maxx = d_tile_bmax[tj3 + 0];
    if (bj_minx > bj_maxx) continue;

    float bj_miny = d_tile_bmin[tj3 + 1];
    float bj_minz = d_tile_bmin[tj3 + 2];
    float bj_maxy = d_tile_bmax[tj3 + 1];
    float bj_maxz = d_tile_bmax[tj3 + 2];

    if (box_box_dist_sq(ai_minx, ai_miny, ai_minz, ai_maxx, ai_maxy, ai_maxz,
                        bj_minx, bj_miny, bj_minz, bj_maxx, bj_maxy, bj_maxz) >= occ_cut_sq) {
      continue;
    }

    int j_load = tile_j * 32 + int(lane);
    bool act_j = false;
    if (j_load < p.n_atoms) {
      act_j = is_chain_active(d_chain_id[j_load], chain_mask);
    }
    sj_act[lane] = act_j ? 1 : 0;
    if (act_j) {
      sj_x[lane] = d_x[batch_off + j_load];
      sj_y[lane] = d_y[batch_off + j_load];
      sj_z[lane] = d_z[batch_off + j_load];
      sj_r[lane] = d_r_star[j_load];
    } else {
      sj_x[lane] = 0.0f;
      sj_y[lane] = 0.0f;
      sj_z[lane] = 0.0f;
      sj_r[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active_i) {
      int j_base = tile_j * 32;
      for (int k = 0; k < 32; ++k) {
        if (!sj_act[k]) continue;
        int j = j_base + k;
        if (j == i) continue;
        float rj = sj_r[k];
        if (rj <= 0.0f) continue;

        float dx = xi - sj_x[k];
        float dy = yi - sj_y[k];
        float dz = zi - sj_z[k];
        float d2 = dx * dx + dy * dy + dz * dz;
        float sum_r = shell_ri + rj;
        if (d2 < sum_r * sum_r) {
          occ_f += lens_volume(sqrt(d2), shell_ri, rj);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  df64 e_sp = {0.0f, 0.0f};
  df64 e_sn = {0.0f, 0.0f};
  df64 e_se = {0.0f, 0.0f};

  if (active_i) {
    df64 occ = df_make(occ_f);
    df64 shell_ri_d = df_make(shell_ri);
    df64 ri_d = df_make(ri);
    df64 occ_scale = df_make(p.cfg.occlusion_scale);

    df64 shell_vol = df_mul(DF_FOUR_THIRDS_PI, df_mul(df_mul(shell_ri_d, shell_ri_d), shell_ri_d));
    df64 self_vol  = df_mul(DF_FOUR_THIRDS_PI, df_mul(df_mul(ri_d, ri_d), ri_d));

    df64 max_free_raw = df_sub(shell_vol, df_mul(occ_scale, self_vol));
    df64 max_free_vol = (max_free_raw.hi > 1e-6f) ? max_free_raw : df_make(1e-6f);

    df64 raw_free_vol = df_sub(shell_vol, df_mul(df_add(occ, self_vol), occ_scale));
    bool unclamped = (raw_free_vol.hi > 0.0f) && (df_sub(max_free_vol, raw_free_vol).hi > 0.0f);

    df64 free_vol = raw_free_vol;
    if (free_vol.hi < 0.0f || (free_vol.hi == 0.0f && free_vol.lo < 0.0f)) {
      free_vol = {0.0f, 0.0f};
    } else if (df_sub(free_vol, max_free_vol).hi > 0.0f) {
      free_vol = max_free_vol;
    }

    df64 free_frac = df_div(free_vol, max_free_vol);
    df64 df_docc = unclamped ? df_div(df_make(-p.cfg.occlusion_scale), max_free_vol) : df64{0.0f, 0.0f};

    float eps_in_f = fmax(p.cfg.eps_in, 1.0f);
    float eps_w_f  = fmax(p.cfg.eps_water, eps_in_f);
    df64 eps_in = df_make(eps_in_f);
    df64 deps   = df_sub_ff(eps_w_f, eps_in_f);
    df64 eps_i  = df_add(eps_in, df_mul(deps, free_frac));

    df64 qi = df_two_prod(p.cfg.charge_scale, d_charge[i]);
    df64 cs2 = df_two_prod(p.cfg.charge_scale, p.cfg.charge_scale);
    df64 born_b = df_mul_f(cs2, d_lens_born_b[i]);
    float a_born_f = fmax(d_born_radius[i], 0.8f);
    float kappa_f  = fmax(p.cfg.salt_kappa, 0.0f);
    df64 a_born = df_make(a_born_f);
    df64 kappa_d = df_make(kappa_f);

    float exp_kaf_f = (kappa_f > 0.0f) ? exp(-kappa_f * a_born_f * df_to_float(free_frac)) : 1.0f;
    df64 exp_kaf = df_make(exp_kaf_f);
    df64 inv_eps_i = df_div(df_make(1.0f), eps_i);
    df64 inv_eps_in = df_div(df_make(1.0f), eps_in);
    df64 inv_diff = df_sub(inv_eps_in, df_mul(exp_kaf, inv_eps_i));
    df64 cap = df_div(max_free_vol, df_make(p.cfg.water_volume));
    df64 np_scale = df_make(p.cfg.np_scale);

    df64 dE_df = {0.0f, 0.0f};

    if (p.cfg.w_solv_polar != 0.0f && born_b.hi > 0.0f) {
      df64 pre = df_mul_f(df_mul(DF_K_COULOMB, born_b), -0.5f * p.cfg.w_solv_polar);
      e_sp = df_mul(pre, inv_diff);
      df64 d_inv_diff_df = df_mul(df_mul(exp_kaf, inv_eps_i),
                                  df_add(df_mul(kappa_d, a_born), df_mul(deps, inv_eps_i)));
      dE_df = df_add(dE_df, df_mul(pre, d_inv_diff_df));
    }

    if (p.cfg.w_solv_nonpolar != 0.0f && p.cfg.np_scale != 0.0f) {
      float evdw_i = d_eps_vdw[i];
      df64 npc = (evdw_i > 0.0f && p.cfg.water_eps > 0.0f)
                     ? df_sqrt(df_two_prod(evdw_i, p.cfg.water_eps))
                     : df64{0.0f, 0.0f};
      df64 sn_c = df_mul(df_mul_f(np_scale, -p.cfg.w_solv_nonpolar), df_mul(npc, cap));
      e_sn = df_mul(sn_c, free_frac);
      dE_df = df_add(dE_df, sn_c);
    }

    if (p.cfg.w_solv_entropy != 0.0f && p.cfg.np_scale != 0.0f) {
      float phi_apolar_f = 1.0f;
      if (p.cfg.apolar_q0 > 0.0f) {
        float q_norm = df_to_float(qi) / p.cfg.apolar_q0;
        phi_apolar_f = exp(-q_norm * q_norm);
      }
      df64 ktln2 = df_mul(df_mul_f(DF_K_BOLTZMANN, p.cfg.temperature), DF_LN2);
      df64 se_c = df_mul(df_mul_f(np_scale, p.cfg.w_solv_entropy),
                         df_mul(df_mul_f(ktln2, phi_apolar_f), cap));
      e_se = df_mul(se_c, free_frac);
      dE_df = df_add(dE_df, se_c);
    }

    d_eps_local[batch_off + i] = df_to_float(eps_i);
    d_free_frac[batch_off + i] = df_to_float(free_frac);
    d_df_docc[batch_off + i]   = df_to_float(df_docc);
    d_dE_df[batch_off + i]     = df_to_float(dE_df);
  } else if (i < p.n_atoms) {
    d_df_docc[batch_off + i] = 0.0f;
    d_dE_df[batch_off + i]   = 0.0f;
  }

  e_sp = df_simd_sum(e_sp);
  e_sn = df_simd_sum(e_sn);
  e_se = df_simd_sum(e_se);

  if (lane == 0u) {
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_SOLV_POLAR, e_sp);
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_SOLV_NONPOLAR, e_sn);
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_SOLV_ENTROPY, e_se);
  }
}

kernel void k_lens_solvation_frozen(
    device const float* d_r_star      [[buffer(0)]],
    device const float* d_eps_vdw     [[buffer(1)]],
    device const float* d_charge      [[buffer(2)]],
    device const float* d_born_radius [[buffer(3)]],
    device const float* d_lens_born_b [[buffer(4)]],
    device const int*   d_chain_id    [[buffer(5)]],
    device const float* d_free_frac   [[buffer(6)]],
    device atomic_uint* d_energies    [[buffer(7)]],
    device atomic_uint* d_nonfinite   [[buffer(8)]],
    constant EnergyLaunchParams& p    [[buffer(9)]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint2 tgid                        [[threadgroup_position_in_grid]]) {
  constexpr uint BLOCK_SIZE = 256u;
  constexpr uint NUM_WARPS  = BLOCK_SIZE / 32u;
  int i = int(tgid.x * BLOCK_SIZE + tid);
  int b = p.start_batch + int(tgid.y);
  ulong chain_mask = get_chain_mask(p.cfg);

  df64 e_sp = {0.0f, 0.0f};
  df64 e_sn = {0.0f, 0.0f};
  df64 e_se = {0.0f, 0.0f};

  if (i < p.n_atoms) {
    if (is_chain_active(d_chain_id[i], chain_mask)) {
      size_t idx = size_t(b) * size_t(p.stride) + size_t(i);
      df64 ri_d = df_make(d_r_star[i]);
      df64 shell_ri_d = df_add_f(ri_d, p.cfg.probe_radius);
      df64 shell_vol = df_mul(DF_FOUR_THIRDS_PI, df_mul(df_mul(shell_ri_d, shell_ri_d), shell_ri_d));
      df64 self_vol  = df_mul(DF_FOUR_THIRDS_PI, df_mul(df_mul(ri_d, ri_d), ri_d));
      df64 max_free_raw = df_sub(shell_vol, df_mul_f(self_vol, p.cfg.occlusion_scale));
      df64 max_free_vol = (max_free_raw.hi > 1e-6f) ? max_free_raw : df_make(1e-6f);

      float ff_f = clamp(d_free_frac[idx], 0.0f, 1.0f);
      df64 free_frac = df_make(ff_f);
      df64 cap = df_div(max_free_vol, df_make(p.cfg.water_volume));
      df64 np_scale = df_make(p.cfg.np_scale);

      float eps_in_f = fmax(p.cfg.eps_in, 1.0f);
      float eps_w_f  = fmax(p.cfg.eps_water, eps_in_f);
      df64 eps_in = df_make(eps_in_f);
      df64 eps_i  = df_add(eps_in, df_mul(df_sub_ff(eps_w_f, eps_in_f), free_frac));

      float a_born_f = fmax(d_born_radius[i], 0.8f);
      float kappa_f  = fmax(p.cfg.salt_kappa, 0.0f);
      float exp_kaf_f = (kappa_f > 0.0f) ? exp(-kappa_f * a_born_f * ff_f) : 1.0f;
      df64 inv_diff = df_sub(df_div(df_make(1.0f), eps_in), df_div(df_make(exp_kaf_f), eps_i));

      df64 qi = df_two_prod(p.cfg.charge_scale, d_charge[i]);
      df64 cs2 = df_two_prod(p.cfg.charge_scale, p.cfg.charge_scale);
      df64 born_b = df_mul_f(cs2, d_lens_born_b[i]);

      if (p.cfg.w_solv_polar != 0.0f && born_b.hi > 0.0f) {
        df64 pre = df_mul_f(df_mul(DF_K_COULOMB, born_b), -0.5f * p.cfg.w_solv_polar);
        e_sp = df_mul(pre, inv_diff);
      }
      if (p.cfg.w_solv_nonpolar != 0.0f && p.cfg.np_scale != 0.0f) {
        float evdw_i = d_eps_vdw[i];
        df64 npc = (evdw_i > 0.0f && p.cfg.water_eps > 0.0f)
                       ? df_sqrt(df_two_prod(evdw_i, p.cfg.water_eps))
                       : df64{0.0f, 0.0f};
        e_sn = df_mul(df_mul_f(np_scale, -p.cfg.w_solv_nonpolar), df_mul(df_mul(npc, cap), free_frac));
      }
      if (p.cfg.w_solv_entropy != 0.0f && p.cfg.np_scale != 0.0f) {
        float phi_apolar_f = 1.0f;
        if (p.cfg.apolar_q0 > 0.0f) {
          float q_norm = df_to_float(qi) / p.cfg.apolar_q0;
          phi_apolar_f = exp(-q_norm * q_norm);
        }
        df64 ktln2 = df_mul(df_mul_f(DF_K_BOLTZMANN, p.cfg.temperature), DF_LN2);
        e_se = df_mul(df_mul_f(np_scale, p.cfg.w_solv_entropy),
                      df_mul(df_mul_f(ktln2, phi_apolar_f), df_mul(cap, free_frac)));
      }
    }
  }

  threadgroup df64 smem[NUM_WARPS];
  e_sp = df_tg_sum(e_sp, smem, tid, NUM_WARPS);
  e_sn = df_tg_sum(e_sn, smem, tid, NUM_WARPS);
  e_se = df_tg_sum(e_se, smem, tid, NUM_WARPS);

  if (tid == 0u) {
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_SOLV_POLAR, e_sp);
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_SOLV_NONPOLAR, e_sn);
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_SOLV_ENTROPY, e_se);
  }
}

// ============================================================================
// 2B. Continuum-Lens Nonbonded (VDW + Cavity-Screened Local Dielectric Coulomb)
// ============================================================================

struct NonbondedTileSmem {
  float   sj_x[32];
  float   sj_y[32];
  float   sj_z[32];
  float   sj_r[32];
  float   sj_seps[32];
  float   sj_q[32];
  float   sj_f[32];
  uint8_t sj_act[32];
};

inline void lens_nonbonded_impl(
    bool COMPUTE_FORCES,
    device const float*   d_x,
    device const float*   d_y,
    device const float*   d_z,
    device const float*   d_r_star,
    device const float*   d_sqrt_eps_vdw,
    device const float*   d_charge,
    device const int*     d_chain_id,
    device const uint8_t* d_is_hydrogen,
    device const float*   d_free_frac,
    device const float*   d_df_docc,
    device const int*     d_excl_offset,
    device const int*     d_excl_partner,
    device const uint8_t* d_excl_type,
    device const float*   d_tile_bmin,
    device const float*   d_tile_bmax,
    device float*         d_fx,
    device float*         d_fy,
    device float*         d_fz,
    device float*         d_dE_docc,
    device atomic_uint*   d_energies,
    device atomic_uint*   d_nonfinite,
    device atomic_int*    d_clashes,
    constant EnergyLaunchParams& p,
    threadgroup NonbondedTileSmem& sm,
    uint  lane,
    uint2 tgid) {
  int tile_i = int(tgid.x);
  int b      = p.start_batch + int(tgid.y);
  ulong chain_mask = get_chain_mask(p.cfg);

  size_t tile_base = size_t(b) * size_t(p.num_tiles);
  size_t ti3 = (tile_base + size_t(tile_i)) * 3;
  float ai_minx = d_tile_bmin[ti3 + 0];
  float ai_maxx = d_tile_bmax[ti3 + 0];
  if (ai_minx > ai_maxx) return;

  float ai_miny = d_tile_bmin[ti3 + 1];
  float ai_minz = d_tile_bmin[ti3 + 2];
  float ai_maxy = d_tile_bmax[ti3 + 1];
  float ai_maxz = d_tile_bmax[ti3 + 2];

  int i = tile_i * 32 + int(lane);
  size_t batch_off = size_t(b) * size_t(p.stride);

  bool active_i = false;
  bool is_heavy_i = false;
  float xi = 0.0f, yi = 0.0f, zi = 0.0f;
  float ri = 0.0f, sepsi = 0.0f, qi = 0.0f, fi = 0.0f;
  int excl_beg = 0, excl_end = 0;
  int excl_min = 0, excl_max = -1;

  if (i < p.n_atoms) {
    if (is_chain_active(d_chain_id[i], chain_mask)) {
      active_i = true;
      is_heavy_i = (d_is_hydrogen[i] == 0);
      xi = d_x[batch_off + i];
      yi = d_y[batch_off + i];
      zi = d_z[batch_off + i];
      ri = d_r_star[i];
      sepsi = d_sqrt_eps_vdw[i];
      qi = p.cfg.charge_scale * d_charge[i];
      fi = d_free_frac[batch_off + i];
      excl_beg = d_excl_offset[i];
      excl_end = d_excl_offset[i + 1];
      if (excl_beg < excl_end) {
        excl_min = d_excl_partner[excl_beg];
        excl_max = d_excl_partner[excl_end - 1];
      }
    }
  }

  float cutoff       = p.cfg.cutoff;
  float cutoff_sq    = cutoff * cutoff;
  float switch_on    = p.cfg.switch_on;
  float switch_on_sq = switch_on * switch_on;
  bool  use_switch   = (cutoff > switch_on);
  float inv_sw_span  = use_switch ? (1.0f / (cutoff_sq - switch_on_sq)) : 0.0f;
  float min_sep      = fmax(p.cfg.min_sep, 1e-7f);
  float inv_min_sep  = 1.0f / min_sep;

  float eps_in = fmax(p.cfg.eps_in, 1.0f);
  float eps_w  = fmax(p.cfg.eps_water, eps_in);
  float deps   = eps_w - eps_in;
  float kappa  = fmax(p.cfg.salt_kappa, 0.0f);
  float lam    = fmax(p.cfg.cavity_lambda, 0.0f);

  df64 acc_vdw_atr   = {0.0f, 0.0f};
  df64 acc_vdw_rep   = {0.0f, 0.0f};
  df64 acc_elec      = {0.0f, 0.0f};
  df64 acc_dEelec_df = {0.0f, 0.0f};
  df64 acc_fx        = {0.0f, 0.0f};
  df64 acc_fy        = {0.0f, 0.0f};
  df64 acc_fz        = {0.0f, 0.0f};
  int  acc_clashes   = 0;

  float pair_weight = COMPUTE_FORCES ? 0.5f : 1.0f;

  for (int tile_j = (COMPUTE_FORCES ? 0 : tile_i); tile_j < p.num_tiles; ++tile_j) {
    size_t tj3 = (tile_base + size_t(tile_j)) * 3;
    float bj_minx = d_tile_bmin[tj3 + 0];
    float bj_maxx = d_tile_bmax[tj3 + 0];
    if (bj_minx > bj_maxx) continue;

    float bj_miny = d_tile_bmin[tj3 + 1];
    float bj_minz = d_tile_bmin[tj3 + 2];
    float bj_maxy = d_tile_bmax[tj3 + 1];
    float bj_maxz = d_tile_bmax[tj3 + 2];

    if (box_box_dist_sq(ai_minx, ai_miny, ai_minz, ai_maxx, ai_maxy, ai_maxz,
                        bj_minx, bj_miny, bj_minz, bj_maxx, bj_maxy, bj_maxz) >= cutoff_sq) {
      continue;
    }

    int j_load = tile_j * 32 + int(lane);
    bool act_j = false;
    if (j_load < p.n_atoms) {
      act_j = is_chain_active(d_chain_id[j_load], chain_mask);
    }
    // 0 = inactive, 1 = active heavy atom, 2 = active hydrogen
    sm.sj_act[lane] = act_j ? (d_is_hydrogen[j_load] == 0 ? 1 : 2) : 0;
    if (act_j) {
      sm.sj_x[lane]    = d_x[batch_off + j_load];
      sm.sj_y[lane]    = d_y[batch_off + j_load];
      sm.sj_z[lane]    = d_z[batch_off + j_load];
      sm.sj_r[lane]    = d_r_star[j_load];
      sm.sj_seps[lane] = d_sqrt_eps_vdw[j_load];
      sm.sj_q[lane]    = p.cfg.charge_scale * d_charge[j_load];
      sm.sj_f[lane]    = d_free_frac[batch_off + j_load];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active_i) {
      int j_base = tile_j * 32;
      bool tile_has_excl = (excl_beg < excl_end) && !(j_base + 31 < excl_min || j_base > excl_max);
      int k_start = (!COMPUTE_FORCES && tile_j == tile_i) ? (int(lane) + 1) : 0;

      for (int k = k_start; k < 32; ++k) {
        if (!sm.sj_act[k]) continue;
        int j = j_base + k;
        if (COMPUTE_FORCES && j == i) continue;

        float dx = xi - sm.sj_x[k];
        float dy = yi - sm.sj_y[k];
        float dz = zi - sm.sj_z[k];
        float d2 = dx * dx + dy * dy + dz * dz;
        if (!(d2 < cutoff_sq)) continue;

        uint8_t excl = EXCL_NONE;
        if (tile_has_excl && j >= excl_min && j <= excl_max) {
          excl = lookup_exclusion(j, excl_beg, excl_end, d_excl_partner, d_excl_type);
          if (excl == EXCL_12_13) continue;
        }

        float inv_r = (d2 > 1e-14f) ? rsqrt(d2) : 0.0f;
        float r = d2 * inv_r;
        float r_sum = p.cfg.vdw_r_scale * (ri + sm.sj_r[k]);

        if (excl == EXCL_NONE && j > i && is_heavy_i && sm.sj_act[k] == 1 &&
            r < p.cfg.clash_tolerance * r_sum) {
          ++acc_clashes;
        }

        float scale_vdw  = (excl == EXCL_14) ? p.cfg.vdw_14_scale : 1.0f;
        float scale_elec = (excl == EXCL_14) ? p.cfg.elec_14_scale : 1.0f;

        float sw = 1.0f;
        float dsw_dr = 0.0f;
        if (use_switch && d2 > switch_on_sq) {
          float u = (cutoff_sq - d2) * inv_sw_span;
          sw = u * u * (3.0f - 2.0f * u);
          if (COMPUTE_FORCES) {
            dsw_dr = -12.0f * r * u * (1.0f - u) * inv_sw_span;
          }
        }

        float e_atr = 0.0f;
        float e_rep = 0.0f;
        float de_vdw_dr = 0.0f;
        float eps_ij = scale_vdw * (sepsi * sm.sj_seps[k]);
        eval_vdw_split(COMPUTE_FORCES, r, inv_r, r_sum, eps_ij, sw, dsw_dr,
                       p.cfg, min_sep, inv_min_sep, e_atr, e_rep, de_vdw_dr);

        float u_elec = 0.0f;
        float du_elec_dr = 0.0f;
        df64  dE_dfi_pair = {0.0f, 0.0f};
        float qq = qi * sm.sj_q[k];
        if (p.cfg.w_elec != 0.0f && scale_elec != 0.0f && qq != 0.0f) {
          bool  clamped     = (r < min_sep);
          float r_eff       = clamped ? min_sep : r;
          float inv_re      = clamped ? inv_min_sep : inv_r;
          float fbar        = 0.5f * (fi + sm.sj_f[k]);
          float x           = lam * r_eff;
          float exp_mx      = (lam > 0.0f) ? exp(-x) : 1.0f;
          float phi         = exp_mx * (1.0f + x + 0.5f * x * x);
          float one_m_fbar  = 1.0f - fbar;
          float F_ij        = 1.0f - one_m_fbar * phi;
          float eps_eff     = eps_in + deps * F_ij;
          float inv_eps_eff = 1.0f / eps_eff;
          float exp_kFr     = (kappa > 0.0f) ? exp(-kappa * F_ij * r_eff) : 1.0f;
          u_elec = p.cfg.w_elec * scale_elec * K_COULOMB_F * qq * inv_eps_eff * inv_re * exp_kFr;

          if (COMPUTE_FORCES) {
            float dlogu_dF = -(deps * inv_eps_eff + kappa * r_eff);
            if (!clamped) {
              float dF_dr = 0.5f * one_m_fbar * lam * x * x * exp_mx;
              du_elec_dr = u_elec * (-inv_re - kappa * F_ij + dlogu_dF * dF_dr);
            }
            dE_dfi_pair = df_mul_f(df_two_prod(0.5f * phi * dlogu_dF, u_elec), sw);
          }
        }

        acc_vdw_atr = df_add_f(acc_vdw_atr, pair_weight * e_atr);
        acc_vdw_rep = df_add_f(acc_vdw_rep, pair_weight * e_rep);
        acc_elec    = df_add(acc_elec, df_mul_f(df_two_prod(u_elec, sw), pair_weight));

        if (COMPUTE_FORCES) {
          acc_dEelec_df = df_add(acc_dEelec_df, dE_dfi_pair);
          if (r > 1e-7f) {
            float de_elec_dr = du_elec_dr * sw + u_elec * dsw_dr;
            df64  f_over_r   = df_two_prod(-(de_vdw_dr + de_elec_dr), inv_r);
            acc_fx = df_add(acc_fx, df_mul_f(f_over_r, dx));
            acc_fy = df_add(acc_fy, df_mul_f(f_over_r, dy));
            acc_fz = df_add(acc_fz, df_mul_f(f_over_r, dz));
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (COMPUTE_FORCES) {
    if (active_i) {
      d_fx[batch_off + i] += df_to_float(acc_fx);
      d_fy[batch_off + i] += df_to_float(acc_fy);
      d_fz[batch_off + i] += df_to_float(acc_fz);
      df64 dE_df_total = df_add_f(acc_dEelec_df, d_dE_docc[batch_off + i]);
      d_dE_docc[batch_off + i] = df_to_float(df_mul_f(dE_df_total, d_df_docc[batch_off + i]));
    } else if (i < p.n_atoms) {
      d_dE_docc[batch_off + i] = 0.0f;
    }
  }

  acc_vdw_atr = df_simd_sum(acc_vdw_atr);
  acc_vdw_rep = df_simd_sum(acc_vdw_rep);
  df64 acc_vdw = df_add(acc_vdw_atr, acc_vdw_rep);
  acc_elec    = df_simd_sum(acc_elec);
  acc_clashes = simd_sum(acc_clashes);

  if (lane == 0u) {
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_VDW, acc_vdw);
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_VDW_ATR, acc_vdw_atr);
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_VDW_REP, acc_vdw_rep);
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_ELEC, acc_elec);
    if (acc_clashes != 0) {
      atomic_fetch_add_explicit(&d_clashes[b], acc_clashes, memory_order_relaxed);
    }
  }
}

kernel void k_lens_nonbonded_noforce(
    device const float*   d_x            [[buffer(0)]],
    device const float*   d_y            [[buffer(1)]],
    device const float*   d_z            [[buffer(2)]],
    device const float*   d_r_star       [[buffer(3)]],
    device const float*   d_sqrt_eps_vdw [[buffer(4)]],
    device const float*   d_charge       [[buffer(5)]],
    device const int*     d_chain_id     [[buffer(6)]],
    device const float*   d_free_frac    [[buffer(7)]],
    device const float*   d_df_docc      [[buffer(8)]],
    device const int*     d_excl_offset  [[buffer(9)]],
    device const int*     d_excl_partner [[buffer(10)]],
    device const uint8_t* d_excl_type    [[buffer(11)]],
    device const float*   d_tile_bmin    [[buffer(12)]],
    device const float*   d_tile_bmax    [[buffer(13)]],
    device float*         d_fx           [[buffer(14)]],
    device float*         d_fy           [[buffer(15)]],
    device float*         d_fz           [[buffer(16)]],
    device float*         d_dE_docc      [[buffer(17)]],
    device atomic_uint*   d_energies     [[buffer(18)]],
    device atomic_uint*   d_nonfinite    [[buffer(19)]],
    device atomic_int*    d_clashes      [[buffer(20)]],
    constant EnergyLaunchParams& p       [[buffer(21)]],
    device const uint8_t* d_is_hydrogen  [[buffer(22)]],
    uint  lane                           [[thread_index_in_threadgroup]],
    uint2 tgid                           [[threadgroup_position_in_grid]]) {
  threadgroup NonbondedTileSmem sm;
  lens_nonbonded_impl(false, d_x, d_y, d_z, d_r_star, d_sqrt_eps_vdw, d_charge, d_chain_id,
                      d_is_hydrogen, d_free_frac, d_df_docc, d_excl_offset, d_excl_partner,
                      d_excl_type, d_tile_bmin, d_tile_bmax, d_fx, d_fy, d_fz, d_dE_docc,
                      d_energies, d_nonfinite, d_clashes, p, sm, lane, tgid);
}

kernel void k_lens_nonbonded_force(
    device const float*   d_x            [[buffer(0)]],
    device const float*   d_y            [[buffer(1)]],
    device const float*   d_z            [[buffer(2)]],
    device const float*   d_r_star       [[buffer(3)]],
    device const float*   d_sqrt_eps_vdw [[buffer(4)]],
    device const float*   d_charge       [[buffer(5)]],
    device const int*     d_chain_id     [[buffer(6)]],
    device const float*   d_free_frac    [[buffer(7)]],
    device const float*   d_df_docc      [[buffer(8)]],
    device const int*     d_excl_offset  [[buffer(9)]],
    device const int*     d_excl_partner [[buffer(10)]],
    device const uint8_t* d_excl_type    [[buffer(11)]],
    device const float*   d_tile_bmin    [[buffer(12)]],
    device const float*   d_tile_bmax    [[buffer(13)]],
    device float*         d_fx           [[buffer(14)]],
    device float*         d_fy           [[buffer(15)]],
    device float*         d_fz           [[buffer(16)]],
    device float*         d_dE_docc      [[buffer(17)]],
    device atomic_uint*   d_energies     [[buffer(18)]],
    device atomic_uint*   d_nonfinite    [[buffer(19)]],
    device atomic_int*    d_clashes      [[buffer(20)]],
    constant EnergyLaunchParams& p       [[buffer(21)]],
    device const uint8_t* d_is_hydrogen  [[buffer(22)]],
    uint  lane                           [[thread_index_in_threadgroup]],
    uint2 tgid                           [[threadgroup_position_in_grid]]) {
  threadgroup NonbondedTileSmem sm;
  lens_nonbonded_impl(true, d_x, d_y, d_z, d_r_star, d_sqrt_eps_vdw, d_charge, d_chain_id,
                      d_is_hydrogen, d_free_frac, d_df_docc, d_excl_offset, d_excl_partner,
                      d_excl_type, d_tile_bmin, d_tile_bmax, d_fx, d_fy, d_fz, d_dE_docc,
                      d_energies, d_nonfinite, d_clashes, p, sm, lane, tgid);
}

// ============================================================================
// 2C. Exact Analytical Lens-Derivative Chain-Rule Forces
// ============================================================================

kernel void k_lens_forces(
    device const float* d_x         [[buffer(0)]],
    device const float* d_y         [[buffer(1)]],
    device const float* d_z         [[buffer(2)]],
    device const float* d_r_star    [[buffer(3)]],
    device const int*   d_chain_id  [[buffer(4)]],
    device const float* d_dE_docc   [[buffer(5)]],
    device const float* d_tile_bmin [[buffer(6)]],
    device const float* d_tile_bmax [[buffer(7)]],
    device float*       d_fx        [[buffer(8)]],
    device float*       d_fy        [[buffer(9)]],
    device float*       d_fz        [[buffer(10)]],
    constant EnergyLaunchParams& p  [[buffer(11)]],
    uint  lane                      [[thread_index_in_threadgroup]],
    uint2 tgid                      [[threadgroup_position_in_grid]]) {
  int tile_i = int(tgid.x);
  int b      = p.start_batch + int(tgid.y);
  ulong chain_mask = get_chain_mask(p.cfg);

  size_t tile_base = size_t(b) * size_t(p.num_tiles);
  size_t ti3 = (tile_base + size_t(tile_i)) * 3;
  float ai_minx = d_tile_bmin[ti3 + 0];
  float ai_maxx = d_tile_bmax[ti3 + 0];
  if (ai_minx > ai_maxx) return;

  float ai_miny = d_tile_bmin[ti3 + 1];
  float ai_minz = d_tile_bmin[ti3 + 2];
  float ai_maxy = d_tile_bmax[ti3 + 1];
  float ai_maxz = d_tile_bmax[ti3 + 2];

  int i = tile_i * 32 + int(lane);
  size_t batch_off = size_t(b) * size_t(p.stride);

  bool active_i = false;
  float xi = 0.0f, yi = 0.0f, zi = 0.0f;
  float ri = 0.0f, shell_ri = 0.0f, gi = 0.0f;

  if (i < p.n_atoms) {
    if (is_chain_active(d_chain_id[i], chain_mask)) {
      active_i = true;
      xi = d_x[batch_off + i];
      yi = d_y[batch_off + i];
      zi = d_z[batch_off + i];
      ri = d_r_star[i];
      shell_ri = ri + p.cfg.probe_radius;
      gi = d_dE_docc[batch_off + i];
    }
  }

  float max_cut    = 2.0f * p.max_r_star + p.cfg.probe_radius;
  float max_cut_sq = max_cut * max_cut;

  threadgroup float   sj_x[32];
  threadgroup float   sj_y[32];
  threadgroup float   sj_z[32];
  threadgroup float   sj_r[32];
  threadgroup float   sj_g[32];
  threadgroup uint8_t sj_act[32];

  float acc_fx = 0.0f;
  float acc_fy = 0.0f;
  float acc_fz = 0.0f;

  for (int tile_j = 0; tile_j < p.num_tiles; ++tile_j) {
    size_t tj3 = (tile_base + size_t(tile_j)) * 3;
    float bj_minx = d_tile_bmin[tj3 + 0];
    float bj_maxx = d_tile_bmax[tj3 + 0];
    if (bj_minx > bj_maxx) continue;

    float bj_miny = d_tile_bmin[tj3 + 1];
    float bj_minz = d_tile_bmin[tj3 + 2];
    float bj_maxy = d_tile_bmax[tj3 + 1];
    float bj_maxz = d_tile_bmax[tj3 + 2];

    if (box_box_dist_sq(ai_minx, ai_miny, ai_minz, ai_maxx, ai_maxy, ai_maxz,
                        bj_minx, bj_miny, bj_minz, bj_maxx, bj_maxy, bj_maxz) >= max_cut_sq) {
      continue;
    }

    int j_load = tile_j * 32 + int(lane);
    bool act_j = false;
    if (j_load < p.n_atoms) {
      act_j = is_chain_active(d_chain_id[j_load], chain_mask);
    }
    sj_act[lane] = act_j ? 1 : 0;
    if (act_j) {
      sj_x[lane] = d_x[batch_off + j_load];
      sj_y[lane] = d_y[batch_off + j_load];
      sj_z[lane] = d_z[batch_off + j_load];
      sj_r[lane] = d_r_star[j_load];
      sj_g[lane] = d_dE_docc[batch_off + j_load];
    } else {
      sj_x[lane] = 0.0f;
      sj_y[lane] = 0.0f;
      sj_z[lane] = 0.0f;
      sj_r[lane] = 0.0f;
      sj_g[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active_i) {
      int j_base = tile_j * 32;
      float probe_f = p.cfg.probe_radius;
      for (int k = 0; k < 32; ++k) {
        if (!sj_act[k]) continue;
        int j = j_base + k;
        if (j == i) continue;

        float dx = xi - sj_x[k];
        float dy = yi - sj_y[k];
        float dz = zi - sj_z[k];
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= max_cut_sq || d2 < 1e-12f) continue;

        float rj = sj_r[k];
        float gj = sj_g[k];
        if (gi == 0.0f && gj == 0.0f) continue;

        float inv_d = rsqrt(d2);
        float d = d2 * inv_d;
        float dE_dd = 0.0f;
        if (gi != 0.0f && rj > 0.0f) {
          dE_dd += gi * lens_volume_deriv_f(d, shell_ri, rj);
        }
        if (gj != 0.0f && ri > 0.0f) {
          dE_dd += gj * lens_volume_deriv_f(d, rj + probe_f, ri);
        }
        if (dE_dd != 0.0f) {
          float f_over_r = -dE_dd * inv_d;
          acc_fx += f_over_r * dx;
          acc_fy += f_over_r * dy;
          acc_fz += f_over_r * dz;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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

kernel void k_bonds(
    device const float*    d_x         [[buffer(0)]],
    device const float*    d_y         [[buffer(1)]],
    device const float*    d_z         [[buffer(2)]],
    device const int*      d_chain_id  [[buffer(3)]],
    device const BondTerm* d_bonds     [[buffer(4)]],
    device atomic_float*   d_fx        [[buffer(5)]],
    device atomic_float*   d_fy        [[buffer(6)]],
    device atomic_float*   d_fz        [[buffer(7)]],
    device atomic_uint*    d_energies  [[buffer(8)]],
    device atomic_uint*    d_nonfinite [[buffer(9)]],
    constant EnergyLaunchParams& p     [[buffer(10)]],
    uint  tid                          [[thread_index_in_threadgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]]) {
  constexpr uint BLOCK_SIZE = 128u;
  constexpr uint NUM_WARPS  = BLOCK_SIZE / 32u;
  int idx = int(tgid.x * BLOCK_SIZE + tid);
  int b   = p.start_batch + int(tgid.y);
  ulong chain_mask = get_chain_mask(p.cfg);

  df64 e_local = {0.0f, 0.0f};

  if (idx < p.n_items) {
    BondTerm bt = d_bonds[idx];
    if (is_chain_active(d_chain_id[bt.i], chain_mask) &&
        is_chain_active(d_chain_id[bt.j], chain_mask)) {
      size_t off = size_t(b) * size_t(p.stride);
      df64 dx = df_sub_ff(d_x[off + bt.i], d_x[off + bt.j]);
      df64 dy = df_sub_ff(d_y[off + bt.i], d_y[off + bt.j]);
      df64 dz = df_sub_ff(d_z[off + bt.i], d_z[off + bt.j]);
      df64 r2 = df_add(df_add(df_mul(dx, dx), df_mul(dy, dy)), df_mul(dz, dz));
      df64 r  = df_sqrt(r2);
      df64 dr = df_sub(r, df_make(bt.r0));
      df64 wk = df_two_prod(p.weight, bt.k);
      e_local = df_mul(wk, df_mul(dr, dr));

      if (p.compute_forces != 0 && r.hi > 1e-8f) {
        df64 coef = df_div(df_mul_f(df_mul(wk, dr), -2.0f), r);
        float fx = df_to_float(df_mul(coef, dx));
        float fy = df_to_float(df_mul(coef, dy));
        float fz = df_to_float(df_mul(coef, dz));
        atomic_fetch_add_explicit(&d_fx[off + bt.i],  fx, memory_order_relaxed);
        atomic_fetch_add_explicit(&d_fy[off + bt.i],  fy, memory_order_relaxed);
        atomic_fetch_add_explicit(&d_fz[off + bt.i],  fz, memory_order_relaxed);
        atomic_fetch_add_explicit(&d_fx[off + bt.j], -fx, memory_order_relaxed);
        atomic_fetch_add_explicit(&d_fy[off + bt.j], -fy, memory_order_relaxed);
        atomic_fetch_add_explicit(&d_fz[off + bt.j], -fz, memory_order_relaxed);
      }
    }
  }

  threadgroup df64 smem[NUM_WARPS];
  df64 block_e = df_tg_sum(e_local, smem, tid, NUM_WARPS);
  if (tid == 0u) {
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_BOND, block_e);
  }
}

// ============================================================================
// 5. Angle Bend Kernel
// ============================================================================

kernel void k_angles(
    device const float*     d_x         [[buffer(0)]],
    device const float*     d_y         [[buffer(1)]],
    device const float*     d_z         [[buffer(2)]],
    device const int*       d_chain_id  [[buffer(3)]],
    device const AngleTerm* d_angles    [[buffer(4)]],
    device atomic_float*    d_fx        [[buffer(5)]],
    device atomic_float*    d_fy        [[buffer(6)]],
    device atomic_float*    d_fz        [[buffer(7)]],
    device atomic_uint*     d_energies  [[buffer(8)]],
    device atomic_uint*     d_nonfinite [[buffer(9)]],
    constant EnergyLaunchParams& p      [[buffer(10)]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint2 tgid                          [[threadgroup_position_in_grid]]) {
  constexpr uint BLOCK_SIZE = 128u;
  constexpr uint NUM_WARPS  = BLOCK_SIZE / 32u;
  int idx = int(tgid.x * BLOCK_SIZE + tid);
  int b   = p.start_batch + int(tgid.y);
  ulong chain_mask = get_chain_mask(p.cfg);

  df64 e_local = {0.0f, 0.0f};

  if (idx < p.n_items) {
    AngleTerm at = d_angles[idx];
    if (is_chain_active(d_chain_id[at.i], chain_mask) &&
        is_chain_active(d_chain_id[at.j], chain_mask) &&
        is_chain_active(d_chain_id[at.k], chain_mask)) {
      size_t off = size_t(b) * size_t(p.stride);
      float xj = d_x[off + at.j];
      float yj = d_y[off + at.j];
      float zj = d_z[off + at.j];

      df64 ux = df_sub_ff(d_x[off + at.i], xj);
      df64 uy = df_sub_ff(d_y[off + at.i], yj);
      df64 uz = df_sub_ff(d_z[off + at.i], zj);

      df64 vx = df_sub_ff(d_x[off + at.k], xj);
      df64 vy = df_sub_ff(d_y[off + at.k], yj);
      df64 vz = df_sub_ff(d_z[off + at.k], zj);

      df64 ru = df_sqrt(df_add(df_add(df_mul(ux, ux), df_mul(uy, uy)), df_mul(uz, uz)));
      df64 rv = df_sqrt(df_add(df_add(df_mul(vx, vx), df_mul(vy, vy)), df_mul(vz, vz)));

      if (ru.hi > 1e-8f && rv.hi > 1e-8f) {
        df64 inv_ru = df_div(df_make(1.0f), ru);
        df64 inv_rv = df_div(df_make(1.0f), rv);
        df64 uhx = df_mul(ux, inv_ru), uhy = df_mul(uy, inv_ru), uhz = df_mul(uz, inv_ru);
        df64 vhx = df_mul(vx, inv_rv), vhy = df_mul(vy, inv_rv), vhz = df_mul(vz, inv_rv);

        df64 cos_t = df_add(df_add(df_mul(uhx, vhx), df_mul(uhy, vhy)), df_mul(uhz, vhz));
        if (cos_t.hi >  0.999999f) cos_t = df_make( 0.999999f);
        if (cos_t.hi < -0.999999f) cos_t = df_make(-0.999999f);

        float cos_f = df_to_float(cos_t);
        // 1-step Taylor correction on acos(cos_t.hi + cos_t.lo):
        // acos(c + dc) ~= acos(c) - dc / sqrt(1 - c^2)
        float sin_f = fmax(sqrt(fmax(1.0f - cos_f * cos_f, 0.0f)), 1e-6f);
        float c_hi = cos_t.hi;
        float theta_hi = acos(clamp(c_hi, -0.999999f, 0.999999f));
        df64 theta = df_quick_two_sum(theta_hi, -cos_t.lo / sin_f);

        df64 dtheta = df_sub(theta, df_make(at.theta0));
        df64 wk = df_two_prod(p.weight, at.k_theta);
        e_local = df_mul(wk, df_mul(dtheta, dtheta));

        if (p.compute_forces != 0) {
          df64 one_m_c2 = df_sub(df_make(1.0f), df_mul(cos_t, cos_t));
          df64 sin_t = (one_m_c2.hi > 1e-12f) ? df_sqrt(one_m_c2) : df_make(1e-6f);
          if (sin_t.hi < 1e-6f) sin_t = df_make(1e-6f);
          df64 dedt_over_sin = df_div(df_mul_f(df_mul(wk, dtheta), 2.0f), sin_t);

          df64 ci = df_mul(dedt_over_sin, inv_ru);
          df64 ck = df_mul(dedt_over_sin, inv_rv);

          df64 fix = df_mul(ci, df_sub(vhx, df_mul(cos_t, uhx)));
          df64 fiy = df_mul(ci, df_sub(vhy, df_mul(cos_t, uhy)));
          df64 fiz = df_mul(ci, df_sub(vhz, df_mul(cos_t, uhz)));

          df64 fkx = df_mul(ck, df_sub(uhx, df_mul(cos_t, vhx)));
          df64 fky = df_mul(ck, df_sub(uhy, df_mul(cos_t, vhy)));
          df64 fkz = df_mul(ck, df_sub(uhz, df_mul(cos_t, vhz)));

          df64 fjx = df_add(fix, fkx); fjx = {-fjx.hi, -fjx.lo};
          df64 fjy = df_add(fiy, fky); fjy = {-fjy.hi, -fjy.lo};
          df64 fjz = df_add(fiz, fkz); fjz = {-fjz.hi, -fjz.lo};

          atomic_fetch_add_explicit(&d_fx[off + at.i], df_to_float(fix), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fy[off + at.i], df_to_float(fiy), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fz[off + at.i], df_to_float(fiz), memory_order_relaxed);

          atomic_fetch_add_explicit(&d_fx[off + at.j], df_to_float(fjx), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fy[off + at.j], df_to_float(fjy), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fz[off + at.j], df_to_float(fjz), memory_order_relaxed);

          atomic_fetch_add_explicit(&d_fx[off + at.k], df_to_float(fkx), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fy[off + at.k], df_to_float(fky), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fz[off + at.k], df_to_float(fkz), memory_order_relaxed);
        }
      }
    }
  }

  threadgroup df64 smem[NUM_WARPS];
  df64 block_e = df_tg_sum(e_local, smem, tid, NUM_WARPS);
  if (tid == 0u) {
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_ANGLE, block_e);
  }
}

// ============================================================================
// 6. Proper Dihedrals & Impropers (Exact Blondel-Karplus Forces)
// ============================================================================

kernel void k_torsions(
    device const float*       d_x         [[buffer(0)]],
    device const float*       d_y         [[buffer(1)]],
    device const float*       d_z         [[buffer(2)]],
    device const int*         d_chain_id  [[buffer(3)]],
    device const TorsionTerm* d_terms     [[buffer(4)]],
    device atomic_float*      d_fx        [[buffer(5)]],
    device atomic_float*      d_fy        [[buffer(6)]],
    device atomic_float*      d_fz        [[buffer(7)]],
    device atomic_uint*       d_energies  [[buffer(8)]],
    device atomic_uint*       d_nonfinite [[buffer(9)]],
    constant EnergyLaunchParams& p        [[buffer(10)]],
    uint  tid                             [[thread_index_in_threadgroup]],
    uint2 tgid                            [[threadgroup_position_in_grid]]) {
  constexpr uint BLOCK_SIZE = 128u;
  constexpr uint NUM_WARPS  = BLOCK_SIZE / 32u;
  int idx = int(tgid.x * BLOCK_SIZE + tid);
  int b   = p.start_batch + int(tgid.y);
  ulong chain_mask = get_chain_mask(p.cfg);

  df64 e_local = {0.0f, 0.0f};

  if (idx < p.n_items) {
    TorsionTerm tt = d_terms[idx];
    if (is_chain_active(d_chain_id[tt.i], chain_mask) &&
        is_chain_active(d_chain_id[tt.j], chain_mask) &&
        is_chain_active(d_chain_id[tt.k], chain_mask) &&
        is_chain_active(d_chain_id[tt.l], chain_mask)) {
      size_t off = size_t(b) * size_t(p.stride);
      float xi = d_x[off + tt.i], yi = d_y[off + tt.i], zi = d_z[off + tt.i];
      float xj = d_x[off + tt.j], yj = d_y[off + tt.j], zj = d_z[off + tt.j];
      float xk = d_x[off + tt.k], yk = d_y[off + tt.k], zk = d_z[off + tt.k];
      float xl = d_x[off + tt.l], yl = d_y[off + tt.l], zl = d_z[off + tt.l];

      df64 Fx = df_sub_ff(xi, xj), Fy = df_sub_ff(yi, yj), Fz = df_sub_ff(zi, zj);
      df64 Gx = df_sub_ff(xj, xk), Gy = df_sub_ff(yj, yk), Gz = df_sub_ff(zj, zk);
      df64 Hx = df_sub_ff(xl, xk), Hy = df_sub_ff(yl, yk), Hz = df_sub_ff(zl, zk);

      df64 Ax = df_sub(df_mul(Fy, Gz), df_mul(Fz, Gy));
      df64 Ay = df_sub(df_mul(Fz, Gx), df_mul(Fx, Gz));
      df64 Az = df_sub(df_mul(Fx, Gy), df_mul(Fy, Gx));

      df64 Bx = df_sub(df_mul(Hy, Gz), df_mul(Hz, Gy));
      df64 By = df_sub(df_mul(Hz, Gx), df_mul(Hx, Gz));
      df64 Bz = df_sub(df_mul(Hx, Gy), df_mul(Hy, Gx));

      df64 A2 = df_add(df_add(df_mul(Ax, Ax), df_mul(Ay, Ay)), df_mul(Az, Az));
      df64 B2 = df_add(df_add(df_mul(Bx, Bx), df_mul(By, By)), df_mul(Bz, Bz));
      df64 G2 = df_add(df_add(df_mul(Gx, Gx), df_mul(Gy, Gy)), df_mul(Gz, Gz));

      if (G2.hi > 1e-16f && A2.hi > 1e-16f && B2.hi > 1e-16f) {
        df64 G = df_sqrt(G2);
        df64 BAx = df_sub(df_mul(By, Az), df_mul(Bz, Ay));
        df64 BAy = df_sub(df_mul(Bz, Ax), df_mul(Bx, Az));
        df64 BAz = df_sub(df_mul(Bx, Ay), df_mul(By, Ax));

        df64 sy = df_div(df_add(df_add(df_mul(BAx, Gx), df_mul(BAy, Gy)), df_mul(BAz, Gz)), G);
        df64 sx = df_add(df_add(df_mul(Ax, Bx), df_mul(Ay, By)), df_mul(Az, Bz));

        float phi = atan2(df_to_float(sy), df_to_float(sx));
        df64 wv = df_two_prod(p.weight, tt.vn_div);
        float arg = tt.period * phi - tt.phase;
        float c_arg, s_arg;
        s_arg = sincos(arg, c_arg);
        e_local = df_mul_f(wv, 1.0f + c_arg);

        if (p.compute_forces != 0) {
          df64 neg_dedphi = df_mul_f(df_mul_f(wv, tt.period), s_arg);
          df64 ci = df_mul(df64{-neg_dedphi.hi, -neg_dedphi.lo}, df_div(G, A2));
          df64 cl = df_mul(neg_dedphi, df_div(G, B2));

          df64 fix = df_mul(ci, Ax), fiy = df_mul(ci, Ay), fiz = df_mul(ci, Az);
          df64 flx = df_mul(cl, Bx), fly = df_mul(cl, By), flz = df_mul(cl, Bz);

          df64 inv_G2 = df_div(df_make(1.0f), G2);
          df64 cF = df_mul(df_add(df_add(df_mul(Fx, Gx), df_mul(Fy, Gy)), df_mul(Fz, Gz)), inv_G2);
          df64 cH = df_mul(df_add(df_add(df_mul(Hx, Gx), df_mul(Hy, Gy)), df_mul(Hz, Gz)), inv_G2);

          df64 m1_m_cF = df_sub(df_make(-1.0f), cF);
          df64 neg_cH  = {-cH.hi, -cH.lo};
          df64 cH_m_1  = df_sub(cH, df_make(1.0f));

          df64 fjx = df_add(df_mul(m1_m_cF, fix), df_mul(neg_cH, flx));
          df64 fjy = df_add(df_mul(m1_m_cF, fiy), df_mul(neg_cH, fly));
          df64 fjz = df_add(df_mul(m1_m_cF, fiz), df_mul(neg_cH, flz));

          df64 fkx = df_add(df_mul(cF, fix), df_mul(cH_m_1, flx));
          df64 fky = df_add(df_mul(cF, fiy), df_mul(cH_m_1, fly));
          df64 fkz = df_add(df_mul(cF, fiz), df_mul(cH_m_1, flz));

          atomic_fetch_add_explicit(&d_fx[off + tt.i], df_to_float(fix), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fy[off + tt.i], df_to_float(fiy), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fz[off + tt.i], df_to_float(fiz), memory_order_relaxed);

          atomic_fetch_add_explicit(&d_fx[off + tt.j], df_to_float(fjx), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fy[off + tt.j], df_to_float(fjy), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fz[off + tt.j], df_to_float(fjz), memory_order_relaxed);

          atomic_fetch_add_explicit(&d_fx[off + tt.k], df_to_float(fkx), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fy[off + tt.k], df_to_float(fky), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fz[off + tt.k], df_to_float(fkz), memory_order_relaxed);

          atomic_fetch_add_explicit(&d_fx[off + tt.l], df_to_float(flx), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fy[off + tt.l], df_to_float(fly), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fz[off + tt.l], df_to_float(flz), memory_order_relaxed);
        }
      }
    }
  }

  threadgroup df64 smem[NUM_WARPS];
  df64 block_e = df_tg_sum(e_local, smem, tid, NUM_WARPS);
  if (tid == 0u) {
    atomic_add_energy(d_energies, d_nonfinite, b, p.term_idx, block_e);
  }
}

// ============================================================================
// 7. Directional Hydrogen Bond Kernel (Exact 4-Body Analytical Forces)
// ============================================================================

kernel void k_hbond(
    device const float*         d_x         [[buffer(0)]],
    device const float*         d_y         [[buffer(1)]],
    device const float*         d_z         [[buffer(2)]],
    device const int*           d_chain_id  [[buffer(3)]],
    device const float*         d_free_frac [[buffer(4)]],
    device const HBondDonor*    d_donors    [[buffer(5)]],
    device const HBondAcceptor* d_acceptors [[buffer(6)]],
    device atomic_float*        d_fx        [[buffer(7)]],
    device atomic_float*        d_fy        [[buffer(8)]],
    device atomic_float*        d_fz        [[buffer(9)]],
    device atomic_uint*         d_energies  [[buffer(10)]],
    device atomic_uint*         d_nonfinite [[buffer(11)]],
    constant EnergyLaunchParams& p          [[buffer(12)]],
    uint  tid                               [[thread_index_in_threadgroup]],
    uint2 tgid                              [[threadgroup_position_in_grid]]) {
  constexpr uint BLOCK_SIZE = 64u;
  constexpr uint NUM_WARPS  = BLOCK_SIZE / 32u;
  int d_i = int(tgid.x * BLOCK_SIZE + tid);
  int b   = p.start_batch + int(tgid.y);
  ulong chain_mask = get_chain_mask(p.cfg);

  df64 e_local = {0.0f, 0.0f};

  if (d_i < p.n_items) {
    HBondDonor don = d_donors[d_i];
    if (is_chain_active(don.chain_id, chain_mask)) {
      size_t off = size_t(b) * size_t(p.stride);
      float xDf = d_x[off + don.d_idx], yDf = d_y[off + don.d_idx], zDf = d_z[off + don.d_idx];
      float xHf = d_x[off + don.h_idx], yHf = d_y[off + don.h_idx], zHf = d_z[off + don.h_idx];

      df64 vDHx = df_sub_ff(xHf, xDf);
      df64 vDHy = df_sub_ff(yHf, yDf);
      df64 vDHz = df_sub_ff(zHf, zDf);
      df64 rDH  = df_sqrt(df_add(df_add(df_mul(vDHx, vDHx), df_mul(vDHy, vDHy)), df_mul(vDHz, vDHz)));

      if (rDH.hi > 1e-8f) {
        df64 inv_rDH = df_div(df_make(1.0f), rDH);
        df64 uDHx = df_mul(vDHx, inv_rDH);
        df64 uDHy = df_mul(vDHy, inv_rDH);
        df64 uDHz = df_mul(vDHz, inv_rDH);

        float f_D_free = d_free_frac[off + don.d_idx];
        float cut_f    = p.cfg.hbond_cutoff;
        float cut_sq_f = cut_f * cut_f;
        df64  cut_sq   = df_two_prod(cut_f, cut_f);
        float min_d_f  = p.cfg.hbond_min_dist;
        float sw_on_f  = p.cfg.hbond_switch_on;
        df64  sw_on_sq = df_two_prod(sw_on_f, sw_on_f);
        bool  use_sw   = (cut_f > sw_on_f);
        df64  inv_sw_span = use_sw ? df_div(df_make(1.0f), df_sub(cut_sq, sw_on_sq)) : df64{0.0f, 0.0f};

        df64 acc_fDx = {0.0f, 0.0f}, acc_fDy = {0.0f, 0.0f}, acc_fDz = {0.0f, 0.0f};
        df64 acc_fHx = {0.0f, 0.0f}, acc_fHy = {0.0f, 0.0f}, acc_fHz = {0.0f, 0.0f};
        bool touched_dh = false;

        for (int a_i = 0; a_i < p.n_acceptors; ++a_i) {
          HBondAcceptor acc = d_acceptors[a_i];
          if (!is_chain_active(acc.chain_id, chain_mask)) continue;
          if (don.res_idx == acc.res_idx) continue;
          if (don.d_idx == acc.a_idx || don.d_idx == acc.b_idx ||
              don.h_idx == acc.a_idx || don.h_idx == acc.b_idx) {
            continue;
          }

          float xAf = d_x[off + acc.a_idx];
          float yAf = d_y[off + acc.a_idx];
          float zAf = d_z[off + acc.a_idx];
          float dx_f = xAf - xHf;
          float dy_f = yAf - yHf;
          float dz_f = zAf - zHf;
          float rHA_sq_f = dx_f * dx_f + dy_f * dy_f + dz_f * dz_f;
          if (!(rHA_sq_f < cut_sq_f) || !(rHA_sq_f > 1e-8f)) continue;

          bool has_base = (acc.b_idx >= 0 && acc.b_idx < p.n_atoms);
          if (has_base && !is_chain_active(d_chain_id[acc.b_idx], chain_mask)) {
            continue;
          }

          df64 vHAx = df_sub_ff(xAf, xHf);
          df64 vHAy = df_sub_ff(yAf, yHf);
          df64 vHAz = df_sub_ff(zAf, zHf);
          df64 rHA_sq = df_add(df_add(df_mul(vHAx, vHAx), df_mul(vHAy, vHAy)), df_mul(vHAz, vHAz));
          if (!(df_sub(cut_sq, rHA_sq).hi > 0.0f)) continue;

          df64 rHA     = df_sqrt(rHA_sq);
          df64 inv_rHA = df_div(df_make(1.0f), rHA);
          df64 uHAx = df_mul(vHAx, inv_rHA);
          df64 uHAy = df_mul(vHAy, inv_rHA);
          df64 uHAz = df_mul(vHAz, inv_rHA);

          df64 cD = df_add(df_add(df_mul(uDHx, uHAx), df_mul(uDHy, uHAy)), df_mul(uDHz, uHAz));
          if (cD.hi <= 0.0f) continue;

          df64 pA = df_make(1.0f);
          df64 inv_rAB = {0.0f, 0.0f};
          df64 uABx = {0.0f, 0.0f}, uABy = {0.0f, 0.0f}, uABz = {0.0f, 0.0f};
          if (has_base) {
            df64 vABx = df_sub_ff(d_x[off + acc.b_idx], xAf);
            df64 vABy = df_sub_ff(d_y[off + acc.b_idx], yAf);
            df64 vABz = df_sub_ff(d_z[off + acc.b_idx], zAf);
            df64 rAB  = df_sqrt(df_add(df_add(df_mul(vABx, vABx), df_mul(vABy, vABy)), df_mul(vABz, vABz)));
            if (rAB.hi > 1e-8f) {
              inv_rAB = df_div(df_make(1.0f), rAB);
              uABx = df_mul(vABx, inv_rAB);
              uABy = df_mul(vABy, inv_rAB);
              uABz = df_mul(vABz, inv_rAB);
              pA = df_add(df_add(df_mul(uHAx, uABx), df_mul(uHAy, uABy)), df_mul(uHAz, uABz));
              if (pA.hi <= 0.0f) continue;
            } else {
              has_base = false;
            }
          }

          float r0_f = p.cfg.hbond_r0_sc;
          float e0_f = p.cfg.hbond_e0_sc;
          bool charged = (don.d_class == HB_DON_SC_NH_CHARGED) ||
                         (acc.a_class == HB_ACC_SC_O_CHARGED);
          if (charged) {
            r0_f = p.cfg.hbond_r0_charged;
            e0_f = p.cfg.hbond_e0_charged;
          } else if (don.d_class == HB_DON_BB_NH && acc.a_class == HB_ACC_BB_O) {
            r0_f = p.cfg.hbond_r0_bb;
            e0_f = p.cfg.hbond_e0_bb;
          }
          df64 e0 = df_make(e0_f);

          df64 e_rad = {0.0f, 0.0f};
          df64 de_rad_dr = {0.0f, 0.0f};
          if (rHA.hi < min_d_f && min_d_f > 0.0f) {
            df64 t   = df_div(df_make(r0_f), df_make(min_d_f));
            df64 t2  = df_mul(t, t);
            df64 t4  = df_mul(t2, t2);
            df64 t10 = df_mul(df_mul(t4, t4), t2);
            df64 t12 = df_mul(t10, t2);
            df64 e_min  = df_mul(e0, df_sub(df_mul_f(t12, 5.0f), df_mul_f(t10, 6.0f)));
            df64 de_min = df_div(df_mul(e0, df_mul_f(df_sub(t10, t12), 60.0f)), df_make(min_d_f));
            e_rad = df_add(e_min, df_mul(de_min, df_sub(rHA, df_make(min_d_f))));
            de_rad_dr = de_min;
          } else {
            df64 t   = df_mul_f(inv_rHA, r0_f);
            df64 t2  = df_mul(t, t);
            df64 t4  = df_mul(t2, t2);
            df64 t10 = df_mul(df_mul(t4, t4), t2);
            df64 t12 = df_mul(t10, t2);
            e_rad = df_mul(e0, df_sub(df_mul_f(t12, 5.0f), df_mul_f(t10, 6.0f)));
            de_rad_dr = df_mul(df_mul_f(df_mul(e0, df_sub(t12, t10)), -60.0f), inv_rHA);
          }

          df64 sw = df_make(1.0f);
          df64 dsw_dr = {0.0f, 0.0f};
          if (use_sw && df_sub(rHA_sq, sw_on_sq).hi > 0.0f) {
            df64 u = df_mul(df_sub(cut_sq, rHA_sq), inv_sw_span);
            sw = df_mul(df_mul(u, u), df_sub(df_make(3.0f), df_mul_f(u, 2.0f)));
            dsw_dr = df_mul(df_mul_f(df_mul(rHA, df_mul(u, df_sub(df_make(1.0f), u))), -12.0f),
                            inv_sw_span);
          }

          df64 R       = df_mul(e_rad, sw);
          df64 R_prime = df_add(df_mul(de_rad_dr, sw), df_mul(e_rad, dsw_dr));
          df64 FD      = df_mul(cD, cD);
          df64 FA      = has_base ? df_mul(pA, pA) : df_make(1.0f);

          float f_A_free = d_free_frac[off + acc.a_idx];
          df64 burial = df_add_f(df_two_prod(p.cfg.hbond_burial_weight,
                                             1.0f - 0.5f * (f_D_free + f_A_free)), 1.0f);
          df64 W = df_mul_f(burial, p.cfg.w_hbond);

          e_local = df_add(e_local, df_mul(df_mul(W, R), df_mul(FD, FA)));

          if (p.compute_forces != 0) {
            df64 g_r = df_mul(df_mul(W, R_prime), df_mul(FD, FA));
            df64 g_D = df_mul(df_mul(W, R), df_mul(df_mul_f(cD, 2.0f), FA));
            df64 g_A = has_base ? df_mul(df_mul(W, R), df_mul(FD, df_mul_f(pA, 2.0f))) : df64{0.0f, 0.0f};

            df64 dDHx = df_mul(df_sub(uHAx, df_mul(cD, uDHx)), inv_rDH);
            df64 dDHy = df_mul(df_sub(uHAy, df_mul(cD, uDHy)), inv_rDH);
            df64 dDHz = df_mul(df_sub(uHAz, df_mul(cD, uDHz)), inv_rDH);

            df64 dHAx = df_mul(df_sub(uDHx, df_mul(cD, uHAx)), inv_rHA);
            df64 dHAy = df_mul(df_sub(uDHy, df_mul(cD, uHAy)), inv_rHA);
            df64 dHAz = df_mul(df_sub(uDHz, df_mul(cD, uHAz)), inv_rHA);

            df64 pHAx = {0.0f, 0.0f}, pHAy = {0.0f, 0.0f}, pHAz = {0.0f, 0.0f};
            df64 pABx = {0.0f, 0.0f}, pABy = {0.0f, 0.0f}, pABz = {0.0f, 0.0f};
            if (has_base) {
              pHAx = df_mul(df_sub(uABx, df_mul(pA, uHAx)), inv_rHA);
              pHAy = df_mul(df_sub(uABy, df_mul(pA, uHAy)), inv_rHA);
              pHAz = df_mul(df_sub(uABz, df_mul(pA, uHAz)), inv_rHA);

              pABx = df_mul(df_sub(uHAx, df_mul(pA, uABx)), inv_rAB);
              pABy = df_mul(df_sub(uHAy, df_mul(pA, uABy)), inv_rAB);
              pABz = df_mul(df_sub(uHAz, df_mul(pA, uABz)), inv_rAB);
            }

            df64 fDx = df_mul(g_D, dDHx);
            df64 fDy = df_mul(g_D, dDHy);
            df64 fDz = df_mul(g_D, dDHz);

            df64 gr_uHAx = df_mul(g_r, uHAx), gr_uHAy = df_mul(g_r, uHAy), gr_uHAz = df_mul(g_r, uHAz);
            df64 gD_dHAx = df_mul(g_D, dHAx), gD_dHAy = df_mul(g_D, dHAy), gD_dHAz = df_mul(g_D, dHAz);
            df64 gA_pHAx = df_mul(g_A, pHAx), gA_pHAy = df_mul(g_A, pHAy), gA_pHAz = df_mul(g_A, pHAz);
            df64 gA_pABx = df_mul(g_A, pABx), gA_pABy = df_mul(g_A, pABy), gA_pABz = df_mul(g_A, pABz);

            df64 fHx = df_add(df_add(df_sub(gr_uHAx, fDx), gD_dHAx), gA_pHAx);
            df64 fHy = df_add(df_add(df_sub(gr_uHAy, fDy), gD_dHAy), gA_pHAy);
            df64 fHz = df_add(df_add(df_sub(gr_uHAz, fDz), gD_dHAz), gA_pHAz);

            df64 fAx = df_sub(df_sub(df_sub(gA_pABx, gr_uHAx), gD_dHAx), gA_pHAx);
            df64 fAy = df_sub(df_sub(df_sub(gA_pABy, gr_uHAy), gD_dHAy), gA_pHAy);
            df64 fAz = df_sub(df_sub(df_sub(gA_pABz, gr_uHAz), gD_dHAz), gA_pHAz);

            acc_fDx = df_add(acc_fDx, fDx);
            acc_fDy = df_add(acc_fDy, fDy);
            acc_fDz = df_add(acc_fDz, fDz);
            acc_fHx = df_add(acc_fHx, fHx);
            acc_fHy = df_add(acc_fHy, fHy);
            acc_fHz = df_add(acc_fHz, fHz);
            touched_dh = true;

            atomic_fetch_add_explicit(&d_fx[off + acc.a_idx], df_to_float(fAx), memory_order_relaxed);
            atomic_fetch_add_explicit(&d_fy[off + acc.a_idx], df_to_float(fAy), memory_order_relaxed);
            atomic_fetch_add_explicit(&d_fz[off + acc.a_idx], df_to_float(fAz), memory_order_relaxed);

            if (has_base) {
              atomic_fetch_add_explicit(&d_fx[off + acc.b_idx], -df_to_float(gA_pABx), memory_order_relaxed);
              atomic_fetch_add_explicit(&d_fy[off + acc.b_idx], -df_to_float(gA_pABy), memory_order_relaxed);
              atomic_fetch_add_explicit(&d_fz[off + acc.b_idx], -df_to_float(gA_pABz), memory_order_relaxed);
            }
          }
        }

        if (p.compute_forces != 0 && touched_dh) {
          atomic_fetch_add_explicit(&d_fx[off + don.d_idx], df_to_float(acc_fDx), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fy[off + don.d_idx], df_to_float(acc_fDy), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fz[off + don.d_idx], df_to_float(acc_fDz), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fx[off + don.h_idx], df_to_float(acc_fHx), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fy[off + don.h_idx], df_to_float(acc_fHy), memory_order_relaxed);
          atomic_fetch_add_explicit(&d_fz[off + don.h_idx], df_to_float(acc_fHz), memory_order_relaxed);
        }
      }
    }
  }

  threadgroup df64 smem[NUM_WARPS];
  df64 block_e = df_tg_sum(e_local, smem, tid, NUM_WARPS);
  if (tid == 0u) {
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_HBOND, block_e);
  }
}

// ============================================================================
// 8. Harmonic Position Tether Kernel
// ============================================================================

kernel void k_tether(
    device const float*   d_x           [[buffer(0)]],
    device const float*   d_y           [[buffer(1)]],
    device const float*   d_z           [[buffer(2)]],
    device const float*   d_ref_x       [[buffer(3)]],
    device const float*   d_ref_y       [[buffer(4)]],
    device const float*   d_ref_z       [[buffer(5)]],
    device const int*     d_chain_id    [[buffer(6)]],
    device const uint8_t* d_is_backbone [[buffer(7)]],
    device float*         d_fx          [[buffer(8)]],
    device float*         d_fy          [[buffer(9)]],
    device float*         d_fz          [[buffer(10)]],
    device atomic_uint*   d_energies    [[buffer(11)]],
    device atomic_uint*   d_nonfinite   [[buffer(12)]],
    constant EnergyLaunchParams& p      [[buffer(13)]],
    uint  tid                           [[thread_index_in_threadgroup]],
    uint2 tgid                          [[threadgroup_position_in_grid]]) {
  constexpr uint BLOCK_SIZE = 256u;
  constexpr uint NUM_WARPS  = BLOCK_SIZE / 32u;
  int i = int(tgid.x * BLOCK_SIZE + tid);
  int b = p.start_batch + int(tgid.y);
  ulong chain_mask = get_chain_mask(p.cfg);

  df64 e_local = {0.0f, 0.0f};

  if (i < p.n_atoms) {
    bool bb_ok = (p.flag == 0) || (d_is_backbone[i] != 0);
    if (bb_ok && is_chain_active(d_chain_id[i], chain_mask)) {
      size_t idx = size_t(b) * size_t(p.stride) + size_t(i);
      df64 dx = df_sub_ff(d_x[idx], d_ref_x[i]);
      df64 dy = df_sub_ff(d_y[idx], d_ref_y[i]);
      df64 dz = df_sub_ff(d_z[idx], d_ref_z[i]);
      df64 d2 = df_add(df_add(df_mul(dx, dx), df_mul(dy, dy)), df_mul(dz, dz));
      e_local = df_mul_f(d2, 0.5f * p.weight);
      if (p.compute_forces != 0) {
        d_fx[idx] += df_to_float(df_mul_f(dx, -p.weight));
        d_fy[idx] += df_to_float(df_mul_f(dy, -p.weight));
        d_fz[idx] += df_to_float(df_mul_f(dz, -p.weight));
      }
    }
  }

  threadgroup df64 smem[NUM_WARPS];
  df64 block_e = df_tg_sum(e_local, smem, tid, NUM_WARPS);
  if (tid == 0u) {
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_TETHER, block_e);
  }
}

// ============================================================================
// 9. Sidechain Conformational Entropy Kernel (Pickett-Sternberg)
// ============================================================================

kernel void k_rot_entropy(
    device const float* d_rot_ent_atom [[buffer(0)]],
    device const float* d_free_frac    [[buffer(1)]],
    device const int*   d_chain_id     [[buffer(2)]],
    device atomic_uint* d_energies     [[buffer(3)]],
    device atomic_uint* d_nonfinite    [[buffer(4)]],
    constant EnergyLaunchParams& p     [[buffer(5)]],
    uint  tid                          [[thread_index_in_threadgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]]) {
  constexpr uint BLOCK_SIZE = 256u;
  constexpr uint NUM_WARPS  = BLOCK_SIZE / 32u;
  int i = int(tgid.x * BLOCK_SIZE + tid);
  int b = p.start_batch + int(tgid.y);
  ulong chain_mask = get_chain_mask(p.cfg);

  df64 e_local = {0.0f, 0.0f};

  if (i < p.n_atoms) {
    if (is_chain_active(d_chain_id[i], chain_mask)) {
      float re_i = d_rot_ent_atom[i];
      if (re_i != 0.0f) {
        size_t idx = size_t(b) * size_t(p.stride) + size_t(i);
        float free_f = clamp(d_free_frac[idx], 0.0f, 1.0f);
        e_local = df_mul_f(df_two_prod(p.weight, re_i), 1.0f - free_f);
      }
    }
  }

  threadgroup df64 smem[NUM_WARPS];
  df64 block_e = df_tg_sum(e_local, smem, tid, NUM_WARPS);
  if (tid == 0u) {
    atomic_add_energy(d_energies, d_nonfinite, b, TERM_ROT_ENTROPY, block_e);
  }
}
