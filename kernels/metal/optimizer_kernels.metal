#include <metal_stdlib>
using namespace metal;

constant int   kMaxChis = 8;
constant float kTwoPi   = 6.28318530717958647692f;
constant float kInvTwoPi = 0.15915494309189533577f;

struct df64 {
  float hi;
  float lo;
};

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

inline float df_to_float(df64 a) {
  return a.hi + a.lo;
}

struct RotGroup {
  int axis_a;
  int axis_b;
  int res_idx;
  int chi_idx;
  int atom_i;
  int atom_l;
  int member_start;
  int member_count;
};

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
  int   mode;
  int   n_chis;
  int   groups[kMaxChis];
  float values[kMaxChis];
};

inline bool is_chain_active(int cid, ulong chain_mask) {
  if (chain_mask == 0UL) return true;
  return (cid >= 0 && cid < 64) && ((chain_mask & (1UL << cid)) != 0UL);
}

inline float device_dihedral_rad(
    float ix, float iy, float iz,
    float jx, float jy, float jz,
    float kx, float ky, float kz,
    float lx, float ly, float lz) {
  float b1x = jx - ix, b1y = jy - iy, b1z = jz - iz;
  float b2x = kx - jx, b2y = ky - jy, b2z = kz - jz;
  float b3x = lx - kx, b3y = ly - ky, b3z = lz - kz;

  float n1x = b1y * b2z - b1z * b2y;
  float n1y = b1z * b2x - b1x * b2z;
  float n1z = b1x * b2y - b1y * b2x;

  float n2x = b2y * b3z - b2z * b3y;
  float n2y = b2z * b3x - b2x * b3z;
  float n2z = b2x * b3y - b2y * b3x;

  float b2_len = sqrt(b2x * b2x + b2y * b2y + b2z * b2z);
  float sin_term = b2_len * (b1x * n2x + b1y * n2y + b1z * n2z);
  float cos_term = n1x * n2x + n1y * n2y + n1z * n2z;
  return atan2(sin_term, cos_term);
}

inline float wrap_pi(float angle) {
  return angle - kTwoPi * rint(angle * kInvTwoPi);
}

inline void rodrigues_rotate(
    thread float& x, thread float& y, thread float& z,
    float px, float py, float pz,
    float ux, float uy, float uz,
    float c, float s, float omc) {
  float vx = x - px;
  float vy = y - py;
  float vz = z - pz;

  float dot = ux * vx + uy * vy + uz * vz;
  float cx  = uy * vz - uz * vy;
  float cy  = uz * vx - ux * vz;
  float cz  = ux * vy - uy * vx;

  x = px + vx * c + cx * s + ux * dot * omc;
  y = py + vy * c + cy * s + uy * dot * omc;
  z = pz + vz * c + cz * s + uz * dot * omc;
}

// ============================================================================
// 1. Batched Dihedral & Rotamer Builder Kernels
// ============================================================================

struct ApplyDihedralsParams {
  int stride;
  int n_atoms;
  int n_rot_groups;
};

kernel void k_apply_dihedrals_batch(
    device float*          d_x          [[buffer(0)]],
    device float*          d_y          [[buffer(1)]],
    device float*          d_z          [[buffer(2)]],
    device const RotGroup* d_rot_groups [[buffer(3)]],
    device const int*      d_rot_members [[buffer(4)]],
    device const int*      d_group_idx  [[buffer(5)]],
    device const float*    d_delta_rad  [[buffer(6)]],
    constant ApplyDihedralsParams& p    [[buffer(7)]],
    uint tid                            [[thread_position_in_threadgroup]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint tg_size                        [[threads_per_threadgroup]]) {
  int b = int(tgid);
  size_t base = size_t(b) * size_t(p.stride);

  threadgroup float s_px, s_py, s_pz;
  threadgroup float s_ux, s_uy, s_uz;
  threadgroup float s_c, s_s, s_omc;
  threadgroup int   s_start, s_count, s_valid;

  if (tid == 0u) {
    s_valid = 0;
    int gidx = d_group_idx[b];
    float delta = d_delta_rad[b];
    if (gidx >= 0 && gidx < p.n_rot_groups && isfinite(delta) && fabs(delta) > 1e-7f) {
      RotGroup g = d_rot_groups[gidx];
      if (g.member_count > 0 &&
          g.axis_a >= 0 && g.axis_a < p.n_atoms &&
          g.axis_b >= 0 && g.axis_b < p.n_atoms) {
        float ax = d_x[base + g.axis_a], ay = d_y[base + g.axis_a], az = d_z[base + g.axis_a];
        float bx = d_x[base + g.axis_b], by = d_y[base + g.axis_b], bz = d_z[base + g.axis_b];
        float dx = bx - ax, dy = by - ay, dz = bz - az;
        float len2 = dx * dx + dy * dy + dz * dz;
        if (len2 > 1e-12f) {
          float inv_len = rsqrt(len2);
          s_px = bx; s_py = by; s_pz = bz;
          s_ux = dx * inv_len; s_uy = dy * inv_len; s_uz = dz * inv_len;
          float c_val;
          s_s = sincos(delta, c_val);
          s_c = c_val;
          s_omc = 1.0f - c_val;
          s_start = g.member_start;
          s_count = g.member_count;
          s_valid = 1;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!s_valid) return;

  float px = s_px, py = s_py, pz = s_pz;
  float ux = s_ux, uy = s_uy, uz = s_uz;
  float c = s_c, s = s_s, omc = s_omc;
  int start = s_start, count = s_count;

  for (int i = int(tid); i < count; i += int(tg_size)) {
    int m = d_rot_members[start + i];
    if (m >= 0 && m < p.n_atoms) {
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

struct SetRotamersParams {
  int stride;
  int n_atoms;
  int n_rot_groups;
  int slot_offset;
  int n_chis;
  ChiGroupList group_ids;
};

kernel void k_set_residue_rotamers_batch(
    device float*          d_x              [[buffer(0)]],
    device float*          d_y              [[buffer(1)]],
    device float*          d_z              [[buffer(2)]],
    device const RotGroup* d_rot_groups     [[buffer(3)]],
    device const int*      d_rot_members    [[buffer(4)]],
    device const float*    d_target_chi_rad [[buffer(5)]],
    constant SetRotamersParams& p           [[buffer(6)]],
    uint tid                                [[thread_position_in_threadgroup]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tg_size                            [[threads_per_threadgroup]]) {
  int cand = int(tgid);
  int slot = p.slot_offset + cand;
  size_t base = size_t(slot) * size_t(p.stride);

  threadgroup float s_px, s_py, s_pz;
  threadgroup float s_ux, s_uy, s_uz;
  threadgroup float s_c, s_s, s_omc;
  threadgroup int   s_start, s_count, s_valid;

  for (int chi = 0; chi < p.n_chis; ++chi) {
    if (tid == 0u) {
      s_valid = 0;
      int gidx = p.group_ids.g[chi];
      float target = d_target_chi_rad[cand * p.n_chis + chi];
      if (gidx >= 0 && gidx < p.n_rot_groups && isfinite(target)) {
        RotGroup g = d_rot_groups[gidx];
        if (g.member_count > 0 &&
            g.atom_i >= 0 && g.atom_i < p.n_atoms &&
            g.axis_a >= 0 && g.axis_a < p.n_atoms &&
            g.axis_b >= 0 && g.axis_b < p.n_atoms &&
            g.atom_l >= 0 && g.atom_l < p.n_atoms) {
          float ix = d_x[base + g.atom_i], iy = d_y[base + g.atom_i], iz = d_z[base + g.atom_i];
          float ax = d_x[base + g.axis_a], ay = d_y[base + g.axis_a], az = d_z[base + g.axis_a];
          float bx = d_x[base + g.axis_b], by = d_y[base + g.axis_b], bz = d_z[base + g.axis_b];
          float lx = d_x[base + g.atom_l], ly = d_y[base + g.atom_l], lz = d_z[base + g.atom_l];
          float dx = bx - ax, dy = by - ay, dz = bz - az;
          float len2 = dx * dx + dy * dy + dz * dz;
          if (len2 > 1e-12f) {
            float cur = device_dihedral_rad(ix, iy, iz, ax, ay, az, bx, by, bz, lx, ly, lz);
            float delta = wrap_pi(target - cur);
            if (fabs(delta) > 1e-7f) {
              float inv_len = rsqrt(len2);
              s_px = bx; s_py = by; s_pz = bz;
              s_ux = dx * inv_len; s_uy = dy * inv_len; s_uz = dz * inv_len;
              float c_val;
              s_s = sincos(delta, c_val);
              s_c = c_val;
              s_omc = 1.0f - c_val;
              s_start = g.member_start;
              s_count = g.member_count;
              s_valid = 1;
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_valid) {
      float px = s_px, py = s_py, pz = s_pz;
      float ux = s_ux, uy = s_uy, uz = s_uz;
      float c = s_c, s = s_s, omc = s_omc;
      int start = s_start, count = s_count;
      for (int i = int(tid); i < count; i += int(tg_size)) {
        int m = d_rot_members[start + i];
        if (m >= 0 && m < p.n_atoms) {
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// 2. Batched Rigid-Body Transform Kernel
// ============================================================================

struct RigidLaunchParams {
  int stride;
  int n_atoms;
  int target_chain;
};

kernel void k_rigid_transform_batch(
    device float*                      d_x        [[buffer(0)]],
    device float*                      d_y        [[buffer(1)]],
    device float*                      d_z        [[buffer(2)]],
    device const int*                  d_chain_id [[buffer(3)]],
    device const RigidTransformParams* d_params   [[buffer(4)]],
    constant RigidLaunchParams&        p          [[buffer(5)]],
    uint tid                                      [[thread_position_in_threadgroup]],
    uint tgid                                     [[threadgroup_position_in_grid]]) {
  constexpr uint kBlock = 256u;
  int b = int(tgid);
  size_t base = size_t(b) * size_t(p.stride);

  threadgroup df64 s_sx[kBlock];
  threadgroup df64 s_sy[kBlock];
  threadgroup df64 s_sz[kBlock];
  threadgroup int  s_cnt[kBlock];

  df64 lx = {0.0f, 0.0f}, ly = {0.0f, 0.0f}, lz = {0.0f, 0.0f};
  int lcnt = 0;

  for (int i = int(tid); i < p.n_atoms; i += int(kBlock)) {
    if (d_chain_id[i] == p.target_chain) {
      lx = df_add_f(lx, d_x[base + i]);
      ly = df_add_f(ly, d_y[base + i]);
      lz = df_add_f(lz, d_z[base + i]);
      ++lcnt;
    }
  }

  s_sx[tid]  = lx;
  s_sy[tid]  = ly;
  s_sz[tid]  = lz;
  s_cnt[tid] = lcnt;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint off = kBlock / 2u; off > 0u; off >>= 1u) {
    if (tid < off) {
      s_sx[tid]  = df_add(s_sx[tid], s_sx[tid + off]);
      s_sy[tid]  = df_add(s_sy[tid], s_sy[tid + off]);
      s_sz[tid]  = df_add(s_sz[tid], s_sz[tid + off]);
      s_cnt[tid] += s_cnt[tid + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float s_cx, s_cy, s_cz;
  threadgroup float s_ux, s_uy, s_uz;
  threadgroup float s_c, s_s, s_omc;
  threadgroup float s_tx, s_ty, s_tz;
  threadgroup int   s_valid;

  if (tid == 0u) {
    int total = s_cnt[0];
    if (total > 0) {
      float inv_n = 1.0f / float(total);
      s_cx = df_to_float(s_sx[0]) * inv_n;
      s_cy = df_to_float(s_sy[0]) * inv_n;
      s_cz = df_to_float(s_sz[0]) * inv_n;

      RigidTransformParams rp = d_params[b];
      s_tx = rp.tx; s_ty = rp.ty; s_tz = rp.tz;

      float theta2 = rp.rx * rp.rx + rp.ry * rp.ry + rp.rz * rp.rz;
      if (theta2 > 1e-14f) {
        float theta = sqrt(theta2);
        float inv_t = 1.0f / theta;
        s_ux = rp.rx * inv_t;
        s_uy = rp.ry * inv_t;
        s_uz = rp.rz * inv_t;
        float c_val;
        s_s = sincos(theta, c_val);
        s_c = c_val;
        s_omc = 1.0f - c_val;
      } else {
        s_ux = 0.0f; s_uy = 0.0f; s_uz = 0.0f;
        s_c  = 1.0f; s_s  = 0.0f; s_omc = 0.0f;
      }
      s_valid = 1;
    } else {
      s_valid = 0;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!s_valid) return;

  float cx = s_cx, cy = s_cy, cz = s_cz;
  float ux = s_ux, uy = s_uy, uz = s_uz;
  float c = s_c, s = s_s, omc = s_omc;
  float tx = s_tx, ty = s_ty, tz = s_tz;

  for (int i = int(tid); i < p.n_atoms; i += int(kBlock)) {
    if (d_chain_id[i] == p.target_chain) {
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

struct FireLaunchParams {
  int   stride;
  int   n_atoms;
  int   freeze_backbone;
  uint  chain_mask_lo;
  uint  chain_mask_hi;
  float dt_min;
  float dt_max;
  float max_displacement;
  float f_tol;
};

kernel void k_fire_step(
    device float*          d_x           [[buffer(0)]],
    device float*          d_y           [[buffer(1)]],
    device float*          d_z           [[buffer(2)]],
    device float*          d_vx          [[buffer(3)]],
    device float*          d_vy          [[buffer(4)]],
    device float*          d_vz          [[buffer(5)]],
    device const float*    d_fx          [[buffer(6)]],
    device const float*    d_fy          [[buffer(7)]],
    device const float*    d_fz          [[buffer(8)]],
    device const uint8_t*  d_is_backbone [[buffer(9)]],
    device const int*      d_chain_id    [[buffer(10)]],
    device FireBatchState* d_state       [[buffer(11)]],
    constant FireLaunchParams& p         [[buffer(12)]],
    uint tid                             [[thread_position_in_threadgroup]],
    uint tgid                            [[threadgroup_position_in_grid]]) {
  constexpr uint  kBlock      = 256u;
  constexpr int   kNMin       = 5;
  constexpr float kFInc       = 1.1f;
  constexpr float kFDec       = 0.5f;
  constexpr float kAlphaStart = 0.1f;
  constexpr float kFAlpha     = 0.99f;

  int b = int(tgid);
  size_t base = size_t(b) * size_t(p.stride);
  ulong chain_mask = ulong(p.chain_mask_lo) | (ulong(p.chain_mask_hi) << 32);

  threadgroup FireBatchState s_st;
  if (tid == 0u) {
    s_st = d_state[b];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (s_st.converged) return;

  threadgroup df64 s_P[kBlock];
  threadgroup df64 s_f2[kBlock];
  threadgroup df64 s_v2[kBlock];
  threadgroup int  s_nfree[kBlock];
  threadgroup int  s_nonfinite[kBlock];

  df64 lP  = {0.0f, 0.0f};
  df64 lf2 = {0.0f, 0.0f};
  df64 lv2 = {0.0f, 0.0f};
  int lfree = 0;
  int l_nonfinite = 0;

  for (int i = int(tid); i < p.n_atoms; i += int(kBlock)) {
    if (!is_chain_active(d_chain_id[i], chain_mask)) continue;
    if (p.freeze_backbone && d_is_backbone[i]) continue;
    float fx = d_fx[base + i], fy = d_fy[base + i], fz = d_fz[base + i];
    if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) {
      l_nonfinite = 1;
      fx = 0.0f; fy = 0.0f; fz = 0.0f;
    }
    float vx = d_vx[base + i], vy = d_vy[base + i], vz = d_vz[base + i];
    if (!isfinite(vx) || !isfinite(vy) || !isfinite(vz)) {
      l_nonfinite = 1;
      vx = 0.0f; vy = 0.0f; vz = 0.0f;
    }

    lP  = df_add(lP,  df_add(df_add(df_two_prod(fx, vx), df_two_prod(fy, vy)), df_two_prod(fz, vz)));
    lf2 = df_add(lf2, df_add(df_add(df_two_prod(fx, fx), df_two_prod(fy, fy)), df_two_prod(fz, fz)));
    lv2 = df_add(lv2, df_add(df_add(df_two_prod(vx, vx), df_two_prod(vy, vy)), df_two_prod(vz, vz)));
    ++lfree;
  }

  s_P[tid]         = lP;
  s_f2[tid]        = lf2;
  s_v2[tid]        = lv2;
  s_nfree[tid]     = lfree;
  s_nonfinite[tid] = l_nonfinite;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint off = kBlock / 2u; off > 0u; off >>= 1u) {
    if (tid < off) {
      s_P[tid]          = df_add(s_P[tid],  s_P[tid + off]);
      s_f2[tid]         = df_add(s_f2[tid], s_f2[tid + off]);
      s_v2[tid]         = df_add(s_v2[tid], s_v2[tid + off]);
      s_nfree[tid]     += s_nfree[tid + off];
      s_nonfinite[tid] |= s_nonfinite[tid + off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float s_cv, s_cf, s_dt;
  threadgroup int   s_stop;

  if (tid == 0u) {
    float P  = df_to_float(s_P[0]);
    float f2 = df_to_float(s_f2[0]);
    float v2 = df_to_float(s_v2[0]);
    int nfree_raw = s_nfree[0];
    int has_nonfinite =
        (s_nonfinite[0] != 0 || !isfinite(P) || !isfinite(f2) || !isfinite(v2)) ? 1 : 0;

    float rms_f = (nfree_raw > 0) ? sqrt(fmax(f2, 0.0f) / float(nfree_raw)) : 0.0f;
    s_st.rms_force = has_nonfinite ? INFINITY : rms_f;

    if (nfree_raw == 0) {
      s_st.converged = 1;
      d_state[b] = s_st;
      s_stop = 1;
    } else if (!has_nonfinite && isfinite(rms_f) && rms_f <= p.f_tol) {
      s_st.converged = 1;
      d_state[b] = s_st;
      s_stop = 1;
    } else {
      s_stop = 0;
      if (!has_nonfinite && v2 > 0.0f && P > 0.0f) {
        s_st.n_pos += 1;
        if (s_st.n_pos > kNMin) {
          s_st.dt = fmin(s_st.dt * kFInc, p.dt_max);
          s_st.alpha *= kFAlpha;
        }
        s_cv = 1.0f - s_st.alpha;
        float ratio = (f2 > 1e-30f) ? sqrt(v2 / f2) : 0.0f;
        float cf_val = s_st.alpha * ratio;
        s_cf = isfinite(cf_val) ? cf_val : 0.0f;
      } else if (has_nonfinite || v2 > 0.0f) {
        s_st.n_pos = 0;
        s_st.dt = fmax(s_st.dt * kFDec, p.dt_min);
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
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (s_stop) return;

  float cv = s_cv, cf = s_cf, dt = s_dt;
  float max_d2 = p.max_displacement * p.max_displacement;

  for (int i = int(tid); i < p.n_atoms; i += int(kBlock)) {
    if (!is_chain_active(d_chain_id[i], chain_mask)) continue;
    if (p.freeze_backbone && d_is_backbone[i]) {
      d_vx[base + i] = 0.0f;
      d_vy[base + i] = 0.0f;
      d_vz[base + i] = 0.0f;
      continue;
    }

    float fx = d_fx[base + i], fy = d_fy[base + i], fz = d_fz[base + i];
    if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) {
      fx = 0.0f; fy = 0.0f; fz = 0.0f;
    }

    float vx, vy, vz;
    if (cv == 0.0f) {
      vx = cf * fx + dt * fx;
      vy = cf * fy + dt * fy;
      vz = cf * fz + dt * fz;
    } else {
      float vx_old = d_vx[base + i], vy_old = d_vy[base + i], vz_old = d_vz[base + i];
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

    float dx = dt * vx, dy = dt * vy, dz = dt * vz;
    float disp2 = dx * dx + dy * dy + dz * dz;
    if (!isfinite(disp2) || !isfinite(dx) || !isfinite(dy) || !isfinite(dz) ||
        !isfinite(vx) || !isfinite(vy) || !isfinite(vz)) {
      dx = 0.0f; dy = 0.0f; dz = 0.0f;
      vx = 0.0f; vy = 0.0f; vz = 0.0f;
    } else if (disp2 > max_d2 && disp2 > 0.0f) {
      float scale = p.max_displacement * rsqrt(disp2);
      dx *= scale; dy *= scale; dz *= scale;
      vx *= scale; vy *= scale; vz *= scale;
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

struct TorsionSlotParams {
  int stride;
  int n_atoms;
  int slot_idx;
  int offset;
  int count;
};

kernel void k_project_torques(
    device const float*    d_x             [[buffer(0)]],
    device const float*    d_y             [[buffer(1)]],
    device const float*    d_z             [[buffer(2)]],
    device const float*    d_fx            [[buffer(3)]],
    device const float*    d_fy            [[buffer(4)]],
    device const float*    d_fz            [[buffer(5)]],
    device const RotGroup* d_rot_groups    [[buffer(6)]],
    device const int*      d_rot_members   [[buffer(7)]],
    device const int*      d_active_groups [[buffer(8)]],
    device float*          d_torques       [[buffer(9)]],
    constant TorsionSlotParams& p          [[buffer(10)]],
    uint tid                               [[thread_position_in_threadgroup]],
    uint tgid                              [[threadgroup_position_in_grid]]) {
  constexpr uint kBlock = 64u;
  int idx = int(tgid);
  size_t base = size_t(p.slot_idx) * size_t(p.stride);

  threadgroup float s_px, s_py, s_pz;
  threadgroup float s_ux, s_uy, s_uz;
  threadgroup int   s_start, s_count, s_valid;
  threadgroup df64  s_tau[kBlock];

  if (tid == 0u) {
    s_valid = 0;
    int gidx = d_active_groups[idx];
    RotGroup g = d_rot_groups[gidx];
    if (g.member_count > 0 &&
        g.axis_a >= 0 && g.axis_a < p.n_atoms &&
        g.axis_b >= 0 && g.axis_b < p.n_atoms) {
      float ax = d_x[base + g.axis_a], ay = d_y[base + g.axis_a], az = d_z[base + g.axis_a];
      float bx = d_x[base + g.axis_b], by = d_y[base + g.axis_b], bz = d_z[base + g.axis_b];
      float dx = bx - ax, dy = by - ay, dz = bz - az;
      float len2 = dx * dx + dy * dy + dz * dz;
      if (len2 > 1e-12f) {
        float inv_len = rsqrt(len2);
        s_px = bx; s_py = by; s_pz = bz;
        s_ux = dx * inv_len; s_uy = dy * inv_len; s_uz = dz * inv_len;
        s_start = g.member_start;
        s_count = g.member_count;
        s_valid = 1;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!s_valid) {
    if (tid == 0u) d_torques[idx] = 0.0f;
    return;
  }

  float px = s_px, py = s_py, pz = s_pz;
  float ux = s_ux, uy = s_uy, uz = s_uz;
  int start = s_start, count = s_count;

  df64 ltau = {0.0f, 0.0f};
  for (int i = int(tid); i < count; i += int(kBlock)) {
    int m = d_rot_members[start + i];
    if (m >= 0 && m < p.n_atoms) {
      float rx = d_x[base + m] - px;
      float ry = d_y[base + m] - py;
      float rz = d_z[base + m] - pz;
      float fx = d_fx[base + m], fy = d_fy[base + m], fz = d_fz[base + m];
      if (isfinite(fx) && isfinite(fy) && isfinite(fz)) {
        df64 cx = df_add(df_two_prod(ry, fz), df_two_prod(-rz, fy));
        df64 cy = df_add(df_two_prod(rz, fx), df_two_prod(-rx, fz));
        df64 cz = df_add(df_two_prod(rx, fy), df_two_prod(-ry, fx));
        df64 term = df_add(df_add(df_two_prod(ux, df_to_float(cx)),
                                  df_two_prod(uy, df_to_float(cy))),
                           df_two_prod(uz, df_to_float(cz)));
        ltau = df_add(ltau, term);
      }
    }
  }

  s_tau[tid] = ltau;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint off = kBlock / 2u; off > 0u; off >>= 1u) {
    if (tid < off) s_tau[tid] = df_add(s_tau[tid], s_tau[tid + off]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    float tau = df_to_float(s_tau[0]);
    d_torques[idx] = isfinite(tau) ? tau : 0.0f;
  }
}

kernel void k_apply_group_wave_slot(
    device float*          d_x           [[buffer(0)]],
    device float*          d_y           [[buffer(1)]],
    device float*          d_z           [[buffer(2)]],
    device const RotGroup* d_rot_groups  [[buffer(3)]],
    device const int*      d_rot_members [[buffer(4)]],
    device const int*      d_wave_groups [[buffer(5)]],
    device const float*    d_wave_deltas [[buffer(6)]],
    constant TorsionSlotParams& p        [[buffer(7)]],
    uint tid                             [[thread_position_in_threadgroup]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint tg_size                         [[threads_per_threadgroup]]) {
  int idx = p.offset + int(tgid);
  size_t base = size_t(p.slot_idx) * size_t(p.stride);

  threadgroup float s_px, s_py, s_pz;
  threadgroup float s_ux, s_uy, s_uz;
  threadgroup float s_c, s_s, s_omc;
  threadgroup int   s_start, s_count, s_valid;

  if (tid == 0u) {
    s_valid = 0;
    float delta = d_wave_deltas[idx];
    if (isfinite(delta) && fabs(delta) > 1e-7f) {
      RotGroup g = d_rot_groups[d_wave_groups[idx]];
      if (g.member_count > 0 &&
          g.axis_a >= 0 && g.axis_a < p.n_atoms &&
          g.axis_b >= 0 && g.axis_b < p.n_atoms) {
        float ax = d_x[base + g.axis_a], ay = d_y[base + g.axis_a], az = d_z[base + g.axis_a];
        float bx = d_x[base + g.axis_b], by = d_y[base + g.axis_b], bz = d_z[base + g.axis_b];
        float dx = bx - ax, dy = by - ay, dz = bz - az;
        float len2 = dx * dx + dy * dy + dz * dz;
        if (len2 > 1e-12f) {
          float inv_len = rsqrt(len2);
          s_px = bx; s_py = by; s_pz = bz;
          s_ux = dx * inv_len; s_uy = dy * inv_len; s_uz = dz * inv_len;
          float c_val;
          s_s = sincos(delta, c_val);
          s_c = c_val;
          s_omc = 1.0f - c_val;
          s_start = g.member_start;
          s_count = g.member_count;
          s_valid = 1;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!s_valid) return;

  float px = s_px, py = s_py, pz = s_pz;
  float ux = s_ux, uy = s_uy, uz = s_uz;
  float c = s_c, s = s_s, omc = s_omc;
  int start = s_start, count = s_count;

  for (int i = int(tid); i < count; i += int(tg_size)) {
    int m = d_rot_members[start + i];
    if (m >= 0 && m < p.n_atoms) {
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

kernel void k_apply_group_list_sequential(
    device float*          d_x           [[buffer(0)]],
    device float*          d_y           [[buffer(1)]],
    device float*          d_z           [[buffer(2)]],
    device const RotGroup* d_rot_groups  [[buffer(3)]],
    device const int*      d_rot_members [[buffer(4)]],
    device const int*      d_seq_groups  [[buffer(5)]],
    device const float*    d_seq_deltas  [[buffer(6)]],
    constant TorsionSlotParams& p        [[buffer(7)]],
    uint tid                             [[thread_position_in_threadgroup]],
    uint tg_size                         [[threads_per_threadgroup]]) {
  size_t base = size_t(p.slot_idx) * size_t(p.stride);

  threadgroup float s_px, s_py, s_pz;
  threadgroup float s_ux, s_uy, s_uz;
  threadgroup float s_c, s_s, s_omc;
  threadgroup int   s_start, s_count, s_valid;

  for (int step = 0; step < p.count; ++step) {
    int idx = p.offset + step;
    if (tid == 0u) {
      s_valid = 0;
      float delta = d_seq_deltas[idx];
      if (isfinite(delta) && fabs(delta) > 1e-7f) {
        RotGroup g = d_rot_groups[d_seq_groups[idx]];
        if (g.member_count > 0 &&
            g.axis_a >= 0 && g.axis_a < p.n_atoms &&
            g.axis_b >= 0 && g.axis_b < p.n_atoms) {
          float ax = d_x[base + g.axis_a], ay = d_y[base + g.axis_a], az = d_z[base + g.axis_a];
          float bx = d_x[base + g.axis_b], by = d_y[base + g.axis_b], bz = d_z[base + g.axis_b];
          float dx = bx - ax, dy = by - ay, dz = bz - az;
          float len2 = dx * dx + dy * dy + dz * dz;
          if (len2 > 1e-12f) {
            float inv_len = rsqrt(len2);
            s_px = bx; s_py = by; s_pz = bz;
            s_ux = dx * inv_len; s_uy = dy * inv_len; s_uz = dz * inv_len;
            float c_val;
            s_s = sincos(delta, c_val);
            s_c = c_val;
            s_omc = 1.0f - c_val;
            s_start = g.member_start;
            s_count = g.member_count;
            s_valid = 1;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_valid) {
      float px = s_px, py = s_py, pz = s_pz;
      float ux = s_ux, uy = s_uy, uz = s_uz;
      float c = s_c, s = s_s, omc = s_omc;
      int start = s_start, count = s_count;
      for (int i = int(tid); i < count; i += int(tg_size)) {
        int m = d_rot_members[start + i];
        if (m >= 0 && m < p.n_atoms) {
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// 5. Batched Simulated Annealing Proposal & Slot Management Kernels
// ============================================================================

struct SlotRangeParams {
  int stride;
  int n_atoms;
  int src_offset;
  int dst_offset;
};

kernel void k_copy_slots_range(
    device float* d_x             [[buffer(0)]],
    device float* d_y             [[buffer(1)]],
    device float* d_z             [[buffer(2)]],
    constant SlotRangeParams& p   [[buffer(3)]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tg_size                  [[threads_per_threadgroup]]) {
  int k = int(tgid);
  size_t src_base = size_t(p.src_offset + k) * size_t(p.stride);
  size_t dst_base = size_t(p.dst_offset + k) * size_t(p.stride);
  for (int i = int(tid); i < p.n_atoms; i += int(tg_size)) {
    d_x[dst_base + i] = d_x[src_base + i];
    d_y[dst_base + i] = d_y[src_base + i];
    d_z[dst_base + i] = d_z[src_base + i];
  }
}

kernel void k_commit_accepted_slots(
    device float*         d_x      [[buffer(0)]],
    device float*         d_y      [[buffer(1)]],
    device float*         d_z      [[buffer(2)]],
    device const uint8_t* d_accept [[buffer(3)]],
    constant SlotRangeParams& p    [[buffer(4)]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tg_size                   [[threads_per_threadgroup]]) {
  int k = int(tgid);
  if (!d_accept[k]) return;
  size_t src_base = size_t(p.src_offset + k) * size_t(p.stride);
  size_t dst_base = size_t(p.dst_offset + k) * size_t(p.stride);
  for (int i = int(tid); i < p.n_atoms; i += int(tg_size)) {
    d_x[dst_base + i] = d_x[src_base + i];
    d_y[dst_base + i] = d_y[src_base + i];
    d_z[dst_base + i] = d_z[src_base + i];
  }
}

kernel void k_apply_sa_proposals(
    device float*            d_x           [[buffer(0)]],
    device float*            d_y           [[buffer(1)]],
    device float*            d_z           [[buffer(2)]],
    device const RotGroup*   d_rot_groups  [[buffer(3)]],
    device const int*        d_rot_members [[buffer(4)]],
    device const SaProposal* d_proposals   [[buffer(5)]],
    constant ApplyDihedralsParams& p       [[buffer(6)]],
    uint tid                               [[thread_position_in_threadgroup]],
    uint tgid                              [[threadgroup_position_in_grid]],
    uint tg_size                           [[threads_per_threadgroup]]) {
  int b = int(tgid);
  size_t base = size_t(b) * size_t(p.stride);

  threadgroup SaProposal s_prop;
  threadgroup float s_px, s_py, s_pz;
  threadgroup float s_ux, s_uy, s_uz;
  threadgroup float s_c, s_s, s_omc;
  threadgroup int   s_start, s_count, s_valid;

  if (tid == 0u) {
    s_prop = d_proposals[b];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (s_prop.mode == 0) return;

  int n_steps = (s_prop.mode == 1) ? s_prop.n_chis : 1;
  for (int step = 0; step < n_steps; ++step) {
    if (tid == 0u) {
      s_valid = 0;
      int gidx = s_prop.groups[step];
      float val = s_prop.values[step];
      if (gidx >= 0 && gidx < p.n_rot_groups && isfinite(val)) {
        RotGroup g = d_rot_groups[gidx];
        if (g.member_count > 0 &&
            g.axis_a >= 0 && g.axis_a < p.n_atoms &&
            g.axis_b >= 0 && g.axis_b < p.n_atoms) {
          float ax = d_x[base + g.axis_a], ay = d_y[base + g.axis_a], az = d_z[base + g.axis_a];
          float bx = d_x[base + g.axis_b], by = d_y[base + g.axis_b], bz = d_z[base + g.axis_b];
          float dx = bx - ax, dy = by - ay, dz = bz - az;
          float len2 = dx * dx + dy * dy + dz * dz;
          if (len2 > 1e-12f) {
            float delta = val;
            bool ok = true;
            if (s_prop.mode == 1) {
              if (g.atom_i >= 0 && g.atom_i < p.n_atoms &&
                  g.atom_l >= 0 && g.atom_l < p.n_atoms) {
                float cur = device_dihedral_rad(
                    d_x[base + g.atom_i], d_y[base + g.atom_i], d_z[base + g.atom_i],
                    ax, ay, az, bx, by, bz,
                    d_x[base + g.atom_l], d_y[base + g.atom_l], d_z[base + g.atom_l]);
                delta = wrap_pi(val - cur);
              } else {
                ok = false;
              }
            }
            if (ok && fabs(delta) > 1e-7f) {
              float inv_len = rsqrt(len2);
              s_px = bx; s_py = by; s_pz = bz;
              s_ux = dx * inv_len; s_uy = dy * inv_len; s_uz = dz * inv_len;
              float c_val;
              s_s = sincos(delta, c_val);
              s_c = c_val;
              s_omc = 1.0f - c_val;
              s_start = g.member_start;
              s_count = g.member_count;
              s_valid = 1;
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_valid) {
      float px = s_px, py = s_py, pz = s_pz;
      float ux = s_ux, uy = s_uy, uz = s_uz;
      float c = s_c, s = s_s, omc = s_omc;
      int start = s_start, count = s_count;
      for (int i = int(tid); i < count; i += int(tg_size)) {
        int m = d_rot_members[start + i];
        if (m >= 0 && m < p.n_atoms) {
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
