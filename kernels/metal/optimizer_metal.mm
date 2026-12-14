#include "kernels/metal/metal_common.hpp"
#include "protcad/gpu_optimizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace protcad {

namespace {

constexpr int kMaxChis = 8;

struct ChiGroupList {
  int32_t g[kMaxChis];
};

struct RigidTransformParams {
  float tx, ty, tz;
  float rx, ry, rz;
};

struct FireBatchState {
  float   dt;
  float   alpha;
  int32_t n_pos;
  int32_t converged;
  float   rms_force;
  int32_t steps_taken;
};

struct SaProposal {
  int32_t mode;
  int32_t n_chis;
  int32_t groups[kMaxChis];
  float   values[kMaxChis];
};

struct ApplyDihedralsParams {
  int32_t stride;
  int32_t n_atoms;
  int32_t n_rot_groups;
};

struct SetRotamersParams {
  int32_t      stride;
  int32_t      n_atoms;
  int32_t      n_rot_groups;
  int32_t      slot_offset;
  int32_t      n_chis;
  ChiGroupList group_ids;
};

struct RigidLaunchParams {
  int32_t stride;
  int32_t n_atoms;
  int32_t target_chain;
};

struct FireLaunchParams {
  int32_t  stride;
  int32_t  n_atoms;
  int32_t  freeze_backbone;
  uint32_t chain_mask_lo;
  uint32_t chain_mask_hi;
  float    dt_min;
  float    dt_max;
  float    max_displacement;
  float    f_tol;
};

struct TorsionSlotParams {
  int32_t stride;
  int32_t n_atoms;
  int32_t slot_idx;
  int32_t offset;
  int32_t count;
};

struct SlotRangeParams {
  int32_t stride;
  int32_t n_atoms;
  int32_t src_offset;
  int32_t dst_offset;
};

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

void encode_copy_slots_range(MetalEngineState* ms, int stride, int n_atoms,
                             int count, int src_offset, int dst_offset) {
  auto& rt = MetalRuntime::instance();
  id<MTLComputeCommandEncoder> enc = ms->begin_compute();
  SlotRangeParams sp{stride, n_atoms, src_offset, dst_offset};
  [enc setComputePipelineState:rt.pso_copy_slots_range];
  [enc setBuffer:ms->b_x offset:0 atIndex:0];
  [enc setBuffer:ms->b_y offset:0 atIndex:1];
  [enc setBuffer:ms->b_z offset:0 atIndex:2];
  [enc setBytes:&sp length:sizeof(sp) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(count), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  ms->note_dispatch();
}

void encode_commit_accepted_slots(MetalEngineState* ms, int stride, int n_atoms,
                                  int count, id<MTLBuffer> b_accept,
                                  int src_offset, int dst_offset) {
  auto& rt = MetalRuntime::instance();
  id<MTLComputeCommandEncoder> enc = ms->begin_compute();
  SlotRangeParams sp{stride, n_atoms, src_offset, dst_offset};
  [enc setComputePipelineState:rt.pso_commit_accepted_slots];
  [enc setBuffer:ms->b_x offset:0 atIndex:0];
  [enc setBuffer:ms->b_y offset:0 atIndex:1];
  [enc setBuffer:ms->b_z offset:0 atIndex:2];
  [enc setBuffer:b_accept offset:0 atIndex:3];
  [enc setBytes:&sp length:sizeof(sp) atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(count), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  ms->note_dispatch();
}

void encode_apply_sa_proposals(MetalEngineState* ms, int stride, int n_atoms, int n_rot_groups,
                               int count, id<MTLBuffer> b_props) {
  auto& rt = MetalRuntime::instance();
  id<MTLComputeCommandEncoder> enc = ms->begin_compute();
  ApplyDihedralsParams ap{stride, n_atoms, n_rot_groups};
  [enc setComputePipelineState:rt.pso_apply_sa_proposals];
  [enc setBuffer:ms->b_x offset:0 atIndex:0];
  [enc setBuffer:ms->b_y offset:0 atIndex:1];
  [enc setBuffer:ms->b_z offset:0 atIndex:2];
  [enc setBuffer:ms->b_rot_groups offset:0 atIndex:3];
  [enc setBuffer:ms->b_rot_members offset:0 atIndex:4];
  [enc setBuffer:b_props offset:0 atIndex:5];
  [enc setBytes:&ap length:sizeof(ap) atIndex:6];
  [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(count), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  ms->note_dispatch();
}

}  // namespace

// ============================================================================
// GpuOptimizer Implementation (Metal)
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

  @autoreleasepool {
    MetalEngineState* ms = engine.metal_state();
    auto& rt = MetalRuntime::instance();

    id<MTLBuffer> b_gidx  = metal_alloc_shared(static_cast<size_t>(batch_size) * sizeof(int));
    id<MTLBuffer> b_delta = metal_alloc_shared(static_cast<size_t>(batch_size) * sizeof(float));
    std::memcpy(b_gidx.contents, d_group_idx, static_cast<size_t>(batch_size) * sizeof(int));
    std::memcpy(b_delta.contents, d_delta_rad, static_cast<size_t>(batch_size) * sizeof(float));

    id<MTLComputeCommandEncoder> enc = ms->begin_compute();
    ApplyDihedralsParams ap{engine.stride(), engine.n_atoms(), engine.n_rot_groups()};
    [enc setComputePipelineState:rt.pso_apply_dihedrals_batch];
    [enc setBuffer:ms->b_x offset:0 atIndex:0];
    [enc setBuffer:ms->b_y offset:0 atIndex:1];
    [enc setBuffer:ms->b_z offset:0 atIndex:2];
    [enc setBuffer:ms->b_rot_groups offset:0 atIndex:3];
    [enc setBuffer:ms->b_rot_members offset:0 atIndex:4];
    [enc setBuffer:b_gidx offset:0 atIndex:5];
    [enc setBuffer:b_delta offset:0 atIndex:6];
    [enc setBytes:&ap length:sizeof(ap) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(batch_size), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    ms->sync();
  }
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

  @autoreleasepool {
    MetalEngineState* ms = engine.metal_state();
    auto& rt = MetalRuntime::instance();

    id<MTLBuffer> b_params =
        metal_alloc_shared(static_cast<size_t>(batch_size) * sizeof(RigidTransformParams));
    RigidTransformParams* p_out = static_cast<RigidTransformParams*>(b_params.contents);
    for (int b = 0; b < batch_size; ++b) {
      p_out[b].tx = h_tx ? h_tx[b] : 0.0f;
      p_out[b].ty = h_ty ? h_ty[b] : 0.0f;
      p_out[b].tz = h_tz ? h_tz[b] : 0.0f;
      p_out[b].rx = h_rx ? h_rx[b] : 0.0f;
      p_out[b].ry = h_ry ? h_ry[b] : 0.0f;
      p_out[b].rz = h_rz ? h_rz[b] : 0.0f;
    }

    id<MTLComputeCommandEncoder> enc = ms->begin_compute();
    RigidLaunchParams rp{engine.stride(), engine.n_atoms(), target_chain};
    [enc setComputePipelineState:rt.pso_rigid_transform_batch];
    [enc setBuffer:ms->b_x offset:0 atIndex:0];
    [enc setBuffer:ms->b_y offset:0 atIndex:1];
    [enc setBuffer:ms->b_z offset:0 atIndex:2];
    [enc setBuffer:ms->b_chain_id offset:0 atIndex:3];
    [enc setBuffer:b_params offset:0 atIndex:4];
    [enc setBytes:&rp length:sizeof(rp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(batch_size), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ms->sync();
  }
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
    std::vector<float> target_chi_rad;
    std::vector<float> priors;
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

  @autoreleasepool {
    MetalEngineState* ms = engine.metal_state();
    auto& rt = MetalRuntime::instance();
    id<MTLBuffer> b_target_chi = metal_alloc_shared(max_chi_floats * sizeof(float));

    for (int sweep = 0; sweep < pack_cfg.n_sweeps; ++sweep) {
      EnergyConfig step_cfg = base_cfg;
      if (sweep == 0 && pack_cfg.use_soft_rep_first) {
        step_cfg.vdw_mode = VdwMode::SOFT_REP;
      }
      if (pack_cfg.frozen_dielectric) {
        EnergyConfig refresh_cfg = step_cfg;
        refresh_cfg.frozen_dielectric = 0;
        engine.launch_energy(1, refresh_cfg, false);
      }
      step_cfg.frozen_dielectric = pack_cfg.frozen_dielectric ? 1 : 0;

      for (const PackResPlan& plan : plans) {
        const int n_cand = plan.slot_offset + plan.n_lib_cand;
        // Ensure prior GPU work (if any) isn't still reading b_target_chi before overwriting.
        ms->sync();
        std::memcpy(b_target_chi.contents, plan.target_chi_rad.data(),
                    plan.target_chi_rad.size() * sizeof(float));

        engine.broadcast_slot0(n_cand);

        id<MTLComputeCommandEncoder> enc = ms->begin_compute();
        SetRotamersParams sp{};
        sp.stride       = engine.stride();
        sp.n_atoms      = engine.n_atoms();
        sp.n_rot_groups = engine.n_rot_groups();
        sp.slot_offset  = plan.slot_offset;
        sp.n_chis       = plan.n_chis;
        sp.group_ids    = plan.group_ids;

        [enc setComputePipelineState:rt.pso_set_residue_rotamers_batch];
        [enc setBuffer:ms->b_x offset:0 atIndex:0];
        [enc setBuffer:ms->b_y offset:0 atIndex:1];
        [enc setBuffer:ms->b_z offset:0 atIndex:2];
        [enc setBuffer:ms->b_rot_groups offset:0 atIndex:3];
        [enc setBuffer:ms->b_rot_members offset:0 atIndex:4];
        [enc setBuffer:b_target_chi offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(plan.n_lib_cand), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ms->note_dispatch();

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

  std::vector<FireBatchState> h_state(static_cast<size_t>(batch_size));

  @autoreleasepool {
    MetalEngineState* ms = engine.metal_state();
    auto& rt = MetalRuntime::instance();

    const size_t vel_elems = static_cast<size_t>(batch_size) * static_cast<size_t>(engine.stride());
    id<MTLBuffer> b_vx    = metal_alloc_shared(vel_elems * sizeof(float));
    id<MTLBuffer> b_vy    = metal_alloc_shared(vel_elems * sizeof(float));
    id<MTLBuffer> b_vz    = metal_alloc_shared(vel_elems * sizeof(float));
    id<MTLBuffer> b_state = metal_alloc_shared(static_cast<size_t>(batch_size) * sizeof(FireBatchState));

    std::memset(b_vx.contents, 0, vel_elems * sizeof(float));
    std::memset(b_vy.contents, 0, vel_elems * sizeof(float));
    std::memset(b_vz.contents, 0, vel_elems * sizeof(float));

    FireBatchState* st_ptr = static_cast<FireBatchState*>(b_state.contents);
    for (int b = 0; b < batch_size; ++b) {
      st_ptr[b].dt          = fire_cfg.dt_init;
      st_ptr[b].alpha       = 0.1f;
      st_ptr[b].n_pos       = 0;
      st_ptr[b].converged   = 0;
      st_ptr[b].rms_force   = 0.0f;
      st_ptr[b].steps_taken = 0;
    }

    EnergyConfig step_cfg = base_cfg;
    step_cfg.tether_k = fire_cfg.backbone_tether_k;
    step_cfg.tether_backbone_only = 1;
    step_cfg.vdw_mode = fire_cfg.use_soft_rep ? VdwMode::SOFT_REP : base_cfg.vdw_mode;

    const int refresh   = std::max(1, fire_cfg.dielectric_refresh);
    const int freeze_bb = fire_cfg.freeze_backbone ? 1 : 0;

    FireLaunchParams fp{};
    fp.stride           = engine.stride();
    fp.n_atoms          = engine.n_atoms();
    fp.freeze_backbone  = freeze_bb;
    fp.chain_mask_lo    = static_cast<uint32_t>(base_cfg.chain_mask & 0xffffffffULL);
    fp.chain_mask_hi    = static_cast<uint32_t>(base_cfg.chain_mask >> 32);
    fp.dt_min           = fire_cfg.dt_min;
    fp.dt_max           = fire_cfg.dt_max;
    fp.max_displacement = fire_cfg.max_displacement;
    fp.f_tol            = fire_cfg.f_tol;

    for (int s = 0; s < fire_cfg.max_steps; ++s) {
      step_cfg.frozen_dielectric = (s % refresh == 0) ? 0 : 1;
      engine.launch_energy(batch_size, step_cfg, /*compute_forces=*/true);

      id<MTLComputeCommandEncoder> enc = ms->begin_compute();
      [enc setComputePipelineState:rt.pso_fire_step];
      [enc setBuffer:ms->b_x offset:0 atIndex:0];
      [enc setBuffer:ms->b_y offset:0 atIndex:1];
      [enc setBuffer:ms->b_z offset:0 atIndex:2];
      [enc setBuffer:b_vx offset:0 atIndex:3];
      [enc setBuffer:b_vy offset:0 atIndex:4];
      [enc setBuffer:b_vz offset:0 atIndex:5];
      [enc setBuffer:ms->b_fx offset:0 atIndex:6];
      [enc setBuffer:ms->b_fy offset:0 atIndex:7];
      [enc setBuffer:ms->b_fz offset:0 atIndex:8];
      [enc setBuffer:ms->b_is_backbone offset:0 atIndex:9];
      [enc setBuffer:ms->b_chain_id offset:0 atIndex:10];
      [enc setBuffer:b_state offset:0 atIndex:11];
      [enc setBytes:&fp length:sizeof(fp) atIndex:12];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(batch_size), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      ms->note_dispatch();

      if (((s + 1) % 25 == 0) && ((s + 1) < fire_cfg.max_steps)) {
        ms->sync();
        bool all_done = true;
        for (int b = 0; b < batch_size; ++b) {
          if (!st_ptr[b].converged) {
            all_done = false;
            break;
          }
        }
        if (all_done) break;
      }
    }

    ms->sync();
    std::memcpy(h_state.data(), b_state.contents,
                static_cast<size_t>(batch_size) * sizeof(FireBatchState));
  }

  auto final_energies = engine.evaluate_batch(batch_size, exact_cfg);
  const double ms_elapsed = elapsed_ms_since(t0);
  for (int b = 0; b < batch_size; ++b) {
    summaries[b].final_energy = final_energies[b];
    summaries[b].steps_taken  = h_state[b].steps_taken;
    summaries[b].elapsed_ms   = ms_elapsed;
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

  struct WaveEntry {
    int active_pos;
    int group_idx;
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

  engine.ensure_batch_capacity(2);

  @autoreleasepool {
    MetalEngineState* ms = engine.metal_state();
    auto& rt = MetalRuntime::instance();

    id<MTLBuffer> b_active_groups = metal_alloc_shared(static_cast<size_t>(n_active) * sizeof(int));
    id<MTLBuffer> b_torques       = metal_alloc_shared(static_cast<size_t>(n_active) * sizeof(float));
    id<MTLBuffer> b_packed_groups = metal_alloc_shared(static_cast<size_t>(n_active) * sizeof(int));
    id<MTLBuffer> b_packed_deltas = metal_alloc_shared(static_cast<size_t>(n_active) * sizeof(float));

    std::memcpy(b_active_groups.contents, groups.data(), static_cast<size_t>(n_active) * sizeof(int));
    std::memcpy(b_packed_groups.contents, packed_groups.data(), static_cast<size_t>(n_active) * sizeof(int));

    const float* torques_ptr = static_cast<const float*>(b_torques.contents);
    float*       deltas_ptr  = static_cast<float*>(b_packed_deltas.contents);

    const int refresh = std::max(1, tcfg.dielectric_refresh);
    float step_rad = tcfg.step_rad;
    const float max_step = std::max(1e-4f, tcfg.max_step_rad);

    for (int s = 0; s < tcfg.max_steps; ++s) {
      EnergyConfig step_cfg = base_cfg;
      step_cfg.frozen_dielectric = (s % refresh == 0) ? 0 : 1;

      engine.launch_energy(1, step_cfg, /*compute_forces=*/true);

      {
        id<MTLComputeCommandEncoder> enc = ms->begin_compute();
        TorsionSlotParams tp{engine.stride(), engine.n_atoms(), 0, 0, n_active};
        [enc setComputePipelineState:rt.pso_project_torques];
        [enc setBuffer:ms->b_x offset:0 atIndex:0];
        [enc setBuffer:ms->b_y offset:0 atIndex:1];
        [enc setBuffer:ms->b_z offset:0 atIndex:2];
        [enc setBuffer:ms->b_fx offset:0 atIndex:3];
        [enc setBuffer:ms->b_fy offset:0 atIndex:4];
        [enc setBuffer:ms->b_fz offset:0 atIndex:5];
        [enc setBuffer:ms->b_rot_groups offset:0 atIndex:6];
        [enc setBuffer:ms->b_rot_members offset:0 atIndex:7];
        [enc setBuffer:b_active_groups offset:0 atIndex:8];
        [enc setBuffer:b_torques offset:0 atIndex:9];
        [enc setBytes:&tp length:sizeof(tp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_active), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        ms->note_dispatch();
      }

      auto cur_e_vec = engine.fetch_energies(1);  // syncs GPU!
      const double cur_E = cur_e_vec[0].total;

      double tau2_sum = 0.0;
      float max_abs_tau = 0.0f;
      for (int i = 0; i < n_active; ++i) {
        const float tau = torques_ptr[i];
        tau2_sum += static_cast<double>(tau) * static_cast<double>(tau);
        max_abs_tau = std::max(max_abs_tau, std::fabs(tau));
      }
      if (max_abs_tau < 1e-4f) break;

      const float rms_tau = static_cast<float>(std::sqrt(tau2_sum / static_cast<double>(n_active)));
      const float scale = std::max(1.0f, rms_tau);

      engine.copy_slot(0, 1);

      EnergyConfig trial_cfg = base_cfg;
      trial_cfg.frozen_dielectric = 1;

      bool accepted = false;
      for (int bt = 0; bt < 6; ++bt) {
        ms->sync();
        for (int i = 0; i < n_active; ++i) {
          const float raw = step_rad * (torques_ptr[packed_active_pos[i]] / scale);
          deltas_ptr[i] = std::clamp(raw, -max_step, max_step);
        }

        for (int c = 0; c < kMaxChis; ++c) {
          if (wave_count[c] <= 0) continue;
          id<MTLComputeCommandEncoder> enc = ms->begin_compute();
          TorsionSlotParams tp{engine.stride(), engine.n_atoms(), 0, wave_offset[c], wave_count[c]};
          [enc setComputePipelineState:rt.pso_apply_group_wave_slot];
          [enc setBuffer:ms->b_x offset:0 atIndex:0];
          [enc setBuffer:ms->b_y offset:0 atIndex:1];
          [enc setBuffer:ms->b_z offset:0 atIndex:2];
          [enc setBuffer:ms->b_rot_groups offset:0 atIndex:3];
          [enc setBuffer:ms->b_rot_members offset:0 atIndex:4];
          [enc setBuffer:b_packed_groups offset:0 atIndex:5];
          [enc setBuffer:b_packed_deltas offset:0 atIndex:6];
          [enc setBytes:&tp length:sizeof(tp) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(wave_count[c]), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
          ms->note_dispatch();
        }

        if (seq_count > 0) {
          id<MTLComputeCommandEncoder> enc = ms->begin_compute();
          TorsionSlotParams tp{engine.stride(), engine.n_atoms(), 0, seq_offset, seq_count};
          [enc setComputePipelineState:rt.pso_apply_group_list_sequential];
          [enc setBuffer:ms->b_x offset:0 atIndex:0];
          [enc setBuffer:ms->b_y offset:0 atIndex:1];
          [enc setBuffer:ms->b_z offset:0 atIndex:2];
          [enc setBuffer:ms->b_rot_groups offset:0 atIndex:3];
          [enc setBuffer:ms->b_rot_members offset:0 atIndex:4];
          [enc setBuffer:b_packed_groups offset:0 atIndex:5];
          [enc setBuffer:b_packed_deltas offset:0 atIndex:6];
          [enc setBytes:&tp length:sizeof(tp) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          ms->note_dispatch();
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

  const int total_slots = 2 * K + 1;
  const int best_slot   = 2 * K;
  engine.ensure_batch_capacity(total_slots);
  engine.broadcast_slot0(total_slots);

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

  EnergyConfig step_cfg = base_cfg;
  step_cfg.frozen_dielectric = 0;

  @autoreleasepool {
    MetalEngineState* ms = engine.metal_state();
    id<MTLBuffer> b_props  = metal_alloc_shared(static_cast<size_t>(K) * sizeof(SaProposal));
    id<MTLBuffer> b_accept = metal_alloc_shared(static_cast<size_t>(K) * sizeof(uint8_t));
    SaProposal* props_ptr  = static_cast<SaProposal*>(b_props.contents);
    uint8_t*    accept_ptr = static_cast<uint8_t*>(b_accept.contents);

    for (int sw = 0; sw < sa_cfg.n_sweeps; ++sw) {
      ms->sync();
      for (int k = 0; k < K; ++k) {
        const SaResInfo& info = movable[res_dist(rng)];
        SaProposal prop{};
        const bool do_rotamer =
            (info.rotamers != nullptr && info.n_rot_chis > 0 && uni01(rng) < 0.5);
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
        props_ptr[k] = prop;
      }

      encode_copy_slots_range(ms, engine.stride(), engine.n_atoms(), K, K, 0);
      encode_apply_sa_proposals(ms, engine.stride(), engine.n_atoms(), engine.n_rot_groups(), K, b_props);

      auto prop_energies = engine.evaluate_batch(K, step_cfg);

      int best_src = -1;
      for (int k = 0; k < K; ++k) {
        const double pe = prop_energies[k].total;
        const double dE = pe - cur_E[k];
        const bool accept = std::isfinite(pe) &&
                            (dE <= 0.0 || uni01(rng) < std::exp(-dE / (K_BOLTZMANN * temps[k])));
        accept_ptr[k] = accept ? 1 : 0;
        if (accept) {
          cur_E[k] = pe;
          if (pe < best_E) {
            best_E = pe;
            best_src = k;
          }
        }
      }

      encode_commit_accepted_slots(ms, engine.stride(), engine.n_atoms(), K, b_accept, 0, K);

      if (best_src >= 0) {
        engine.copy_slot(best_src, best_slot);
      }

      if (K >= 2 && ((sw + 1) % 5 == 0)) {
        const int start_k = ((sw / 5) % 2 == 0) ? 0 : 1;
        for (int k = start_k; k + 1 < K; k += 2) {
          const double beta_k = 1.0 / (K_BOLTZMANN * temps[k]);
          const double beta_n = 1.0 / (K_BOLTZMANN * temps[k + 1]);
          const double log_acc = (beta_k - beta_n) * (cur_E[k] - cur_E[k + 1]);
          if (log_acc >= 0.0 || uni01(rng) < std::exp(log_acc)) {
            engine.copy_slot(K + k, 0);
            engine.copy_slot(K + k + 1, K + k);
            engine.copy_slot(0, K + k + 1);
            std::swap(cur_E[k], cur_E[k + 1]);
          }
        }
      }

      ++summary.steps_taken;
    }
  }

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

  if (!pack_residues.empty() && pack_cfg.n_sweeps > 0) {
    auto pack_res = pack_rotamers(engine, sys, ff, pack_residues, base_cfg, pack_cfg);
    summary.steps_taken += pack_res.steps_taken;
    current_clashes = pack_res.final_energy.clashes;
  }

  if (current_clashes > 0 && fire_cfg.max_steps > 0) {
    FireConfig soft_cfg = fire_cfg;
    soft_cfg.max_steps = std::min(40, fire_cfg.max_steps);
    soft_cfg.use_soft_rep = true;
    auto soft_res = minimize_fire(engine, 1, base_cfg, soft_cfg);
    if (!soft_res.empty()) {
      summary.steps_taken += soft_res[0].steps_taken;
    }
  }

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

    const double t_start = std::max(1.0, static_cast<double>(ens_cfg.temp_start));
    const double t_end   = std::max(1.0, static_cast<double>(ens_cfg.temp_end));

    @autoreleasepool {
      MetalEngineState* ms = engine.metal_state();
      id<MTLBuffer> b_props  = metal_alloc_shared(static_cast<size_t>(K) * sizeof(SaProposal));
      id<MTLBuffer> b_accept = metal_alloc_shared(static_cast<size_t>(K) * sizeof(uint8_t));
      SaProposal* props_ptr  = static_cast<SaProposal*>(b_props.contents);
      uint8_t*    accept_ptr = static_cast<uint8_t*>(b_accept.contents);

      for (int sw = 0; sw < ens_cfg.mc_sweeps; ++sw) {
        const double temp = (ens_cfg.mc_sweeps > 1)
            ? (t_start * std::pow(t_end / t_start,
                                  static_cast<double>(sw) / static_cast<double>(ens_cfg.mc_sweeps - 1)))
            : t_end;
        const double inv_kbt = 1.0 / (K_BOLTZMANN * temp);

        ms->sync();
        props_ptr[0] = SaProposal{};
        props_ptr[0].mode = 0;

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
          props_ptr[k] = prop;
        }

        encode_copy_slots_range(ms, engine.stride(), engine.n_atoms(), K, K, 0);
        encode_apply_sa_proposals(ms, engine.stride(), engine.n_atoms(), engine.n_rot_groups(), K, b_props);

        auto prop_energies = engine.evaluate_batch(K, step_cfg);

        accept_ptr[0] = 0;
        for (int k = 1; k < K; ++k) {
          const double pe = prop_energies[k].total;
          const double dE = pe - cur_E[k];
          const bool accept = std::isfinite(pe) &&
                              (dE <= 0.0 || uni01(rng) < std::exp(-dE * inv_kbt));
          accept_ptr[k] = accept ? 1 : 0;
          if (accept) cur_E[k] = pe;
        }

        encode_commit_accepted_slots(ms, engine.stride(), engine.n_atoms(), K, b_accept, 0, K);
      }

      encode_copy_slots_range(ms, engine.stride(), engine.n_atoms(), K, K, 0);
      engine.copy_slot(anchor_slot, 0);
    }
  } else if (K > 1) {
    engine.broadcast_slot0(K);
  }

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

  // Backup lowest-E_complex replica coordinates so subsequent pack_rotamers calls cannot overwrite it.
  std::vector<float> best_x, best_y, best_z;
  engine.download_coords(best_x, best_y, best_z, min_cx_idx);

  auto restore_best_to_slot0 = [&]() {
    engine.upload_coords(best_x.data(), best_y.data(), best_z.data(), 0, false);
  };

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
      lig_fcfg.backbone_tether_k = 0.0f;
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

  restore_best_to_slot0();
  engine.copy_slot_to_reference(0);
  engine.synchronize();

  result.dg_flex_lig  = result.dg_mean + result.lig_strain;
  result.dg_flex_both = result.dg_mean + result.lig_strain + result.rec_strain;
  result.elapsed_ms   = elapsed_ms_since(t0);
  return result;
}

}  // namespace protcad
