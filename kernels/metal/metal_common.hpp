#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "protcad/gpu_energy.hpp"
#include "protcad/types.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace protcad {

// Fixed-point scale for exact 64-bit energy accumulation on Metal (2^24).
// Resolution: ~5.96e-8 kcal/mol; dynamic range: +/-5.5e11 kcal/mol before clamping.
constexpr double kMetalEnergyScale    = 16777216.0;
constexpr double kMetalInvEnergyScale = 1.0 / 16777216.0;

// ABI-locked 4-byte-aligned EnergyConfig mirror shared byte-for-byte with MSL.
struct MetalEnergyConfig {
  float    cutoff;
  float    switch_on;
  float    min_sep;
  float    vdw_14_scale;
  float    elec_14_scale;
  float    vdw_r_scale;
  float    charge_scale;
  int32_t  vdw_mode;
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
  int32_t  tether_backbone_only;
  float    clash_tolerance;
  int32_t  frozen_dielectric;

  uint32_t chain_mask_lo;
  uint32_t chain_mask_hi;
};

static_assert(sizeof(MetalEnergyConfig) == 50 * 4, "MetalEnergyConfig layout mismatch");
static_assert(sizeof(BondTerm) == 16, "BondTerm layout mismatch");
static_assert(sizeof(AngleTerm) == 20, "AngleTerm layout mismatch");
static_assert(sizeof(TorsionTerm) == 28, "TorsionTerm layout mismatch");
static_assert(sizeof(HBondDonor) == 20, "HBondDonor layout mismatch");
static_assert(sizeof(HBondAcceptor) == 20, "HBondAcceptor layout mismatch");
static_assert(sizeof(RotGroup) == 32, "RotGroup layout mismatch");

inline MetalEnergyConfig pack_metal_energy_config(const EnergyConfig& c) {
  MetalEnergyConfig m{};
  m.cutoff               = c.cutoff;
  m.switch_on            = c.switch_on;
  m.min_sep              = c.min_sep;
  m.vdw_14_scale         = c.vdw_14_scale;
  m.elec_14_scale        = c.elec_14_scale;
  m.vdw_r_scale          = c.vdw_r_scale;
  m.charge_scale         = c.charge_scale;
  m.vdw_mode             = static_cast<int32_t>(c.vdw_mode);
  m.soft_rep_alpha       = c.soft_rep_alpha;
  m.softcore_delta       = c.softcore_delta;

  m.probe_radius         = c.probe_radius;
  m.water_volume         = c.water_volume;
  m.occlusion_scale      = c.occlusion_scale;
  m.eps_in               = c.eps_in;
  m.eps_water            = c.eps_water;
  m.salt_kappa           = c.salt_kappa;
  m.cavity_lambda        = c.cavity_lambda;
  m.np_scale             = c.np_scale;
  m.apolar_q0            = c.apolar_q0;
  m.water_eps            = c.water_eps;
  m.temperature          = c.temperature;

  m.hbond_cutoff         = c.hbond_cutoff;
  m.hbond_switch_on      = c.hbond_switch_on;
  m.hbond_min_dist       = c.hbond_min_dist;
  m.hbond_r0_bb          = c.hbond_r0_bb;
  m.hbond_r0_sc          = c.hbond_r0_sc;
  m.hbond_r0_charged     = c.hbond_r0_charged;
  m.hbond_e0_bb          = c.hbond_e0_bb;
  m.hbond_e0_sc          = c.hbond_e0_sc;
  m.hbond_e0_charged     = c.hbond_e0_charged;
  m.hbond_burial_weight  = c.hbond_burial_weight;

  m.w_bond               = c.w_bond;
  m.w_angle              = c.w_angle;
  m.w_dihedral           = c.w_dihedral;
  m.w_improper           = c.w_improper;
  m.w_vdw                = c.w_vdw;
  m.w_vdw_atr            = c.w_vdw_atr;
  m.w_vdw_rep            = c.w_vdw_rep;
  m.w_elec               = c.w_elec;
  m.w_solv_polar         = c.w_solv_polar;
  m.w_solv_nonpolar      = c.w_solv_nonpolar;
  m.w_solv_entropy       = c.w_solv_entropy;
  m.w_hbond              = c.w_hbond;
  m.w_rot_entropy        = c.w_rot_entropy;

  m.tether_k             = c.tether_k;
  m.tether_backbone_only = c.tether_backbone_only;
  m.clash_tolerance      = c.clash_tolerance;
  m.frozen_dielectric    = c.frozen_dielectric;

  m.chain_mask_lo        = static_cast<uint32_t>(c.chain_mask & 0xffffffffULL);
  m.chain_mask_hi        = static_cast<uint32_t>(c.chain_mask >> 32);
  return m;
}

// Process-wide cached Metal device, command queue, and compiled compute pipelines.
struct MetalRuntime {
  id<MTLDevice>       device = nil;
  id<MTLCommandQueue> queue  = nil;

  // Energy pipelines
  id<MTLComputePipelineState> pso_fill_float            = nil;
  id<MTLComputePipelineState> pso_zero_batch_outputs    = nil;
  id<MTLComputePipelineState> pso_broadcast_slot        = nil;
  id<MTLComputePipelineState> pso_copy_slot             = nil;
  id<MTLComputePipelineState> pso_copy_slot_to_ref      = nil;
  id<MTLComputePipelineState> pso_tile_bboxes           = nil;
  id<MTLComputePipelineState> pso_lens_occlusion        = nil;
  id<MTLComputePipelineState> pso_lens_solvation_frozen = nil;
  id<MTLComputePipelineState> pso_lens_nonbonded_nf     = nil;
  id<MTLComputePipelineState> pso_lens_nonbonded_f      = nil;
  id<MTLComputePipelineState> pso_lens_forces           = nil;
  id<MTLComputePipelineState> pso_bonds                 = nil;
  id<MTLComputePipelineState> pso_angles                = nil;
  id<MTLComputePipelineState> pso_torsions              = nil;
  id<MTLComputePipelineState> pso_hbond                 = nil;
  id<MTLComputePipelineState> pso_tether                = nil;
  id<MTLComputePipelineState> pso_rot_entropy           = nil;

  // Optimizer pipelines
  id<MTLComputePipelineState> pso_apply_dihedrals_batch        = nil;
  id<MTLComputePipelineState> pso_set_residue_rotamers_batch   = nil;
  id<MTLComputePipelineState> pso_rigid_transform_batch        = nil;
  id<MTLComputePipelineState> pso_fire_step                    = nil;
  id<MTLComputePipelineState> pso_project_torques              = nil;
  id<MTLComputePipelineState> pso_apply_group_wave_slot        = nil;
  id<MTLComputePipelineState> pso_apply_group_list_sequential  = nil;
  id<MTLComputePipelineState> pso_copy_slots_range             = nil;
  id<MTLComputePipelineState> pso_commit_accepted_slots        = nil;
  id<MTLComputePipelineState> pso_apply_sa_proposals           = nil;

  static MetalRuntime& instance();
};

inline id<MTLBuffer> metal_alloc_shared(size_t bytes) {
  auto& rt = MetalRuntime::instance();
  const size_t alloc_bytes = std::max<size_t>(bytes, 16);
  id<MTLBuffer> buf = [rt.device newBufferWithLength:alloc_bytes
                                             options:MTLResourceStorageModeShared];
  if (!buf) {
    throw std::runtime_error("Metal newBufferWithLength failed (" + std::to_string(alloc_bytes) +
                             " bytes)");
  }
  return buf;
}

// Per-engine Metal buffer handles and command encoding state (pimpl behind GpuEnergyEngine::metal_).
struct MetalEngineState {
  float max_r_star = 4.0f;

  // Pending command buffer + compute encoder (mirrors CUDA stream semantics)
  id<MTLCommandBuffer>         cmd_buf        = nil;
  id<MTLComputeCommandEncoder> encoder        = nil;
  id<MTLCommandBuffer>         last_committed = nil;
  int                          queued_ops     = 0;

  // Per-atom static buffers (size = stride)
  id<MTLBuffer> b_r_star       = nil;
  id<MTLBuffer> b_eps_vdw      = nil;
  id<MTLBuffer> b_sqrt_eps_vdw = nil;
  id<MTLBuffer> b_charge       = nil;
  id<MTLBuffer> b_volume       = nil;
  id<MTLBuffer> b_born_radius  = nil;
  id<MTLBuffer> b_lens_born_b  = nil;
  id<MTLBuffer> b_rot_ent_atom = nil;
  id<MTLBuffer> b_chain_id     = nil;
  id<MTLBuffer> b_res_idx      = nil;
  id<MTLBuffer> b_is_backbone  = nil;
  id<MTLBuffer> b_is_hydrogen  = nil;
  id<MTLBuffer> b_ref_x        = nil;
  id<MTLBuffer> b_ref_y        = nil;
  id<MTLBuffer> b_ref_z        = nil;

  // Exclusions CSR
  id<MTLBuffer> b_excl_offset  = nil;
  id<MTLBuffer> b_excl_partner = nil;
  id<MTLBuffer> b_excl_type    = nil;

  // Bonded & H-bond & kinematics
  id<MTLBuffer> b_bonds       = nil;
  id<MTLBuffer> b_angles      = nil;
  id<MTLBuffer> b_dihedrals   = nil;
  id<MTLBuffer> b_impropers   = nil;
  id<MTLBuffer> b_hb_donors   = nil;
  id<MTLBuffer> b_hb_accept   = nil;
  id<MTLBuffer> b_rot_groups  = nil;
  id<MTLBuffer> b_rot_members = nil;

  // Batched dynamic buffers
  id<MTLBuffer> b_x            = nil;
  id<MTLBuffer> b_y            = nil;
  id<MTLBuffer> b_z            = nil;
  id<MTLBuffer> b_fx           = nil;
  id<MTLBuffer> b_fy           = nil;
  id<MTLBuffer> b_fz           = nil;
  id<MTLBuffer> b_eps_local    = nil;
  id<MTLBuffer> b_free_frac    = nil;
  id<MTLBuffer> b_df_docc      = nil;
  id<MTLBuffer> b_dE_docc      = nil;
  id<MTLBuffer> b_tile_bmin    = nil;
  id<MTLBuffer> b_tile_bmax    = nil;
  id<MTLBuffer> b_energies_i64 = nil;  // max_batch * NUM_ENERGY_TERMS * 8 bytes (2 x atomic_uint)
  id<MTLBuffer> b_nonfinite    = nil;  // max_batch * 4 bytes (atomic_uint)
  id<MTLBuffer> b_clashes      = nil;  // max_batch * 4 bytes (atomic_int)

  // Host-side double shadow buffer so GpuEnergyEngine::d_energies() remains valid if queried
  std::vector<double> host_energies_shadow;

  id<MTLComputeCommandEncoder> begin_compute() {
    if (!cmd_buf) {
      cmd_buf = [MetalRuntime::instance().queue commandBuffer];
      if (!cmd_buf) {
        throw std::runtime_error("Metal commandBuffer creation failed");
      }
      encoder = [cmd_buf computeCommandEncoder];
      queued_ops = 0;
    } else if (!encoder) {
      encoder = [cmd_buf computeCommandEncoder];
    }
    return encoder;
  }

  void note_dispatch() {
    ++queued_ops;
    if (queued_ops >= 160) {
      flush_async();
    }
  }

  void flush_async() {
    if (encoder) {
      [encoder endEncoding];
      encoder = nil;
    }
    if (cmd_buf) {
      [cmd_buf commit];
      last_committed = cmd_buf;
      cmd_buf = nil;
      queued_ops = 0;
    }
  }

  void sync() {
    flush_async();
    if (last_committed) {
      [last_committed waitUntilCompleted];
      if (last_committed.status == MTLCommandBufferStatusError) {
        NSError* err = last_committed.error;
        std::string msg = err ? err.localizedDescription.UTF8String : "unknown Metal GPU error";
        last_committed = nil;
        throw std::runtime_error("Metal command buffer error: " + msg);
      }
      last_committed = nil;
    }
  }
};

}  // namespace protcad
