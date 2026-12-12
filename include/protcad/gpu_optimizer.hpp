#pragma once

#include "protcad/forcefield.hpp"
#include "protcad/gpu_energy.hpp"
#include "protcad/types.hpp"

#include <cstdint>
#include <vector>

namespace protcad {

struct PackConfig {
  int   n_sweeps           = 2;      // ICM coordinate-descent sweeps over packable residues
  bool  include_current    = true;   // always include current conformation as candidate 0
  bool  expand_subrotamers = false;  // add +/- subrotamer_deg perturbations on chi1
  float subrotamer_deg     = 15.0f;
  float rotamer_prior_w    = 0.25f;  // weight on rotamer library -ln(p) prior energy
  bool  use_soft_rep_first = true;   // sweep 0 uses SOFT_REP to resolve initial mutation clashes
  bool  frozen_dielectric  = false;  // if true, skip per-candidate occlusion (faster, omits solvation delta)
};

struct FireConfig {
  int   max_steps          = 150;
  float dt_init            = 0.002f;  // initial pseudo-timestep
  float dt_max             = 0.010f;
  float dt_min             = 0.0002f;
  float max_displacement   = 0.08f;   // cap max per-atom displacement per step (A)
  float f_tol              = 0.5f;    // RMS force stop threshold (kcal/(mol*A))
  int   dielectric_refresh = 15;      // refresh local occlusion/dielectric every N steps
  float backbone_tether_k  = 5.0f;    // harmonic tether on backbone atoms (0 = unrestrained)
  bool  freeze_backbone    = false;   // hard-freeze backbone atoms (only move sidechains/H)
  bool  use_soft_rep       = false;   // use linearized soft repulsion during initial clash relief
};

struct TorsionMinConfig {
  int   max_steps          = 60;
  float step_rad           = 0.05f;  // initial angular step scale (rad)
  float max_step_rad       = 0.15f;  // clamp max dihedral step per iteration (rad)
  int   dielectric_refresh = 10;
};

struct SaReplicaConfig {
  int      n_replicas        = 32;
  int      n_sweeps          = 200;
  float    temp_min          = 300.0f;
  float    temp_max          = 1200.0f;
  float    chi_perturb_deg   = 20.0f;
  uint64_t seed              = 42;
  bool     frozen_dielectric = true;
};

struct OptimizeSummary {
  EnergyBreakdown initial_energy;
  EnergyBreakdown final_energy;
  int             steps_taken = 0;
  double          elapsed_ms  = 0.0;
};

struct EnsembleConfig {
  int      n_replicas         = 16;     // parallel GPU conformations (slot 0 preserved as relaxed anchor)
  int      mc_sweeps          = 20;     // parallel Metropolis sweeps around pack_residues
  float    temp_start         = 600.0f; // annealing start temperature (K)
  float    temp_end           = 300.0f; // sampling end temperature (K)
  float    chi_perturb_deg    = 18.0f;  // Gaussian chi perturbation std dev (deg)
  int      fire_steps         = 40;     // batched GPU FIRE refinement across all K replicas
  float    backbone_tether_k  = 5.0f;   // backbone harmonic tether during batched FIRE
  float    boltzmann_temp     = 300.0f; // temperature (K) for Boltzmann weighting
  uint64_t seed               = 42;
  bool     relax_unbound_lig  = true;   // relax isolated ligand (tether_k=0) to compute ligand strain
  bool     relax_unbound_rec  = false;  // relax isolated receptor local shell to compute receptor strain
  int      unbound_fire_steps = 60;     // FIRE steps for unbound ligand/receptor relaxation
};

struct EnsembleBindingResult {
  EnergyBreakdown mean_binding;     // unweighted mean across K replicas
  EnergyBreakdown boltz_binding;    // Boltzmann-weighted <dG>_beta by complex energy E_cx
  EnergyBreakdown min_cx_binding;   // binding breakdown of lowest-E_complex replica
  double          dg_mean      = 0.0;
  double          dg_boltz     = 0.0;
  double          dg_min_cx    = 0.0;
  double          dg_sd        = 0.0;  // std dev of dG_total across K replicas
  double          eff_samples  = 0.0;  // Kish effective sample size N_eff = (sum w)^2 / sum w^2
  double          lig_strain   = 0.0;  // E_lig_bound(best/mean) - E_lig_free_relaxed
  double          rec_strain   = 0.0;  // E_rec_bound(best/mean) - E_rec_free_relaxed
  double          dg_flex_lig  = 0.0;  // dg_mean + lig_strain
  double          dg_flex_both = 0.0;  // dg_mean + lig_strain + rec_strain
  double          elapsed_ms   = 0.0;
};

class GpuOptimizer {
 public:
  // Apply batched dihedral delta rotations on GPU.
  static void apply_dihedrals_batch(GpuEnergyEngine& engine,
                                    int batch_size,
                                    const int* d_group_idx,
                                    const float* d_delta_rad);

  // Apply batched rigid-body transform (translation + axis-angle rotation about chain COM)
  // to all atoms with chain_id == target_chain across `batch_size` slots.
  static void apply_rigid_transform_batch(GpuEnergyEngine& engine,
                                          int batch_size,
                                          int target_chain,
                                          const float* h_tx, const float* h_ty, const float* h_tz,
                                          const float* h_rx, const float* h_ry, const float* h_rz);

  // GPU Iterative Conditional Modes (ICM) rotamer packing over `pack_residues`.
  static OptimizeSummary pack_rotamers(GpuEnergyEngine& engine,
                                       const SystemTopology& sys,
                                       const ForceField& ff,
                                       const std::vector<int>& pack_residues,
                                       const EnergyConfig& base_cfg,
                                       const PackConfig& pack_cfg = {});

  // Batched GPU FIRE (Fast Inertial Relaxation Engine) minimization across `batch_size` slots
  // simultaneously using exact analytical Cartesian forces from GpuEnergyEngine.
  static std::vector<OptimizeSummary> minimize_fire(GpuEnergyEngine& engine,
                                                    int batch_size,
                                                    const EnergyConfig& base_cfg,
                                                    const FireConfig& fire_cfg = {});

  // GPU Torsion-space gradient descent on slot 0 over the specified `active_rot_groups`
  // (if empty, optimizes all chi rotation groups in the system).
  static OptimizeSummary minimize_torsion(GpuEnergyEngine& engine,
                                          const SystemTopology& sys,
                                          const std::vector<int>& active_rot_groups,
                                          const EnergyConfig& base_cfg,
                                          const TorsionMinConfig& tcfg = {});

  // GPU multi-replica Parallel Simulated Annealing over `pack_residues`.
  static OptimizeSummary sample_sa_replicas(GpuEnergyEngine& engine,
                                            const SystemTopology& sys,
                                            const ForceField& ff,
                                            const std::vector<int>& pack_residues,
                                            const EnergyConfig& base_cfg,
                                            const SaReplicaConfig& sa_cfg = {});

  // Full production relaxation pipeline on slot 0:
  //   1. GPU rotamer packing on `pack_residues` (soft-rep -> full LJ)
  //   2. Short soft-rep FIRE clash relief (if clashes > 0)
  //   3. Full-physics backbone-tethered FIRE minimization
  static OptimizeSummary relax_complex(GpuEnergyEngine& engine,
                                       const SystemTopology& sys,
                                       const ForceField& ff,
                                       const std::vector<int>& pack_residues,
                                       const EnergyConfig& base_cfg,
                                       const PackConfig& pack_cfg = {},
                                       const FireConfig& fire_cfg = {});

  // Batched GPU multi-replica ensemble binding energy + unbound ligand/receptor relaxation.
  static EnsembleBindingResult compute_ensemble_binding(
      GpuEnergyEngine& engine,
      const SystemTopology& sys,
      const ForceField& ff,
      const std::vector<int>& pack_residues,
      uint64_t receptor_mask,
      uint64_t ligand_mask,
      const EnergyConfig& base_cfg,
      const EnsembleConfig& ens_cfg = {});
};

}  // namespace protcad
