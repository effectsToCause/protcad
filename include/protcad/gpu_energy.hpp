#pragma once

#include "protcad/types.hpp"

#ifndef PROTCAD_USE_METAL
#include <cuda_runtime.h>
#endif

#include <cstdint>
#include <string>
#include <vector>

namespace protcad {

#ifdef PROTCAD_USE_METAL
using GpuStream = void*;
struct MetalEngineState;
#else
using GpuStream = cudaStream_t;
#endif

// Indices into the per-batch double energy accumulator array (size NUM_ENERGY_TERMS per batch item)
enum EnergyTermIdx : int {
  TERM_BOND          = 0,
  TERM_ANGLE         = 1,
  TERM_DIHEDRAL      = 2,
  TERM_IMPROPER      = 3,
  TERM_VDW           = 4,
  TERM_ELEC          = 5,
  TERM_SOLV_POLAR    = 6,
  TERM_SOLV_NONPOLAR = 7,
  TERM_SOLV_ENTROPY  = 8,
  TERM_HBOND         = 9,
  TERM_TETHER        = 10,
  TERM_VDW_ATR       = 11,
  TERM_VDW_REP       = 12,
  TERM_ROT_ENTROPY   = 13,
  NUM_ENERGY_TERMS   = 14,
};

// GPU-resident molecular physics engine supporting batched evaluation of B conformations
// sharing a topology (rotamer candidates, MC replicas, FIRE walkers) with exact analytical forces
// under the ProtCAD 4.0 unified continuum-lens Hamiltonian.
class GpuEnergyEngine {
 public:
  GpuEnergyEngine() = default;
  ~GpuEnergyEngine();

  GpuEnergyEngine(const GpuEnergyEngine&) = delete;
  GpuEnergyEngine& operator=(const GpuEnergyEngine&) = delete;
  GpuEnergyEngine(GpuEnergyEngine&& other) noexcept;
  GpuEnergyEngine& operator=(GpuEnergyEngine&& other) noexcept;

  // Upload SystemTopology to GPU and allocate buffers for up to `max_batch` concurrent conformations.
  void upload_topology(const SystemTopology& sys, int max_batch = 1, GpuStream stream = nullptr);

  // Wait for all queued GPU operations on this engine to complete.
  void synchronize() const;

  // Human-readable active GPU device description (throws if no compatible GPU is available).
  static std::string device_name();

  // Fast in-place upload of updated per-atom physics parameters (charges, VDW, Born)
  // after calling ForceField::apply_atomic_param_set() without reallocating topology buffers.
  void update_atomic_params(const SystemTopology& sys);

  // Ensure batch capacity >= `batch_size` (reallocates per-batch buffers only if growing).
  void ensure_batch_capacity(int batch_size);

  // Copy host coordinates (size = n_atoms) into batch slot `batch_idx` (or broadcast to all B slots).
  void upload_coords(const float* hx, const float* hy, const float* hz,
                     int batch_idx = 0, bool broadcast_all = false);
  void upload_coords_from_topology(const SystemTopology& sys,
                                   int batch_idx = 0, bool broadcast_all = false);

  // Download coordinates from batch slot `batch_idx` back to host vectors (resized to n_atoms).
  void download_coords(std::vector<float>& hx, std::vector<float>& hy, std::vector<float>& hz,
                       int batch_idx = 0) const;

  // Download per-atom local dielectric values eps_i (from the most recent evaluation of batch_idx).
  void download_eps_local(std::vector<float>& heps, int batch_idx = 0) const;

  // Set reference coordinates for harmonic position tethering (defaults to uploaded topology coords).
  void set_reference_coords(const float* hx, const float* hy, const float* hz);
  void copy_slot_to_reference(int batch_idx = 0);

  // Copy one batch slot's coordinates into another slot (device-to-device, zero CPU roundtrip).
  void copy_slot(int src_batch_idx, int dst_batch_idx);
  // Broadcast slot 0's coordinates to slots [0 .. batch_size - 1] on GPU.
  void broadcast_slot0(int batch_size);

  // Core GPU physics evaluation across `batch_size` conformations in parallel.
  // If `compute_forces` is true, zeros and populates d_fx/d_fy/d_fz (size batch_size * stride).
  // Asynchronous on `stream_`; call `fetch_energies(batch_size)` to sync & download results.
  void launch_energy(int batch_size, const EnergyConfig& cfg, bool compute_forces = false);

  // Convenience synchronous single-conformation or batched evaluation.
  EnergyBreakdown              evaluate(const EnergyConfig& cfg, int batch_idx = 0);
  std::vector<EnergyBreakdown> evaluate_batch(int batch_size, const EnergyConfig& cfg);

  // Download energy breakdowns after an async launch_energy().
  std::vector<EnergyBreakdown> fetch_energies(int batch_size) const;

  // Download analytical forces (Fx, Fy, Fz) for batch slot `batch_idx` (for tests/verification).
  void download_forces(std::vector<float>& fx, std::vector<float>& fy, std::vector<float>& fz,
                       int batch_idx = 0) const;

  // Evaluate rigid-body binding energy (complex - receptor - ligand) for `batch_size` conformations.
  // `receptor_mask` and `ligand_mask` are chain bitmasks (e.g., (1ULL << chain_a)).
  std::vector<BindingEnergyResult> evaluate_binding_batch(int batch_size,
                                                          uint64_t receptor_mask,
                                                          uint64_t ligand_mask,
                                                          const EnergyConfig& cfg);

  // Accessors for GpuOptimizer (direct device memory access, zero host copies)
  int       n_atoms() const { return n_atoms_; }
  int       stride() const { return stride_; }        // n_atoms rounded up to multiple of 32
  int       num_tiles() const { return num_tiles_; }  // stride / 32
  int       max_batch() const { return max_batch_; }
  GpuStream stream() const { return stream_; }

#ifdef PROTCAD_USE_METAL
  MetalEngineState* metal_state() const { return metal_; }
#endif

  float*       d_x() { return d_x_; }
  float*       d_y() { return d_y_; }
  float*       d_z() { return d_z_; }
  const float* d_x() const { return d_x_; }
  const float* d_y() const { return d_y_; }
  const float* d_z() const { return d_z_; }

  float*       d_fx() { return d_fx_; }
  float*       d_fy() { return d_fy_; }
  float*       d_fz() { return d_fz_; }
  const float* d_fx() const { return d_fx_; }
  const float* d_fy() const { return d_fy_; }
  const float* d_fz() const { return d_fz_; }

  double*       d_energies() { return d_energies_; }
  const double* d_energies() const { return d_energies_; }

  const int*      d_chain_id() const { return d_chain_id_; }
  const uint8_t*  d_is_backbone() const { return d_is_backbone_; }
  const RotGroup* d_rot_groups() const { return d_rot_groups_; }
  const int*      d_rot_members() const { return d_rot_members_; }
  int             n_rot_groups() const { return n_rot_groups_; }

  void free_all();

 private:
  void alloc_batch_buffers(int batch_size);
  void free_batch_buffers();
  void launch_energy_range(int start_batch, int batch_size, const EnergyConfig& cfg,
                           bool compute_forces);

  int n_atoms_       = 0;
  int stride_        = 0;  // multiple of 32
  int num_tiles_     = 0;
  int max_batch_     = 0;
  int n_bonds_       = 0;
  int n_angles_      = 0;
  int n_dihedrals_   = 0;
  int n_impropers_   = 0;
  int n_hb_donors_   = 0;
  int n_hb_accept_   = 0;
  int n_rot_groups_  = 0;
  int n_rot_members_ = 0;

  GpuStream stream_ = nullptr;

#ifdef PROTCAD_USE_METAL
  MetalEngineState* metal_ = nullptr;
#endif

  // Per-atom static parameters (size = stride_)
  float*   d_r_star_       = nullptr;
  float*   d_eps_vdw_      = nullptr;
  float*   d_sqrt_eps_vdw_ = nullptr;
  float*   d_charge_       = nullptr;
  float*   d_volume_       = nullptr;
  float*   d_born_radius_  = nullptr;
  float*   d_lens_born_b_  = nullptr;
  float*   d_rot_ent_atom_ = nullptr;
  int*     d_chain_id_     = nullptr;
  int*     d_res_idx_      = nullptr;
  uint8_t* d_is_backbone_  = nullptr;
  uint8_t* d_is_hydrogen_  = nullptr;
  float*   d_ref_x_        = nullptr;
  float*   d_ref_y_        = nullptr;
  float*   d_ref_z_        = nullptr;

  // Exclusions CSR
  int*     d_excl_offset_  = nullptr;
  int*     d_excl_partner_ = nullptr;
  uint8_t* d_excl_type_    = nullptr;

  // Bonded terms
  BondTerm*    d_bonds_     = nullptr;
  AngleTerm*   d_angles_    = nullptr;
  TorsionTerm* d_dihedrals_ = nullptr;
  TorsionTerm* d_impropers_ = nullptr;

  // H-bond lists
  HBondDonor*    d_hb_donors_ = nullptr;
  HBondAcceptor* d_hb_accept_ = nullptr;

  // Kinematic rotation groups
  RotGroup* d_rot_groups_  = nullptr;
  int*      d_rot_members_ = nullptr;

  // Batched dynamic state (size = max_batch_ * stride_ unless noted)
  float*  d_x_         = nullptr;
  float*  d_y_         = nullptr;
  float*  d_z_         = nullptr;
  float*  d_fx_        = nullptr;
  float*  d_fy_        = nullptr;
  float*  d_fz_        = nullptr;
  float*  d_eps_local_ = nullptr;
  float*  d_free_frac_ = nullptr;
  float*  d_df_docc_   = nullptr;
  float*  d_dE_docc_   = nullptr;
  float*  d_tile_bmin_ = nullptr;  // float3 packed as 3 floats: max_batch * num_tiles * 3
  float*  d_tile_bmax_ = nullptr;  // max_batch * num_tiles * 3
  double* d_energies_  = nullptr;  // max_batch * NUM_ENERGY_TERMS
  int*    d_clashes_   = nullptr;  // max_batch
};

}  // namespace protcad
