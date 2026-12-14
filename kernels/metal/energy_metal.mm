#include "kernels/metal/metal_common.hpp"
#include "metal_shaders_embed.hpp"
#include "protcad/gpu_energy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace protcad {

namespace {

struct FillFloatParams {
  uint32_t n;
  float    val;
};

struct ZeroBatchParams {
  int32_t start_batch;
  int32_t batch_size;
  int32_t stride;
  int32_t compute_forces;
};

struct BroadcastParams {
  int32_t stride;
  int32_t src_slot;
  int32_t dst_slot;
  int32_t batch_size;
};

struct EnergyLaunchParams {
  int32_t           n_atoms;
  int32_t           stride;
  int32_t           num_tiles;
  int32_t           start_batch;
  int32_t           batch_size;
  int32_t           n_items;
  int32_t           n_acceptors;
  int32_t           term_idx;
  int32_t           compute_forces;
  float             max_r_star;
  float             weight;
  int32_t           flag;
  MetalEnergyConfig cfg;
};

id<MTLLibrary> compile_metal_source(id<MTLDevice> dev, const char* src, const char* label) {
  @autoreleasepool {
    NSError* err = nil;
    NSString* ns_src = [NSString stringWithUTF8String:src];
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion3_2;
    if (@available(macOS 15.0, *)) {
      opts.mathMode = MTLMathModeSafe;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    id<MTLLibrary> lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
    if (!lib) {
      std::string msg = err ? err.localizedDescription.UTF8String : "unknown compile error";
      throw std::runtime_error(std::string("Metal shader compile failed (") + label + "): " + msg);
    }
    return lib;
  }
}

id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
  @autoreleasepool {
    NSString* fn_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) {
      throw std::runtime_error(std::string("Metal function not found: ") + name);
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
      std::string msg = err ? err.localizedDescription.UTF8String : "unknown PSO error";
      throw std::runtime_error(std::string("Metal PSO creation failed (") + name + "): " + msg);
    }
    return pso;
  }
}

template <typename T>
id<MTLBuffer> alloc_and_upload_padded_mtl(const std::vector<T>& host_vec, int padded_n) {
  const size_t n = static_cast<size_t>(std::max(padded_n, 0));
  id<MTLBuffer> buf = metal_alloc_shared(n * sizeof(T));
  if (n > 0) {
    std::memset(buf.contents, 0, n * sizeof(T));
    const size_t copy_n = std::min(host_vec.size(), n);
    if (copy_n > 0) {
      std::memcpy(buf.contents, host_vec.data(), copy_n * sizeof(T));
    }
  }
  return buf;
}

template <typename T>
id<MTLBuffer> alloc_and_upload_vec_mtl(const std::vector<T>& host_vec) {
  id<MTLBuffer> buf = metal_alloc_shared(host_vec.size() * sizeof(T));
  if (!host_vec.empty()) {
    std::memcpy(buf.contents, host_vec.data(), host_vec.size() * sizeof(T));
  }
  return buf;
}

template <typename T>
void upload_padded_inplace_mtl(id<MTLBuffer> buf, const std::vector<T>& host_vec, int padded_n) {
  if (!buf || padded_n <= 0) return;
  const size_t n = static_cast<size_t>(padded_n);
  const size_t copy_n = std::min(host_vec.size(), n);
  if (copy_n > 0) {
    std::memcpy(buf.contents, host_vec.data(), copy_n * sizeof(T));
  }
  if (copy_n < n) {
    std::memset(static_cast<T*>(buf.contents) + copy_n, 0, (n - copy_n) * sizeof(T));
  }
}

inline EnergyBreakdown unpack_metal_energy(const uint32_t* energies_u32,
                                           uint32_t nonfinite_flag,
                                           int clashes,
                                           double* shadow_row) {
  double row[NUM_ENERGY_TERMS] = {};
  if (nonfinite_flag != 0u) {
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    for (int t = 0; t < NUM_ENERGY_TERMS; ++t) row[t] = nan_v;
  } else {
    for (int t = 0; t < NUM_ENERGY_TERMS; ++t) {
      const uint64_t u = static_cast<uint64_t>(energies_u32[2 * t + 0]) |
                         (static_cast<uint64_t>(energies_u32[2 * t + 1]) << 32);
      int64_t s = 0;
      std::memcpy(&s, &u, sizeof(int64_t));
      row[t] = static_cast<double>(s) * kMetalInvEnergyScale;
    }
  }
  if (shadow_row) {
    std::memcpy(shadow_row, row, sizeof(row));
  }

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
// MetalRuntime Singleton
// ============================================================================

MetalRuntime& MetalRuntime::instance() {
  static MetalRuntime rt;
  static std::once_flag init_flag;
  std::call_once(init_flag, [&]() {
    @autoreleasepool {
      rt.device = MTLCreateSystemDefaultDevice();
      if (!rt.device) {
        throw std::runtime_error("No Metal GPU device available");
      }
      rt.queue = [rt.device newCommandQueue];
      if (!rt.queue) {
        throw std::runtime_error("Metal newCommandQueue failed");
      }

      id<MTLLibrary> en_lib =
          compile_metal_source(rt.device, kMetalEnergyShaderSource, "energy_kernels.metal");
      id<MTLLibrary> opt_lib =
          compile_metal_source(rt.device, kMetalOptimizerShaderSource, "optimizer_kernels.metal");

      rt.pso_fill_float            = make_pso(rt.device, en_lib, "k_fill_float");
      rt.pso_zero_batch_outputs    = make_pso(rt.device, en_lib, "k_zero_batch_outputs");
      rt.pso_broadcast_slot        = make_pso(rt.device, en_lib, "k_broadcast_slot");
      rt.pso_copy_slot             = make_pso(rt.device, en_lib, "k_copy_slot");
      rt.pso_copy_slot_to_ref      = make_pso(rt.device, en_lib, "k_copy_slot_to_ref");
      rt.pso_tile_bboxes           = make_pso(rt.device, en_lib, "k_tile_bboxes");
      rt.pso_lens_occlusion        = make_pso(rt.device, en_lib, "k_lens_occlusion");
      rt.pso_lens_solvation_frozen = make_pso(rt.device, en_lib, "k_lens_solvation_frozen");
      rt.pso_lens_nonbonded_nf     = make_pso(rt.device, en_lib, "k_lens_nonbonded_noforce");
      rt.pso_lens_nonbonded_f      = make_pso(rt.device, en_lib, "k_lens_nonbonded_force");
      rt.pso_lens_forces           = make_pso(rt.device, en_lib, "k_lens_forces");
      rt.pso_bonds                 = make_pso(rt.device, en_lib, "k_bonds");
      rt.pso_angles                = make_pso(rt.device, en_lib, "k_angles");
      rt.pso_torsions              = make_pso(rt.device, en_lib, "k_torsions");
      rt.pso_hbond                 = make_pso(rt.device, en_lib, "k_hbond");
      rt.pso_tether                = make_pso(rt.device, en_lib, "k_tether");
      rt.pso_rot_entropy           = make_pso(rt.device, en_lib, "k_rot_entropy");

      rt.pso_apply_dihedrals_batch       = make_pso(rt.device, opt_lib, "k_apply_dihedrals_batch");
      rt.pso_set_residue_rotamers_batch  = make_pso(rt.device, opt_lib, "k_set_residue_rotamers_batch");
      rt.pso_rigid_transform_batch       = make_pso(rt.device, opt_lib, "k_rigid_transform_batch");
      rt.pso_fire_step                   = make_pso(rt.device, opt_lib, "k_fire_step");
      rt.pso_project_torques             = make_pso(rt.device, opt_lib, "k_project_torques");
      rt.pso_apply_group_wave_slot       = make_pso(rt.device, opt_lib, "k_apply_group_wave_slot");
      rt.pso_apply_group_list_sequential = make_pso(rt.device, opt_lib, "k_apply_group_list_sequential");
      rt.pso_copy_slots_range            = make_pso(rt.device, opt_lib, "k_copy_slots_range");
      rt.pso_commit_accepted_slots       = make_pso(rt.device, opt_lib, "k_commit_accepted_slots");
      rt.pso_apply_sa_proposals          = make_pso(rt.device, opt_lib, "k_apply_sa_proposals");
    }
  });
  return rt;
}

// ============================================================================
// GpuEnergyEngine Lifecycle & Memory Management (Metal)
// ============================================================================

void GpuEnergyEngine::synchronize() const {
  if (metal_) {
    @autoreleasepool {
      metal_->sync();
    }
  }
}

std::string GpuEnergyEngine::device_name() {
  @autoreleasepool {
    auto& rt = MetalRuntime::instance();
    std::string name = rt.device.name ? rt.device.name.UTF8String : "Apple GPU";
    return name + " (Metal unified memory)";
  }
}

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
      metal_(other.metal_),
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
  other.n_atoms_ = other.stride_ = other.num_tiles_ = other.max_batch_ = 0;
  other.n_bonds_ = other.n_angles_ = other.n_dihedrals_ = other.n_impropers_ = 0;
  other.n_hb_donors_ = other.n_hb_accept_ = other.n_rot_groups_ = other.n_rot_members_ = 0;
  other.stream_ = nullptr;
  other.metal_ = nullptr;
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
  if (metal_) {
    @autoreleasepool {
      metal_->sync();
      metal_->b_x            = nil;
      metal_->b_y            = nil;
      metal_->b_z            = nil;
      metal_->b_fx           = nil;
      metal_->b_fy           = nil;
      metal_->b_fz           = nil;
      metal_->b_eps_local    = nil;
      metal_->b_free_frac    = nil;
      metal_->b_df_docc      = nil;
      metal_->b_dE_docc      = nil;
      metal_->b_tile_bmin    = nil;
      metal_->b_tile_bmax    = nil;
      metal_->b_energies_i64 = nil;
      metal_->b_nonfinite    = nil;
      metal_->b_clashes      = nil;
      metal_->host_energies_shadow.clear();
    }
  }
  d_x_ = d_y_ = d_z_ = nullptr;
  d_fx_ = d_fy_ = d_fz_ = nullptr;
  d_eps_local_ = d_free_frac_ = d_df_docc_ = d_dE_docc_ = nullptr;
  d_tile_bmin_ = d_tile_bmax_ = nullptr;
  d_energies_ = nullptr;
  d_clashes_ = nullptr;
  max_batch_ = 0;
}

void GpuEnergyEngine::free_all() {
  free_batch_buffers();
  if (metal_) {
    @autoreleasepool {
      delete metal_;
      metal_ = nullptr;
    }
  }
  d_r_star_ = d_eps_vdw_ = d_sqrt_eps_vdw_ = d_charge_ = d_volume_ = nullptr;
  d_born_radius_ = d_lens_born_b_ = d_rot_ent_atom_ = nullptr;
  d_chain_id_ = d_res_idx_ = nullptr;
  d_is_backbone_ = d_is_hydrogen_ = nullptr;
  d_ref_x_ = d_ref_y_ = d_ref_z_ = nullptr;
  d_excl_offset_ = d_excl_partner_ = nullptr;
  d_excl_type_ = nullptr;
  d_bonds_ = nullptr;
  d_angles_ = nullptr;
  d_dihedrals_ = d_impropers_ = nullptr;
  d_hb_donors_ = nullptr;
  d_hb_accept_ = nullptr;
  d_rot_groups_ = nullptr;
  d_rot_members_ = nullptr;
  n_atoms_ = stride_ = num_tiles_ = 0;
  n_bonds_ = n_angles_ = n_dihedrals_ = n_impropers_ = 0;
  n_hb_donors_ = n_hb_accept_ = n_rot_groups_ = n_rot_members_ = 0;
}

void GpuEnergyEngine::alloc_batch_buffers(int batch_size) {
  @autoreleasepool {
    if (!metal_) metal_ = new MetalEngineState();
    metal_->sync();

    if (batch_size <= 0) batch_size = 1;
    const int old_batch = max_batch_;

    const size_t n_atom_slots = static_cast<size_t>(batch_size) * static_cast<size_t>(stride_);
    const size_t n_tile3      = static_cast<size_t>(batch_size) * static_cast<size_t>(num_tiles_) * 3;
    const size_t n_en_u32     = static_cast<size_t>(batch_size) * NUM_ENERGY_TERMS * 2;

    const size_t fbytes = n_atom_slots * sizeof(float);
    id<MTLBuffer> new_x    = metal_alloc_shared(fbytes);
    id<MTLBuffer> new_y    = metal_alloc_shared(fbytes);
    id<MTLBuffer> new_z    = metal_alloc_shared(fbytes);
    id<MTLBuffer> new_fx   = metal_alloc_shared(fbytes);
    id<MTLBuffer> new_fy   = metal_alloc_shared(fbytes);
    id<MTLBuffer> new_fz   = metal_alloc_shared(fbytes);
    id<MTLBuffer> new_eps  = metal_alloc_shared(fbytes);
    id<MTLBuffer> new_free = metal_alloc_shared(fbytes);
    id<MTLBuffer> new_df   = metal_alloc_shared(fbytes);
    id<MTLBuffer> new_dE   = metal_alloc_shared(fbytes);

    if (n_atom_slots > 0) {
      std::memset(new_x.contents, 0, fbytes);
      std::memset(new_y.contents, 0, fbytes);
      std::memset(new_z.contents, 0, fbytes);
      std::memset(new_fx.contents, 0, fbytes);
      std::memset(new_fy.contents, 0, fbytes);
      std::memset(new_fz.contents, 0, fbytes);
      std::memset(new_df.contents, 0, fbytes);
      std::memset(new_dE.contents, 0, fbytes);
      float* eps_p  = static_cast<float*>(new_eps.contents);
      float* free_p = static_cast<float*>(new_free.contents);
      std::fill(eps_p, eps_p + n_atom_slots, 4.0f);
      std::fill(free_p, free_p + n_atom_slots, 1.0f);
    }

    id<MTLBuffer> new_bmin = metal_alloc_shared(n_tile3 * sizeof(float));
    id<MTLBuffer> new_bmax = metal_alloc_shared(n_tile3 * sizeof(float));
    id<MTLBuffer> new_en   = metal_alloc_shared(n_en_u32 * sizeof(uint32_t));
    id<MTLBuffer> new_nf   = metal_alloc_shared(static_cast<size_t>(batch_size) * sizeof(uint32_t));
    id<MTLBuffer> new_cl   = metal_alloc_shared(static_cast<size_t>(batch_size) * sizeof(int));

    std::memset(new_en.contents, 0, n_en_u32 * sizeof(uint32_t));
    std::memset(new_nf.contents, 0, static_cast<size_t>(batch_size) * sizeof(uint32_t));
    std::memset(new_cl.contents, 0, static_cast<size_t>(batch_size) * sizeof(int));

    if (old_batch > 0 && stride_ > 0 && metal_->b_x) {
      const int keep_b = std::min(old_batch, batch_size);
      const size_t copy_bytes = static_cast<size_t>(keep_b) * stride_ * sizeof(float);
      std::memcpy(new_x.contents, metal_->b_x.contents, copy_bytes);
      std::memcpy(new_y.contents, metal_->b_y.contents, copy_bytes);
      std::memcpy(new_z.contents, metal_->b_z.contents, copy_bytes);
      std::memcpy(new_eps.contents, metal_->b_eps_local.contents, copy_bytes);
      std::memcpy(new_free.contents, metal_->b_free_frac.contents, copy_bytes);
    }

    metal_->b_x            = new_x;
    metal_->b_y            = new_y;
    metal_->b_z            = new_z;
    metal_->b_fx           = new_fx;
    metal_->b_fy           = new_fy;
    metal_->b_fz           = new_fz;
    metal_->b_eps_local    = new_eps;
    metal_->b_free_frac    = new_free;
    metal_->b_df_docc      = new_df;
    metal_->b_dE_docc      = new_dE;
    metal_->b_tile_bmin    = new_bmin;
    metal_->b_tile_bmax    = new_bmax;
    metal_->b_energies_i64 = new_en;
    metal_->b_nonfinite    = new_nf;
    metal_->b_clashes      = new_cl;
    metal_->host_energies_shadow.assign(static_cast<size_t>(batch_size) * NUM_ENERGY_TERMS, 0.0);

    d_x_         = static_cast<float*>(new_x.contents);
    d_y_         = static_cast<float*>(new_y.contents);
    d_z_         = static_cast<float*>(new_z.contents);
    d_fx_        = static_cast<float*>(new_fx.contents);
    d_fy_        = static_cast<float*>(new_fy.contents);
    d_fz_        = static_cast<float*>(new_fz.contents);
    d_eps_local_ = static_cast<float*>(new_eps.contents);
    d_free_frac_ = static_cast<float*>(new_free.contents);
    d_df_docc_   = static_cast<float*>(new_df.contents);
    d_dE_docc_   = static_cast<float*>(new_dE.contents);
    d_tile_bmin_ = static_cast<float*>(new_bmin.contents);
    d_tile_bmax_ = static_cast<float*>(new_bmax.contents);
    d_energies_  = metal_->host_energies_shadow.data();
    d_clashes_   = static_cast<int*>(new_cl.contents);
    max_batch_   = batch_size;
  }
}

void GpuEnergyEngine::ensure_batch_capacity(int batch_size) {
  if (batch_size > max_batch_) {
    alloc_batch_buffers(batch_size);
  }
}

void GpuEnergyEngine::upload_topology(const SystemTopology& sys, int max_batch, GpuStream stream) {
  @autoreleasepool {
    free_all();
    stream_ = stream;
    (void)MetalRuntime::instance();
    metal_ = new MetalEngineState();

    n_atoms_       = sys.n_atoms;
    stride_        = (n_atoms_ > 0) ? ((n_atoms_ + 31) / 32) * 32 : 0;
    num_tiles_     = stride_ / 32;
    n_bonds_       = static_cast<int>(sys.bonds.size());
    n_angles_      = static_cast<int>(sys.angles.size());
    n_dihedrals_   = static_cast<int>(sys.dihedrals.size());
    n_impropers_   = static_cast<int>(sys.impropers.size());
    n_hb_donors_   = static_cast<int>(sys.hb_donors.size());
    n_hb_accept_   = static_cast<int>(sys.hb_acceptors.size());
    n_rot_groups_  = static_cast<int>(sys.rot_groups.size());
    n_rot_members_ = static_cast<int>(sys.rot_members.size());

    std::vector<float> h_sqrt_eps(n_atoms_, 0.0f);
    float max_r_star = 0.0f;
    for (int i = 0; i < n_atoms_; ++i) {
      h_sqrt_eps[i] = std::sqrt(std::max(sys.eps[i], 0.0f));
      if (sys.r_star[i] > max_r_star) max_r_star = sys.r_star[i];
    }
    metal_->max_r_star = std::max(max_r_star, 2.5f);

    metal_->b_r_star       = alloc_and_upload_padded_mtl(sys.r_star, stride_);
    metal_->b_eps_vdw      = alloc_and_upload_padded_mtl(sys.eps, stride_);
    metal_->b_sqrt_eps_vdw = alloc_and_upload_padded_mtl(h_sqrt_eps, stride_);
    metal_->b_charge       = alloc_and_upload_padded_mtl(sys.charge, stride_);
    metal_->b_volume       = alloc_and_upload_padded_mtl(sys.volume, stride_);
    metal_->b_born_radius  = alloc_and_upload_padded_mtl(sys.born_radius, stride_);
    metal_->b_lens_born_b  = alloc_and_upload_padded_mtl(sys.lens_born_b, stride_);
    metal_->b_rot_ent_atom = alloc_and_upload_padded_mtl(sys.rot_ent_atom, stride_);
    metal_->b_chain_id     = alloc_and_upload_padded_mtl(sys.chain_id, stride_);
    metal_->b_res_idx      = alloc_and_upload_padded_mtl(sys.res_idx, stride_);
    metal_->b_is_backbone  = alloc_and_upload_padded_mtl(sys.is_backbone, stride_);
    metal_->b_is_hydrogen  = alloc_and_upload_padded_mtl(sys.is_hydrogen, stride_);
    metal_->b_ref_x        = alloc_and_upload_padded_mtl(sys.x, stride_);
    metal_->b_ref_y        = alloc_and_upload_padded_mtl(sys.y, stride_);
    metal_->b_ref_z        = alloc_and_upload_padded_mtl(sys.z, stride_);

    if (!sys.excl_offset.empty()) {
      metal_->b_excl_offset = alloc_and_upload_vec_mtl(sys.excl_offset);
    } else {
      std::vector<int> zero_off(static_cast<size_t>(std::max(n_atoms_, 0)) + 1, 0);
      metal_->b_excl_offset = alloc_and_upload_vec_mtl(zero_off);
    }
    metal_->b_excl_partner = alloc_and_upload_vec_mtl(sys.excl_partner);
    metal_->b_excl_type    = alloc_and_upload_vec_mtl(sys.excl_type);

    metal_->b_bonds       = alloc_and_upload_vec_mtl(sys.bonds);
    metal_->b_angles      = alloc_and_upload_vec_mtl(sys.angles);
    metal_->b_dihedrals   = alloc_and_upload_vec_mtl(sys.dihedrals);
    metal_->b_impropers   = alloc_and_upload_vec_mtl(sys.impropers);
    metal_->b_hb_donors   = alloc_and_upload_vec_mtl(sys.hb_donors);
    metal_->b_hb_accept   = alloc_and_upload_vec_mtl(sys.hb_acceptors);
    metal_->b_rot_groups  = alloc_and_upload_vec_mtl(sys.rot_groups);
    metal_->b_rot_members = alloc_and_upload_vec_mtl(sys.rot_members);

    d_r_star_       = static_cast<float*>(metal_->b_r_star.contents);
    d_eps_vdw_      = static_cast<float*>(metal_->b_eps_vdw.contents);
    d_sqrt_eps_vdw_ = static_cast<float*>(metal_->b_sqrt_eps_vdw.contents);
    d_charge_       = static_cast<float*>(metal_->b_charge.contents);
    d_volume_       = static_cast<float*>(metal_->b_volume.contents);
    d_born_radius_  = static_cast<float*>(metal_->b_born_radius.contents);
    d_lens_born_b_  = static_cast<float*>(metal_->b_lens_born_b.contents);
    d_rot_ent_atom_ = static_cast<float*>(metal_->b_rot_ent_atom.contents);
    d_chain_id_     = static_cast<int*>(metal_->b_chain_id.contents);
    d_res_idx_      = static_cast<int*>(metal_->b_res_idx.contents);
    d_is_backbone_  = static_cast<uint8_t*>(metal_->b_is_backbone.contents);
    d_is_hydrogen_  = static_cast<uint8_t*>(metal_->b_is_hydrogen.contents);
    d_ref_x_        = static_cast<float*>(metal_->b_ref_x.contents);
    d_ref_y_        = static_cast<float*>(metal_->b_ref_y.contents);
    d_ref_z_        = static_cast<float*>(metal_->b_ref_z.contents);
    d_excl_offset_  = static_cast<int*>(metal_->b_excl_offset.contents);
    d_excl_partner_ = static_cast<int*>(metal_->b_excl_partner.contents);
    d_excl_type_    = static_cast<uint8_t*>(metal_->b_excl_type.contents);
    d_bonds_        = static_cast<BondTerm*>(metal_->b_bonds.contents);
    d_angles_       = static_cast<AngleTerm*>(metal_->b_angles.contents);
    d_dihedrals_    = static_cast<TorsionTerm*>(metal_->b_dihedrals.contents);
    d_impropers_    = static_cast<TorsionTerm*>(metal_->b_impropers.contents);
    d_hb_donors_    = static_cast<HBondDonor*>(metal_->b_hb_donors.contents);
    d_hb_accept_    = static_cast<HBondAcceptor*>(metal_->b_hb_accept.contents);
    d_rot_groups_   = static_cast<RotGroup*>(metal_->b_rot_groups.contents);
    d_rot_members_  = static_cast<int*>(metal_->b_rot_members.contents);

    alloc_batch_buffers(std::max(1, max_batch));
    if (n_atoms_ > 0) {
      upload_coords(sys.x.data(), sys.y.data(), sys.z.data(), 0, true);
    }
    metal_->sync();
  }
}

void GpuEnergyEngine::update_atomic_params(const SystemTopology& sys) {
  if (sys.n_atoms != n_atoms_) {
    throw std::invalid_argument("GpuEnergyEngine::update_atomic_params: n_atoms mismatch");
  }
  if (n_atoms_ == 0 || !metal_) return;

  @autoreleasepool {
    metal_->sync();
    std::vector<float> h_sqrt_eps(n_atoms_, 0.0f);
    float max_r_star = 0.0f;
    for (int i = 0; i < n_atoms_; ++i) {
      h_sqrt_eps[i] = std::sqrt(std::max(sys.eps[i], 0.0f));
      if (sys.r_star[i] > max_r_star) max_r_star = sys.r_star[i];
    }
    metal_->max_r_star = std::max(max_r_star, 2.5f);

    upload_padded_inplace_mtl(metal_->b_r_star, sys.r_star, stride_);
    upload_padded_inplace_mtl(metal_->b_eps_vdw, sys.eps, stride_);
    upload_padded_inplace_mtl(metal_->b_sqrt_eps_vdw, h_sqrt_eps, stride_);
    upload_padded_inplace_mtl(metal_->b_charge, sys.charge, stride_);
    upload_padded_inplace_mtl(metal_->b_volume, sys.volume, stride_);
    upload_padded_inplace_mtl(metal_->b_born_radius, sys.born_radius, stride_);
    upload_padded_inplace_mtl(metal_->b_lens_born_b, sys.lens_born_b, stride_);
    upload_padded_inplace_mtl(metal_->b_rot_ent_atom, sys.rot_ent_atom, stride_);
  }
}

void GpuEnergyEngine::upload_coords(const float* hx, const float* hy, const float* hz,
                                    int batch_idx, bool broadcast_all) {
  if (n_atoms_ == 0) return;
  if (batch_idx < 0) {
    throw std::invalid_argument("GpuEnergyEngine::upload_coords: negative batch_idx");
  }
  ensure_batch_capacity(batch_idx + 1);
  @autoreleasepool {
    metal_->sync();
    const size_t off   = static_cast<size_t>(batch_idx) * stride_;
    const size_t bytes = static_cast<size_t>(n_atoms_) * sizeof(float);
    std::memcpy(d_x_ + off, hx, bytes);
    std::memcpy(d_y_ + off, hy, bytes);
    std::memcpy(d_z_ + off, hz, bytes);

    if (broadcast_all && max_batch_ > 1) {
      auto& rt = MetalRuntime::instance();
      id<MTLComputeCommandEncoder> enc = metal_->begin_compute();
      BroadcastParams bp{stride_, batch_idx, 0, max_batch_};
      [enc setComputePipelineState:rt.pso_broadcast_slot];
      [enc setBuffer:metal_->b_x offset:0 atIndex:0];
      [enc setBuffer:metal_->b_y offset:0 atIndex:1];
      [enc setBuffer:metal_->b_z offset:0 atIndex:2];
      [enc setBuffer:metal_->b_eps_local offset:0 atIndex:3];
      [enc setBuffer:metal_->b_free_frac offset:0 atIndex:4];
      [enc setBytes:&bp length:sizeof(bp) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((stride_ + 255) / 256),
                                            static_cast<NSUInteger>(max_batch_), 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      metal_->note_dispatch();
    }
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
  @autoreleasepool {
    metal_->sync();
    const size_t off   = static_cast<size_t>(batch_idx) * stride_;
    const size_t bytes = static_cast<size_t>(n_atoms_) * sizeof(float);
    std::memcpy(hx.data(), d_x_ + off, bytes);
    std::memcpy(hy.data(), d_y_ + off, bytes);
    std::memcpy(hz.data(), d_z_ + off, bytes);
  }
}

void GpuEnergyEngine::download_eps_local(std::vector<float>& heps, int batch_idx) const {
  if (batch_idx < 0 || batch_idx >= max_batch_) {
    throw std::out_of_range("GpuEnergyEngine::download_eps_local: batch_idx out of range");
  }
  heps.resize(n_atoms_);
  if (n_atoms_ == 0) return;
  @autoreleasepool {
    metal_->sync();
    const size_t off   = static_cast<size_t>(batch_idx) * stride_;
    const size_t bytes = static_cast<size_t>(n_atoms_) * sizeof(float);
    std::memcpy(heps.data(), d_eps_local_ + off, bytes);
  }
}

void GpuEnergyEngine::set_reference_coords(const float* hx, const float* hy, const float* hz) {
  if (n_atoms_ == 0 || !metal_) return;
  @autoreleasepool {
    metal_->sync();
    const size_t bytes = static_cast<size_t>(n_atoms_) * sizeof(float);
    std::memcpy(d_ref_x_, hx, bytes);
    std::memcpy(d_ref_y_, hy, bytes);
    std::memcpy(d_ref_z_, hz, bytes);
  }
}

void GpuEnergyEngine::copy_slot_to_reference(int batch_idx) {
  if (n_atoms_ == 0) return;
  if (batch_idx < 0 || batch_idx >= max_batch_) {
    throw std::out_of_range("GpuEnergyEngine::copy_slot_to_reference: batch_idx out of range");
  }
  @autoreleasepool {
    auto& rt = MetalRuntime::instance();
    id<MTLComputeCommandEncoder> enc = metal_->begin_compute();
    BroadcastParams bp{stride_, batch_idx, 0, n_atoms_};
    [enc setComputePipelineState:rt.pso_copy_slot_to_ref];
    [enc setBuffer:metal_->b_x offset:0 atIndex:0];
    [enc setBuffer:metal_->b_y offset:0 atIndex:1];
    [enc setBuffer:metal_->b_z offset:0 atIndex:2];
    [enc setBuffer:metal_->b_ref_x offset:0 atIndex:3];
    [enc setBuffer:metal_->b_ref_y offset:0 atIndex:4];
    [enc setBuffer:metal_->b_ref_z offset:0 atIndex:5];
    [enc setBytes:&bp length:sizeof(bp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_atoms_ + 255) / 256), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    metal_->note_dispatch();
  }
}

void GpuEnergyEngine::copy_slot(int src_batch_idx, int dst_batch_idx) {
  if (src_batch_idx == dst_batch_idx || n_atoms_ == 0) return;
  if (src_batch_idx < 0 || src_batch_idx >= max_batch_) {
    throw std::out_of_range("GpuEnergyEngine::copy_slot: src_batch_idx out of range");
  }
  ensure_batch_capacity(dst_batch_idx + 1);
  @autoreleasepool {
    auto& rt = MetalRuntime::instance();
    id<MTLComputeCommandEncoder> enc = metal_->begin_compute();
    BroadcastParams bp{stride_, src_batch_idx, dst_batch_idx, 1};
    [enc setComputePipelineState:rt.pso_copy_slot];
    [enc setBuffer:metal_->b_x offset:0 atIndex:0];
    [enc setBuffer:metal_->b_y offset:0 atIndex:1];
    [enc setBuffer:metal_->b_z offset:0 atIndex:2];
    [enc setBuffer:metal_->b_eps_local offset:0 atIndex:3];
    [enc setBuffer:metal_->b_free_frac offset:0 atIndex:4];
    [enc setBytes:&bp length:sizeof(bp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((stride_ + 255) / 256), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    metal_->note_dispatch();
  }
}

void GpuEnergyEngine::broadcast_slot0(int batch_size) {
  if (batch_size <= 1 || n_atoms_ == 0) return;
  ensure_batch_capacity(batch_size);
  @autoreleasepool {
    auto& rt = MetalRuntime::instance();
    id<MTLComputeCommandEncoder> enc = metal_->begin_compute();
    BroadcastParams bp{stride_, 0, 0, batch_size};
    [enc setComputePipelineState:rt.pso_broadcast_slot];
    [enc setBuffer:metal_->b_x offset:0 atIndex:0];
    [enc setBuffer:metal_->b_y offset:0 atIndex:1];
    [enc setBuffer:metal_->b_z offset:0 atIndex:2];
    [enc setBuffer:metal_->b_eps_local offset:0 atIndex:3];
    [enc setBuffer:metal_->b_free_frac offset:0 atIndex:4];
    [enc setBytes:&bp length:sizeof(bp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((stride_ + 255) / 256),
                                          static_cast<NSUInteger>(batch_size), 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    metal_->note_dispatch();
  }
}

void GpuEnergyEngine::launch_energy_range(int start_batch, int batch_size,
                                          const EnergyConfig& cfg, bool compute_forces) {
  if (batch_size <= 0) return;
  if (start_batch < 0) {
    throw std::invalid_argument("GpuEnergyEngine::launch_energy_range: negative start_batch");
  }
  ensure_batch_capacity(start_batch + batch_size);

  @autoreleasepool {
    auto& rt = MetalRuntime::instance();
    id<MTLComputeCommandEncoder> enc = metal_->begin_compute();

    // 0. Zero output energies, clashes, nonfinite flags, and (optionally) forces
    {
      ZeroBatchParams zp{start_batch, batch_size, stride_, compute_forces ? 1 : 0};
      const int n_zero_x = compute_forces ? std::max(stride_, NUM_ENERGY_TERMS * 2)
                                          : (NUM_ENERGY_TERMS * 2);
      [enc setComputePipelineState:rt.pso_zero_batch_outputs];
      [enc setBuffer:metal_->b_energies_i64 offset:0 atIndex:0];
      [enc setBuffer:metal_->b_nonfinite offset:0 atIndex:1];
      [enc setBuffer:metal_->b_clashes offset:0 atIndex:2];
      [enc setBuffer:metal_->b_fx offset:0 atIndex:3];
      [enc setBuffer:metal_->b_fy offset:0 atIndex:4];
      [enc setBuffer:metal_->b_fz offset:0 atIndex:5];
      [enc setBytes:&zp length:sizeof(zp) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_zero_x + 63) / 64),
                                            static_cast<NSUInteger>(batch_size), 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    if (n_atoms_ == 0) {
      metal_->note_dispatch();
      return;
    }

    EnergyLaunchParams lp{};
    lp.n_atoms        = n_atoms_;
    lp.stride         = stride_;
    lp.num_tiles      = num_tiles_;
    lp.start_batch    = start_batch;
    lp.batch_size     = batch_size;
    lp.compute_forces = compute_forces ? 1 : 0;
    lp.max_r_star     = metal_->max_r_star;
    lp.cfg            = pack_metal_energy_config(cfg);

    const MTLSize tile_grid = MTLSizeMake(static_cast<NSUInteger>(num_tiles_),
                                          static_cast<NSUInteger>(batch_size), 1);
    const MTLSize tile_tg   = MTLSizeMake(32, 1, 1);

    // 1. Tile AABBs
    {
      [enc setComputePipelineState:rt.pso_tile_bboxes];
      [enc setBuffer:metal_->b_x offset:0 atIndex:0];
      [enc setBuffer:metal_->b_y offset:0 atIndex:1];
      [enc setBuffer:metal_->b_z offset:0 atIndex:2];
      [enc setBuffer:metal_->b_chain_id offset:0 atIndex:3];
      [enc setBuffer:metal_->b_tile_bmin offset:0 atIndex:4];
      [enc setBuffer:metal_->b_tile_bmax offset:0 atIndex:5];
      [enc setBytes:&lp length:sizeof(lp) atIndex:6];
      [enc dispatchThreadgroups:tile_grid threadsPerThreadgroup:tile_tg];
    }

    // 2a. Continuum-lens occlusion + self-solvation
    if (cfg.frozen_dielectric == 0) {
      [enc setComputePipelineState:rt.pso_lens_occlusion];
      [enc setBuffer:metal_->b_x offset:0 atIndex:0];
      [enc setBuffer:metal_->b_y offset:0 atIndex:1];
      [enc setBuffer:metal_->b_z offset:0 atIndex:2];
      [enc setBuffer:metal_->b_r_star offset:0 atIndex:3];
      [enc setBuffer:metal_->b_eps_vdw offset:0 atIndex:4];
      [enc setBuffer:metal_->b_charge offset:0 atIndex:5];
      [enc setBuffer:metal_->b_born_radius offset:0 atIndex:6];
      [enc setBuffer:metal_->b_lens_born_b offset:0 atIndex:7];
      [enc setBuffer:metal_->b_chain_id offset:0 atIndex:8];
      [enc setBuffer:metal_->b_tile_bmin offset:0 atIndex:9];
      [enc setBuffer:metal_->b_tile_bmax offset:0 atIndex:10];
      [enc setBuffer:metal_->b_eps_local offset:0 atIndex:11];
      [enc setBuffer:metal_->b_free_frac offset:0 atIndex:12];
      [enc setBuffer:metal_->b_df_docc offset:0 atIndex:13];
      [enc setBuffer:metal_->b_dE_docc offset:0 atIndex:14];
      [enc setBuffer:metal_->b_energies_i64 offset:0 atIndex:15];
      [enc setBuffer:metal_->b_nonfinite offset:0 atIndex:16];
      [enc setBytes:&lp length:sizeof(lp) atIndex:17];
      [enc dispatchThreadgroups:tile_grid threadsPerThreadgroup:tile_tg];
    } else {
      [enc setComputePipelineState:rt.pso_lens_solvation_frozen];
      [enc setBuffer:metal_->b_r_star offset:0 atIndex:0];
      [enc setBuffer:metal_->b_eps_vdw offset:0 atIndex:1];
      [enc setBuffer:metal_->b_charge offset:0 atIndex:2];
      [enc setBuffer:metal_->b_born_radius offset:0 atIndex:3];
      [enc setBuffer:metal_->b_lens_born_b offset:0 atIndex:4];
      [enc setBuffer:metal_->b_chain_id offset:0 atIndex:5];
      [enc setBuffer:metal_->b_free_frac offset:0 atIndex:6];
      [enc setBuffer:metal_->b_energies_i64 offset:0 atIndex:7];
      [enc setBuffer:metal_->b_nonfinite offset:0 atIndex:8];
      [enc setBytes:&lp length:sizeof(lp) atIndex:9];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_atoms_ + 255) / 256),
                                            static_cast<NSUInteger>(batch_size), 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 2b. Nonbonded (VDW + cavity-screened linear local dielectric Coulomb)
    {
      [enc setComputePipelineState:(compute_forces ? rt.pso_lens_nonbonded_f
                                                   : rt.pso_lens_nonbonded_nf)];
      [enc setBuffer:metal_->b_x offset:0 atIndex:0];
      [enc setBuffer:metal_->b_y offset:0 atIndex:1];
      [enc setBuffer:metal_->b_z offset:0 atIndex:2];
      [enc setBuffer:metal_->b_r_star offset:0 atIndex:3];
      [enc setBuffer:metal_->b_sqrt_eps_vdw offset:0 atIndex:4];
      [enc setBuffer:metal_->b_charge offset:0 atIndex:5];
      [enc setBuffer:metal_->b_chain_id offset:0 atIndex:6];
      [enc setBuffer:metal_->b_free_frac offset:0 atIndex:7];
      [enc setBuffer:metal_->b_df_docc offset:0 atIndex:8];
      [enc setBuffer:metal_->b_excl_offset offset:0 atIndex:9];
      [enc setBuffer:metal_->b_excl_partner offset:0 atIndex:10];
      [enc setBuffer:metal_->b_excl_type offset:0 atIndex:11];
      [enc setBuffer:metal_->b_tile_bmin offset:0 atIndex:12];
      [enc setBuffer:metal_->b_tile_bmax offset:0 atIndex:13];
      [enc setBuffer:metal_->b_fx offset:0 atIndex:14];
      [enc setBuffer:metal_->b_fy offset:0 atIndex:15];
      [enc setBuffer:metal_->b_fz offset:0 atIndex:16];
      [enc setBuffer:metal_->b_dE_docc offset:0 atIndex:17];
      [enc setBuffer:metal_->b_energies_i64 offset:0 atIndex:18];
      [enc setBuffer:metal_->b_nonfinite offset:0 atIndex:19];
      [enc setBuffer:metal_->b_clashes offset:0 atIndex:20];
      [enc setBytes:&lp length:sizeof(lp) atIndex:21];
      [enc setBuffer:metal_->b_is_hydrogen offset:0 atIndex:22];
      [enc dispatchThreadgroups:tile_grid threadsPerThreadgroup:tile_tg];
    }

    // 2c. Exact analytical lens-derivative forces
    if (compute_forces && cfg.frozen_dielectric == 0) {
      [enc setComputePipelineState:rt.pso_lens_forces];
      [enc setBuffer:metal_->b_x offset:0 atIndex:0];
      [enc setBuffer:metal_->b_y offset:0 atIndex:1];
      [enc setBuffer:metal_->b_z offset:0 atIndex:2];
      [enc setBuffer:metal_->b_r_star offset:0 atIndex:3];
      [enc setBuffer:metal_->b_chain_id offset:0 atIndex:4];
      [enc setBuffer:metal_->b_dE_docc offset:0 atIndex:5];
      [enc setBuffer:metal_->b_tile_bmin offset:0 atIndex:6];
      [enc setBuffer:metal_->b_tile_bmax offset:0 atIndex:7];
      [enc setBuffer:metal_->b_fx offset:0 atIndex:8];
      [enc setBuffer:metal_->b_fy offset:0 atIndex:9];
      [enc setBuffer:metal_->b_fz offset:0 atIndex:10];
      [enc setBytes:&lp length:sizeof(lp) atIndex:11];
      [enc dispatchThreadgroups:tile_grid threadsPerThreadgroup:tile_tg];
    }

    // 3. AMBER Bonded Terms
    if (n_bonds_ > 0 && cfg.w_bond != 0.0f) {
      lp.n_items = n_bonds_;
      lp.weight  = cfg.w_bond;
      [enc setComputePipelineState:rt.pso_bonds];
      [enc setBuffer:metal_->b_x offset:0 atIndex:0];
      [enc setBuffer:metal_->b_y offset:0 atIndex:1];
      [enc setBuffer:metal_->b_z offset:0 atIndex:2];
      [enc setBuffer:metal_->b_chain_id offset:0 atIndex:3];
      [enc setBuffer:metal_->b_bonds offset:0 atIndex:4];
      [enc setBuffer:metal_->b_fx offset:0 atIndex:5];
      [enc setBuffer:metal_->b_fy offset:0 atIndex:6];
      [enc setBuffer:metal_->b_fz offset:0 atIndex:7];
      [enc setBuffer:metal_->b_energies_i64 offset:0 atIndex:8];
      [enc setBuffer:metal_->b_nonfinite offset:0 atIndex:9];
      [enc setBytes:&lp length:sizeof(lp) atIndex:10];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_bonds_ + 127) / 128),
                                            static_cast<NSUInteger>(batch_size), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (n_angles_ > 0 && cfg.w_angle != 0.0f) {
      lp.n_items = n_angles_;
      lp.weight  = cfg.w_angle;
      [enc setComputePipelineState:rt.pso_angles];
      [enc setBuffer:metal_->b_x offset:0 atIndex:0];
      [enc setBuffer:metal_->b_y offset:0 atIndex:1];
      [enc setBuffer:metal_->b_z offset:0 atIndex:2];
      [enc setBuffer:metal_->b_chain_id offset:0 atIndex:3];
      [enc setBuffer:metal_->b_angles offset:0 atIndex:4];
      [enc setBuffer:metal_->b_fx offset:0 atIndex:5];
      [enc setBuffer:metal_->b_fy offset:0 atIndex:6];
      [enc setBuffer:metal_->b_fz offset:0 atIndex:7];
      [enc setBuffer:metal_->b_energies_i64 offset:0 atIndex:8];
      [enc setBuffer:metal_->b_nonfinite offset:0 atIndex:9];
      [enc setBytes:&lp length:sizeof(lp) atIndex:10];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_angles_ + 127) / 128),
                                            static_cast<NSUInteger>(batch_size), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (n_dihedrals_ > 0 && cfg.w_dihedral != 0.0f) {
      lp.n_items  = n_dihedrals_;
      lp.weight   = cfg.w_dihedral;
      lp.term_idx = TERM_DIHEDRAL;
      [enc setComputePipelineState:rt.pso_torsions];
      [enc setBuffer:metal_->b_x offset:0 atIndex:0];
      [enc setBuffer:metal_->b_y offset:0 atIndex:1];
      [enc setBuffer:metal_->b_z offset:0 atIndex:2];
      [enc setBuffer:metal_->b_chain_id offset:0 atIndex:3];
      [enc setBuffer:metal_->b_dihedrals offset:0 atIndex:4];
      [enc setBuffer:metal_->b_fx offset:0 atIndex:5];
      [enc setBuffer:metal_->b_fy offset:0 atIndex:6];
      [enc setBuffer:metal_->b_fz offset:0 atIndex:7];
      [enc setBuffer:metal_->b_energies_i64 offset:0 atIndex:8];
      [enc setBuffer:metal_->b_nonfinite offset:0 atIndex:9];
      [enc setBytes:&lp length:sizeof(lp) atIndex:10];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_dihedrals_ + 127) / 128),
                                            static_cast<NSUInteger>(batch_size), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (n_impropers_ > 0 && cfg.w_improper != 0.0f) {
      lp.n_items  = n_impropers_;
      lp.weight   = cfg.w_improper;
      lp.term_idx = TERM_IMPROPER;
      [enc setComputePipelineState:rt.pso_torsions];
      [enc setBuffer:metal_->b_x offset:0 atIndex:0];
      [enc setBuffer:metal_->b_y offset:0 atIndex:1];
      [enc setBuffer:metal_->b_z offset:0 atIndex:2];
      [enc setBuffer:metal_->b_chain_id offset:0 atIndex:3];
      [enc setBuffer:metal_->b_impropers offset:0 atIndex:4];
      [enc setBuffer:metal_->b_fx offset:0 atIndex:5];
      [enc setBuffer:metal_->b_fy offset:0 atIndex:6];
      [enc setBuffer:metal_->b_fz offset:0 atIndex:7];
      [enc setBuffer:metal_->b_energies_i64 offset:0 atIndex:8];
      [enc setBuffer:metal_->b_nonfinite offset:0 atIndex:9];
      [enc setBytes:&lp length:sizeof(lp) atIndex:10];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_impropers_ + 127) / 128),
                                            static_cast<NSUInteger>(batch_size), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // 4. Directional Hydrogen Bonds
    if (n_hb_donors_ > 0 && n_hb_accept_ > 0 && cfg.w_hbond != 0.0f) {
      lp.n_items     = n_hb_donors_;
      lp.n_acceptors = n_hb_accept_;
      [enc setComputePipelineState:rt.pso_hbond];
      [enc setBuffer:metal_->b_x offset:0 atIndex:0];
      [enc setBuffer:metal_->b_y offset:0 atIndex:1];
      [enc setBuffer:metal_->b_z offset:0 atIndex:2];
      [enc setBuffer:metal_->b_chain_id offset:0 atIndex:3];
      [enc setBuffer:metal_->b_free_frac offset:0 atIndex:4];
      [enc setBuffer:metal_->b_hb_donors offset:0 atIndex:5];
      [enc setBuffer:metal_->b_hb_accept offset:0 atIndex:6];
      [enc setBuffer:metal_->b_fx offset:0 atIndex:7];
      [enc setBuffer:metal_->b_fy offset:0 atIndex:8];
      [enc setBuffer:metal_->b_fz offset:0 atIndex:9];
      [enc setBuffer:metal_->b_energies_i64 offset:0 atIndex:10];
      [enc setBuffer:metal_->b_nonfinite offset:0 atIndex:11];
      [enc setBytes:&lp length:sizeof(lp) atIndex:12];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_hb_donors_ + 63) / 64),
                                            static_cast<NSUInteger>(batch_size), 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    // 5. Optional Sidechain Conformational Entropy
    if (cfg.w_rot_entropy != 0.0f) {
      lp.weight = cfg.w_rot_entropy;
      [enc setComputePipelineState:rt.pso_rot_entropy];
      [enc setBuffer:metal_->b_rot_ent_atom offset:0 atIndex:0];
      [enc setBuffer:metal_->b_free_frac offset:0 atIndex:1];
      [enc setBuffer:metal_->b_chain_id offset:0 atIndex:2];
      [enc setBuffer:metal_->b_energies_i64 offset:0 atIndex:3];
      [enc setBuffer:metal_->b_nonfinite offset:0 atIndex:4];
      [enc setBytes:&lp length:sizeof(lp) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_atoms_ + 255) / 256),
                                            static_cast<NSUInteger>(batch_size), 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 6. Optional Harmonic Position Tether
    if (cfg.tether_k > 0.0f) {
      lp.weight = cfg.tether_k;
      lp.flag   = cfg.tether_backbone_only;
      [enc setComputePipelineState:rt.pso_tether];
      [enc setBuffer:metal_->b_x offset:0 atIndex:0];
      [enc setBuffer:metal_->b_y offset:0 atIndex:1];
      [enc setBuffer:metal_->b_z offset:0 atIndex:2];
      [enc setBuffer:metal_->b_ref_x offset:0 atIndex:3];
      [enc setBuffer:metal_->b_ref_y offset:0 atIndex:4];
      [enc setBuffer:metal_->b_ref_z offset:0 atIndex:5];
      [enc setBuffer:metal_->b_chain_id offset:0 atIndex:6];
      [enc setBuffer:metal_->b_is_backbone offset:0 atIndex:7];
      [enc setBuffer:metal_->b_fx offset:0 atIndex:8];
      [enc setBuffer:metal_->b_fy offset:0 atIndex:9];
      [enc setBuffer:metal_->b_fz offset:0 atIndex:10];
      [enc setBuffer:metal_->b_energies_i64 offset:0 atIndex:11];
      [enc setBuffer:metal_->b_nonfinite offset:0 atIndex:12];
      [enc setBytes:&lp length:sizeof(lp) atIndex:13];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_atoms_ + 255) / 256),
                                            static_cast<NSUInteger>(batch_size), 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    metal_->note_dispatch();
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
  @autoreleasepool {
    metal_->sync();
    const uint32_t* en_u32 = static_cast<const uint32_t*>(metal_->b_energies_i64.contents);
    const uint32_t* nf_u32 = static_cast<const uint32_t*>(metal_->b_nonfinite.contents);
    const int*      cl_ptr = static_cast<const int*>(metal_->b_clashes.contents);

    std::vector<EnergyBreakdown> out(batch_size);
    for (int b = 0; b < batch_size; ++b) {
      out[b] = unpack_metal_energy(
          en_u32 + static_cast<size_t>(b) * (NUM_ENERGY_TERMS * 2),
          nf_u32[b],
          cl_ptr[b],
          metal_->host_energies_shadow.data() + static_cast<size_t>(b) * NUM_ENERGY_TERMS);
    }
    return out;
  }
}

EnergyBreakdown GpuEnergyEngine::evaluate(const EnergyConfig& cfg, int batch_idx) {
  if (batch_idx < 0 || batch_idx >= max_batch_) {
    throw std::out_of_range("GpuEnergyEngine::evaluate: batch_idx out of range");
  }
  launch_energy_range(batch_idx, 1, cfg, false);
  @autoreleasepool {
    metal_->sync();
    const uint32_t* en_u32 = static_cast<const uint32_t*>(metal_->b_energies_i64.contents);
    const uint32_t* nf_u32 = static_cast<const uint32_t*>(metal_->b_nonfinite.contents);
    const int*      cl_ptr = static_cast<const int*>(metal_->b_clashes.contents);
    return unpack_metal_energy(
        en_u32 + static_cast<size_t>(batch_idx) * (NUM_ENERGY_TERMS * 2),
        nf_u32[batch_idx],
        cl_ptr[batch_idx],
        metal_->host_energies_shadow.data() + static_cast<size_t>(batch_idx) * NUM_ENERGY_TERMS);
  }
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
  @autoreleasepool {
    metal_->sync();
    const size_t off   = static_cast<size_t>(batch_idx) * stride_;
    const size_t bytes = static_cast<size_t>(n_atoms_) * sizeof(float);
    std::memcpy(fx.data(), d_fx_ + off, bytes);
    std::memcpy(fy.data(), d_fy_ + off, bytes);
    std::memcpy(fz.data(), d_fz_ + off, bytes);
  }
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
