#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace protcad {

// Physical constants (AMBER / kcal/mol / Angstrom / elementary charge)
constexpr double K_COULOMB    = 332.0636;
constexpr double K_BOLTZMANN  = 0.0019872041;
constexpr double DEFAULT_TEMP = 300.0;
constexpr double PI           = 3.14159265358979323846;
constexpr double DEG2RAD      = PI / 180.0;
constexpr double RAD2DEG      = 180.0 / PI;

// Nonbonded exclusion codes
constexpr uint8_t EXCL_NONE  = 0;
constexpr uint8_t EXCL_12_13 = 1;  // 1-2 or 1-3 covalent pair: completely excluded
constexpr uint8_t EXCL_14    = 2;  // 1-4 covalent pair: scaled VDW (0.5) & Elec (1/1.2)

// VDW functional forms
enum class VdwMode : int {
  LJ_12_6  = 0,  // Standard AMBER 12-6 Lennard-Jones
  SOFT_REP = 1,  // C1-continuous linearized repulsive wall below soft_rep_alpha * R_ij*
  SOFTCORE = 2,  // Beutler softcore: u = 1 / (delta + (r/R_ij*)^6)
};

// Swappable published atomic parameter sets (partial charges & LJ radii/well depths)
enum class AtomicParamSet : int {
  AMBER_FF14SB   = 0,  // Default AMBER ff14SB charges + AMBER14 LJ radii/eps
  AMBER_MDEC_075 = 1,  // AMBER ff14SB with Leontyev-Stuchebrukhov MDEC electronic polarization (0.75x charges)
  CHARMM36M      = 2,  // CHARMM36m atomic partial charges + LJ (Rmin/2, eps) for 20 AAs + termini
  OPLS_AA        = 3,  // OPLS-AA/M atomic partial charges + LJ (R*, eps) for 20 AAs + termini
  AMBER_BONDI    = 4,  // AMBER ff14SB charges + softer Bondi/mbondi2 VDW radii
};

// H-bond donor / acceptor typing
enum class HBondDonorClass : uint8_t {
  BB_NH         = 0,  // Backbone amide N-H
  SC_NH_NEUTRAL = 1,  // Neutral sidechain N-H (Asn, Gln, Trp, His)
  SC_NH_CHARGED = 2,  // Charged sidechain N-H (Arg, Lys, N-term NH3+, Hip)
  SC_OH         = 3,  // Hydroxyl O-H (Ser, Thr, Tyr)
  SC_SH         = 4,  // Thiol S-H (Cys)
};

enum class HBondAcceptorClass : uint8_t {
  BB_O         = 0,  // Backbone carbonyl O
  SC_O_NEUTRAL = 1,  // Neutral sidechain O (Ser, Thr, Tyr, Asn, Gln)
  SC_O_CHARGED = 2,  // Carboxylate O (Asp, Glu, C-term OXT)
  SC_N         = 3,  // Aromatic ring N (His ND1/NE2)
  SC_S         = 4,  // Sulfur (Cys, Met)
};

enum class HBondHyb : uint8_t {
  SP2  = 0,  // Optimal H...A-B angle ~ 120 deg (cos = -0.5)
  SP3  = 1,  // Optimal H...A-B angle ~ 109.5 deg (cos = -1/3)
  RING = 2,  // Aromatic ring acceptor ~ 126 deg (cos = -0.588)
};

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

struct BondTerm {
  int   i  = 0;
  int   j  = 0;
  float k  = 0.0f;  // kcal / (mol * A^2), AMBER convention E = k * (r - r0)^2
  float r0 = 0.0f;  // Angstroms
};

struct AngleTerm {
  int   i       = 0;
  int   j       = 0;  // vertex atom
  int   k       = 0;
  float k_theta = 0.0f;  // kcal / (mol * rad^2), AMBER convention E = k_theta * (theta - theta0)^2
  float theta0  = 0.0f;  // radians
};

struct TorsionTerm {
  int   i      = 0;
  int   j      = 0;
  int   k      = 0;
  int   l      = 0;
  float vn_div = 0.0f;  // PK / IDIVF (kcal/mol)
  float period = 1.0f;  // periodicity n (> 0)
  float phase  = 0.0f;  // phase gamma (radians)
};

struct HBondDonor {
  int     d_idx    = 0;
  int     h_idx    = 0;
  int     chain_id = 0;
  int     res_idx  = 0;
  uint8_t d_class  = 0;  // HBondDonorClass
};

struct HBondAcceptor {
  int     a_idx    = 0;
  int     b_idx    = 0;  // covalently bonded base atom (e.g., carbonyl C for O)
  int     chain_id = 0;
  int     res_idx  = 0;
  uint8_t a_class  = 0;  // HBondAcceptorClass
  uint8_t hyb      = 0;  // HBondHyb
};

// CSR rotation group: rotating around axis (axis_a -> axis_b) transforms atoms in
// rot_members[member_start .. member_start + member_count - 1].
struct RotGroup {
  int axis_a       = 0;
  int axis_b       = 0;
  int res_idx      = 0;
  int chi_idx      = 0;  // 0..3 for chi1..chi4, -1 for phi, -2 for psi
  int atom_i       = 0;  // 4 atoms defining current dihedral angle (atom_i, axis_a, axis_b, atom_l)
  int atom_l       = 0;
  int member_start = 0;
  int member_count = 0;
};

struct ResidueInfo {
  std::string res_name;       // canonical 3-letter name (e.g. "ALA", "HIE", "CYX", "ZN3")
  std::string template_name;  // exact template in AMBER prep/OFF lib (e.g. "ALN", "ALA", "ALC")
  char aa1             = 'X';
  char chain_char      = 'A';
  int  pdb_resseq      = 0;
  char icode           = ' ';
  int  chain_id        = 0;
  int  atom_start      = 0;
  int  atom_count      = 0;
  bool is_nterm        = false;
  bool is_cterm        = false;
  bool is_het          = false;
  int  rot_group_start = 0;  // chi1..chi4 rot groups
  int  rot_group_count = 0;
  int  phi_group       = -1;
  int  psi_group       = -1;
};

struct ChainInfo {
  char chain_char = 'A';
  int  chain_id   = 0;
  int  res_start  = 0;
  int  res_count  = 0;
  int  atom_start = 0;
  int  atom_count = 0;
};

// Complete flat Structure-of-Arrays (SoA) molecular topology
struct SystemTopology {
  int n_atoms    = 0;
  int n_residues = 0;
  int n_chains   = 0;

  // Per-atom SoA arrays (size = n_atoms)
  std::vector<float>       x;
  std::vector<float>       y;
  std::vector<float>       z;
  std::vector<float>       r_star;        // VDW R* (A), R_ij* = R_i* + R_j*
  std::vector<float>       eps;           // VDW LJ well depth (kcal/mol)
  std::vector<float>       charge;        // partial charge (e)
  std::vector<float>       volume;        // atomic VDW volume (A^3)
  std::vector<float>       born_radius;   // intrinsic mbondi2 Born radius a_i (A)
  std::vector<float>       lens_born_b;   // intra-group Still-screened Born coefficient B_i >= 0 (e^2/A)
  std::vector<float>       rot_ent_atom;  // Pickett-Sternberg sidechain burial entropy scale (kcal/mol)
  std::vector<int>         res_idx;
  std::vector<int>         chain_id;
  std::vector<uint8_t>     is_backbone;   // 1 for N, CA, C, O, H, OXT, HA
  std::vector<uint8_t>     is_hydrogen;   // 1 for hydrogen atoms
  std::vector<uint8_t>     elem_class;    // 0=C, 1=N, 2=O, 3=S, 4=H_C, 5=H_POL, 6=OTHER
  std::vector<std::string> atom_name;
  std::vector<std::string> amber_type;

  // Hierarchy metadata
  std::vector<ResidueInfo> residues;
  std::vector<ChainInfo>   chains;

  // Covalent bonded terms
  std::vector<BondTerm>    bonds;
  std::vector<AngleTerm>   angles;
  std::vector<TorsionTerm> dihedrals;
  std::vector<TorsionTerm> impropers;

  // Compressed per-atom exclusion CSR (size excl_offset = n_atoms + 1; partners sorted ascending)
  std::vector<int>     excl_offset;
  std::vector<int>     excl_partner;
  std::vector<uint8_t> excl_type;  // EXCL_12_13 or EXCL_14

  // Directional H-bond donors & acceptors
  std::vector<HBondDonor>    hb_donors;
  std::vector<HBondAcceptor> hb_acceptors;

  // Kinematic dihedral rotation groups (CSR)
  std::vector<RotGroup> rot_groups;
  std::vector<int>      rot_members;
};

// ProtCAD 4.0 Unified Continuum-Lens Physics Configuration
struct EnergyConfig {
  // Nonbonded cutoff & VDW parameters
  float   cutoff         = 12.0f;
  float   switch_on      = 10.0f;
  float   min_sep        = 0.8f;
  float   vdw_14_scale   = 0.5f;
  float   elec_14_scale  = 1.0f / 1.2f;
  float   vdw_r_scale    = 1.0f;   // uniform VDW radius multiplier
  float   charge_scale   = 1.0f;   // uniform partial charge multiplier
  VdwMode vdw_mode       = VdwMode::LJ_12_6;
  float   soft_rep_alpha = 0.60f;  // r / R_ij* below which repulsive wall is linearized in SOFT_REP
  float   softcore_delta = 0.05f;

  // ProtCAD 4.0 Continuum-Lens Solvation & Cavity-Screened Local Dielectric
  float probe_radius    = 4.35f;    // hydration-shell probe diameter (A)
  float water_volume    = 107.31f;  // effective shell water exclusion volume (A^3)
  float occlusion_scale = 0.5f;     // two-sphere lens overlap scaling factor
  float eps_in          = 4.0f;     // interior protein dielectric floor
  float eps_water       = 78.4f;    // bulk water dielectric
  float salt_kappa      = 0.127f;   // Debye-Huckel inverse screening length (1/A; ~150 mM NaCl; 0 = pure water)
  float cavity_lambda   = 0.15f;    // finite-protein cavity screening decay (1/A) on local dielectric
  float np_scale        = 0.20f;    // overlap-normalized nonpolar/hydrophobic shell scale
  float apolar_q0       = 0.25f;    // Gaussian apolarity width q0 in exp(-(q/q0)^2); 0 disables mask
  float water_eps       = 0.152f;   // TIP3P water oxygen LJ well depth (kcal/mol)
  float temperature     = 300.0f;   // temperature (K) for hydrophobic shell entropy

  // Explicit directional hydrogen-bond parameters (10-12 radial * angular factors)
  float hbond_cutoff        = 3.2f;
  float hbond_switch_on     = 2.8f;
  float hbond_min_dist      = 1.3f;
  float hbond_r0_bb         = 1.92f;
  float hbond_r0_sc         = 1.88f;
  float hbond_r0_charged    = 1.82f;
  float hbond_e0_bb         = 1.50f;
  float hbond_e0_sc         = 1.75f;
  float hbond_e0_charged    = 2.50f;
  float hbond_burial_weight = 0.50f;  // burial boost: scale = 1 + weight * (1 - 0.5*(f_D + f_A))

  // Term weights
  float w_bond          = 1.0f;
  float w_angle         = 1.0f;
  float w_dihedral      = 1.0f;
  float w_improper      = 1.0f;
  float w_vdw           = 1.0f;
  float w_vdw_atr       = 1.0f;  // multiplier on attractive VDW dispersion (<= 0)
  float w_vdw_rep       = 1.0f;  // multiplier on repulsive VDW core (>= 0)
  float w_elec          = 1.0f;
  float w_solv_polar    = 1.0f;
  float w_solv_nonpolar = 1.0f;
  float w_solv_entropy  = 1.0f;
  float w_hbond         = 1.0f;
  float w_rot_entropy   = 0.0f;  // optional Pickett-Sternberg sidechain burial conformational entropy

  // Optional harmonic position tether to reference coordinates (used during refinement)
  float tether_k             = 0.0f;  // kcal / (mol * A^2); E_tether = 0.5 * k * |r - r_ref|^2
  int   tether_backbone_only = 1;

  // Clash detection
  float clash_tolerance = 0.75f;  // heavy-atom clash threshold: r < clash_tolerance * (R*_i + R*_j)

  // Optimization speed flag: if 1, reuse cached lens occlusion/dielectric from prior pass
  int frozen_dielectric = 0;

  // Optional chain bitmask (0 = all chains active; bit c = chain c active)
  uint64_t chain_mask = 0;
};

struct EnergyBreakdown {
  double bond          = 0.0;
  double angle         = 0.0;
  double dihedral      = 0.0;
  double improper      = 0.0;
  double vdw           = 0.0;
  double vdw_atr       = 0.0;  // attractive dispersion part of vdw (<= 0)
  double vdw_rep       = 0.0;  // repulsive steric part of vdw (>= 0)
  double elec          = 0.0;
  double solv_polar    = 0.0;
  double solv_nonpolar = 0.0;
  double solv_entropy  = 0.0;
  double hbond         = 0.0;
  double rot_entropy   = 0.0;  // burial-weighted sidechain conformational entropy penalty
  double tether        = 0.0;
  double total         = 0.0;
  int    clashes       = 0;

  void compute_total() {
    total = bond + angle + dihedral + improper + vdw + elec +
            solv_polar + solv_nonpolar + solv_entropy + hbond + rot_entropy + tether;
  }

  EnergyBreakdown operator-(const EnergyBreakdown& o) const {
    EnergyBreakdown d;
    d.bond          = bond - o.bond;
    d.angle         = angle - o.angle;
    d.dihedral      = dihedral - o.dihedral;
    d.improper      = improper - o.improper;
    d.vdw           = vdw - o.vdw;
    d.vdw_atr       = vdw_atr - o.vdw_atr;
    d.vdw_rep       = vdw_rep - o.vdw_rep;
    d.elec          = elec - o.elec;
    d.solv_polar    = solv_polar - o.solv_polar;
    d.solv_nonpolar = solv_nonpolar - o.solv_nonpolar;
    d.solv_entropy  = solv_entropy - o.solv_entropy;
    d.hbond         = hbond - o.hbond;
    d.rot_entropy   = rot_entropy - o.rot_entropy;
    d.tether        = tether - o.tether;
    d.total         = total - o.total;
    d.clashes       = clashes - o.clashes;
    return d;
  }

  EnergyBreakdown operator+(const EnergyBreakdown& o) const {
    EnergyBreakdown s;
    s.bond          = bond + o.bond;
    s.angle         = angle + o.angle;
    s.dihedral      = dihedral + o.dihedral;
    s.improper      = improper + o.improper;
    s.vdw           = vdw + o.vdw;
    s.vdw_atr       = vdw_atr + o.vdw_atr;
    s.vdw_rep       = vdw_rep + o.vdw_rep;
    s.elec          = elec + o.elec;
    s.solv_polar    = solv_polar + o.solv_polar;
    s.solv_nonpolar = solv_nonpolar + o.solv_nonpolar;
    s.solv_entropy  = solv_entropy + o.solv_entropy;
    s.hbond         = hbond + o.hbond;
    s.rot_entropy   = rot_entropy + o.rot_entropy;
    s.tether        = tether + o.tether;
    s.total         = total + o.total;
    s.clashes       = clashes + o.clashes;
    return s;
  }
};

struct BindingEnergyResult {
  EnergyBreakdown complex_e;
  EnergyBreakdown receptor_e;
  EnergyBreakdown ligand_e;
  EnergyBreakdown binding;  // complex - receptor - ligand
};

}  // namespace protcad
