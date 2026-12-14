#pragma once

#include "protcad/types.hpp"

#include <array>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace protcad {

struct VdwAtomType {
  std::string type;
  float       r_star         = 1.7f;
  float       eps            = 0.1f;
  float       polarizability = 0.0f;
  float       volume         = 20.0f;
  bool        polar          = false;
};

struct PrepAtom {
  std::string name;
  std::string amber_type;
  char        tree_code  = 'M';
  int         parent_idx = -1;  // 0-based index into PrepResidue::atoms (-1 for root bonded to -M)
  float       charge     = 0.0f;
};

struct PrepResidue {
  std::string                                        name;  // e.g. "ALA", "ALN", "ALC", "HIE", "ZN3"
  std::vector<PrepAtom>                              atoms;
  std::vector<std::pair<std::string, std::string>>   loop_bonds;
  std::vector<std::array<std::string, 4>>            impropers;  // may contain "-M" or "+M"
  std::unordered_map<std::string, Vec3>              template_coords;  // derived via NeRF Z-matrix / OFF
  std::vector<std::vector<std::string>>              chi_chains;       // IUPAC chi1..chi4 chains
  std::vector<std::string>                           branch_points;
};

struct RotamerEntry {
  std::vector<float> chi_deg;  // chi angles in degrees (e.g. 60, 180, -60)
  float              probability = 0.0f;
  float              energy      = 0.0f;
};

struct AmberBondParam {
  float k  = 0.0f;
  float r0 = 0.0f;
};

struct AmberAngleParam {
  float k_theta = 0.0f;
  float theta0  = 0.0f;  // radians
};

struct AmberTorsionEntry {
  float vn_div = 0.0f;
  float period = 1.0f;
  float phase  = 0.0f;  // radians
};

class ForceField {
 public:
  // Load native AMBER forcefield parameters directly from `data_dir`:
  //   - parm10.dat + frcmod.ff14SB (bonded terms + LJ nonbonded types)
  //   - amber.prep and/or AMBER OFF *.lib / *.off files (residue topology & partial charges)
  // Automatically derives ideal 3D Z-matrix coordinates (NeRF), IUPAC chi-dihedral chains,
  // and hybridization-aware rotamer libraries on load.
  static ForceField load(const std::string& data_dir);

  // Auto-resolve the forcefield data directory when --data is not explicitly given:
  //   1. $PROTCAD_DATA_DIR environment variable
  //   2. ./data relative to current working directory
  //   3. <executable_dir>/../data or <executable_dir>/data
  //   4. Build-time PROTCAD_DATA_DIR fallback
  static std::string default_data_dir();

  // VDW lookup by AMBER atom type
  const VdwAtomType* find_vdw(const std::string& amber_type) const;

  // Residue template lookup by exact 3-letter name (e.g. "ALA", "ALN", "ALC", "HIE", "ZN3")
  const PrepResidue* find_residue(const std::string& res_name) const;

  // Map canonical 3-letter AA (or 1-letter char) + terminal state to exact AMBER template name.
  static std::string canonical_name(const std::string& raw_resname);
  static std::string template_name_for(const std::string& canonical_res, bool is_nterm, bool is_cterm);
  static char        aa3_to_aa1(const std::string& res_name);
  static std::string aa1_to_aa3(char aa1);

  // AMBER ff14SB bonded parameter lookups
  bool lookup_bond(const std::string& a, const std::string& b, AmberBondParam& out) const;
  bool lookup_angle(const std::string& a, const std::string& b, const std::string& c,
                    AmberAngleParam& out) const;
  bool lookup_dihedral(const std::string& a, const std::string& b,
                       const std::string& c, const std::string& d,
                       std::vector<AmberTorsionEntry>& out) const;
  bool lookup_improper(const std::string& a, const std::string& b,
                       const std::string& c, const std::string& d,
                       std::vector<AmberTorsionEntry>& out) const;

  // Hybridization-aware rotamer library lookup by canonical 3-letter AA name (e.g. "LEU")
  const std::vector<RotamerEntry>& rotamers_for(const std::string& canonical_res) const;

  // H-bond classification helpers
  static bool classify_donor(const std::string& res_name, const std::string& d_atom_name,
                             const std::string& d_amber_type, const std::string& h_amber_type,
                             bool is_backbone_d, bool is_nterm, HBondDonorClass& out_class);
  static bool classify_acceptor(const std::string& res_name, const std::string& a_atom_name,
                                const std::string& a_amber_type, bool is_backbone_a, bool is_cterm,
                                HBondAcceptorClass& out_class, HBondHyb& out_hyb);

  static uint8_t classify_element(const std::string& atom_name, const std::string& amber_type,
                                  bool bonded_to_polar);

  // Populate intrinsic mbondi2 Born radii, exact intra-group Still-screened Born coefficients B_i,
  // and Pickett-Sternberg sidechain conformational entropy scales for every atom in `sys`.
  static void populate_solvation_params(SystemTopology& sys);

  // Swap per-atom charges & VDW parameters on `sys` to a published atomic parameter set
  // (AMBER_FF14SB, AMBER_MDEC_075, CHARMM36M, OPLS_AA, AMBER_BONDI) and refresh solvation params.
  void apply_atomic_param_set(SystemTopology& sys, AtomicParamSet param_set) const;

  static const char*    param_set_name(AtomicParamSet ps);
  static AtomicParamSet parse_param_set(const std::string& name);

 private:
  std::unordered_map<std::string, VdwAtomType>                    vdw_;
  std::unordered_map<std::string, PrepResidue>                    residues_;
  std::unordered_map<std::string, AmberBondParam>                 bonds_;
  std::unordered_map<std::string, AmberAngleParam>                angles_;
  std::unordered_map<std::string, std::vector<AmberTorsionEntry>> dihedrals_;
  std::unordered_map<std::string, std::vector<AmberTorsionEntry>> impropers_;
  std::unordered_map<std::string, std::vector<RotamerEntry>>      rotamers_;
  std::vector<RotamerEntry>                                       empty_rotamers_;
};

}  // namespace protcad
