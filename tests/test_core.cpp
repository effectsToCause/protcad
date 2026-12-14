#include "protcad/forcefield.hpp"
#include "protcad/structure.hpp"
#include "protcad/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace protcad;

namespace {

struct TestRunner {
  int passed = 0;
  int failed = 0;

  void check(bool cond, const std::string& label, const std::string& detail = "") {
    if (cond) {
      ++passed;
      std::cout << "  [PASS] " << label;
      if (!detail.empty()) std::cout << " (" << detail << ")";
      std::cout << "\n";
    } else {
      ++failed;
      std::cerr << "  [FAIL] " << label;
      if (!detail.empty()) std::cerr << " (" << detail << ")";
      std::cerr << "\n";
    }
  }
};

std::string resolve_data_dir(int argc, char** argv) {
  if (argc > 1 && argv[1] && argv[1][0] != '\0') {
    return argv[1];
  }
  if (const char* env = std::getenv("PROTCAD_DATA_DIR"); env && env[0] != '\0') {
    return env;
  }
#ifdef PROTCAD_DATA_DIR
  {
    std::string macro_dir = PROTCAD_DATA_DIR;
    if (!macro_dir.empty() && fs::exists(macro_dir)) return macro_dir;
  }
#endif
  if (fs::exists("data/amberVDW.frc")) return "data";
  if (fs::exists("../data/amberVDW.frc")) return "../data";
  return "data";
}

std::string resolve_pdb_path(const std::string& data_dir, int argc, char** argv) {
  if (argc > 2 && argv[2] && argv[2][0] != '\0') {
    return argv[2];
  }
  const std::vector<fs::path> candidates = {
      fs::path("tests/data/1crn.pdb"),
      fs::path(data_dir).parent_path() / "tests/data/1crn.pdb",
      fs::path("../tests/data/1crn.pdb"),
  };
  for (const auto& p : candidates) {
    if (fs::exists(p)) return p.string();
  }
  return "tests/data/1crn.pdb";
}

double atom_dist(const SystemTopology& sys, int i, int j) {
  const double dx = static_cast<double>(sys.x[i]) - static_cast<double>(sys.x[j]);
  const double dy = static_cast<double>(sys.y[i]) - static_cast<double>(sys.y[j]);
  const double dz = static_cast<double>(sys.z[i]) - static_cast<double>(sys.z[j]);
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

int find_atom_in_residue(const SystemTopology& sys, int res_idx, const std::string& name) {
  const auto& r = sys.residues[res_idx];
  for (int a = r.atom_start; a < r.atom_start + r.atom_count; ++a) {
    if (sys.atom_name[a] == name) return a;
  }
  return -1;
}

double wrap_deg_diff(double a_deg, double b_deg) {
  double d = std::fmod(a_deg - b_deg + 180.0, 360.0);
  if (d < 0.0) d += 360.0;
  return d - 180.0;
}

// ============================================================================
// 1. ForceField::load verification
// ============================================================================

void test_forcefield(const ForceField& ff, TestRunner& tr) {
  std::cout << "\n=== [1] ForceField::load ===\n";

  // Core AMBER ff14SB protein + ion VDW types from data/amber/parm10.dat + frcmod.ff14SB
  static const std::array<const char*, 49> kVdwTypes = {
      "C",  "CA", "CB", "CC", "CD", "CK", "CM", "CN", "CQ", "CR", "CT", "CV", "CW", "C*",
      "CX", "CO", "2C", "3C", "C8", "H",  "HC", "H1", "H2", "H3", "HA", "H4", "H5", "HO",
      "HS", "HP", "N",  "NA", "NB", "NC", "N2", "N3", "NT", "N*", "O",  "O2", "OH", "OS",
      "OP", "P",  "S",  "SH", "MG", "ZN", "F",
  };

  int vdw_found = 0;
  std::string missing_vdw;
  bool vdw_params_valid = true;
  for (const char* t : kVdwTypes) {
    const VdwAtomType* v = ff.find_vdw(t);
    if (v != nullptr) {
      ++vdw_found;
      if (!std::isfinite(v->r_star) || !std::isfinite(v->eps) || !std::isfinite(v->volume) ||
          v->r_star < 0.0f || v->eps < 0.0f || v->volume < 0.0f) {
        vdw_params_valid = false;
      }
    } else {
      if (!missing_vdw.empty()) missing_vdw += ",";
      missing_vdw += t;
    }
  }
  tr.check(vdw_found == static_cast<int>(kVdwTypes.size()) && vdw_params_valid,
           "All canonical AMBER ff14SB protein & ion VDW types loaded with valid parameters",
           std::to_string(vdw_found) + "/" + std::to_string(kVdwTypes.size()) +
               (missing_vdw.empty() ? "" : (" missing: " + missing_vdw)));

  // Spot-check key AMBER VDW parameters
  const VdwAtomType* v_c = ff.find_vdw("C");
  const VdwAtomType* v_o = ff.find_vdw("O");
  const VdwAtomType* v_zn = ff.find_vdw("ZN");
  tr.check(v_c && std::fabs(v_c->r_star - 1.9080f) < 1e-3f &&
               v_o && std::fabs(v_o->r_star - 1.6612f) < 1e-3f &&
               v_zn && std::fabs(v_zn->r_star - 1.1000f) < 1e-3f,
           "VDW spot-check (C, O, ZN R* values)");

  // Canonical 20 AAs + N-term + C-term templates
  static const std::array<const char*, 20> kCanonical20 = {
      "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
      "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
  };

  int mid_ok = 0, nterm_ok = 0, cterm_ok = 0;
  std::string missing_res;
  for (const char* aa : kCanonical20) {
    const std::string can = ForceField::canonical_name(aa);
    const std::string t_mid = ForceField::template_name_for(can, false, false);
    const std::string t_n   = ForceField::template_name_for(can, true, false);
    const std::string t_c   = ForceField::template_name_for(can, false, true);

    const PrepResidue* r_mid = ff.find_residue(t_mid);
    const PrepResidue* r_n   = ff.find_residue(t_n);
    const PrepResidue* r_c   = ff.find_residue(t_c);

    if (r_mid && !r_mid->atoms.empty() && !r_mid->template_coords.empty()) ++mid_ok;
    else missing_res += " " + t_mid;

    if (r_n && !r_n->atoms.empty() && !r_n->template_coords.empty()) ++nterm_ok;
    else missing_res += " " + t_n;

    if (r_c && !r_c->atoms.empty() && !r_c->template_coords.empty()) ++cterm_ok;
    else missing_res += " " + t_c;
  }
  tr.check(mid_ok == 20 && nterm_ok == 20 && cterm_ok == 20,
           "All 20 canonical AAs + N-term + C-term templates present with coords",
           "mid=" + std::to_string(mid_ok) + "/20, N=" + std::to_string(nterm_ok) +
               "/20, C=" + std::to_string(cterm_ok) + "/20" + missing_res);

  // Explicit check of named terminal & special templates
  static const std::array<const char*, 12> kNamedTemplates = {
      "ALN", "GYN", "LNN", "ALC", "GYC", "LYC", "HIE", "HID", "HIP", "CYX", "ZN3", "PRN",
  };
  int named_ok = 0;
  std::string missing_named;
  for (const char* name : kNamedTemplates) {
    const PrepResidue* r = ff.find_residue(name);
    if (r && !r->atoms.empty()) {
      ++named_ok;
    } else {
      missing_named += std::string(" ") + name;
    }
  }
  tr.check(named_ok == static_cast<int>(kNamedTemplates.size()),
           "Named templates (ALN, GYN, LNN, ALC, GYC, LYC, HIE, HID, HIP, CYX, ZN3, PRN)",
           std::to_string(named_ok) + "/" + std::to_string(kNamedTemplates.size()) + missing_named);
  tr.check(ForceField::template_name_for("ALA", true, false) == "ALN" &&
               ForceField::template_name_for("GLY", true, false) == "GYN" &&
               ForceField::template_name_for("LYS", true, false) == "LNN" &&
               ForceField::template_name_for("ALA", false, true) == "ALC" &&
               ForceField::template_name_for("GLY", false, true) == "GYC",
           "ForceField::template_name_for terminal mappings");

  // AMBER bond lookups
  struct BondQuery { const char* a; const char* b; float r0_min; float r0_max; };
  static const std::array<BondQuery, 7> kBondQueries = {{
      {"C", "N", 1.28f, 1.40f},
      {"C", "O", 1.18f, 1.28f},
      {"N", "H", 0.95f, 1.06f},
      {"CX", "C", 1.45f, 1.58f},
      {"CX", "N", 1.40f, 1.52f},
      {"CT", "CT", 1.48f, 1.58f},
      {"S", "S", 1.98f, 2.10f},
  }};
  int bonds_ok = 0;
  for (const auto& q : kBondQueries) {
    AmberBondParam p;
    if (ff.lookup_bond(q.a, q.b, p) && p.k > 50.0f && p.r0 >= q.r0_min && p.r0 <= q.r0_max) {
      ++bonds_ok;
    }
  }
  tr.check(bonds_ok == static_cast<int>(kBondQueries.size()),
           "AMBER ff14SB bond parameter lookups (incl. disulfide S-S)",
           std::to_string(bonds_ok) + "/" + std::to_string(kBondQueries.size()));

  // AMBER angle lookups
  struct AngleQuery { const char* a; const char* b; const char* c; };
  static const std::array<AngleQuery, 6> kAngleQueries = {{
      {"N", "CX", "C"},
      {"CX", "C", "O"},
      {"CX", "C", "N"},
      {"C", "N", "H"},
      {"CT", "CT", "CT"},
      {"2C", "S", "S"},
  }};
  int angles_ok = 0;
  for (const auto& q : kAngleQueries) {
    AmberAngleParam p;
    if (ff.lookup_angle(q.a, q.b, q.c, p) && p.k_theta > 10.0f &&
        p.theta0 > 1.0f && p.theta0 < 3.0f) {
      ++angles_ok;
    }
  }
  tr.check(angles_ok == static_cast<int>(kAngleQueries.size()),
           "AMBER ff14SB angle parameter lookups",
           std::to_string(angles_ok) + "/" + std::to_string(kAngleQueries.size()));

  // AMBER dihedral lookups
  struct DiheQuery { const char* a; const char* b; const char* c; const char* d; };
  static const std::array<DiheQuery, 4> kDiheQueries = {{
      {"C", "N", "CX", "C"},
      {"N", "CX", "C", "N"},
      {"CT", "CT", "CT", "CT"},
      {"CX", "C", "N", "H"},
  }};
  int dihe_ok = 0;
  for (const auto& q : kDiheQueries) {
    std::vector<AmberTorsionEntry> terms;
    if (ff.lookup_dihedral(q.a, q.b, q.c, q.d, terms) && !terms.empty()) {
      ++dihe_ok;
    }
  }
  tr.check(dihe_ok == static_cast<int>(kDiheQueries.size()),
           "AMBER ff14SB dihedral parameter lookups (phi/psi/aliphatic/peptide)",
           std::to_string(dihe_ok) + "/" + std::to_string(kDiheQueries.size()));

  // AMBER improper lookups
  static const std::array<DiheQuery, 3> kImprQueries = {{
      {"CX", "N", "C", "O"},
      {"C", "CX", "N", "H"},
      {"CA", "CA", "CA", "HA"},
  }};
  int impr_ok = 0;
  for (const auto& q : kImprQueries) {
    std::vector<AmberTorsionEntry> terms;
    if (ff.lookup_improper(q.a, q.b, q.c, q.d, terms) && !terms.empty()) {
      ++impr_ok;
    }
  }
  tr.check(impr_ok == static_cast<int>(kImprQueries.size()),
           "AMBER ff14SB improper torsion lookups",
           std::to_string(impr_ok) + "/" + std::to_string(kImprQueries.size()));

  // Rotamer tables for all 17 rotameric canonical AAs (ALA, GLY, PRO have no chi rotamer library)
  struct RotSpec { const char* aa; size_t expected_chis; };
  static const std::array<RotSpec, 17> kRotSpecs = {{
      {"SER", 1}, {"THR", 1}, {"VAL", 1}, {"CYS", 1},
      {"ASP", 2}, {"ASN", 2}, {"HIS", 2}, {"ILE", 2},
      {"LEU", 2}, {"PHE", 2}, {"TRP", 2}, {"TYR", 2},
      {"GLU", 3}, {"GLN", 3}, {"MET", 3},
      {"ARG", 4}, {"LYS", 4},
  }};
  int rot_ok = 0;
  size_t total_rots = 0;
  std::string rot_fail;
  for (const auto& rs : kRotSpecs) {
    const auto& rots = ff.rotamers_for(rs.aa);
    bool ok = !rots.empty();
    for (const auto& e : rots) {
      if (e.chi_deg.size() < rs.expected_chis || !std::isfinite(e.probability) ||
          e.probability < 0.0f) {
        ok = false;
        break;
      }
    }
    if (ok) {
      ++rot_ok;
      total_rots += rots.size();
    } else {
      rot_fail += std::string(" ") + rs.aa + "(" + std::to_string(rots.size()) + ")";
    }
  }
  tr.check(rot_ok == static_cast<int>(kRotSpecs.size()),
           "Rotamer library tables loaded for all 17 rotameric AAs",
           std::to_string(rot_ok) + "/17, total entries=" + std::to_string(total_rots) + rot_fail);
  tr.check(ff.rotamers_for("ALA").empty() && ff.rotamers_for("GLY").empty() &&
               ff.rotamers_for("PRO").empty(),
           "Non-rotameric AAs (ALA, GLY, PRO) return empty rotamer list");
}

// ============================================================================
// 2. StructureBuilder::load_pdb on 1crn.pdb
// ============================================================================

void test_load_pdb(const SystemTopology& sys, TestRunner& tr) {
  std::cout << "\n=== [2] StructureBuilder::load_pdb (1crn.pdb) ===\n";

  tr.check(sys.n_residues == 46, "1CRN residue count == 46",
           "got " + std::to_string(sys.n_residues));
  tr.check(sys.n_atoms >= 635 && sys.n_atoms <= 660,
           "1CRN atom count ~648 with rebuilt hydrogens",
           "got " + std::to_string(sys.n_atoms));
  tr.check(sys.n_chains == 1, "1CRN chain count == 1",
           "got " + std::to_string(sys.n_chains));

  // Verify 3 disulfides: (3,40), (4,32), (16,26) in PDB resseq
  const std::set<int> expected_cyx_resseq = {3, 4, 16, 26, 32, 40};
  std::set<int> detected_cyx_resseq;
  for (const auto& r : sys.residues) {
    if (r.res_name == "CYX") detected_cyx_resseq.insert(r.pdb_resseq);
  }
  tr.check(detected_cyx_resseq == expected_cyx_resseq,
           "Disulfide CYX detection (resseq 3, 4, 16, 26, 32, 40)",
           "detected " + std::to_string(detected_cyx_resseq.size()) + " CYX residues");

  // Verify 3 SG-SG disulfide covalent bonds match pairs (3,40), (4,32), (16,26)
  const std::set<std::pair<int, int>> expected_ss_pairs = {{3, 40}, {4, 32}, {16, 26}};
  std::set<std::pair<int, int>> found_ss_pairs;
  double max_ss_err = 0.0;
  for (const auto& b : sys.bonds) {
    if (sys.atom_name[b.i] == "SG" && sys.atom_name[b.j] == "SG") {
      int r1 = sys.residues[sys.res_idx[b.i]].pdb_resseq;
      int r2 = sys.residues[sys.res_idx[b.j]].pdb_resseq;
      if (r1 > r2) std::swap(r1, r2);
      found_ss_pairs.insert({r1, r2});
      const double d = atom_dist(sys, b.i, b.j);
      max_ss_err = std::max(max_ss_err, std::fabs(d - static_cast<double>(b.r0)));
    }
  }
  std::ostringstream ss_info;
  ss_info << found_ss_pairs.size() << " SG-SG bonds, max |d-r0|=" << std::fixed
          << std::setprecision(3) << max_ss_err << " A";
  tr.check(found_ss_pairs == expected_ss_pairs,
           "Disulfide SG-SG bonds match (3-40, 4-32, 16-26)", ss_info.str());

  // Finite coordinates and parameters
  bool all_finite = true;
  for (int i = 0; i < sys.n_atoms; ++i) {
    if (!std::isfinite(sys.x[i]) || !std::isfinite(sys.y[i]) || !std::isfinite(sys.z[i]) ||
        !std::isfinite(sys.r_star[i]) || !std::isfinite(sys.eps[i]) ||
        !std::isfinite(sys.charge[i]) || !std::isfinite(sys.volume[i])) {
      all_finite = false;
      break;
    }
  }
  tr.check(all_finite, "All coordinates and nonbonded parameters finite");

  // All covalent bond lengths physically sane: 0.85 .. 2.35 A (including rebuilt H)
  double min_bl = 1e9, max_bl = 0.0;
  int bad_bonds = 0;
  std::string worst_bond_desc;
  for (const auto& b : sys.bonds) {
    const double d = atom_dist(sys, b.i, b.j);
    if (d < min_bl) min_bl = d;
    if (d > max_bl) max_bl = d;
    if (!std::isfinite(d) || d < 0.85 || d > 2.35) {
      ++bad_bonds;
      if (worst_bond_desc.empty()) {
        std::ostringstream os;
        os << sys.residues[sys.res_idx[b.i]].res_name << sys.residues[sys.res_idx[b.i]].pdb_resseq
           << ":" << sys.atom_name[b.i] << "-" << sys.atom_name[b.j] << "=" << d << "A";
        worst_bond_desc = os.str();
      }
    }
  }
  std::ostringstream bl_info;
  bl_info << sys.bonds.size() << " bonds, range [" << std::fixed << std::setprecision(3)
          << min_bl << ", " << max_bl << "] A";
  if (!worst_bond_desc.empty()) bl_info << " bad=" << bad_bonds << " (" << worst_bond_desc << ")";
  tr.check(!sys.bonds.empty() && bad_bonds == 0,
           "All covalent bond lengths in [0.85, 2.35] A (incl. rebuilt H)", bl_info.str());

  // Non-empty topology terms
  tr.check(!sys.angles.empty(), "Non-empty angle terms",
           std::to_string(sys.angles.size()));
  tr.check(!sys.dihedrals.empty(), "Non-empty dihedral terms",
           std::to_string(sys.dihedrals.size()));
  tr.check(!sys.impropers.empty(), "Non-empty improper terms",
           std::to_string(sys.impropers.size()));
  tr.check(!sys.hb_donors.empty() && !sys.hb_acceptors.empty(),
           "Non-empty H-bond donors & acceptors",
           "donors=" + std::to_string(sys.hb_donors.size()) +
               ", acceptors=" + std::to_string(sys.hb_acceptors.size()));
  tr.check(!sys.rot_groups.empty() && !sys.rot_members.empty(),
           "Non-empty dihedral rotation groups",
           "groups=" + std::to_string(sys.rot_groups.size()) +
               ", members=" + std::to_string(sys.rot_members.size()));
}

// ============================================================================
// 3. StructureBuilder::mutate verification
// ============================================================================

void test_mutate(const SystemTopology& wt, const ForceField& ff, TestRunner& tr) {
  std::cout << "\n=== [3] StructureBuilder::mutate (1crn.pdb) ===\n";

  // Mutate internal, proline, N-term, C-term positions simultaneously:
  //   res 16 (ARG17) -> ALA
  //   res  5 (SER6)  -> TRP
  //   res 10 (SER11) -> ARG
  //   res 20 (THR21) -> PRO
  //   res  0 (THR1, N-term) -> VAL
  //   res 45 (ASN46, C-term) -> LEU
  const std::vector<MutationSpec> specs = {
      {16, 'A'},
      {5,  'W'},
      {10, 'R'},
      {20, 'P'},
      {0,  'V'},
      {45, 'L'},
  };

  SystemTopology mut = StructureBuilder::mutate(wt, ff, specs);

  tr.check(mut.n_residues == wt.n_residues, "Mutated residue count preserved",
           std::to_string(mut.n_residues));

  // Check residue identities & terminal template names
  const bool id_ok =
      mut.residues[16].res_name == "ALA" && mut.residues[16].aa1 == 'A' &&
      mut.residues[5].res_name  == "TRP" && mut.residues[5].aa1  == 'W' &&
      mut.residues[10].res_name == "ARG" && mut.residues[10].aa1 == 'R' &&
      mut.residues[20].res_name == "PRO" && mut.residues[20].aa1 == 'P' &&
      mut.residues[0].res_name  == "VAL" && mut.residues[0].template_name  == "VAN" &&
      mut.residues[0].is_nterm &&
      mut.residues[45].res_name == "LEU" && mut.residues[45].template_name == "LEC" &&
      mut.residues[45].is_cterm;
  tr.check(id_ok, "Mutated residue names & N/C terminal templates updated (VAN, LEC, PRO, TRP, ARG, ALA)");

  // Check zero NaNs/Infs
  bool all_finite = true;
  for (int i = 0; i < mut.n_atoms; ++i) {
    if (!std::isfinite(mut.x[i]) || !std::isfinite(mut.y[i]) || !std::isfinite(mut.z[i]) ||
        !std::isfinite(mut.r_star[i]) || !std::isfinite(mut.eps[i]) ||
        !std::isfinite(mut.charge[i])) {
      all_finite = false;
      break;
    }
  }
  tr.check(all_finite, "Zero NaNs/Infs in mutated coordinates & parameters");

  // Verify backbone N, CA, C, O preserved to < 1e-4 A on all 46 residues (especially mutated ones)
  static const std::array<const char*, 4> kBbAtoms = {"N", "CA", "C", "O"};
  double max_bb_shift_mut = 0.0;
  double max_bb_shift_all = 0.0;
  std::set<int> mut_set;
  for (const auto& s : specs) mut_set.insert(s.res_idx);

  bool bb_found_all = true;
  for (int r = 0; r < wt.n_residues; ++r) {
    for (const char* aname : kBbAtoms) {
      const int ia = find_atom_in_residue(wt, r, aname);
      const int ib = find_atom_in_residue(mut, r, aname);
      if (ia < 0 || ib < 0) {
        bb_found_all = false;
        continue;
      }
      const double dx = static_cast<double>(wt.x[ia]) - static_cast<double>(mut.x[ib]);
      const double dy = static_cast<double>(wt.y[ia]) - static_cast<double>(mut.y[ib]);
      const double dz = static_cast<double>(wt.z[ia]) - static_cast<double>(mut.z[ib]);
      const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
      max_bb_shift_all = std::max(max_bb_shift_all, d);
      if (mut_set.count(r)) max_bb_shift_mut = std::max(max_bb_shift_mut, d);
    }
  }
  std::ostringstream bb_info;
  bb_info << "max_mut=" << std::scientific << std::setprecision(2) << max_bb_shift_mut
          << " A, max_all=" << max_bb_shift_all << " A";
  tr.check(bb_found_all && max_bb_shift_mut < 1e-4 && max_bb_shift_all < 1e-4,
           "Backbone N, CA, C, O preserved to < 1e-4 A", bb_info.str());

  // Verify all covalent bond lengths in mutated structure (especially new sidechains) are sane
  double min_bl = 1e9, max_bl = 0.0;
  int bad_bonds = 0;
  std::string bad_desc;
  for (const auto& b : mut.bonds) {
    const double d = atom_dist(mut, b.i, b.j);
    min_bl = std::min(min_bl, d);
    max_bl = std::max(max_bl, d);
    if (!std::isfinite(d) || d < 0.85 || d > 2.35) {
      ++bad_bonds;
      if (bad_desc.empty()) {
        std::ostringstream os;
        os << mut.residues[mut.res_idx[b.i]].res_name << mut.residues[mut.res_idx[b.i]].pdb_resseq
           << ":" << mut.atom_name[b.i] << "-" << mut.atom_name[b.j] << "=" << d << "A";
        bad_desc = os.str();
      }
    }
  }
  std::ostringstream mbl_info;
  mbl_info << mut.bonds.size() << " bonds, range [" << std::fixed << std::setprecision(3)
           << min_bl << ", " << max_bl << "] A";
  if (!bad_desc.empty()) mbl_info << " bad=" << bad_bonds << " (" << bad_desc << ")";
  tr.check(!mut.bonds.empty() && bad_bonds == 0,
           "All bond lengths in mutated structure in [0.85, 2.35] A", mbl_info.str());
}

// ============================================================================
// 4. compute_dihedral_rad & set_chi_deg_cpu verification
// ============================================================================

void test_chi_rotations(const SystemTopology& wt, TestRunner& tr) {
  std::cout << "\n=== [4] compute_dihedral_rad & set_chi_deg_cpu ===\n";

  // Find a LEU and an ARG residue in 1CRN with chi1 rot_group
  int leu_res = -1;
  int arg_res = -1;
  for (int r = 0; r < wt.n_residues; ++r) {
    if (leu_res < 0 && wt.residues[r].res_name == "LEU" && wt.residues[r].rot_group_count >= 1) {
      leu_res = r;
    }
    if (arg_res < 0 && wt.residues[r].res_name == "ARG" && wt.residues[r].rot_group_count >= 1) {
      arg_res = r;
    }
  }
  tr.check(leu_res >= 0 && arg_res >= 0,
           "Located LEU and ARG residues with chi1 RotGroups",
           "LEU idx=" + std::to_string(leu_res) + ", ARG idx=" + std::to_string(arg_res));
  if (leu_res < 0 || arg_res < 0) return;

  // Baseline bond lengths
  std::vector<double> base_bl(wt.bonds.size());
  for (size_t k = 0; k < wt.bonds.size(); ++k) {
    base_bl[k] = atom_dist(wt, wt.bonds[k].i, wt.bonds[k].j);
  }

  static const std::array<float, 3> kTargets = {60.0f, 180.0f, -60.0f};
  const std::array<std::pair<const char*, int>, 2> test_res = {{
      {"LEU", leu_res},
      {"ARG", arg_res},
  }};

  for (const auto& [label, res_idx] : test_res) {
    SystemTopology sys = wt;
    const auto& rinfo = sys.residues[res_idx];
    // Find chi1 group (chi_idx == 0)
    int chi1_g = -1;
    for (int g = rinfo.rot_group_start; g < rinfo.rot_group_start + rinfo.rot_group_count; ++g) {
      if (sys.rot_groups[g].chi_idx == 0) {
        chi1_g = g;
        break;
      }
    }
    if (chi1_g < 0) {
      tr.check(false, std::string("chi1 RotGroup found for ") + label);
      continue;
    }

    const RotGroup& rg = sys.rot_groups[chi1_g];
    double max_ang_err = 0.0;
    double max_bl_drift = 0.0;

    for (float target_deg : kTargets) {
      StructureBuilder::set_chi_deg_cpu(sys, res_idx, 0, target_deg);
      const float meas_rad =
          StructureBuilder::compute_dihedral_rad(sys, rg.atom_i, rg.axis_a, rg.axis_b, rg.atom_l);
      const double meas_deg = static_cast<double>(meas_rad) * RAD2DEG;
      const double err = std::fabs(wrap_deg_diff(meas_deg, static_cast<double>(target_deg)));
      max_ang_err = std::max(max_ang_err, err);

      for (size_t k = 0; k < sys.bonds.size(); ++k) {
        const double d = atom_dist(sys, sys.bonds[k].i, sys.bonds[k].j);
        max_bl_drift = std::max(max_bl_drift, std::fabs(d - base_bl[k]));
      }
    }

    std::ostringstream info;
    info << "resseq=" << rinfo.pdb_resseq << ", max_ang_err=" << std::fixed << std::setprecision(4)
         << max_ang_err << " deg, max_bond_drift=" << std::scientific << std::setprecision(2)
         << max_bl_drift << " A";
    tr.check(max_ang_err < 0.05 && max_bl_drift < 1e-4,
             std::string("set_chi_deg_cpu (60, 180, -60 deg) on ") + label +
                 " matches < 0.05 deg & preserves all bond lengths < 1e-4 A",
             info.str());
  }
}

// ============================================================================
// 5. StructureBuilder::truncate_chain verification
// ============================================================================

void verify_truncated(const SystemTopology& src,
                      const SystemTopology& trunc,
                      int chain_id,
                      int expected_poly_res,
                      bool expect_nme,
                      bool expect_ideal_nme,
                      const std::string& label,
                      TestRunner& tr) {
  const int expected_chain_res = expected_poly_res + (expect_nme ? 1 : 0);
  const auto& ch = trunc.chains[chain_id];

  // 1. Exact chain residue count & ChainInfo integrity
  bool chain_info_ok = (trunc.n_chains == src.n_chains) &&
                       (ch.res_count == expected_chain_res);
  int sum_res = 0, sum_atoms = 0;
  for (int c = 0; c < trunc.n_chains; ++c) {
    const auto& ci = trunc.chains[c];
    if (ci.res_start != sum_res || ci.atom_start != sum_atoms) chain_info_ok = false;
    sum_res += ci.res_count;
    sum_atoms += ci.atom_count;
    if (c != chain_id) {
      if (ci.res_count != src.chains[c].res_count || ci.atom_count != src.chains[c].atom_count) {
        chain_info_ok = false;
      }
    }
  }
  if (sum_res != trunc.n_residues || sum_atoms != trunc.n_atoms) chain_info_ok = false;
  tr.check(chain_info_ok, label + ": exact residue count & ChainInfo integrity",
           "chain_res=" + std::to_string(ch.res_count) + "/" + std::to_string(expected_chain_res) +
               ", total_res=" + std::to_string(trunc.n_residues) +
               ", total_atoms=" + std::to_string(trunc.n_atoms));

  // 2. Zero NaNs / Infs
  bool all_finite = true;
  for (int i = 0; i < trunc.n_atoms; ++i) {
    if (!std::isfinite(trunc.x[i]) || !std::isfinite(trunc.y[i]) || !std::isfinite(trunc.z[i]) ||
        !std::isfinite(trunc.r_star[i]) || !std::isfinite(trunc.eps[i]) ||
        !std::isfinite(trunc.charge[i]) || !std::isfinite(trunc.volume[i])) {
      all_finite = false;
      break;
    }
  }
  tr.check(all_finite, label + ": zero NaNs/Infs");

  // 3. Exact net integer charge on truncated chain & preserved charge on other chains
  double chain_q = 0.0;
  for (int a = ch.atom_start; a < ch.atom_start + ch.atom_count; ++a) {
    chain_q += static_cast<double>(trunc.charge[a]);
  }
  double total_q = 0.0;
  for (int a = 0; a < trunc.n_atoms; ++a) {
    total_q += static_cast<double>(trunc.charge[a]);
  }
  double src_other_q = 0.0;
  for (int c = 0; c < src.n_chains; ++c) {
    if (c == chain_id) continue;
    const auto& sc = src.chains[c];
    for (int a = sc.atom_start; a < sc.atom_start + sc.atom_count; ++a) {
      src_other_q += static_cast<double>(src.charge[a]);
    }
  }
  const double trunc_other_q = total_q - chain_q;
  const double chain_q_err = std::fabs(chain_q - std::round(chain_q));
  const double other_q_err = std::fabs(trunc_other_q - src_other_q);
  const bool src_other_is_int = std::fabs(src_other_q - std::round(src_other_q)) < 1e-3;
  const bool total_q_ok = !src_other_is_int || std::fabs(total_q - std::round(total_q)) < 1e-3;
  std::ostringstream q_info;
  q_info << std::fixed << std::setprecision(4) << "chain_q=" << chain_q
         << ", total_q=" << total_q;
  tr.check(chain_q_err < 1e-3 && other_q_err < 1e-4 && total_q_ok,
           label + ": exact net integer chain charge & preserved complex charge", q_info.str());

  // 4. Terminal / NME metadata, peptide bond, & bonded parameters check
  const int last_poly_r = ch.res_start + expected_poly_res - 1;
  const auto& last_poly = trunc.residues[last_poly_r];
  bool term_ok = false;
  std::string term_detail;
  if (!expect_nme) {
    const int c_last = find_atom_in_residue(trunc, last_poly_r, "C");
    const int oxt = find_atom_in_residue(trunc, last_poly_r, "OXT");
    bool has_coxt_bond = false;
    double coxt_dist = -1.0;
    for (const auto& b : trunc.bonds) {
      if ((b.i == c_last && b.j == oxt) || (b.i == oxt && b.j == c_last)) {
        has_coxt_bond = true;
        coxt_dist = atom_dist(trunc, c_last, oxt);
        break;
      }
    }
    term_ok = last_poly.is_cterm && (oxt >= 0) && has_coxt_bond &&
              coxt_dist >= 1.10 && coxt_dist <= 1.40;
    std::ostringstream os;
    os << std::fixed << std::setprecision(3) << "last=" << last_poly.template_name
       << " +OXT, C-OXT=" << coxt_dist << "A";
    term_detail = os.str();
  } else {
    const int nme_r = ch.res_start + expected_poly_res;
    const auto& nme = trunc.residues[nme_r];
    const int oxt = find_atom_in_residue(trunc, last_poly_r, "OXT");
    const int c_last = find_atom_in_residue(trunc, last_poly_r, "C");
    const int ca_last = find_atom_in_residue(trunc, last_poly_r, "CA");
    const int n_nme = find_atom_in_residue(trunc, nme_r, "N");
    const int ch3_nme = find_atom_in_residue(trunc, nme_r, "CH3");
    bool has_cn_bond = false;
    int nme_bond_count = 0;
    double cn_dist = -1.0;
    for (const auto& b : trunc.bonds) {
      if ((b.i == c_last && b.j == n_nme) || (b.i == n_nme && b.j == c_last)) {
        has_cn_bond = true;
        cn_dist = atom_dist(trunc, c_last, n_nme);
      }
      if (trunc.res_idx[b.i] == nme_r || trunc.res_idx[b.j] == nme_r) {
        ++nme_bond_count;
      }
    }
    bool has_nme_improper = false;
    for (const auto& imp : trunc.impropers) {
      if (imp.k == n_nme) {
        has_nme_improper = true;
        break;
      }
    }
    const double n_ch3_dist = (n_nme >= 0 && ch3_nme >= 0) ? atom_dist(trunc, n_nme, ch3_nme) : -1.0;
    const double omega_deg =
        (ca_last >= 0 && c_last >= 0 && n_nme >= 0 && ch3_nme >= 0)
            ? static_cast<double>(
                  StructureBuilder::compute_dihedral_rad(trunc, ca_last, c_last, n_nme, ch3_nme)) *
                  RAD2DEG
            : 0.0;
    term_ok = !last_poly.is_cterm && (oxt < 0) &&
              nme.res_name == "NME" && nme.is_het && nme.aa1 == 'X' &&
              !nme.is_nterm && !nme.is_cterm && nme.atom_count == 6 &&
              nme.pdb_resseq == last_poly.pdb_resseq + 1 &&
              has_cn_bond && nme_bond_count == 6 && has_nme_improper &&
              cn_dist >= 1.15 && cn_dist <= 1.55 &&
              n_ch3_dist >= 1.25 && n_ch3_dist <= 1.65;
    if (expect_ideal_nme) {
      term_ok = term_ok && std::fabs(cn_dist - 1.335) < 0.005 &&
                std::fabs(n_ch3_dist - 1.449) < 0.005 &&
                std::fabs(std::fabs(omega_deg) - 180.0) < 1.0;
    }
    std::ostringstream os;
    os << std::fixed << std::setprecision(3) << "last=" << last_poly.template_name
       << " +NME, C-N=" << cn_dist << "A, N-CH3=" << n_ch3_dist
       << "A, omega=" << std::setprecision(1) << omega_deg << "deg, nme_bonds=" << nme_bond_count;
    term_detail = os.str();
  }
  tr.check(term_ok, label + ": terminal/NME template & peptide bond geometry", term_detail);

  // 5. All covalent bond lengths in [0.85, 2.35] A
  double min_bl = 1e9, max_bl = 0.0;
  int bad_bonds = 0;
  std::string bad_desc;
  for (const auto& b : trunc.bonds) {
    const double d = atom_dist(trunc, b.i, b.j);
    min_bl = std::min(min_bl, d);
    max_bl = std::max(max_bl, d);
    if (!std::isfinite(d) || d < 0.85 || d > 2.35) {
      ++bad_bonds;
      if (bad_desc.empty()) {
        std::ostringstream os;
        os << trunc.residues[trunc.res_idx[b.i]].res_name
           << trunc.residues[trunc.res_idx[b.i]].pdb_resseq << ":" << trunc.atom_name[b.i] << "-"
           << trunc.atom_name[b.j] << "=" << d << "A";
        bad_desc = os.str();
      }
    }
  }
  std::ostringstream bl_info;
  bl_info << trunc.bonds.size() << " bonds, range [" << std::fixed << std::setprecision(3)
          << min_bl << ", " << max_bl << "] A";
  if (!bad_desc.empty()) bl_info << " bad=" << bad_bonds << " (" << bad_desc << ")";
  tr.check(!trunc.bonds.empty() && bad_bonds == 0,
           label + ": all covalent bond lengths in [0.85, 2.35] A", bl_info.str());

  // 6. Heavy atoms of kept polymeric residues (excluding OXT) preserved to < 1e-4 A
  double max_heavy_shift = 0.0;
  for (int k = 0; k < expected_poly_res; ++k) {
    const int sr = src.chains[chain_id].res_start + k;
    const int tr_r = ch.res_start + k;
    const auto& tr_res = trunc.residues[tr_r];
    for (int a = tr_res.atom_start; a < tr_res.atom_start + tr_res.atom_count; ++a) {
      if (trunc.is_hydrogen[a] || trunc.atom_name[a] == "OXT") continue;
      const int sa = find_atom_in_residue(src, sr, trunc.atom_name[a]);
      if (sa < 0) continue;
      const double dx = static_cast<double>(trunc.x[a]) - static_cast<double>(src.x[sa]);
      const double dy = static_cast<double>(trunc.y[a]) - static_cast<double>(src.y[sa]);
      const double dz = static_cast<double>(trunc.z[a]) - static_cast<double>(src.z[sa]);
      max_heavy_shift = std::max(max_heavy_shift, std::sqrt(dx * dx + dy * dy + dz * dz));
    }
  }
  std::ostringstream hs_info;
  hs_info << "max_shift=" << std::scientific << std::setprecision(2) << max_heavy_shift << " A";
  tr.check(max_heavy_shift < 1e-4,
           label + ": kept heavy atoms preserved to < 1e-4 A", hs_info.str());
}

void test_truncate_chain(const SystemTopology& crn,
                         const ForceField& ff,
                         const std::string& /*data_dir*/,
                         TestRunner& tr) {
  std::cout << "\n=== [5] StructureBuilder::truncate_chain ===\n";

  // 5a. 1crn.pdb truncated to 10 residues (cterm & nme) + full 46-mer ideal NME cap
  {
    SystemTopology t_cterm = StructureBuilder::truncate_chain(crn, ff, 0, 10, false);
    verify_truncated(crn, t_cterm, 0, 10, false, false, "1CRN->10 (cterm)", tr);

    SystemTopology t_nme = StructureBuilder::truncate_chain(crn, ff, 0, 10, true);
    verify_truncated(crn, t_nme, 0, 10, true, false, "1CRN->10 (nme from res 11)", tr);

    SystemTopology t_ideal = StructureBuilder::truncate_chain(crn, ff, 0, 46, true);
    verify_truncated(crn, t_ideal, 0, 46, true, true, "1CRN->46 (ideal trans NME)", tr);
  }

}

// ============================================================================
// 6. Solvation params & AtomicParamSet verification
// ============================================================================

void test_solvation_and_param_sets(const SystemTopology& crn,
                                   const ForceField& ff,
                                   const std::string& /*data_dir*/,
                                   TestRunner& tr) {
  std::cout << "\n=== [6] Solvation params & AtomicParamSet ===\n";

  // 6a. AtomicParamSet name <-> parse round-trips
  {
    static const std::array<AtomicParamSet, 5> kAllPS = {
        AtomicParamSet::AMBER_FF14SB,
        AtomicParamSet::AMBER_MDEC_075,
        AtomicParamSet::CHARMM36M,
        AtomicParamSet::OPLS_AA,
        AtomicParamSet::AMBER_BONDI,
    };
    bool ps_roundtrip = true;
    for (AtomicParamSet ps : kAllPS) {
      const std::string nm = ForceField::param_set_name(ps);
      if (nm.empty() || ForceField::parse_param_set(nm) != ps) ps_roundtrip = false;
    }
    tr.check(ps_roundtrip, "param_set_name / parse_param_set round-trip for all 5 AtomicParamSets");
  }

  // 6b. populate_solvation_params verification on 1crn.pdb (born_radius, lens_born_b, rot_ent_atom)
  {
    const int N = crn.n_atoms;
    const bool sizes_ok =
        static_cast<int>(crn.born_radius.size()) == N &&
        static_cast<int>(crn.lens_born_b.size()) == N &&
        static_cast<int>(crn.rot_ent_atom.size()) == N;

    bool values_ok = sizes_ok;
    int pos_rot_ent_atoms = 0;
    int pos_born_b_atoms = 0;
    for (int i = 0; i < N && values_ok; ++i) {
      if (!std::isfinite(crn.born_radius[i]) || crn.born_radius[i] <= 0.0f ||
          !std::isfinite(crn.lens_born_b[i]) || crn.lens_born_b[i] < 0.0f ||
          !std::isfinite(crn.rot_ent_atom[i]) || crn.rot_ent_atom[i] < 0.0f) {
        values_ok = false;
      }
      if (crn.rot_ent_atom[i] > 0.0f) ++pos_rot_ent_atoms;
      if (crn.lens_born_b[i] > 0.0f) ++pos_born_b_atoms;
    }
    tr.check(values_ok && pos_rot_ent_atoms > 20 && pos_born_b_atoms > 100,
             "1CRN solvation parameters (born_radius, lens_born_b >= 0, rot_ent_atom) valid",
             "pos_born_b=" + std::to_string(pos_born_b_atoms) +
                 ", rot_ent_atoms=" + std::to_string(pos_rot_ent_atoms));
  }

  // Helper to verify all 5 AtomicParamSets on a given SystemTopology
  auto verify_all_param_sets = [&](const SystemTopology& base,
                                   const std::string& label,
                                   bool check_every_res_int_q) {
    static const std::array<AtomicParamSet, 5> kAllPS = {
        AtomicParamSet::AMBER_FF14SB,
        AtomicParamSet::AMBER_MDEC_075,
        AtomicParamSet::CHARMM36M,
        AtomicParamSet::OPLS_AA,
        AtomicParamSet::AMBER_BONDI,
    };

    SystemTopology work = base;
    ff.apply_atomic_param_set(work, AtomicParamSet::AMBER_FF14SB);
    const std::vector<float> orig_q = work.charge;
    const std::vector<float> orig_r = work.r_star;
    const std::vector<float> orig_e = work.eps;
    const std::vector<float> orig_v = work.volume;

    double amber_total_q = 0.0;
    for (float q : orig_q) amber_total_q += static_cast<double>(q);

    for (AtomicParamSet ps : kAllPS) {
      ff.apply_atomic_param_set(work, ps);
      const std::string ps_name = ForceField::param_set_name(ps);

      // Finite, r_star > 0 (except AMBER parm10 HO which has r_star == 0, eps == 0), eps >= 0
      bool params_ok = true;
      std::string bad_atom;
      for (int i = 0; i < work.n_atoms; ++i) {
        const bool is_amber_ho =
            (ps == AtomicParamSet::AMBER_FF14SB || ps == AtomicParamSet::AMBER_MDEC_075) &&
            work.amber_type[i] == "HO";
        const bool r_ok = is_amber_ho ? (work.r_star[i] >= 0.0f) : (work.r_star[i] > 0.0f);
        if (!std::isfinite(work.charge[i]) || !std::isfinite(work.r_star[i]) ||
            !std::isfinite(work.eps[i]) || !std::isfinite(work.volume[i]) ||
            !std::isfinite(work.born_radius[i]) || !std::isfinite(work.lens_born_b[i]) ||
            !r_ok || work.eps[i] < 0.0f) {
          params_ok = false;
          bad_atom = work.residues[work.res_idx[i]].res_name + ":" + work.atom_name[i] +
                     " r=" + std::to_string(work.r_star[i]) +
                     " e=" + std::to_string(work.eps[i]);
          break;
        }
      }

      if (ps == AtomicParamSet::AMBER_MDEC_075) {
        double mdec_total_q = 0.0;
        double max_atom_err = 0.0;
        for (int i = 0; i < work.n_atoms; ++i) {
          mdec_total_q += static_cast<double>(work.charge[i]);
          max_atom_err = std::max(max_atom_err,
                                  std::fabs(static_cast<double>(work.charge[i]) -
                                            0.75 * static_cast<double>(orig_q[i])));
        }
        const double net_err = std::fabs(mdec_total_q - 0.75 * amber_total_q);
        std::ostringstream info;
        info << std::fixed << std::setprecision(4) << "q=" << mdec_total_q
             << " vs 0.75*amber=" << (0.75 * amber_total_q);
        tr.check(params_ok && net_err < 1e-3 && max_atom_err < 1e-5,
                 label + " [" + ps_name + "]: 0.75x AMBER charges & valid params", info.str());
      } else {
        // Check net integer charge per chain (and optionally per residue)
        bool chain_q_ok = true;
        double max_chain_err = 0.0;
        for (int c = 0; c < work.n_chains; ++c) {
          const auto& ch = work.chains[c];
          double cq = 0.0;
          for (int a = ch.atom_start; a < ch.atom_start + ch.atom_count; ++a) {
            cq += static_cast<double>(work.charge[a]);
          }
          const double err = std::fabs(cq - std::round(cq));
          max_chain_err = std::max(max_chain_err, err);
          if (err >= 1e-3) chain_q_ok = false;
        }

        bool res_q_ok = true;
        std::string bad_res;
        if (check_every_res_int_q) {
          for (int r = 0; r < work.n_residues; ++r) {
            const auto& res = work.residues[r];
            if (res.res_name == "CY3" || res.res_name == "HD1" ||
                res.res_name == "HE1" || res.res_name == "ZN3") {
              continue;
            }
            double rq = 0.0;
            for (int a = res.atom_start; a < res.atom_start + res.atom_count; ++a) {
              rq += static_cast<double>(work.charge[a]);
            }
            if (std::fabs(rq - std::round(rq)) >= 1e-4) {
              res_q_ok = false;
              std::ostringstream os;
              os << res.template_name << "(" << res.res_name << ",q=" << rq << ")";
              bad_res = os.str();
              break;
            }
          }
        }

        std::ostringstream info;
        info << std::scientific << std::setprecision(2) << "max_chain_q_err=" << max_chain_err;
        if (!bad_res.empty()) info << " bad_res=" << bad_res;
        if (!bad_atom.empty()) info << " bad_atom=" << bad_atom;
        tr.check(params_ok && chain_q_ok && res_q_ok,
                 label + " [" + ps_name + "]: exact integer formal charge & valid LJ/solv params",
                 info.str());
      }
    }

    // Idempotency: re-applying AMBER_FF14SB after CHARMM36M restores bit-exact charges & r_star
    ff.apply_atomic_param_set(work, AtomicParamSet::CHARMM36M);
    ff.apply_atomic_param_set(work, AtomicParamSet::AMBER_FF14SB);
    const bool bit_exact = (work.charge == orig_q) && (work.r_star == orig_r) &&
                           (work.eps == orig_e) && (work.volume == orig_v);
    tr.check(bit_exact, label + ": CHARMM36M -> AMBER_FF14SB restores bit-exact charges/LJ/vol");
  };

  // 6c. All 5 param sets on 1crn.pdb
  verify_all_param_sets(crn, "1CRN", true);

  // 6d. Synthetic all-20-AA structure (mutating 1crn positions 1..20 to all 20 canonical AAs,
  //     plus N-term PRO, C-term GLY, and NME-capped variant)
  {
    const std::string all20 = "ACDEFGHIKLMNPQRSTVWY";
    std::vector<MutationSpec> specs;
    specs.reserve(22);
    specs.push_back({0, 'P'});  // N-term PRO (PRN)
    for (int i = 0; i < 20; ++i) {
      specs.push_back({i + 1, all20[static_cast<size_t>(i)]});
    }
    specs.push_back({45, 'G'});  // C-term GLY (GYC)
    SystemTopology sys20 = StructureBuilder::mutate(crn, ff, specs);
    verify_all_param_sets(sys20, "All-20-AA (+PRN/+GYC)", true);

    // Also test N-term GLY + NME cap
    SystemTopology sys_nme = StructureBuilder::truncate_chain(sys20, ff, 0, 22, true);
    sys_nme = StructureBuilder::mutate(sys_nme, ff, {{0, 'G'}});
    verify_all_param_sets(sys_nme, "All-20-AA (+GYN/+NME)", true);
  }

}

void test_native_amber_loader(const std::string& data_dir,
                              const std::string& pdb_path,
                              TestRunner& tr) {
  std::cout << "\n=== [7] Native AMBER Loader & Intra-Group Still Born Hierarchy ===\n";

  // Verify standalone 3-file AMBER loading (parm10.dat + frcmod.ff14SB + amber.prep)
  const fs::path src_root(data_dir);
  const fs::path tmp_dir = fs::temp_directory_path() / "protcad_native_amber_test";
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  fs::create_directories(tmp_dir, ec);
  fs::copy_file(src_root / "amber" / "parm10.dat", tmp_dir / "parm10.dat",
                fs::copy_options::overwrite_existing);
  fs::copy_file(src_root / "amber" / "frcmod.ff14SB", tmp_dir / "frcmod.ff14SB",
                fs::copy_options::overwrite_existing);
  fs::copy_file(src_root / "amber.prep", tmp_dir / "amber.prep",
                fs::copy_options::overwrite_existing);

  ForceField ff_nat = ForceField::load(tmp_dir.string());

  const std::vector<std::pair<std::string, size_t>> expected_chis = {
      {"SER", 1}, {"CYS", 1}, {"VAL", 1}, {"THR", 1},
      {"LEU", 2}, {"ILE", 2}, {"ASP", 2}, {"ASN", 2},
      {"PHE", 2}, {"TYR", 2}, {"HIE", 2}, {"TRP", 2},
      {"GLU", 3}, {"GLN", 3}, {"MET", 3},
      {"LYS", 4}, {"ARG", 4},
  };
  int chi_ok = 0, rot_ok = 0, coord_ok = 0;
  for (const auto& [resname, n_chi] : expected_chis) {
    const PrepResidue* r = ff_nat.find_residue(resname);
    if (!r) continue;
    if (!r->chi_chains.empty() && r->chi_chains[0].size() == n_chi + 3) ++chi_ok;
    const auto& rots = ff_nat.rotamers_for(resname);
    size_t expect_n = 1;
    for (size_t k = 0; k < n_chi; ++k) expect_n *= 3;
    if (rots.size() == expect_n) ++rot_ok;
    if (r->template_coords.size() == r->atoms.size()) ++coord_ok;
  }
  tr.check(chi_ok == static_cast<int>(expected_chis.size()),
           "Native AMBER: on-the-fly chi chains match all 17 rotatable AAs",
           std::to_string(chi_ok) + "/" + std::to_string(expected_chis.size()));
  tr.check(rot_ok == static_cast<int>(expected_chis.size()),
           "Native AMBER: on-the-fly hybridization rotamers generated for all 17 rotatable AAs",
           std::to_string(rot_ok) + "/" + std::to_string(expected_chis.size()));
  tr.check(coord_ok == static_cast<int>(expected_chis.size()),
           "Native AMBER: on-the-fly NeRF Z-matrix 3D coords populated for all atoms",
           std::to_string(coord_ok) + "/" + std::to_string(expected_chis.size()));

  // Verify exact intra-group Still Born hydration hierarchy across hydrophobic, polar, and charged AAs
  SystemTopology sys_nat = StructureBuilder::load_pdb(pdb_path, ff_nat);
  auto sc_born_e2 = [&](char aa) {
    SystemTopology m = StructureBuilder::mutate(sys_nat, ff_nat, {{5, aa}});
    const auto& r = m.residues[5];
    double s = 0.0;
    for (int i = r.atom_start; i < r.atom_start + r.atom_count; ++i) {
      if (!m.is_backbone[i]) s += m.lens_born_b[i];
    }
    return 0.5 * K_COULOMB * (0.5 - 1.0 / 78.4) * s;
  };
  const double b_leu = sc_born_e2('L');
  const double b_asn = sc_born_e2('N');
  const double b_arg = sc_born_e2('R');
  const double b_lys = sc_born_e2('K');
  const double b_asp = sc_born_e2('D');
  const double b_glu = sc_born_e2('E');
  std::ostringstream bdet;
  bdet << std::fixed << std::setprecision(1)
       << "L=" << b_leu << " N=" << b_asn << " R=" << b_arg
       << " K=" << b_lys << " D=" << b_asp << " E=" << b_glu << " kcal/mol";
  tr.check(b_leu < 2.0 && b_asn > 5.0 && b_asn < 12.0 &&
               b_arg > 28.0 && b_arg < 42.0 && b_lys > 28.0 && b_lys < 45.0 &&
               b_asp > 28.0 && b_asp < 45.0 && b_glu > 28.0 && b_glu < 45.0,
           "Exact intra-group Still Born hierarchy (Leu < 2, Asn ~ 9, Arg/Lys/Asp/Glu ~ 35-39 kcal/mol)",
           bdet.str());

  fs::remove_all(tmp_dir, ec);
}

void test_mmcif_io(const SystemTopology& wt, const ForceField& ff, TestRunner& tr) {
  std::cout << "\n=== [8] mmCIF (.cif) Read & Write Round-Trip ===\n";

  std::error_code ec;
  const fs::path tmp_dir = fs::temp_directory_path(ec) / "protcad_mmcif_test";
  fs::create_directories(tmp_dir, ec);

  const fs::path cif_path = tmp_dir / "1crn_roundtrip.cif";
  // write_pdb auto-selects mmCIF when path ends in .cif
  StructureBuilder::write_pdb(cif_path.string(), wt);

  {
    std::ifstream ifs(cif_path);
    std::string first_line;
    std::getline(ifs, first_line);
    tr.check(first_line.rfind("data_", 0) == 0,
             "write_pdb(.cif) auto-writes PDBx/mmCIF header");
  }

  SystemTopology reloaded = StructureBuilder::load_structure(cif_path.string(), ff);
  tr.check(reloaded.n_atoms == wt.n_atoms &&
               reloaded.n_residues == wt.n_residues &&
               reloaded.chains.size() == wt.chains.size(),
           "mmCIF round-trip preserves atom, residue & chain counts",
           "atoms=" + std::to_string(reloaded.n_atoms) +
               " res=" + std::to_string(reloaded.n_residues));

  tr.check(reloaded.bonds.size() == wt.bonds.size() &&
               reloaded.angles.size() == wt.angles.size() &&
               reloaded.dihedrals.size() == wt.dihedrals.size(),
           "mmCIF round-trip preserves full bonded topology",
           "bonds=" + std::to_string(reloaded.bonds.size()));

  double max_heavy_err = 0.0;
  for (int i = 0; i < std::min(wt.n_atoms, reloaded.n_atoms); ++i) {
    if (wt.is_hydrogen[i]) continue;
    const double dx = static_cast<double>(wt.x[i]) - static_cast<double>(reloaded.x[i]);
    const double dy = static_cast<double>(wt.y[i]) - static_cast<double>(reloaded.y[i]);
    const double dz = static_cast<double>(wt.z[i]) - static_cast<double>(reloaded.z[i]);
    max_heavy_err = std::max(max_heavy_err, std::sqrt(dx * dx + dy * dy + dz * dz));
  }
  std::ostringstream err_info;
  err_info << "max_heavy_err=" << std::scientific << std::setprecision(2) << max_heavy_err << " A";
  tr.check(max_heavy_err < 2e-3,
           "mmCIF round-trip preserves heavy-atom coordinates (< 2e-3 A)", err_info.str());

  // Synthetic mmCIF edge cases: multi-model, altLoc occupancy, insertion code, quoted atom, HETATM ZN
  const fs::path edge_path = tmp_dir / "edge_cases.mmcif";
  {
    std::ofstream ofs(edge_path);
    ofs << "data_edge\n"
        << "# comment line\n"
        << "loop_\n"
        << "_atom_site.group_PDB\n"
        << "_atom_site.id\n"
        << "_atom_site.label_atom_id\n"
        << "_atom_site.label_alt_id\n"
        << "_atom_site.label_comp_id\n"
        << "_atom_site.label_asym_id\n"
        << "_atom_site.label_seq_id\n"
        << "_atom_site.pdbx_PDB_ins_code\n"
        << "_atom_site.Cartn_x\n"
        << "_atom_site.Cartn_y\n"
        << "_atom_site.Cartn_z\n"
        << "_atom_site.occupancy\n"
        << "_atom_site.auth_seq_id\n"
        << "_atom_site.auth_comp_id\n"
        << "_atom_site.auth_asym_id\n"
        << "_atom_site.auth_atom_id\n"
        << "_atom_site.pdbx_PDB_model_num\n"
        // Residue 10 (ALA) with altLoc A (occ 0.30) vs altLoc B (occ 0.70) on CB
        << "ATOM 1 N  . ALA A 1 ?  0.000 0.000 0.000 1.00 10 ALA A N  1\n"
        << "ATOM 2 CA . ALA A 1 ?  1.458 0.000 0.000 1.00 10 ALA A CA 1\n"
        << "ATOM 3 C  . ALA A 1 ?  2.009 1.420 0.000 1.00 10 ALA A C  1\n"
        << "ATOM 4 O  . ALA A 1 ?  1.251 2.390 0.000 1.00 10 ALA A O  1\n"
        << "ATOM 5 CB A ALA A 1 ?  1.980 -0.770 -1.210 0.30 10 ALA A CB 1\n"
        << "ATOM 6 CB B ALA A 1 ?  1.999 -0.760  1.220 0.70 10 ALA A CB 1\n"
        // Residue 10A (insertion code 'A', GLY)
        << "ATOM 7 N  . GLY A 2 A  3.320 1.530 0.000 1.00 10 GLY A 'N'  1\n"
        << "ATOM 8 CA . GLY A 2 A  4.010 2.810 0.000 1.00 10 GLY A CA 1\n"
        << "ATOM 9 C  . GLY A 2 A  5.510 2.650 0.000 1.00 10 GLY A C  1\n"
        << "ATOM 10 O . GLY A 2 A  6.040 1.540 0.000 1.00 10 GLY A O  1\n"
        // HETATM ZN ion with '.' label_seq_id
        << "HETATM 11 ZN . ZN B . ? 10.000 10.000 10.000 1.00 201 ZN B ZN 1\n"
        // Model 2 (must be ignored!)
        << "ATOM 12 N  . ALA A 1 ? 99.000 99.000 99.000 1.00 10 ALA A N  2\n"
        << "#\n";
  }

  SystemTopology edge = StructureBuilder::load_pdb(edge_path.string(), ff);
  bool found_res10_cb_b = false;
  bool found_icode_a    = false;
  bool found_zn         = false;
  for (int r = 0; r < edge.n_residues; ++r) {
    const auto& res = edge.residues[r];
    if (res.pdb_resseq == 10 && res.icode == ' ') {
      const int cb = find_atom_in_residue(edge, r, "CB");
      if (cb >= 0 && std::fabs(edge.z[cb] - 1.220f) < 1e-2f) {
        found_res10_cb_b = true;
      }
    }
    if (res.pdb_resseq == 10 && res.icode == 'A' && res.res_name == "GLY") {
      found_icode_a = true;
    }
    if (res.is_het && res.res_name == "ZN3") {
      found_zn = true;
    }
  }
  tr.check(edge.n_residues == 3 && found_res10_cb_b && found_icode_a && found_zn,
           "mmCIF handles multi-model skip, altLoc occupancy, insertion codes & HETATM ZN");

  fs::remove_all(tmp_dir, ec);
}

}  // namespace

int main(int argc, char** argv) {
  TestRunner tr;

  try {
    const std::string data_dir = resolve_data_dir(argc, argv);
    const std::string pdb_path = resolve_pdb_path(data_dir, argc, argv);

    std::cout << "protcad test_core\n";
    std::cout << "  data_dir: " << data_dir << "\n";
    std::cout << "  pdb_path: " << pdb_path << "\n";

    ForceField ff = ForceField::load(data_dir);
    test_forcefield(ff, tr);

    SystemTopology sys = StructureBuilder::load_pdb(pdb_path, ff);
    test_load_pdb(sys, tr);
    test_mutate(sys, ff, tr);
    test_chi_rotations(sys, tr);
    test_truncate_chain(sys, ff, data_dir, tr);
    test_solvation_and_param_sets(sys, ff, data_dir, tr);
    test_native_amber_loader(data_dir, pdb_path, tr);
    test_mmcif_io(sys, ff, tr);
  } catch (const std::exception& ex) {
    std::cerr << "\n[FATAL EXCEPTION] " << ex.what() << "\n";
    return 1;
  }

  std::cout << "\n========================================\n";
  std::cout << "test_core summary: " << tr.passed << " passed, " << tr.failed << " failed\n";
  std::cout << "========================================\n";
  return (tr.failed == 0) ? 0 : 1;
}
