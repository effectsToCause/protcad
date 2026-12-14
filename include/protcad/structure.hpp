#pragma once

#include "protcad/forcefield.hpp"
#include "protcad/types.hpp"

#include <string>
#include <utility>
#include <vector>

namespace protcad {

struct PdbLoadOptions {
  bool        strip_waters      = true;
  bool        keep_zinc         = true;   // keep ZN / ZN3 metal ions (e.g. zinc fingers)
  bool        detect_disulfides = true;   // CYS SG-SG < 2.3 A -> CYX + disulfide bond
  bool        rebuild_hydrogens = true;   // always rebuild hydrogens from ideal templates
  std::string keep_chains       = "";     // if non-empty, only keep listed chain IDs (e.g. "AB")
};

struct MutationSpec {
  int  res_idx = -1;   // 0-based index into SystemTopology::residues
  char new_aa1 = 'A';  // 1-letter canonical AA code
};

// High-level protein/complex builder, mutator, and I/O
class StructureBuilder {
 public:
  // Parse PDB or mmCIF (.pdb/.cif/.mmcif) file (auto-detected by extension or content),
  // reconstruct missing heavy atoms & hydrogens via Kabsch template alignment, and build
  // full SystemTopology (bonds, angles, dihedrals, impropers, exclusions, H-bonds, rot_groups).
  static SystemTopology load_pdb(const std::string& path,
                                 const ForceField& ff,
                                 const PdbLoadOptions& opts = {});

  // Alias for load_pdb() — supports both PDB and mmCIF (.cif/.mmcif) automatically.
  static SystemTopology load_structure(const std::string& path,
                                       const ForceField& ff,
                                       const PdbLoadOptions& opts = {}) {
    return load_pdb(path, ff, opts);
  }

  // Write SystemTopology coordinates to PDB or mmCIF (auto-selects mmCIF if path ends in .cif/.mmcif).
  // Optional `custom_bfactor` (length sys.n_atoms) populates the B-factor / B_iso_or_equiv column
  // (e.g. per-atom local dielectric eps_i).
  static void write_pdb(const std::string& path,
                        const SystemTopology& sys,
                        const float* custom_x = nullptr,
                        const float* custom_y = nullptr,
                        const float* custom_z = nullptr,
                        const float* custom_bfactor = nullptr);

  // Explicitly write SystemTopology coordinates in PDBx/mmCIF format.
  static void write_cif(const std::string& cif_path,
                        const SystemTopology& sys,
                        const float* custom_x = nullptr,
                        const float* custom_y = nullptr,
                        const float* custom_z = nullptr,
                        const float* custom_bfactor = nullptr);

  // Alias for write_pdb() — auto-selects format from file extension (.cif/.mmcif vs .pdb).
  static void write_structure(const std::string& path,
                              const SystemTopology& sys,
                              const float* custom_x = nullptr,
                              const float* custom_y = nullptr,
                              const float* custom_z = nullptr,
                              const float* custom_bfactor = nullptr) {
    write_pdb(path, sys, custom_x, custom_y, custom_z, custom_bfactor);
  }

  // Apply one or more point mutations to a SystemTopology and rebuild topology cleanly.
  // Preserves exact coordinates of all unmutated residues and backbone (N, CA, C, O) of mutated residues.
  static SystemTopology mutate(const SystemTopology& src,
                               const ForceField& ff,
                               const std::vector<MutationSpec>& mutations);

  // Truncate `chain_id` to at most `max_protein_res` polymeric residues (e.g. 4 for P1-P4).
  // If `use_nme_cap` is false, converts the new last residue to its standard C-terminal template.
  // If `use_nme_cap` is true, keeps the new last residue internal and appends an N-methyl amide (NME) cap.
  static SystemTopology truncate_chain(const SystemTopology& src,
                                       const ForceField& ff,
                                       int chain_id,
                                       int max_protein_res,
                                       bool use_nme_cap = false);

  // Measure current dihedral angle (radians, in [-pi, pi]) for 4 atoms (i, j, k, l).
  static float compute_dihedral_rad(const SystemTopology& sys, int i, int j, int k, int l);

  // Apply a delta dihedral rotation (radians) to a RotGroup on CPU (exact Rodrigues formula).
  static void rotate_group_cpu(SystemTopology& sys, int group_idx, float delta_rad);

  // Set absolute chi angle (degrees) for a residue's chi_idx (0..3) on CPU.
  static void set_chi_deg_cpu(SystemTopology& sys, int res_idx, int chi_idx, float target_deg);

  // Find residue indices within `cutoff_A` heavy-atom distance of any atom in `target_residues`
  // or across the interface between chain_a and chain_b.
  static std::vector<int> find_neighbor_residues(const SystemTopology& sys,
                                                 const std::vector<int>& seed_residues,
                                                 float cutoff_A);
  static std::vector<int> find_interface_residues(const SystemTopology& sys,
                                                  int chain_a, int chain_b,
                                                  float cutoff_A);

  // Find chain_id by PDB chain character (returns -1 if not found).
  static int find_chain_id(const SystemTopology& sys, char chain_char);

  // Extract 1-letter sequence of a chain (protein residues only).
  static std::string chain_sequence(const SystemTopology& sys, int chain_id);

  // Rebuild all bonded terms, exclusions, H-bond lists, and rotation groups from current atom/residue data.
  static void rebuild_topology_terms(SystemTopology& sys, const ForceField& ff);
};

}  // namespace protcad
