#include "protcad/forcefield.hpp"
#include "protcad/gpu_energy.hpp"
#include "protcad/gpu_optimizer.hpp"
#include "protcad/structure.hpp"
#include "protcad/types.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::string trim(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::string to_upper(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return s;
}

void print_usage(const char* prog) {
  std::cerr
      << "Usage: " << prog << " --pdb <file> [options]\n"
      << "\n"
      << "Options:\n"
      << "  --data <dir>         Forcefield data directory (default: auto-detected)\n"
      << "  --pdb, --cif <file>  Input PDB or mmCIF (.pdb/.cif) file (required)\n"
      << "  --out <file>         Output optimized PDB or mmCIF file (optional, auto by ext)\n"
      << "  --receptor <chains>  Receptor chain IDs, e.g. A or ABCD (optional)\n"
      << "  --ligand <chains>    Ligand chain IDs, e.g. B or E (optional)\n"
      << "  --mutate <spec>      Mutations separated by ';' or ',', e.g.\n"
      << "                       A@10:V;B@0:I (0-based chain index) or A:42:V (PDB resseq)\n"
      << "  --pack-radius <A>    Neighbor/interface packing radius in A (default: 6.5)\n"
      << "  --sweeps <N>         ICM rotamer packing sweeps (default: 2)\n"
      << "  --fire-steps <N>     FIRE minimization max steps (default: 150)\n"
      << "  --tether-k <val>     Backbone harmonic tether k in kcal/(mol*A^2) (default: 5.0)\n"
      << "  --sa-replicas <K>    Optional GPU parallel SA replicas (default: 0 = off)\n"
      << "  -h, --help           Show this help message\n";
}

char parse_aa1(const std::string& raw) {
  const std::string s = to_upper(trim(raw));
  char aa = 'X';
  if (s.size() == 1) {
    aa = s[0];
  } else if (s.size() == 3) {
    aa = protcad::ForceField::aa3_to_aa1(s);
  }
  static const std::string kValidAA = "ACDEFGHIKLMNPQRSTVWY";
  if (kValidAA.find(aa) == std::string::npos) {
    throw std::invalid_argument("Invalid target amino acid '" + raw + "'");
  }
  return aa;
}

std::vector<int> parse_chain_ids(const protcad::SystemTopology& sys,
                                 const std::string& chains_str,
                                 const char* label) {
  std::vector<int> ids;
  for (char ch : chains_str) {
    if (std::isspace(static_cast<unsigned char>(ch)) || ch == ',' || ch == ';') {
      continue;
    }
    const int cid = protcad::StructureBuilder::find_chain_id(sys, ch);
    if (cid < 0) {
      throw std::runtime_error(std::string(label) + ": chain '" + ch +
                               "' not found in PDB");
    }
    if (cid >= 64) {
      throw std::runtime_error(std::string(label) + ": chain index >= 64 unsupported");
    }
    if (std::find(ids.begin(), ids.end(), cid) == ids.end()) {
      ids.push_back(cid);
    }
  }
  if (ids.empty()) {
    throw std::runtime_error(std::string(label) + ": no valid chains specified");
  }
  return ids;
}

uint64_t ids_to_mask(const std::vector<int>& ids) {
  uint64_t mask = 0ULL;
  for (int cid : ids) mask |= (1ULL << cid);
  return mask;
}

// Collect global SystemTopology residue indices of protein residues in chain `cid`
std::vector<int> chain_protein_residues(const protcad::SystemTopology& sys, int cid) {
  std::vector<int> out;
  const auto& ch = sys.chains[cid];
  out.reserve(static_cast<size_t>(ch.res_count));
  for (int r = ch.res_start; r < ch.res_start + ch.res_count; ++r) {
    const auto& res = sys.residues[r];
    if (res.is_het || res.aa1 == 'X') continue;
    out.push_back(r);
  }
  return out;
}

int parse_strict_int(const std::string& s, const std::string& context) {
  if (s.empty()) {
    throw std::invalid_argument("Empty integer in mutation spec '" + context + "'");
  }
  size_t pos = 0;
  int val = 0;
  try {
    val = std::stoi(s, &pos);
  } catch (const std::exception&) {
    throw std::invalid_argument("Invalid integer '" + s + "' in mutation spec '" + context + "'");
  }
  if (pos != s.size()) {
    throw std::invalid_argument("Invalid integer '" + s + "' in mutation spec '" + context + "'");
  }
  return val;
}

std::vector<protcad::MutationSpec> parse_mutations(const protcad::SystemTopology& sys,
                                                   const std::string& spec_list) {
  std::vector<protcad::MutationSpec> muts;
  if (trim(spec_list).empty()) return muts;

  // Cache protein residue lists per chain_id
  std::unordered_map<int, std::vector<int>> prot_res_by_chain;
  std::unordered_map<int, size_t> res_to_mut_idx;

  size_t start = 0;
  while (start <= spec_list.size()) {
    size_t sep = spec_list.find_first_of(";,", start);
    if (sep == std::string::npos) sep = spec_list.size();
    const std::string tok = trim(spec_list.substr(start, sep - start));
    start = sep + 1;
    if (tok.empty()) continue;

    int target_res_idx = -1;
    char new_aa1 = 'X';

    const size_t at_pos = tok.find('@');
    if (at_pos != std::string::npos) {
      // Format: CHAIN@IDX:AA1 (0-based protein residue index within CHAIN)
      const size_t colon_pos = tok.find(':', at_pos + 1);
      if (at_pos != 1 || colon_pos == std::string::npos) {
        throw std::invalid_argument("Invalid mutation token '" + tok +
                                    "' (expected CHAIN@IDX:AA1)");
      }
      const char chain_char = tok[0];
      const int cid = protcad::StructureBuilder::find_chain_id(sys, chain_char);
      if (cid < 0) {
        throw std::runtime_error("Mutation '" + tok + "': chain '" +
                                 std::string(1, chain_char) + "' not found");
      }
      const int idx = parse_strict_int(tok.substr(at_pos + 1, colon_pos - at_pos - 1), tok);
      new_aa1 = parse_aa1(tok.substr(colon_pos + 1));

      auto it = prot_res_by_chain.find(cid);
      if (it == prot_res_by_chain.end()) {
        it = prot_res_by_chain.emplace(cid, chain_protein_residues(sys, cid)).first;
      }
      const auto& prot_res = it->second;
      if (idx < 0 || idx >= static_cast<int>(prot_res.size())) {
        throw std::out_of_range("Mutation '" + tok + "': residue index " +
                                std::to_string(idx) + " out of range [0, " +
                                std::to_string(prot_res.size()) + ") for chain " +
                                std::string(1, chain_char));
      }
      target_res_idx = prot_res[static_cast<size_t>(idx)];
    } else {
      // Format: CHAIN:RESSEQ[ICODE]:AA1 (PDB residue number)
      const size_t c1 = tok.find(':');
      const size_t c2 = (c1 == std::string::npos) ? std::string::npos : tok.find(':', c1 + 1);
      if (c1 != 1 || c2 == std::string::npos || tok.find(':', c2 + 1) != std::string::npos) {
        throw std::invalid_argument("Invalid mutation token '" + tok +
                                    "' (expected CHAIN@IDX:AA1 or CHAIN:RESSEQ:AA1)");
      }
      const char chain_char = tok[0];
      const int cid = protcad::StructureBuilder::find_chain_id(sys, chain_char);
      if (cid < 0) {
        throw std::runtime_error("Mutation '" + tok + "': chain '" +
                                 std::string(1, chain_char) + "' not found");
      }

      std::string resseq_str = trim(tok.substr(c1 + 1, c2 - c1 - 1));
      if (resseq_str.empty()) {
        throw std::invalid_argument("Empty resseq in mutation token '" + tok + "'");
      }
      char icode = ' ';
      if (std::isalpha(static_cast<unsigned char>(resseq_str.back()))) {
        icode = static_cast<char>(std::toupper(static_cast<unsigned char>(resseq_str.back())));
        resseq_str.pop_back();
      }
      const int resseq = parse_strict_int(resseq_str, tok);
      new_aa1 = parse_aa1(tok.substr(c2 + 1));

      const auto& ch = sys.chains[cid];
      for (int r = ch.res_start; r < ch.res_start + ch.res_count; ++r) {
        const auto& res = sys.residues[r];
        if (res.is_het) continue;
        if (res.pdb_resseq == resseq && res.icode == icode) {
          target_res_idx = r;
          break;
        }
      }
      if (target_res_idx < 0) {
        throw std::runtime_error("Mutation '" + tok + "': residue " +
                                 std::string(1, chain_char) + ":" + std::to_string(resseq) +
                                 (icode == ' ' ? "" : std::string(1, icode)) + " not found");
      }
    }

    auto existing = res_to_mut_idx.find(target_res_idx);
    if (existing != res_to_mut_idx.end()) {
      muts[existing->second].new_aa1 = new_aa1;
    } else {
      res_to_mut_idx[target_res_idx] = muts.size();
      muts.push_back(protcad::MutationSpec{target_res_idx, new_aa1});
    }
  }

  return muts;
}

void print_before_after_table(const char* title,
                              const protcad::EnergyBreakdown& before,
                              const protcad::EnergyBreakdown& after) {
  const protcad::EnergyBreakdown delta = after - before;
  std::printf("%s\n", title);
  std::printf("%-16s %13s %13s %13s\n", "Term", "Before", "After", "Delta");
  std::printf("------------------------------------------------------------\n");
  auto row = [](const char* name, double b, double a, double d) {
    std::printf("%-16s %13.4f %13.4f %13.4f\n", name, b, a, d);
  };
  row("bond",          before.bond,          after.bond,          delta.bond);
  row("angle",         before.angle,         after.angle,         delta.angle);
  row("dihedral",      before.dihedral,      after.dihedral,      delta.dihedral);
  row("improper",      before.improper,      after.improper,      delta.improper);
  row("vdw",           before.vdw,           after.vdw,           delta.vdw);
  row("elec",          before.elec,          after.elec,          delta.elec);
  row("solv_polar",    before.solv_polar,    after.solv_polar,    delta.solv_polar);
  row("solv_nonpolar", before.solv_nonpolar, after.solv_nonpolar, delta.solv_nonpolar);
  row("solv_entropy",  before.solv_entropy,  after.solv_entropy,  delta.solv_entropy);
  row("hbond",         before.hbond,         after.hbond,         delta.hbond);
  std::printf("------------------------------------------------------------\n");
  row("total",         before.total,         after.total,         delta.total);
  std::printf("%-16s %13d %13d %13d\n",
              "clashes", before.clashes, after.clashes, delta.clashes);
}

}  // namespace

int main(int argc, char** argv) {
  std::string data_dir;
  std::string pdb_path;
  std::string out_path;
  std::string receptor_str;
  std::string ligand_str;
  std::string mutate_str;
  float pack_radius = 6.5f;
  int sweeps = 2;
  int fire_steps = 150;
  float tether_k = 5.0f;
  int sa_replicas = 0;

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      auto need_val = [&](const char* opt) -> std::string {
        if (i + 1 >= argc) {
          throw std::invalid_argument(std::string("Missing value for ") + opt);
        }
        return argv[++i];
      };

      if (arg == "-h" || arg == "--help") {
        print_usage(argv[0]);
        return 0;
      } else if (arg == "--data") {
        data_dir = need_val("--data");
      } else if (arg == "--pdb" || arg == "--cif") {
        pdb_path = need_val(arg.c_str());
      } else if (arg == "--out") {
        out_path = need_val("--out");
      } else if (arg == "--receptor") {
        receptor_str = need_val("--receptor");
      } else if (arg == "--ligand") {
        ligand_str = need_val("--ligand");
      } else if (arg == "--mutate") {
        mutate_str = need_val("--mutate");
      } else if (arg == "--pack-radius") {
        pack_radius = std::stof(need_val("--pack-radius"));
        if (pack_radius < 0.0f) throw std::invalid_argument("--pack-radius must be >= 0");
      } else if (arg == "--sweeps") {
        sweeps = std::stoi(need_val("--sweeps"));
        if (sweeps < 0) throw std::invalid_argument("--sweeps must be >= 0");
      } else if (arg == "--fire-steps") {
        fire_steps = std::stoi(need_val("--fire-steps"));
        if (fire_steps < 0) throw std::invalid_argument("--fire-steps must be >= 0");
      } else if (arg == "--tether-k") {
        tether_k = std::stof(need_val("--tether-k"));
        if (tether_k < 0.0f) throw std::invalid_argument("--tether-k must be >= 0");
      } else if (arg == "--sa-replicas") {
        sa_replicas = std::stoi(need_val("--sa-replicas"));
        if (sa_replicas < 0) throw std::invalid_argument("--sa-replicas must be >= 0");
      } else {
        throw std::invalid_argument("Unknown option: " + arg);
      }
    }

    if (pdb_path.empty()) {
      print_usage(argv[0]);
      std::cerr << "\nError: --pdb <file> is required.\n";
      return 1;
    }

    const bool has_rec = !receptor_str.empty();
    const bool has_lig = !ligand_str.empty();
    if (has_rec != has_lig) {
      throw std::invalid_argument("Both --receptor and --ligand must be provided together.");
    }
    const bool compute_binding = has_rec && has_lig;

    const auto t_wall0 = Clock::now();
    if (data_dir.empty()) {
      data_dir = protcad::ForceField::default_data_dir();
    }

    const protcad::ForceField ff = protcad::ForceField::load(data_dir);
    protcad::SystemTopology sys = protcad::StructureBuilder::load_pdb(pdb_path, ff);

    std::vector<int> rec_cids;
    std::vector<int> lig_cids;
    uint64_t rec_mask = 0ULL;
    uint64_t lig_mask = 0ULL;
    if (compute_binding) {
      rec_cids = parse_chain_ids(sys, receptor_str, "--receptor");
      lig_cids = parse_chain_ids(sys, ligand_str, "--ligand");
      rec_mask = ids_to_mask(rec_cids);
      lig_mask = ids_to_mask(lig_cids);
      if ((rec_mask & lig_mask) != 0ULL) {
        throw std::invalid_argument("--receptor and --ligand share one or more chains.");
      }
    }

    // Parse and apply optional mutations
    std::vector<protcad::MutationSpec> muts = parse_mutations(sys, mutate_str);
    std::vector<int> mut_res_indices;
    mut_res_indices.reserve(muts.size());
    std::vector<std::string> mut_descriptions;
    for (const auto& m : muts) {
      const auto& res = sys.residues[m.res_idx];
      mut_res_indices.push_back(m.res_idx);
      mut_descriptions.push_back(std::string(1, res.chain_char) + ":" +
                                 std::to_string(res.pdb_resseq) + " " +
                                 std::string(1, res.aa1) + "->" + std::string(1, m.new_aa1));
    }
    if (!muts.empty()) {
      sys = protcad::StructureBuilder::mutate(sys, ff, muts);
    }

    // Determine packable residues
    std::vector<uint8_t> pack_mark(static_cast<size_t>(sys.n_residues), 0);
    if (!mut_res_indices.empty()) {
      const auto nbrs = protcad::StructureBuilder::find_neighbor_residues(
          sys, mut_res_indices, pack_radius);
      for (int r : nbrs) pack_mark[static_cast<size_t>(r)] = 1;
    }
    if (compute_binding) {
      for (int rc : rec_cids) {
        for (int lc : lig_cids) {
          const auto iface = protcad::StructureBuilder::find_interface_residues(
              sys, rc, lc, pack_radius);
          for (int r : iface) pack_mark[static_cast<size_t>(r)] = 1;
        }
      }
    }
    if (mut_res_indices.empty() && !compute_binding) {
      for (int r = 0; r < sys.n_residues; ++r) {
        pack_mark[static_cast<size_t>(r)] = 1;
      }
    }

    std::vector<int> pack_residues;
    for (int r = 0; r < sys.n_residues; ++r) {
      if (pack_mark[static_cast<size_t>(r)] && !sys.residues[r].is_het) {
        pack_residues.push_back(r);
      }
    }

    std::printf("ProtCAD Structure Optimization\n");
    std::printf("  PDB          : %s\n", pdb_path.c_str());
    std::printf("  System       : %d atoms, %d residues, %d chains\n",
                sys.n_atoms, sys.n_residues, sys.n_chains);
    if (!mut_descriptions.empty()) {
      std::printf("  Mutations    : ");
      for (size_t i = 0; i < mut_descriptions.size(); ++i) {
        if (i > 0) std::printf(", ");
        std::printf("%s", mut_descriptions[i].c_str());
      }
      std::printf("\n");
    }
    std::printf("  Pack residues: %zu (radius=%.2f A, sweeps=%d)\n",
                pack_residues.size(), pack_radius, sweeps);
    std::printf("  FIRE         : max_steps=%d, backbone_tether_k=%.2f\n",
                fire_steps, tether_k);
    if (sa_replicas > 0) {
      std::printf("  SA replicas  : %d\n", sa_replicas);
    }
    if (compute_binding) {
      std::printf("  Binding      : receptor=%s  ligand=%s\n",
                  receptor_str.c_str(), ligand_str.c_str());
    }
    std::printf("\n");

    protcad::GpuEnergyEngine engine;
    engine.upload_topology(sys, 1);

    protcad::EnergyConfig score_cfg;
    score_cfg.vdw_mode = protcad::VdwMode::LJ_12_6;
    score_cfg.tether_k = 0.0f;
    score_cfg.frozen_dielectric = 0;

    // Initial energies (before optimization)
    const protcad::EnergyBreakdown before_total = engine.evaluate(score_cfg, 0);
    protcad::BindingEnergyResult before_bind{};
    if (compute_binding) {
      before_bind = engine.evaluate_binding_batch(1, rec_mask, lig_mask, score_cfg)[0];
    }

    // Run optimization
    protcad::PackConfig pack_cfg;
    pack_cfg.n_sweeps = sweeps;

    protcad::FireConfig fire_cfg;
    fire_cfg.max_steps = fire_steps;
    fire_cfg.backbone_tether_k = tether_k;

    const auto t_opt0 = Clock::now();
    int total_steps = 0;
    double sa_ms = 0.0;

    if (sa_replicas <= 0) {
      const auto summary = protcad::GpuOptimizer::relax_complex(
          engine, sys, ff, pack_residues, score_cfg, pack_cfg, fire_cfg);
      total_steps = summary.steps_taken;
    } else {
      int current_clashes = before_total.clashes;

      if (!pack_residues.empty() && pack_cfg.n_sweeps > 0) {
        const auto pack_res = protcad::GpuOptimizer::pack_rotamers(
            engine, sys, ff, pack_residues, score_cfg, pack_cfg);
        total_steps += pack_res.steps_taken;
        current_clashes = pack_res.final_energy.clashes;
      }

      if (!pack_residues.empty()) {
        protcad::SaReplicaConfig sa_cfg;
        sa_cfg.n_replicas = sa_replicas;
        const auto sa_res = protcad::GpuOptimizer::sample_sa_replicas(
            engine, sys, ff, pack_residues, score_cfg, sa_cfg);
        total_steps += sa_res.steps_taken;
        sa_ms = sa_res.elapsed_ms;
        current_clashes = sa_res.final_energy.clashes;
      }

      if (current_clashes > 0 && fire_cfg.max_steps > 0) {
        protcad::FireConfig soft_cfg = fire_cfg;
        soft_cfg.max_steps = std::min(40, fire_cfg.max_steps);
        soft_cfg.use_soft_rep = true;
        const auto soft_res = protcad::GpuOptimizer::minimize_fire(
            engine, 1, score_cfg, soft_cfg);
        if (!soft_res.empty()) total_steps += soft_res[0].steps_taken;
      }

      if (fire_cfg.max_steps > 0) {
        protcad::FireConfig full_cfg = fire_cfg;
        full_cfg.use_soft_rep = false;
        const auto fire_res = protcad::GpuOptimizer::minimize_fire(
            engine, 1, score_cfg, full_cfg);
        if (!fire_res.empty()) total_steps += fire_res[0].steps_taken;
      }
    }
    const auto t_opt1 = Clock::now();

    // Final energies (exact LJ, tether_k = 0)
    const protcad::EnergyBreakdown after_total = engine.evaluate(score_cfg, 0);
    std::vector<float> eps_local;
    if (!out_path.empty()) {
      engine.download_eps_local(eps_local, 0);
    }
    protcad::BindingEnergyResult after_bind{};
    if (compute_binding) {
      after_bind = engine.evaluate_binding_batch(1, rec_mask, lig_mask, score_cfg)[0];
    }

    print_before_after_table("System Energy (kcal/mol)", before_total, after_total);
    if (compute_binding) {
      std::printf("\n");
      print_before_after_table("Binding Energy dG = Complex - Receptor - Ligand (kcal/mol)",
                               before_bind.binding, after_bind.binding);
      std::printf("\n  Receptor total: %.4f -> %.4f kcal/mol\n",
                  before_bind.receptor_e.total, after_bind.receptor_e.total);
      std::printf("  Ligand total  : %.4f -> %.4f kcal/mol\n",
                  before_bind.ligand_e.total, after_bind.ligand_e.total);
    }

    if (!out_path.empty()) {
      std::vector<float> hx, hy, hz;
      engine.download_coords(hx, hy, hz, 0);
      const std::filesystem::path p(out_path);
      if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
      }
      protcad::StructureBuilder::write_pdb(
          out_path, sys, hx.data(), hy.data(), hz.data(), eps_local.data());
    }

    const auto t_wall1 = Clock::now();
    std::printf("\nOptimization summary\n");
    std::printf("  Steps taken  : %d\n", total_steps);
    std::printf("  Optimize time: %.2f ms", elapsed_ms(t_opt0, t_opt1));
    if (sa_replicas > 0) {
      std::printf(" (SA: %.2f ms)", sa_ms);
    }
    std::printf("\n");
    std::printf("  Total wall   : %.2f ms\n", elapsed_ms(t_wall0, t_wall1));
    if (!out_path.empty()) {
      std::printf("  Wrote output : %s (B-factor = local dielectric eps_i)\n", out_path.c_str());
    }

    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }
}
