#include "protcad/forcefield.hpp"
#include "protcad/gpu_energy.hpp"
#include "protcad/gpu_optimizer.hpp"
#include "protcad/structure.hpp"
#include "protcad/types.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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

std::string to_lower(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

std::string to_upper(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return s;
}

enum class BenchMode {
  RIGID = 0,
  PACK  = 1,
  RELAX = 2,
};

enum class PackScope {
  ALL    = 0,
  LIGAND = 1,
};

BenchMode parse_mode(const std::string& raw) {
  const std::string s = to_lower(raw);
  if (s == "rigid") return BenchMode::RIGID;
  if (s == "pack")  return BenchMode::PACK;
  if (s == "relax") return BenchMode::RELAX;
  throw std::invalid_argument("Invalid --mode '" + raw + "' (expected: rigid, pack, relax)");
}

const char* mode_name(BenchMode m) {
  switch (m) {
    case BenchMode::RIGID: return "rigid";
    case BenchMode::PACK:  return "pack";
    case BenchMode::RELAX: return "relax";
  }
  return "unknown";
}

PackScope parse_pack_scope(const std::string& raw) {
  const std::string s = to_lower(raw);
  if (s == "all")    return PackScope::ALL;
  if (s == "ligand") return PackScope::LIGAND;
  throw std::invalid_argument("Invalid --pack-scope '" + raw + "' (expected: all, ligand)");
}

const char* pack_scope_name(PackScope s) {
  switch (s) {
    case PackScope::ALL:    return "all";
    case PackScope::LIGAND: return "ligand";
  }
  return "unknown";
}

bool parse_ligand_cap_nme(const std::string& raw) {
  const std::string s = to_lower(raw);
  if (s == "cterm") return false;
  if (s == "nme")   return true;
  throw std::invalid_argument("Invalid --ligand-cap '" + raw + "' (expected: cterm, nme)");
}

void print_usage(const char* prog) {
  std::cerr
      << "Usage: " << prog << " --manifest <csv> --out <csv> [options]\n"
      << "\n"
      << "Options:\n"
      << "  --data <dir>               Forcefield data directory (default: auto-detected)\n"
      << "  --manifest <csv>           Input task manifest CSV (required)\n"
      << "                             Columns: task_id,template_pdb,receptor_chains,\n"
      << "                                      ligand_chain,receptor_mutations,ligand_mutations\n"
      << "  --out <csv>                Output results CSV path (required)\n"
      << "  --mode <rigid|pack|relax>  Scoring/optimization mode (default: relax)\n"
      << "  --pack-scope <all|ligand>  Packing shell scope (default: all)\n"
      << "                             all    = mutated neighbors + interface + ligand\n"
      << "                             ligand = ligand + active receptor neighbors within pack-radius\n"
      << "  --paired-ddg               Matched local ddG mode for consecutive *_parent/*_child pairs\n"
      << "  --sweeps <N>               ICM rotamer packing sweeps (default: 2)\n"
      << "  --fire-steps <N>           FIRE minimization max steps (default: 120)\n"
      << "  --tether-k <val>           Backbone harmonic tether k (default: 5.0)\n"
      << "  --pack-radius <A>          Mutation neighbor packing radius in A (default: 6.5)\n"
      << "  --iface-radius <A>         Interface packing radius in A (default: 5.5)\n"
      << "  --max-ligand-res <N>       Truncate ligand chain to N residues (default: 0 = full)\n"
      << "  --ligand-cap <cterm|nme>   C-terminal cap for truncated ligand (default: cterm)\n"
      << "  --ensemble-k <K>           GPU ensemble replica count (default: 0 = disabled)\n"
      << "  --ens-sweeps <N>           Ensemble Metropolis MC sweeps (default: 16)\n"
      << "  --ens-fire <N>             Ensemble batched FIRE refinement steps (default: 30)\n"
      << "  --ens-temp <T>             Ensemble sampling/Boltzmann temp in K (default: 300.0)\n"
      << "  --relax-unbound-lig        Relax isolated ligand for ligand strain\n"
      << "  --relax-unbound-rec        Relax isolated receptor for receptor strain\n"
      << "  --limit <N>                Process only first N manifest rows (optional)\n"
      << "  -h, --help                 Show this help message\n";
}

// Parse a single RFC-4180 CSV line into fields (strips trailing '\r').
std::vector<std::string> parse_csv_line(const std::string& raw_line) {
  std::string line = raw_line;
  if (!line.empty() && line.back() == '\r') line.pop_back();

  std::vector<std::string> fields;
  std::string cur;
  bool in_quotes = false;

  for (size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (in_quotes) {
      if (c == '"') {
        if (i + 1 < line.size() && line[i + 1] == '"') {
          cur.push_back('"');
          ++i;
        } else {
          in_quotes = false;
        }
      } else {
        cur.push_back(c);
      }
    } else {
      if (c == ',') {
        fields.push_back(std::move(cur));
        cur.clear();
      } else if (c == '"' && cur.empty()) {
        in_quotes = true;
      } else {
        cur.push_back(c);
      }
    }
  }
  fields.push_back(std::move(cur));
  return fields;
}

std::string csv_escape(const std::string& s) {
  bool need_quote = false;
  for (char c : s) {
    if (c == ',' || c == '"' || c == '\n' || c == '\r') {
      need_quote = true;
      break;
    }
  }
  if (!need_quote) return s;
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (char c : s) {
    if (c == '"') out.push_back('"');
    out.push_back(c);
  }
  out.push_back('"');
  return out;
}

struct ManifestTask {
  std::string task_id;
  std::string template_pdb;
  std::string receptor_chains;
  std::string ligand_chain;
  std::string binder_mutations;
  std::string peptide_mutations;
};

std::vector<ManifestTask> load_manifest(const std::string& manifest_path, int limit) {
  std::ifstream ifs(manifest_path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Cannot open manifest CSV: " + manifest_path);
  }

  std::string header_line;
  while (std::getline(ifs, header_line)) {
    if (!trim(header_line).empty()) break;
  }
  if (header_line.empty()) {
    throw std::runtime_error("Manifest CSV is empty: " + manifest_path);
  }

  // Strip UTF-8 BOM if present
  if (header_line.size() >= 3 &&
      static_cast<unsigned char>(header_line[0]) == 0xEF &&
      static_cast<unsigned char>(header_line[1]) == 0xBB &&
      static_cast<unsigned char>(header_line[2]) == 0xBF) {
    header_line.erase(0, 3);
  }

  const auto headers = parse_csv_line(header_line);
  std::unordered_map<std::string, size_t> col;
  for (size_t i = 0; i < headers.size(); ++i) {
    col[to_lower(trim(headers[i]))] = i;
  }

  auto req_col = [&](const char* name) -> size_t {
    auto it = col.find(name);
    if (it == col.end()) {
      throw std::runtime_error(std::string("Manifest CSV missing required column: ") + name);
    }
    return it->second;
  };

  const size_t c_task_id  = req_col("task_id");
  const size_t c_template = req_col("template_pdb");
  const size_t c_rec      = req_col("receptor_chains");
  const size_t c_lig      = req_col("ligand_chain");
  const size_t c_bmut     = (col.count("receptor_mutations") ? req_col("receptor_mutations") : req_col("binder_mutations"));
  const size_t c_pmut     = (col.count("ligand_mutations") ? req_col("ligand_mutations") : req_col("peptide_mutations"));

  std::vector<ManifestTask> tasks;
  std::string line;
  while (std::getline(ifs, line)) {
    if (trim(line).empty()) continue;
    const auto f = parse_csv_line(line);
    auto get = [&](size_t idx) -> std::string {
      return (idx < f.size()) ? trim(f[idx]) : std::string{};
    };

    ManifestTask t;
    t.task_id           = get(c_task_id);
    t.template_pdb      = get(c_template);
    t.receptor_chains   = get(c_rec);
    t.ligand_chain      = get(c_lig);
    t.binder_mutations  = get(c_bmut);
    t.peptide_mutations = get(c_pmut);
    tasks.push_back(std::move(t));

    if (limit > 0 && static_cast<int>(tasks.size()) >= limit) break;
  }

  return tasks;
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
                               "' not found in template PDB");
    }
    if (cid >= 64) {
      throw std::runtime_error(std::string(label) + ": chain index >= 64 unsupported");
    }
    if (std::find(ids.begin(), ids.end(), cid) == ids.end()) {
      ids.push_back(cid);
    }
  }
  if (ids.empty()) {
    throw std::runtime_error(std::string(label) + ": no chains specified");
  }
  return ids;
}

uint64_t ids_to_mask(const std::vector<int>& ids) {
  uint64_t mask = 0ULL;
  for (int cid : ids) mask |= (1ULL << cid);
  return mask;
}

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

int parse_strict_int(const std::string& s, const std::string& tok) {
  if (s.empty()) {
    throw std::invalid_argument("Empty index in mutation '" + tok + "'");
  }
  size_t pos = 0;
  int val = 0;
  try {
    val = std::stoi(s, &pos);
  } catch (const std::exception&) {
    throw std::invalid_argument("Invalid index '" + s + "' in mutation '" + tok + "'");
  }
  if (pos != s.size()) {
    throw std::invalid_argument("Invalid index '" + s + "' in mutation '" + tok + "'");
  }
  return val;
}

// Append semicolon-separated CHAIN@IDX:AA1 mutations into `muts`, deduplicating by res_idx.
// If `skip_idx_ge > 0`, tokens targeting a chain in `skip_chain_mask` with `idx >= skip_idx_ge`
// are silently skipped (used when truncating ligand chains to `--max-ligand-res`).
void parse_manifest_mutations(const protcad::SystemTopology& sys,
                              const std::string& mut_str,
                              std::unordered_map<int, std::vector<int>>& prot_res_cache,
                              std::unordered_map<int, size_t>& res_to_mut_idx,
                              std::vector<protcad::MutationSpec>& muts,
                              uint64_t skip_chain_mask = 0ULL,
                              int skip_idx_ge = -1) {
  if (trim(mut_str).empty()) return;

  size_t start = 0;
  while (start <= mut_str.size()) {
    size_t sep = mut_str.find(';', start);
    if (sep == std::string::npos) sep = mut_str.size();
    const std::string tok = trim(mut_str.substr(start, sep - start));
    start = sep + 1;
    if (tok.empty()) continue;

    const size_t at_pos = tok.find('@');
    const size_t colon_pos = (at_pos == std::string::npos) ? std::string::npos
                                                           : tok.find(':', at_pos + 1);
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
    const char aa1 = parse_aa1(tok.substr(colon_pos + 1));

    if (skip_idx_ge > 0 && cid < 64 &&
        ((skip_chain_mask & (1ULL << cid)) != 0ULL) && idx >= skip_idx_ge) {
      continue;
    }

    auto it = prot_res_cache.find(cid);
    if (it == prot_res_cache.end()) {
      it = prot_res_cache.emplace(cid, chain_protein_residues(sys, cid)).first;
    }
    const auto& prot_res = it->second;
    if (idx < 0 || idx >= static_cast<int>(prot_res.size())) {
      throw std::out_of_range("Mutation '" + tok + "': index " + std::to_string(idx) +
                              " out of range [0, " + std::to_string(prot_res.size()) +
                              ") for chain " + std::string(1, chain_char));
    }

    const int target_res = prot_res[static_cast<size_t>(idx)];
    auto existing = res_to_mut_idx.find(target_res);
    if (existing != res_to_mut_idx.end()) {
      muts[existing->second].new_aa1 = aa1;
    } else {
      res_to_mut_idx[target_res] = muts.size();
      muts.push_back(protcad::MutationSpec{target_res, aa1});
    }
  }
}

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool is_matching_ddg_pair(const ManifestTask& parent, const ManifestTask& child) {
  static const std::string kParentSuffix = "_parent";
  static const std::string kChildSuffix  = "_child";
  if (!ends_with(parent.task_id, kParentSuffix) || !ends_with(child.task_id, kChildSuffix)) {
    return false;
  }
  const std::string p_prefix =
      parent.task_id.substr(0, parent.task_id.size() - kParentSuffix.size());
  const std::string c_prefix =
      child.task_id.substr(0, child.task_id.size() - kChildSuffix.size());
  if (p_prefix.empty() || p_prefix != c_prefix) return false;
  return parent.template_pdb == child.template_pdb &&
         parent.receptor_chains == child.receptor_chains &&
         parent.ligand_chain == child.ligand_chain &&
         parent.peptide_mutations == child.peptide_mutations;
}

std::string make_parent_cache_key(const ManifestTask& task) {
  std::string key;
  key.reserve(task.template_pdb.size() + task.receptor_chains.size() +
              task.ligand_chain.size() + task.binder_mutations.size() +
              task.peptide_mutations.size() + 4);
  key += task.template_pdb;
  key.push_back('\x1f');
  key += task.receptor_chains;
  key.push_back('\x1f');
  key += task.ligand_chain;
  key.push_back('\x1f');
  key += task.binder_mutations;
  key.push_back('\x1f');
  key += task.peptide_mutations;
  return key;
}

std::vector<protcad::MutationSpec> compute_diff_mutations(
    const protcad::SystemTopology& tmpl,
    const std::vector<protcad::MutationSpec>& parent_muts,
    const std::vector<protcad::MutationSpec>& child_muts) {
  std::unordered_map<int, char> parent_map;
  parent_map.reserve(parent_muts.size() * 2 + 1);
  for (const auto& m : parent_muts) parent_map[m.res_idx] = m.new_aa1;

  std::unordered_map<int, char> child_map;
  child_map.reserve(child_muts.size() * 2 + 1);
  for (const auto& m : child_muts) child_map[m.res_idx] = m.new_aa1;

  std::vector<int> touched_res;
  touched_res.reserve(parent_map.size() + child_map.size());
  for (const auto& kv : parent_map) touched_res.push_back(kv.first);
  for (const auto& kv : child_map) {
    if (parent_map.find(kv.first) == parent_map.end()) {
      touched_res.push_back(kv.first);
    }
  }
  std::sort(touched_res.begin(), touched_res.end());

  std::vector<protcad::MutationSpec> diff;
  for (int r : touched_res) {
    const char tmpl_aa = tmpl.residues[r].aa1;
    const auto pit = parent_map.find(r);
    const auto cit = child_map.find(r);
    const char p_aa = (pit != parent_map.end()) ? pit->second : tmpl_aa;
    const char c_aa = (cit != child_map.end()) ? cit->second : tmpl_aa;
    if (c_aa != p_aa) {
      diff.push_back(protcad::MutationSpec{r, c_aa});
    }
  }
  return diff;
}

std::vector<int> build_pack_residues(const protcad::SystemTopology& sys,
                                     const std::vector<int>& rec_cids,
                                     const std::vector<int>& lig_cids,
                                     uint64_t active_mask,
                                     const std::vector<protcad::MutationSpec>& muts,
                                     float pack_radius,
                                     float iface_radius,
                                     PackScope scope) {
  std::vector<uint8_t> pack_mark(static_cast<size_t>(sys.n_residues), 0);

  if (scope == PackScope::LIGAND) {
    std::vector<int> lig_res;
    for (int lc : lig_cids) {
      const auto& ch = sys.chains[lc];
      for (int r = ch.res_start; r < ch.res_start + ch.res_count; ++r) {
        if (!sys.residues[r].is_het) {
          lig_res.push_back(r);
          pack_mark[static_cast<size_t>(r)] = 1;
        }
      }
    }
    if (!lig_res.empty()) {
      const auto nbrs = protcad::StructureBuilder::find_neighbor_residues(
          sys, lig_res, pack_radius);
      for (int r : nbrs) pack_mark[static_cast<size_t>(r)] = 1;
    }
  } else {
    if (!muts.empty()) {
      std::vector<int> mut_res;
      mut_res.reserve(muts.size());
      for (const auto& m : muts) mut_res.push_back(m.res_idx);
      const auto nbrs = protcad::StructureBuilder::find_neighbor_residues(
          sys, mut_res, pack_radius);
      for (int r : nbrs) pack_mark[static_cast<size_t>(r)] = 1;
    }

    for (int rc : rec_cids) {
      for (int lc : lig_cids) {
        const auto iface = protcad::StructureBuilder::find_interface_residues(
            sys, rc, lc, iface_radius);
        for (int r : iface) pack_mark[static_cast<size_t>(r)] = 1;
      }
    }

    for (int lc : lig_cids) {
      const auto& ch = sys.chains[lc];
      for (int r = ch.res_start; r < ch.res_start + ch.res_count; ++r) {
        if (!sys.residues[r].is_het) pack_mark[static_cast<size_t>(r)] = 1;
      }
    }
  }

  std::vector<int> pack_residues;
  for (int r = 0; r < sys.n_residues; ++r) {
    if (!pack_mark[static_cast<size_t>(r)]) continue;
    const auto& res = sys.residues[r];
    if (res.is_het) continue;
    if ((active_mask & (1ULL << res.chain_id)) == 0ULL) continue;
    pack_residues.push_back(r);
  }
  return pack_residues;
}

std::vector<int> build_matched_local_pack(const protcad::SystemTopology& parent_sys,
                                          const protcad::SystemTopology& child_sys,
                                          uint64_t rec_mask,
                                          uint64_t lig_mask,
                                          const std::vector<int>& diff_res_indices,
                                          float pack_radius) {
  if (diff_res_indices.empty()) return {};

  const uint64_t active_mask = rec_mask | lig_mask;
  std::vector<uint8_t> pack_mark(static_cast<size_t>(child_sys.n_residues), 0);

  for (int r : diff_res_indices) {
    if (r >= 0 && r < child_sys.n_residues) {
      pack_mark[static_cast<size_t>(r)] = 1;
    }
  }

  // Check if any diff residue is within 8.0 A of ligand (in either parent or child).
  bool diff_near_ligand = false;
  for (int r : diff_res_indices) {
    if (r >= 0 && r < child_sys.n_residues &&
        (lig_mask & (1ULL << child_sys.residues[r].chain_id)) != 0ULL) {
      diff_near_ligand = true;
      break;
    }
  }
  auto check_near_ligand = [&](const protcad::SystemTopology& s) {
    if (diff_near_ligand) return;
    const auto near_lig = protcad::StructureBuilder::find_neighbor_residues(
        s, diff_res_indices, 8.0f);
    for (int r : near_lig) {
      if ((lig_mask & (1ULL << s.residues[r].chain_id)) != 0ULL) {
        diff_near_ligand = true;
        break;
      }
    }
  };
  check_near_ligand(child_sys);
  check_near_ligand(parent_sys);

  // Union neighbors in child_sys and parent_sys so shrinking mutations (e.g. Y->A)
  // still include neighbors that contacted the parent sidechain.
  auto mark_neighbors = [&](const protcad::SystemTopology& s) {
    const auto nbrs = protcad::StructureBuilder::find_neighbor_residues(
        s, diff_res_indices, pack_radius);
    for (int r : nbrs) {
      const auto& res = s.residues[r];
      if (res.is_het) continue;
      const uint64_t cbit = 1ULL << res.chain_id;
      if ((active_mask & cbit) == 0ULL) continue;
      if ((lig_mask & cbit) != 0ULL && !diff_near_ligand) continue;
      pack_mark[static_cast<size_t>(r)] = 1;
    }
  };
  mark_neighbors(child_sys);
  mark_neighbors(parent_sys);

  std::vector<int> local_pack;
  for (int r = 0; r < child_sys.n_residues; ++r) {
    if (!pack_mark[static_cast<size_t>(r)]) continue;
    const auto& res = child_sys.residues[r];
    if (res.is_het) continue;
    if ((active_mask & (1ULL << res.chain_id)) == 0ULL) continue;
    local_pack.push_back(r);
  }
  return local_pack;
}

struct EvalScores {
  protcad::BindingEnergyResult lj;
  protcad::BindingEnergyResult soft;
  protcad::EnsembleBindingResult ens;
  bool has_ens = false;
};

EvalScores evaluate_current_slot0(protcad::GpuEnergyEngine& engine,
                                  uint64_t rec_mask,
                                  uint64_t lig_mask) {
  protcad::EnergyConfig score_cfg;
  score_cfg.vdw_mode = protcad::VdwMode::LJ_12_6;
  score_cfg.tether_k = 0.0f;
  score_cfg.frozen_dielectric = 0;

  EvalScores out;
  out.lj = engine.evaluate_binding_batch(1, rec_mask, lig_mask, score_cfg)[0];

  protcad::EnergyConfig soft_cfg = score_cfg;
  soft_cfg.vdw_mode = protcad::VdwMode::SOFT_REP;
  soft_cfg.soft_rep_alpha = 0.65f;
  out.soft = engine.evaluate_binding_batch(1, rec_mask, lig_mask, soft_cfg)[0];
  return out;
}

void write_ok_row(std::ofstream& ofs,
                  const std::string& task_id,
                  int n_atoms,
                  size_t n_muts,
                  size_t n_pack_res,
                  double task_ms,
                  const EvalScores& scores) {
  char row_buf[2048];
  const auto& b = scores.lj.binding;
  const double d_ens_mean   = scores.has_ens ? scores.ens.dg_mean      : b.total;
  const double d_ens_boltz  = scores.has_ens ? scores.ens.dg_boltz     : b.total;
  const double d_ens_min_cx = scores.has_ens ? scores.ens.dg_min_cx    : b.total;
  const double d_ens_sd     = scores.has_ens ? scores.ens.dg_sd        : 0.0;
  const double ens_neff     = scores.has_ens ? scores.ens.eff_samples  : 1.0;
  const double lig_strain   = scores.has_ens ? scores.ens.lig_strain   : 0.0;
  const double rec_strain   = scores.has_ens ? scores.ens.rec_strain   : 0.0;
  const double d_flex_lig   = scores.has_ens ? scores.ens.dg_flex_lig  : b.total;
  const double d_flex_both  = scores.has_ens ? scores.ens.dg_flex_both : b.total;

  std::snprintf(
      row_buf, sizeof(row_buf),
      ",ok,%d,%zu,%zu,%.2f,"
      "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,"
      "%.4f,%.4f,%.4f,%d,%.4f,%.4f,"
      "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
      n_atoms, n_muts, n_pack_res, task_ms,
      b.bond, b.angle, b.dihedral, b.improper, b.vdw, b.elec,
      b.solv_polar, b.solv_nonpolar, b.solv_entropy, b.hbond, b.total, b.clashes,
      scores.soft.binding.vdw, scores.soft.binding.total,
      scores.lj.complex_e.total, scores.lj.complex_e.clashes,
      scores.lj.receptor_e.total, scores.lj.ligand_e.total,
      d_ens_mean, d_ens_boltz, d_ens_min_cx, d_ens_sd, ens_neff,
      lig_strain, rec_strain, d_flex_lig, d_flex_both);
  ofs << csv_escape(task_id) << row_buf;
}

void write_error_row(std::ofstream& ofs,
                     const std::string& task_id,
                     double task_ms) {
  char row_buf[128];
  std::snprintf(row_buf, sizeof(row_buf),
                ",error,0,0,0,%.2f,,,,,,,,,,,,,,,,,,,,,,,,,,,\n", task_ms);
  ofs << csv_escape(task_id) << row_buf;
}

struct CachedParentState {
  protcad::SystemTopology sys;
  size_t n_muts = 0;
  size_t n_pack_res = 0;
};

}  // namespace

int main(int argc, char** argv) {
  std::string data_dir;
  std::string manifest_path;
  std::string out_path;
  BenchMode mode = BenchMode::RELAX;
  PackScope pack_scope = PackScope::ALL;
  bool paired_ddg = false;
  int sweeps = 2;
  int fire_steps = 120;
  float tether_k = 5.0f;
  float pack_radius = 6.5f;
  float iface_radius = 5.5f;
  int max_ligand_res = 0;
  bool use_nme_cap = false;
  int ensemble_k = 0;
  int ens_sweeps = 16;
  int ens_fire = 30;
  float ens_temp = 300.0f;
  bool relax_unbound_lig = false;
  bool relax_unbound_rec = false;
  int limit = 0;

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
      } else if (arg == "--manifest") {
        manifest_path = need_val("--manifest");
      } else if (arg == "--out") {
        out_path = need_val("--out");
      } else if (arg == "--mode") {
        mode = parse_mode(need_val("--mode"));
      } else if (arg == "--pack-scope") {
        pack_scope = parse_pack_scope(need_val("--pack-scope"));
      } else if (arg == "--paired-ddg") {
        paired_ddg = true;
      } else if (arg == "--sweeps") {
        sweeps = std::stoi(need_val("--sweeps"));
        if (sweeps < 0) throw std::invalid_argument("--sweeps must be >= 0");
      } else if (arg == "--fire-steps") {
        fire_steps = std::stoi(need_val("--fire-steps"));
        if (fire_steps < 0) throw std::invalid_argument("--fire-steps must be >= 0");
      } else if (arg == "--tether-k") {
        tether_k = std::stof(need_val("--tether-k"));
        if (tether_k < 0.0f) throw std::invalid_argument("--tether-k must be >= 0");
      } else if (arg == "--pack-radius") {
        pack_radius = std::stof(need_val("--pack-radius"));
        if (pack_radius < 0.0f) throw std::invalid_argument("--pack-radius must be >= 0");
      } else if (arg == "--iface-radius") {
        iface_radius = std::stof(need_val("--iface-radius"));
        if (iface_radius < 0.0f) throw std::invalid_argument("--iface-radius must be >= 0");
      } else if (arg == "--max-ligand-res") {
        max_ligand_res = std::stoi(need_val("--max-ligand-res"));
        if (max_ligand_res < 0) throw std::invalid_argument("--max-ligand-res must be >= 0");
      } else if (arg == "--ligand-cap") {
        use_nme_cap = parse_ligand_cap_nme(need_val("--ligand-cap"));
      } else if (arg == "--ensemble-k") {
        ensemble_k = std::stoi(need_val("--ensemble-k"));
        if (ensemble_k < 0) throw std::invalid_argument("--ensemble-k must be >= 0");
      } else if (arg == "--ens-sweeps") {
        ens_sweeps = std::stoi(need_val("--ens-sweeps"));
        if (ens_sweeps < 0) throw std::invalid_argument("--ens-sweeps must be >= 0");
      } else if (arg == "--ens-fire") {
        ens_fire = std::stoi(need_val("--ens-fire"));
        if (ens_fire < 0) throw std::invalid_argument("--ens-fire must be >= 0");
      } else if (arg == "--ens-temp") {
        ens_temp = std::stof(need_val("--ens-temp"));
        if (!std::isfinite(ens_temp) || ens_temp <= 0.0f) {
          throw std::invalid_argument("--ens-temp must be finite and > 0");
        }
      } else if (arg == "--relax-unbound-lig") {
        relax_unbound_lig = true;
      } else if (arg == "--relax-unbound-rec") {
        relax_unbound_rec = true;
      } else if (arg == "--limit") {
        limit = std::stoi(need_val("--limit"));
        if (limit <= 0) throw std::invalid_argument("--limit must be > 0");
      } else {
        throw std::invalid_argument("Unknown option: " + arg);
      }
    }

    if (manifest_path.empty() || out_path.empty()) {
      print_usage(argv[0]);
      std::cerr << "\nError: --manifest <csv> and --out <csv> are required.\n";
      return 1;
    }

    const bool run_ensemble = (ensemble_k > 0 || relax_unbound_lig || relax_unbound_rec);

    const auto t_wall0 = Clock::now();
    if (data_dir.empty()) {
      data_dir = protcad::ForceField::default_data_dir();
    }

    const protcad::ForceField ff = protcad::ForceField::load(data_dir);
    const auto tasks = load_manifest(manifest_path, limit);

    const std::filesystem::path out_p(out_path);
    if (out_p.has_parent_path()) {
      std::filesystem::create_directories(out_p.parent_path());
    }
    std::ofstream ofs(out_path);
    if (!ofs.is_open()) {
      throw std::runtime_error("Cannot open output CSV for writing: " + out_path);
    }

    ofs << "task_id,status,n_atoms,n_muts,n_pack_res,elapsed_ms,"
        << "d_bond,d_angle,d_dihedral,d_improper,d_vdw,d_elec,"
        << "d_solv_polar,d_solv_nonpolar,d_solv_entropy,d_hbond,d_total,d_clashes,"
        << "d_soft_vdw,d_soft_total,complex_total,complex_clashes,rec_total,lig_total,"
        << "d_ens_mean,d_ens_boltz,d_ens_min_cx,d_ens_sd,ens_neff,"
        << "lig_strain,rec_strain,d_flex_lig,d_flex_both\n";

    std::printf("ProtCAD Batch Benchmark\n");
    std::printf("  Manifest    : %s (%zu tasks)\n", manifest_path.c_str(), tasks.size());
    std::printf("  Output      : %s\n", out_path.c_str());
    std::printf("  Mode        : %s (pack_scope=%s, paired_ddg=%s, sweeps=%d, fire_steps=%d, "
                "tether_k=%.2f, pack_r=%.2f A, iface_r=%.2f A)\n",
                mode_name(mode), pack_scope_name(pack_scope), paired_ddg ? "on" : "off",
                sweeps, fire_steps, tether_k, pack_radius, iface_radius);
    std::printf("  Ligand      : max_ligand_res=%d, cap=%s\n",
                max_ligand_res, use_nme_cap ? "nme" : "cterm");
    std::printf("  Ensemble    : %s (K=%d, sweeps=%d, fire=%d, temp=%.1f K, "
                "relax_lig=%s, relax_rec=%s)\n\n",
                run_ensemble ? "on" : "off", ensemble_k, ens_sweeps, ens_fire, ens_temp,
                relax_unbound_lig ? "on" : "off", relax_unbound_rec ? "on" : "off");
    std::fflush(stdout);

    std::unordered_map<std::string, protcad::SystemTopology> template_cache;
    std::unordered_map<std::string, CachedParentState> parent_cache;
    protcad::GpuEnergyEngine engine;

    protcad::PackConfig pack_cfg;
    pack_cfg.n_sweeps = sweeps;

    protcad::FireConfig fire_cfg;
    fire_cfg.max_steps = fire_steps;
    fire_cfg.backbone_tether_k = tether_k;

    protcad::EnsembleConfig ens_cfg;
    ens_cfg.n_replicas        = std::max(1, ensemble_k);
    ens_cfg.mc_sweeps         = (ensemble_k > 1) ? ens_sweeps : 0;
    ens_cfg.fire_steps        = (ensemble_k > 1) ? ens_fire : 0;
    ens_cfg.temp_start        = std::max(600.0f, 2.0f * ens_temp);
    ens_cfg.temp_end          = ens_temp;
    ens_cfg.boltzmann_temp    = ens_temp;
    ens_cfg.backbone_tether_k = tether_k;
    ens_cfg.relax_unbound_lig = relax_unbound_lig;
    ens_cfg.relax_unbound_rec = relax_unbound_rec;
    ens_cfg.seed              = 42;

    size_t n_ok = 0;
    size_t n_err = 0;
    size_t prev_done = 0;
    double sum_task_ms = 0.0;

    auto fetch_template = [&](const std::string& pdb_path,
                              const std::string& lig_chain_str) -> const protcad::SystemTopology& {
      std::string cache_key = pdb_path;
      if (max_ligand_res > 0) {
        cache_key.push_back('\x1f');
        cache_key += lig_chain_str;
        cache_key.push_back('\x1f');
        cache_key += std::to_string(max_ligand_res);
        cache_key.push_back('\x1f');
        cache_key += use_nme_cap ? "nme" : "cterm";
      }
      auto it = template_cache.find(cache_key);
      if (it == template_cache.end()) {
        protcad::SystemTopology loaded = protcad::StructureBuilder::load_pdb(pdb_path, ff);
        if (max_ligand_res > 0) {
          const auto lig_cids = parse_chain_ids(loaded, lig_chain_str, "ligand_chain");
          for (int lc : lig_cids) {
            loaded = protcad::StructureBuilder::truncate_chain(
                loaded, ff, lc, max_ligand_res, use_nme_cap);
          }
        }
        it = template_cache.emplace(std::move(cache_key), std::move(loaded)).first;
      }
      return it->second;
    };

    auto run_opt = [&](const protcad::SystemTopology& sys,
                       const std::vector<int>& pack_res,
                       const protcad::EnergyConfig& opt_cfg) {
      if (mode == BenchMode::PACK) {
        (void)protcad::GpuOptimizer::pack_rotamers(
            engine, sys, ff, pack_res, opt_cfg, pack_cfg);
      } else if (mode == BenchMode::RELAX) {
        (void)protcad::GpuOptimizer::relax_complex(
            engine, sys, ff, pack_res, opt_cfg, pack_cfg, fire_cfg);
      }
    };

    auto evaluate_slot0_and_ensemble = [&](const protcad::SystemTopology& sys,
                                           const std::vector<int>& pack_res,
                                           uint64_t rec_mask,
                                           uint64_t lig_mask) -> EvalScores {
      EvalScores scores = evaluate_current_slot0(engine, rec_mask, lig_mask);
      if (run_ensemble) {
        protcad::EnergyConfig score_cfg;
        score_cfg.vdw_mode = protcad::VdwMode::LJ_12_6;
        score_cfg.tether_k = 0.0f;
        score_cfg.frozen_dielectric = 0;
        score_cfg.chain_mask = rec_mask | lig_mask;
        scores.ens = protcad::GpuOptimizer::compute_ensemble_binding(
            engine, sys, ff, pack_res, rec_mask, lig_mask, score_cfg, ens_cfg);
        scores.has_ens = true;
      }
      return scores;
    };

    for (size_t idx = 0; idx < tasks.size(); ++idx) {
      if (paired_ddg && idx + 1 < tasks.size() &&
          is_matching_ddg_pair(tasks[idx], tasks[idx + 1])) {
        const auto& parent_task = tasks[idx];
        const auto& child_task  = tasks[idx + 1];
        const auto t_pair0 = Clock::now();

        try {
          // 1. Load or fetch cached template topology (truncated if --max-ligand-res > 0)
          const protcad::SystemTopology& tmpl =
              fetch_template(parent_task.template_pdb, parent_task.ligand_chain);

          // 2. Resolve receptor & ligand chain masks
          const auto rec_cids = parse_chain_ids(tmpl, parent_task.receptor_chains, "receptor_chains");
          const auto lig_cids = parse_chain_ids(tmpl, parent_task.ligand_chain, "ligand_chain");
          const uint64_t rec_mask = ids_to_mask(rec_cids);
          const uint64_t lig_mask = ids_to_mask(lig_cids);
          const uint64_t active_mask = rec_mask | lig_mask;
          if ((rec_mask & lig_mask) != 0ULL) {
            throw std::runtime_error("receptor_chains and ligand_chain overlap");
          }

          protcad::EnergyConfig opt_cfg;
          opt_cfg.vdw_mode = protcad::VdwMode::LJ_12_6;
          opt_cfg.tether_k = 0.0f;
          opt_cfg.frozen_dielectric = 0;
          opt_cfg.chain_mask = active_mask;

          // 3. Parse parent & child mutations relative to template
          //    (skipping peptide mutations targeting truncated ligand indices >= max_ligand_res)
          std::unordered_map<int, std::vector<int>> prot_res_cache;

          std::unordered_map<int, size_t> parent_res_map;
          std::vector<protcad::MutationSpec> parent_muts;
          parse_manifest_mutations(tmpl, parent_task.binder_mutations, prot_res_cache,
                                   parent_res_map, parent_muts);
          parse_manifest_mutations(tmpl, parent_task.peptide_mutations, prot_res_cache,
                                   parent_res_map, parent_muts,
                                   lig_mask, max_ligand_res > 0 ? max_ligand_res : -1);

          std::unordered_map<int, size_t> child_res_map;
          std::vector<protcad::MutationSpec> child_muts;
          parse_manifest_mutations(tmpl, child_task.binder_mutations, prot_res_cache,
                                   child_res_map, child_muts);
          parse_manifest_mutations(tmpl, child_task.peptide_mutations, prot_res_cache,
                                   child_res_map, child_muts,
                                   lig_mask, max_ligand_res > 0 ? max_ligand_res : -1);

          // 4. Build & relax parent_sys (cached by template + chains + binder/peptide mutations)
          const std::string parent_key = make_parent_cache_key(parent_task);
          auto pit = parent_cache.find(parent_key);
          if (pit == parent_cache.end()) {
            protcad::SystemTopology parent_sys =
                parent_muts.empty() ? tmpl
                                    : protcad::StructureBuilder::mutate(tmpl, ff, parent_muts);
            const auto parent_pack = build_pack_residues(
                parent_sys, rec_cids, lig_cids, active_mask, parent_muts,
                pack_radius, iface_radius, pack_scope);

            if (mode != BenchMode::RIGID) {
              engine.upload_topology(parent_sys, 1);
              run_opt(parent_sys, parent_pack, opt_cfg);
              engine.download_coords(parent_sys.x, parent_sys.y, parent_sys.z, 0);
            }

            CachedParentState state;
            state.sys = std::move(parent_sys);
            state.n_muts = parent_muts.size();
            state.n_pack_res = parent_pack.size();
            pit = parent_cache.emplace(parent_key, std::move(state)).first;
          }
          const protcad::SystemTopology& parent_sys = pit->second.sys;

          // 5. Compute diff mutations (including reversions back to template WT) and apply
          //    directly onto the relaxed parent_sys
          const auto diff_muts = compute_diff_mutations(tmpl, parent_muts, child_muts);
          protcad::SystemTopology child_sys_buf;
          const protcad::SystemTopology* child_sys_ptr = &parent_sys;
          if (!diff_muts.empty()) {
            child_sys_buf = protcad::StructureBuilder::mutate(parent_sys, ff, diff_muts);
            child_sys_ptr = &child_sys_buf;
          }
          const protcad::SystemTopology& child_sys = *child_sys_ptr;

          // 6. Compute matched local packing shell around diff residues
          std::vector<int> diff_res_indices;
          diff_res_indices.reserve(diff_muts.size());
          for (const auto& m : diff_muts) diff_res_indices.push_back(m.res_idx);
          const auto local_pack = build_matched_local_pack(
              parent_sys, child_sys, rec_mask, lig_mask, diff_res_indices, pack_radius);

          // 7. Matched local relaxation, scoring & ensemble on parent_sys (leaves cache untouched)
          engine.upload_topology(parent_sys, 1);
          run_opt(parent_sys, local_pack, opt_cfg);
          const EvalScores parent_scores =
              evaluate_slot0_and_ensemble(parent_sys, local_pack, rec_mask, lig_mask);
          const double parent_ms = elapsed_ms(t_pair0, Clock::now());

          // 8. Matched local relaxation, scoring & ensemble on child_sys (same local_pack & seed)
          const auto t_child0 = Clock::now();
          engine.upload_topology(child_sys, 1);
          run_opt(child_sys, local_pack, opt_cfg);
          const EvalScores child_scores =
              evaluate_slot0_and_ensemble(child_sys, local_pack, rec_mask, lig_mask);
          const double child_ms = elapsed_ms(t_child0, Clock::now());

          sum_task_ms += parent_ms + child_ms;
          n_ok += 2;

          write_ok_row(ofs, parent_task.task_id, parent_sys.n_atoms,
                       parent_muts.size(), local_pack.size(), parent_ms, parent_scores);
          write_ok_row(ofs, child_task.task_id, child_sys.n_atoms,
                       child_muts.size(), local_pack.size(), child_ms, child_scores);
        } catch (const std::exception& ex) {
          const double pair_ms = elapsed_ms(t_pair0, Clock::now());
          n_err += 2;
          std::cerr << "[error] paired task_ids=" << parent_task.task_id << ","
                    << child_task.task_id << " template=" << parent_task.template_pdb
                    << ": " << ex.what() << "\n";
          write_error_row(ofs, parent_task.task_id, pair_ms * 0.5);
          write_error_row(ofs, child_task.task_id, pair_ms * 0.5);
        }

        ++idx;
      } else {
        const auto& task = tasks[idx];
        const auto t_task0 = Clock::now();

        try {
          // 1. Load or fetch cached template topology (truncated if --max-ligand-res > 0)
          const protcad::SystemTopology& tmpl =
              fetch_template(task.template_pdb, task.ligand_chain);

          // 2. Resolve receptor & ligand chain masks
          const auto rec_cids = parse_chain_ids(tmpl, task.receptor_chains, "receptor_chains");
          const auto lig_cids = parse_chain_ids(tmpl, task.ligand_chain, "ligand_chain");
          const uint64_t rec_mask = ids_to_mask(rec_cids);
          const uint64_t lig_mask = ids_to_mask(lig_cids);
          const uint64_t active_mask = rec_mask | lig_mask;
          if ((rec_mask & lig_mask) != 0ULL) {
            throw std::runtime_error("receptor_chains and ligand_chain overlap");
          }

          // 3. Parse binder + peptide mutations
          //    (skipping peptide mutations targeting truncated ligand indices >= max_ligand_res)
          std::unordered_map<int, std::vector<int>> prot_res_cache;
          std::unordered_map<int, size_t> res_to_mut_idx;
          std::vector<protcad::MutationSpec> muts;
          parse_manifest_mutations(tmpl, task.binder_mutations, prot_res_cache,
                                   res_to_mut_idx, muts);
          parse_manifest_mutations(tmpl, task.peptide_mutations, prot_res_cache,
                                   res_to_mut_idx, muts,
                                   lig_mask, max_ligand_res > 0 ? max_ligand_res : -1);

          // 4. Build mutated SystemTopology (or reuse template directly if no mutations)
          protcad::SystemTopology mutated_sys;
          const protcad::SystemTopology* sys_ptr = &tmpl;
          if (!muts.empty()) {
            mutated_sys = protcad::StructureBuilder::mutate(tmpl, ff, muts);
            sys_ptr = &mutated_sys;
          }
          const protcad::SystemTopology& sys = *sys_ptr;

          // 5. Compute packing shell according to --pack-scope
          const auto pack_residues = build_pack_residues(
              sys, rec_cids, lig_cids, active_mask, muts,
              pack_radius, iface_radius, pack_scope);

          // 6. Upload topology to GPU and run selected mode
          engine.upload_topology(sys, 1);

          protcad::EnergyConfig opt_cfg;
          opt_cfg.vdw_mode = protcad::VdwMode::LJ_12_6;
          opt_cfg.tether_k = 0.0f;
          opt_cfg.frozen_dielectric = 0;
          opt_cfg.chain_mask = active_mask;

          run_opt(sys, pack_residues, opt_cfg);

          // 7. Score final binding energy (LJ_12_6 + SOFT_REP) + optional ensemble/unbound strain
          const EvalScores scores =
              evaluate_slot0_and_ensemble(sys, pack_residues, rec_mask, lig_mask);

          const double task_ms = elapsed_ms(t_task0, Clock::now());
          sum_task_ms += task_ms;
          ++n_ok;

          write_ok_row(ofs, task.task_id, sys.n_atoms, muts.size(),
                       pack_residues.size(), task_ms, scores);
        } catch (const std::exception& ex) {
          const double task_ms = elapsed_ms(t_task0, Clock::now());
          ++n_err;
          std::cerr << "[error] task_id=" << task.task_id
                    << " template=" << task.template_pdb
                    << ": " << ex.what() << "\n";
          write_error_row(ofs, task.task_id, task_ms);
        }
      }

      const size_t done = idx + 1;
      if ((done / 20) > (prev_done / 20) || done == tasks.size()) {
        ofs.flush();
        const double wall_s = elapsed_ms(t_wall0, Clock::now()) / 1000.0;
        const double avg_ms = (n_ok > 0) ? (sum_task_ms / static_cast<double>(n_ok)) : 0.0;
        if (paired_ddg) {
          std::printf("  [%zu/%zu] ok=%zu err=%zu  wall=%.2fs  avg=%.1f ms/complex  "
                      "(cached PDBs=%zu, cached parents=%zu)\n",
                      done, tasks.size(), n_ok, n_err, wall_s, avg_ms,
                      template_cache.size(), parent_cache.size());
        } else {
          std::printf("  [%zu/%zu] ok=%zu err=%zu  wall=%.2fs  avg=%.1f ms/complex  "
                      "(cached PDBs=%zu)\n",
                      done, tasks.size(), n_ok, n_err, wall_s, avg_ms, template_cache.size());
        }
        std::fflush(stdout);
      }
      prev_done = done;
    }

    ofs.flush();
    const double total_wall_s = elapsed_ms(t_wall0, Clock::now()) / 1000.0;
    const double avg_ms = (n_ok > 0) ? (sum_task_ms / static_cast<double>(n_ok)) : 0.0;

    std::printf("\nBatch Benchmark Complete\n");
    std::printf("  Total tasks : %zu\n", tasks.size());
    std::printf("  Succeeded   : %zu\n", n_ok);
    std::printf("  Failed      : %zu\n", n_err);
    std::printf("  Total wall  : %.2f s\n", total_wall_s);
    std::printf("  Avg/complex : %.2f ms\n", avg_ms);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }
}
