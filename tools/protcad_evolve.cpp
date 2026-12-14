#include "protcad/forcefield.hpp"
#include "protcad/gpu_energy.hpp"
#include "protcad/gpu_optimizer.hpp"
#include "protcad/structure.hpp"
#include "protcad/types.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

constexpr const char* kAllAA20 = "ACDEFGHIKLMNPQRSTVWY";
constexpr const char* kHydrophobicAA = "AILMFWYVG";
constexpr const char* kPolarAA = "RNDEQHKSTPG";

double elapsed_s(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double>(t1 - t0).count();
}

std::string trim(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::string to_lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string to_upper(std::string s) {
  for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return s;
}

bool parse_bool(const std::string& raw) {
  const std::string s = to_lower(trim(raw));
  if (s == "true" || s == "1" || s == "yes" || s == "on") return true;
  if (s == "false" || s == "0" || s == "no" || s == "off") return false;
  throw std::invalid_argument("Invalid boolean value: '" + raw + "'");
}

std::vector<std::string> split_tokens(const std::string& s, const char* delims = ",;") {
  std::vector<std::string> out;
  std::string cur;
  for (char c : s) {
    bool is_delim = false;
    for (const char* d = delims; *d != '\0'; ++d) {
      if (c == *d) {
        is_delim = true;
        break;
      }
    }
    if (is_delim) {
      const std::string t = trim(cur);
      if (!t.empty()) out.push_back(t);
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  const std::string t = trim(cur);
  if (!t.empty()) out.push_back(t);
  return out;
}

bool is_canonical_aa1(char c) {
  for (const char* p = kAllAA20; *p != '\0'; ++p) {
    if (*p == c) return true;
  }
  return false;
}

int aa1_to_idx(char c) {
  for (int i = 0; i < 20; ++i) {
    if (kAllAA20[i] == c) return i;
  }
  return -1;
}

std::string sanitize_aa_alphabet(const std::string& raw) {
  std::string out;
  std::array<bool, 20> seen{};
  // Accept either packed string "ACDEF..." or comma-separated tokens "A,R,N,He,..."
  if (raw.find(',') != std::string::npos || raw.find(';') != std::string::npos) {
    for (const auto& tok : split_tokens(raw, ",; ")) {
      if (tok.empty()) continue;
      char c = static_cast<char>(std::toupper(static_cast<unsigned char>(tok[0])));
      if (tok.size() >= 2) {
        const std::string u = to_upper(tok);
        if (u == "HE" || u == "HD" || u == "HP" || u == "HIS" || u == "HIE" || u == "HID") c = 'H';
        else if (u == "CX" || u == "CF" || u == "CYS" || u == "CYX") c = 'C';
        else if (u == "DH" || u == "ASP") c = 'D';
        else if (u == "EH" || u == "GLU") c = 'E';
        else if (u.size() == 3) c = protcad::ForceField::aa3_to_aa1(u);
      }
      const int idx = aa1_to_idx(c);
      if (idx >= 0 && !seen[static_cast<size_t>(idx)]) {
        seen[static_cast<size_t>(idx)] = true;
        out.push_back(c);
      }
    }
  } else {
    for (char ch : raw) {
      const char c = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
      const int idx = aa1_to_idx(c);
      if (idx >= 0 && !seen[static_cast<size_t>(idx)]) {
        seen[static_cast<size_t>(idx)] = true;
        out.push_back(c);
      }
    }
  }
  if (out.empty()) out = kAllAA20;
  return out;
}

struct EvolveOptions {
  std::string data_dir;
  std::string input_path;
  std::string out_dir       = "evolve_out";
  std::string out_format    = "auto";  // auto, cif, pdb
  std::string chains_str;              // e.g. "A" or "A,B,C" or "0,1,2"
  std::string positions_str;           // e.g. "A:10-20,A:42" or "0,1,2,5"
  std::string freeze_str;              // e.g. "A:4,A:8" or "4,8"
  bool        symmetric     = false;

  std::string aa_alphabet     = kAllAA20;
  bool        polarity_by_eps = false;
  float       eps_cutoff      = -1.0f;  // < 0 => auto (mean residue dielectric)

  std::string receptor_str;
  std::string ligand_str;
  float       w_bind = 1.0f;
  float       w_fold = -1.0f;  // < 0 => auto (1.0 monomer, 0.25 binder)

  int      pool_size           = 8;
  int      rounds              = 10;
  int      sites_per_round     = 4;     // 0 => all active sites
  int      candidates_per_site = 0;     // 0 => all allowed AAs at site
  int      min_hamming         = 1;
  int      seed_random         = 2;
  int      recombine_every     = 2;
  float    eta                 = 0.35f;
  float    decay               = 0.05f;
  float    temp                = 1.0f;  // 0 => greedy

  float    pack_radius         = 6.0f;
  int      screen_sweeps       = 1;
  int      screen_fire         = 25;
  int      final_fire          = 150;
  float    tether_k            = 5.0f;
  bool     tether_k_explicit   = false;
  bool     backbone_relax      = false;
  uint64_t seed                = 42ULL;
};

void write_config_template(const std::string& path) {
  std::ofstream ofs(path);
  if (!ofs.is_open()) {
    throw std::runtime_error("Cannot write config template: " + path);
  }
  ofs << "# ProtCAD 4.0 Sequence Evolver config (CLI flags override any setting below)\n"
      << "input = input.cif\n"
      << "out_dir = evolve_out\n"
      << "out_format = auto              # auto (match input), cif, or pdb\n"
      << "\n"
      << "# Active design sites\n"
      << "# Leave positions blank to design all non-HET residues (or interface if receptor+ligand set)\n"
      << "chains =                       # e.g. A or A,B,C (blank = all chains)\n"
      << "positions =                    # e.g. A:10-20,A:42 or A@0-10 or A:ALL\n"
      << "freeze =                       # e.g. A:4,A:8\n"
      << "symmetric = false              # true = link active chains as homomer copies\n"
      << "\n"
      << "# Amino acid alphabet & dielectric-guided polarity\n"
      << "amino_acids = ACDEFGHIKLMNPQRSTVWY\n"
      << "polarity_by_eps = true         # buried (eps < cutoff) -> hydrophobic, exposed -> polar\n"
      << "eps_cutoff = auto              # auto = mean residue dielectric, or numeric e.g. 28.0\n"
      << "\n"
      << "# Optional binder / interface multi-state design\n"
      << "receptor =                     # e.g. A (blank = monomer fold-stability design)\n"
      << "ligand =                       # e.g. B\n"
      << "w_bind = 1.0                   # binding dG weight (used when receptor & ligand are set)\n"
      << "w_fold = auto                  # auto = 1.0 (monomer) or 0.25 (binder)\n"
      << "\n"
      << "# Pool gradient-descent parameters\n"
      << "pool = 8                       # elite pool size\n"
      << "rounds = 10                    # evolution generations\n"
      << "sites_per_round = 4            # positions scanned per pool member per round (0 = all)\n"
      << "candidates_per_site = 0        # AAs tested per site per round (0 = all allowed)\n"
      << "min_hamming = 1                # minimum sequence Hamming distance between pool members\n"
      << "seed_random = 2                # initial random mutations on non-WT seed slots (slot 0 = WT)\n"
      << "recombine_every = 2            # crossover / PSSM-sampled recombinants every N rounds (0 = off)\n"
      << "eta = 0.35                     # PSSM mirror-descent step size (1 / (kcal/mol))\n"
      << "decay = 0.05                   # PSSM logit decay per round\n"
      << "temp = 1.0                     # Boltzmann temperature (kcal/mol); 0 = pure greedy\n"
      << "\n"
      << "# Relaxation parameters\n"
      << "pack_radius = 6.0              # local neighbor packing radius around mutated site (A)\n"
      << "screen_sweeps = 1              # rotamer-packing sweeps during fast screening\n"
      << "screen_fire = 25               # FIRE steps during fast screening\n"
      << "final_fire = 150               # FIRE steps when polishing pool elites\n"
      << "tether_k = 5.0                 # backbone harmonic tether (0 = free all-atom)\n"
      << "backbone_relax = false         # true sets tether_k = 1.0 unless tether_k is set\n"
      << "seed = 42\n";
}

void print_usage(const char* prog) {
  std::cerr
      << "Usage:\n"
      << "  " << prog << " <evolve.in> [overrides...]\n"
      << "  " << prog << " --cif <file> [options]\n"
      << "  " << prog << " --init [evolve.in]       Generate starter config file\n"
      << "\n"
      << "Core options:\n"
      << "  --config <file>              Config file (key=value or legacy evolver.in CSV)\n"
      << "  --pdb, --cif <file>          Input PDB or mmCIF structure\n"
      << "  --out-dir <dir>              Output directory (default: evolve_out)\n"
      << "  --out-format <auto|cif|pdb>  Output structure format (default: auto)\n"
      << "  --data <dir>                 Forcefield data dir (default: auto-detected)\n"
      << "\n"
      << "Design specification:\n"
      << "  --chains <spec>              Active chains, e.g. A or A,B,C\n"
      << "  --positions <spec>           Active positions, e.g. A:10-20,A:42 or A@0-10\n"
      << "  --freeze <spec>              Frozen positions excluded from mutation\n"
      << "  --symmetric                  Link active chains as homomer copies\n"
      << "  --aa <letters>               Allowed 1-letter AAs (default: all 20)\n"
      << "  --polarity-by-eps            Filter allowed AAs by local dielectric eps_i\n"
      << "  --eps-cutoff <val|auto>      Dielectric burial threshold (default: auto = mean)\n"
      << "  --receptor <chains>          Receptor chain IDs for binder design\n"
      << "  --ligand <chains>            Ligand chain IDs for binder design\n"
      << "  --w-bind <w>                 Binding dG weight (default: 1.0)\n"
      << "  --w-fold <w>                 Fold stability dG weight (default: 1.0 monomer / 0.25 binder)\n"
      << "\n"
      << "Pool mirror-descent options:\n"
      << "  --pool <P>                   Elite pool size (default: 8)\n"
      << "  --rounds <R>                 Descent rounds (default: 10)\n"
      << "  --sites-per-round <M>        Positions scanned per member per round (default: 4, 0=all)\n"
      << "  --candidates-per-site <K>    AAs scanned per site (default: 0=all allowed)\n"
      << "  --min-hamming <D>            Min Hamming distance between pool members (default: 1)\n"
      << "  --seed-random <N>            Initial random mutations on non-WT seeds (default: 2)\n"
      << "  --recombine-every <N>        Crossover/PSSM recombination period (default: 2, 0=off)\n"
      << "  --eta <f>                    PSSM mirror-descent learning rate (default: 0.35)\n"
      << "  --decay <f>                  PSSM logit decay per round (default: 0.05)\n"
      << "  --temp <f>                   Boltzmann temperature in kcal/mol (default: 1.0, 0=greedy)\n"
      << "\n"
      << "Relaxation options:\n"
      << "  --pack-radius <A>            Neighbor packing radius (default: 6.0)\n"
      << "  --screen-sweeps <N>          Packing sweeps during fast screen (default: 1)\n"
      << "  --screen-fire <N>            FIRE steps during fast screen (default: 25)\n"
      << "  --final-fire <N>             FIRE steps when polishing elites (default: 150)\n"
      << "  --tether-k <k>               Backbone tether k (default: 5.0)\n"
      << "  --backbone-relax             Soft backbone relaxation (tether_k = 1.0)\n"
      << "  --seed <N>                   RNG seed (default: 42)\n"
      << "  -h, --help                   Show this help message\n";
}

// Parse both modern `key = value` configs and legacy `Key,val1,val2,` evolver.in CSV files.
void load_config_file(const std::string& path, EvolveOptions& opt) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Cannot open config file: " + path);
  }

  std::string line;
  int line_no = 0;
  while (std::getline(ifs, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const auto hash_pos = line.find('#');
    if (hash_pos != std::string::npos) line.erase(hash_pos);
    line = trim(line);
    if (line.empty()) continue;

    std::string key, val;
    const auto eq_pos = line.find('=');
    const auto comma_pos = line.find(',');
    if (eq_pos != std::string::npos && (comma_pos == std::string::npos || eq_pos < comma_pos)) {
      key = to_lower(trim(line.substr(0, eq_pos)));
      val = trim(line.substr(eq_pos + 1));
    } else if (comma_pos != std::string::npos) {
      // Legacy protEvolver CSV line: "Active Positions,0,1,2,3,"
      key = to_lower(trim(line.substr(0, comma_pos)));
      val = trim(line.substr(comma_pos + 1));
      while (!val.empty() && val.back() == ',') val.pop_back();
      val = trim(val);
    } else {
      throw std::invalid_argument("Malformed config line " + std::to_string(line_no) + ": " + line);
    }

    // Normalize spaces/dashes in keys to underscores
    for (char& c : key) {
      if (c == ' ' || c == '-') c = '_';
    }

    if (key == "input" || key == "input_pdb_file" || key == "pdb" || key == "cif") {
      opt.input_path = val;
    } else if (key == "data" || key == "data_dir") {
      opt.data_dir = val;
    } else if (key == "out_dir" || key == "output_dir") {
      if (!val.empty()) opt.out_dir = val;
    } else if (key == "out_format") {
      if (!val.empty()) opt.out_format = to_lower(val);
    } else if (key == "chains" || key == "active_chains") {
      opt.chains_str = val;
    } else if (key == "positions" || key == "active_positions") {
      opt.positions_str = val;
    } else if (key == "freeze" || key == "frozen_positions") {
      opt.freeze_str = val;
    } else if (key == "random_positions") {
      // Legacy field: if non-empty, use its count as seed_random hint
      const auto toks = split_tokens(val, ",;");
      if (!toks.empty()) opt.seed_random = static_cast<int>(toks.size());
    } else if (key == "symmetric") {
      opt.symmetric = parse_bool(val);
    } else if (key == "amino_acids" || key == "aa") {
      if (!val.empty()) opt.aa_alphabet = sanitize_aa_alphabet(val);
    } else if (key == "polarity_by_eps" || key == "polarity_assignment") {
      opt.polarity_by_eps = parse_bool(val);
    } else if (key == "eps_cutoff") {
      if (val.empty() || to_lower(val) == "auto") opt.eps_cutoff = -1.0f;
      else opt.eps_cutoff = std::stof(val);
    } else if (key == "receptor") {
      opt.receptor_str = val;
    } else if (key == "ligand") {
      opt.ligand_str = val;
    } else if (key == "w_bind") {
      if (!val.empty()) opt.w_bind = std::stof(val);
    } else if (key == "w_fold") {
      if (val.empty() || to_lower(val) == "auto") opt.w_fold = -1.0f;
      else opt.w_fold = std::stof(val);
    } else if (key == "pool" || key == "pool_size") {
      if (!val.empty()) opt.pool_size = std::stoi(val);
    } else if (key == "rounds") {
      if (!val.empty()) opt.rounds = std::stoi(val);
    } else if (key == "sites_per_round") {
      if (!val.empty()) opt.sites_per_round = std::stoi(val);
    } else if (key == "candidates_per_site") {
      if (!val.empty()) opt.candidates_per_site = std::stoi(val);
    } else if (key == "min_hamming") {
      if (!val.empty()) opt.min_hamming = std::stoi(val);
    } else if (key == "seed_random") {
      if (!val.empty()) opt.seed_random = std::stoi(val);
    } else if (key == "recombine_every") {
      if (!val.empty()) opt.recombine_every = std::stoi(val);
    } else if (key == "eta") {
      if (!val.empty()) opt.eta = std::stof(val);
    } else if (key == "decay") {
      if (!val.empty()) opt.decay = std::stof(val);
    } else if (key == "temp" || key == "temperature") {
      if (!val.empty()) opt.temp = std::stof(val);
    } else if (key == "pack_radius") {
      if (!val.empty()) opt.pack_radius = std::stof(val);
    } else if (key == "screen_sweeps") {
      if (!val.empty()) opt.screen_sweeps = std::stoi(val);
    } else if (key == "screen_fire") {
      if (!val.empty()) opt.screen_fire = std::stoi(val);
    } else if (key == "final_fire") {
      if (!val.empty()) opt.final_fire = std::stoi(val);
    } else if (key == "tether_k") {
      if (!val.empty()) {
        opt.tether_k = std::stof(val);
        opt.tether_k_explicit = true;
      }
    } else if (key == "backbone_relax" || key == "backbone_relaxation") {
      opt.backbone_relax = parse_bool(val);
    } else if (key == "seed") {
      if (!val.empty()) opt.seed = std::stoull(val);
    } else {
      throw std::invalid_argument("Unknown config key '" + key + "' on line " +
                                  std::to_string(line_no));
    }
  }
}

std::vector<int> parse_chain_ids(const protcad::SystemTopology& sys,
                                 const std::string& spec,
                                 const char* opt_name) {
  std::vector<int> out;
  std::set<int> seen;
  if (spec.find(',') != std::string::npos || spec.find(';') != std::string::npos ||
      spec.find(' ') != std::string::npos) {
    for (const auto& tok : split_tokens(spec, ",; ")) {
      int cid = -1;
      // Allow either 0-based numeric chain index (legacy evolver.in) or single chain letter
      bool all_digits = !tok.empty();
      for (char c : tok) {
        if (!std::isdigit(static_cast<unsigned char>(c))) all_digits = false;
      }
      if (all_digits) {
        int idx = std::stoi(tok);
        if (idx >= 0 && idx < sys.n_chains) cid = idx;
      }
      if (cid < 0 && tok.size() == 1) {
        cid = protcad::StructureBuilder::find_chain_id(sys, tok[0]);
      }
      if (cid < 0) {
        throw std::invalid_argument(std::string(opt_name) + ": unknown chain '" + tok + "'");
      }
      if (seen.insert(cid).second) out.push_back(cid);
    }
  } else {
    // Check if it's a single numeric chain index (only if no matching chain letter)
    bool all_digits = !spec.empty();
    for (char c : spec) {
      if (!std::isdigit(static_cast<unsigned char>(c))) all_digits = false;
    }
    if (all_digits && protcad::StructureBuilder::find_chain_id(sys, spec[0]) < 0) {
      int idx = std::stoi(spec);
      if (idx < 0 || idx >= sys.n_chains) {
        throw std::invalid_argument(std::string(opt_name) + ": chain index out of range: " + spec);
      }
      out.push_back(idx);
    } else {
      for (char c : spec) {
        if (std::isspace(static_cast<unsigned char>(c))) continue;
        const int cid = protcad::StructureBuilder::find_chain_id(sys, c);
        if (cid < 0) {
          throw std::invalid_argument(std::string(opt_name) + ": chain '" + std::string(1, c) +
                                      "' not found in structure");
        }
        if (seen.insert(cid).second) out.push_back(cid);
      }
    }
  }
  return out;
}

uint64_t chains_to_mask(const std::vector<int>& cids) {
  uint64_t m = 0ULL;
  for (int cid : cids) {
    if (cid >= 0 && cid < 64) m |= (1ULL << cid);
  }
  return m;
}

// Parse residue selector tokens into a set of 0-based SystemTopology residue indices.
// Supports:
//   "A:10"       -> chain A, PDB resseq 10
//   "A:10-20"    -> chain A, PDB resseq 10..20 inclusive
//   "A:ALL"      -> all non-HET residues of chain A
//   "A@0"        -> chain A, 0-based chain residue index 0
//   "A@0-10"     -> chain A, 0-based chain residue indices 0..10 inclusive
//   "5" / "5-12" -> 0-based chain residue index across `default_chains` (legacy evolver.in style)
std::set<int> parse_position_set(const protcad::SystemTopology& sys,
                                 const std::string& spec,
                                 const std::vector<int>& default_chains,
                                 const char* opt_name) {
  std::set<int> out;
  if (trim(spec).empty()) return out;

  for (const auto& tok : split_tokens(spec, ",; ")) {
    const auto colon = tok.find(':');
    const auto at    = tok.find('@');

    if (colon != std::string::npos || at != std::string::npos) {
      const bool by_idx = (at != std::string::npos && (colon == std::string::npos || at < colon));
      const size_t sep  = by_idx ? at : colon;
      if (sep != 1) {
        throw std::invalid_argument(std::string(opt_name) + ": invalid token '" + tok + "'");
      }
      const char ch = tok[0];
      const int cid = protcad::StructureBuilder::find_chain_id(sys, ch);
      if (cid < 0) {
        throw std::invalid_argument(std::string(opt_name) + ": chain '" + std::string(1, ch) +
                                    "' not found");
      }
      const auto& chain = sys.chains[cid];
      const std::string rest = to_upper(tok.substr(sep + 1));

      if (!by_idx && rest == "ALL") {
        for (int r = chain.res_start; r < chain.res_start + chain.res_count; ++r) {
          if (!sys.residues[r].is_het) out.insert(r);
        }
        continue;
      }

      // Range lo-hi or single value (watch for leading '-' on negative PDB resseq)
      size_t dash = rest.find('-', 1);
      int lo = 0, hi = 0;
      if (dash != std::string::npos) {
        lo = std::stoi(rest.substr(0, dash));
        hi = std::stoi(rest.substr(dash + 1));
      } else {
        lo = hi = std::stoi(rest);
      }
      if (lo > hi) std::swap(lo, hi);

      if (by_idx) {
        for (int local = lo; local <= hi; ++local) {
          if (local >= 0 && local < chain.res_count) {
            const int r = chain.res_start + local;
            if (!sys.residues[r].is_het) out.insert(r);
          }
        }
      } else {
        for (int r = chain.res_start; r < chain.res_start + chain.res_count; ++r) {
          if (!sys.residues[r].is_het &&
              sys.residues[r].pdb_resseq >= lo &&
              sys.residues[r].pdb_resseq <= hi) {
            out.insert(r);
          }
        }
      }
    } else {
      // Bare integer or range (legacy 0-based within-chain index across default_chains)
      size_t dash = tok.find('-', 1);
      int lo = 0, hi = 0;
      if (dash != std::string::npos) {
        lo = std::stoi(tok.substr(0, dash));
        hi = std::stoi(tok.substr(dash + 1));
      } else {
        lo = hi = std::stoi(tok);
      }
      if (lo > hi) std::swap(lo, hi);
      for (int cid : default_chains) {
        const auto& chain = sys.chains[cid];
        for (int local = lo; local <= hi; ++local) {
          if (local >= 0 && local < chain.res_count) {
            const int r = chain.res_start + local;
            if (!sys.residues[r].is_het) out.insert(r);
          }
        }
      }
    }
  }
  return out;
}

// ============================================================================
// Exact Unfolded Gly-X-Gly Tripeptide Reference Energies E_ref(X)
// ============================================================================
// Computes the lowest-energy relaxed unfolded reference energy for all 20 canonical
// amino acids under the exact same ForceField and EnergyConfig so that
//   dG_fold(seq) = E_folded(seq) - sum_{i in active} E_ref(aa_i)
// cancels all internal covalent bonded and Born self-solvation artifacts across AAs.

std::array<double, 20> compute_gxg_reference_energies(
    const protcad::ForceField& ff,
    const protcad::EnergyConfig& score_cfg) {
  // Build an extended beta-strand GYN-ALA-GYC backbone PDB in a temp file
  std::error_code ec;
  const fs::path tmp_pdb = fs::temp_directory_path(ec) / "protcad_evolve_gxg_ref.pdb";
  {
    std::ofstream ofs(tmp_pdb);
    if (!ofs.is_open()) {
      throw std::runtime_error("Cannot create temporary Gly-X-Gly reference PDB");
    }
    // Ideal extended beta-strand backbone (phi=-135, psi=+135, omega=180)
    ofs << "ATOM      1  N   GLY A   1      -3.712   0.520   0.000  1.00  0.00           N\n"
        << "ATOM      2  CA  GLY A   1      -2.371  -0.068   0.000  1.00  0.00           C\n"
        << "ATOM      3  C   GLY A   1      -1.309   1.028   0.000  1.00  0.00           C\n"
        << "ATOM      4  O   GLY A   1      -1.630   2.216   0.000  1.00  0.00           O\n"
        << "ATOM      5  N   ALA A   2      -0.047   0.614   0.000  1.00  0.00           N\n"
        << "ATOM      6  CA  ALA A   2       1.089   1.531   0.000  1.00  0.00           C\n"
        << "ATOM      7  C   ALA A   2       2.393   0.742   0.000  1.00  0.00           C\n"
        << "ATOM      8  O   ALA A   2       2.382  -0.487   0.000  1.00  0.00           O\n"
        << "ATOM      9  CB  ALA A   2       1.046   2.404   1.258  1.00  0.00           C\n"
        << "ATOM     10  N   GLY A   3       3.516   1.454   0.000  1.00  0.00           N\n"
        << "ATOM     11  CA  GLY A   3       4.835   0.834   0.000  1.00  0.00           C\n"
        << "ATOM     12  C   GLY A   3       5.915   1.911   0.000  1.00  0.00           C\n"
        << "ATOM     13  O   GLY A   3       5.595   3.099   0.000  1.00  0.00           O\n"
        << "END\n";
  }

  protcad::PdbLoadOptions lopts;
  lopts.detect_disulfides = false;
  const protcad::SystemTopology base = protcad::StructureBuilder::load_pdb(tmp_pdb.string(), ff, lopts);
  fs::remove(tmp_pdb, ec);

  std::array<double, 20> ref_e{};
  protcad::GpuEnergyEngine eng;

  protcad::PackConfig pcfg;
  pcfg.n_sweeps = 2;
  pcfg.include_current = true;
  pcfg.use_soft_rep_first = true;
  pcfg.frozen_dielectric = false;

  protcad::FireConfig fcfg;
  fcfg.max_steps = 150;
  fcfg.backbone_tether_k = 0.0f;
  fcfg.use_soft_rep = false;

  for (int a = 0; a < 20; ++a) {
    const char aa1 = kAllAA20[a];
    protcad::SystemTopology tri =
        protcad::StructureBuilder::mutate(base, ff, {{1, aa1}});
    eng.upload_topology(tri, 64);
    protcad::GpuOptimizer::pack_rotamers(eng, tri, ff, {1}, score_cfg, pcfg);
    auto fsum = protcad::GpuOptimizer::minimize_fire(eng, 1, score_cfg, fcfg);
    ref_e[static_cast<size_t>(a)] = fsum[0].final_energy.total;
  }

  return ref_e;
}

// ============================================================================
// Design Site & Pool Member Representations
// ============================================================================

struct DesignSite {
  std::vector<int> res_indices;  // 1 residue normally, or K linked residues in --symmetric mode
  std::string      label;        // e.g. "A:9" or "A:9+B:9+C:9"
  char             wt_aa   = 'A';
  float            init_eps = 4.0f;
  std::vector<char> allowed_aas;
  std::array<double, 20> logits{};      // PSSM logits theta_{i,a}
  std::array<double, 20> ema_dloss{};   // running mean delta-loss per AA
  std::array<int, 20>    eval_count{};  // number of times each AA was evaluated at this site

  std::vector<double> probs() const {
    std::vector<double> p(allowed_aas.size(), 0.0);
    if (allowed_aas.empty()) return p;
    double max_l = -1e300;
    for (char c : allowed_aas) {
      const int idx = aa1_to_idx(c);
      max_l = std::max(max_l, logits[static_cast<size_t>(idx)]);
    }
    double sum = 0.0;
    for (size_t k = 0; k < allowed_aas.size(); ++k) {
      const int idx = aa1_to_idx(allowed_aas[k]);
      p[k] = std::exp(logits[static_cast<size_t>(idx)] - max_l);
      sum += p[k];
    }
    if (sum > 0.0) {
      for (double& v : p) v /= sum;
    }
    return p;
  }
};

struct PoolMember {
  std::string            seq;        // 1 char per DesignSite (length = n_sites)
  protcad::SystemTopology sys;       // relaxed 3D coordinates + topology
  std::vector<float>     eps_local;  // per-atom local dielectric eps_i
  double                 e_folded = 0.0;
  double                 dg_fold  = 0.0;
  double                 dg_bind  = 0.0;
  double                 loss     = 1e300;
  int                    clashes  = 0;
  bool                   polished = false;
};

int seq_hamming(const std::string& a, const std::string& b) {
  int d = 0;
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    if (a[i] != b[i]) ++d;
  }
  return d;
}

std::string format_mutations(const std::vector<DesignSite>& sites, const std::string& seq) {
  std::ostringstream os;
  bool first = true;
  for (size_t i = 0; i < sites.size(); ++i) {
    if (seq[i] != sites[i].wt_aa) {
      if (!first) os << ";";
      os << sites[i].label << ":" << sites[i].wt_aa << "->" << seq[i];
      first = false;
    }
  }
  return first ? "WT" : os.str();
}

double compute_ref_sum(const std::vector<DesignSite>& sites,
                       const std::string& seq,
                       const std::array<double, 20>& ref_e) {
  double s = 0.0;
  for (size_t i = 0; i < sites.size(); ++i) {
    const int a = aa1_to_idx(seq[i]);
    if (a >= 0) {
      s += static_cast<double>(sites[i].res_indices.size()) * ref_e[static_cast<size_t>(a)];
    }
  }
  return s;
}

std::string full_active_sequence(const protcad::SystemTopology& sys,
                                 const std::vector<int>& active_chains) {
  std::string out;
  for (size_t i = 0; i < active_chains.size(); ++i) {
    if (i > 0) out.push_back(':');
    out += protcad::StructureBuilder::chain_sequence(sys, active_chains[i]);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  const auto t_start = Clock::now();

  try {
    // Handle --init [filename] or zero-arg template creation
    if (argc == 1) {
      const std::string tmpl = "evolve.in";
      if (!fs::exists(tmpl)) {
        write_config_template(tmpl);
        std::cout << "Generated starter config template: " << tmpl << "\n"
                  << "Edit it and run:  " << argv[0] << " " << tmpl << "\n"
                  << "Or run `" << argv[0] << " --help` for CLI options.\n";
      } else {
        print_usage(argv[0]);
      }
      return 0;
    }

    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "-h" || arg == "--help") {
        print_usage(argv[0]);
        return 0;
      }
      if (arg == "--init") {
        const std::string out_cfg = (i + 1 < argc && argv[i + 1][0] != '-') ? argv[i + 1] : "evolve.in";
        write_config_template(out_cfg);
        std::cout << "Wrote starter config template: " << out_cfg << "\n";
        return 0;
      }
    }

    EvolveOptions opt;

    // Pass 1: load config file first (either positional arg 1 or --config <file>) so CLI overrides it
    std::string config_path;
    int first_opt_arg = 1;
    if (argc >= 2 && argv[1][0] != '-') {
      config_path = argv[1];
      first_opt_arg = 2;
    }
    for (int i = first_opt_arg; i < argc; ++i) {
      if (std::string(argv[i]) == "--config") {
        if (i + 1 >= argc) throw std::invalid_argument("Missing value for --config");
        config_path = argv[++i];
      }
    }
    if (!config_path.empty()) {
      load_config_file(config_path, opt);
    }

    // Pass 2: parse CLI overrides
    for (int i = first_opt_arg; i < argc; ++i) {
      const std::string arg = argv[i];
      auto need_val = [&](const char* name) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + name);
        return argv[++i];
      };

      if (arg == "--config") {
        (void)need_val("--config");
      } else if (arg == "--pdb" || arg == "--cif" || arg == "--input") {
        opt.input_path = need_val(arg.c_str());
      } else if (arg == "--data") {
        opt.data_dir = need_val("--data");
      } else if (arg == "--out-dir") {
        opt.out_dir = need_val("--out-dir");
      } else if (arg == "--out-format") {
        opt.out_format = to_lower(need_val("--out-format"));
      } else if (arg == "--chains") {
        opt.chains_str = need_val("--chains");
      } else if (arg == "--positions") {
        opt.positions_str = need_val("--positions");
      } else if (arg == "--freeze") {
        opt.freeze_str = need_val("--freeze");
      } else if (arg == "--symmetric") {
        opt.symmetric = true;
      } else if (arg == "--aa") {
        opt.aa_alphabet = sanitize_aa_alphabet(need_val("--aa"));
      } else if (arg == "--polarity-by-eps") {
        opt.polarity_by_eps = true;
      } else if (arg == "--no-polarity-by-eps") {
        opt.polarity_by_eps = false;
      } else if (arg == "--eps-cutoff") {
        const std::string v = to_lower(need_val("--eps-cutoff"));
        opt.eps_cutoff = (v == "auto") ? -1.0f : std::stof(v);
      } else if (arg == "--receptor") {
        opt.receptor_str = need_val("--receptor");
      } else if (arg == "--ligand") {
        opt.ligand_str = need_val("--ligand");
      } else if (arg == "--w-bind") {
        opt.w_bind = std::stof(need_val("--w-bind"));
      } else if (arg == "--w-fold") {
        const std::string v = to_lower(need_val("--w-fold"));
        opt.w_fold = (v == "auto") ? -1.0f : std::stof(v);
      } else if (arg == "--pool") {
        opt.pool_size = std::stoi(need_val("--pool"));
      } else if (arg == "--rounds") {
        opt.rounds = std::stoi(need_val("--rounds"));
      } else if (arg == "--sites-per-round") {
        opt.sites_per_round = std::stoi(need_val("--sites-per-round"));
      } else if (arg == "--candidates-per-site") {
        opt.candidates_per_site = std::stoi(need_val("--candidates-per-site"));
      } else if (arg == "--min-hamming") {
        opt.min_hamming = std::stoi(need_val("--min-hamming"));
      } else if (arg == "--seed-random") {
        opt.seed_random = std::stoi(need_val("--seed-random"));
      } else if (arg == "--recombine-every") {
        opt.recombine_every = std::stoi(need_val("--recombine-every"));
      } else if (arg == "--eta") {
        opt.eta = std::stof(need_val("--eta"));
      } else if (arg == "--decay") {
        opt.decay = std::stof(need_val("--decay"));
      } else if (arg == "--temp") {
        opt.temp = std::stof(need_val("--temp"));
      } else if (arg == "--pack-radius") {
        opt.pack_radius = std::stof(need_val("--pack-radius"));
      } else if (arg == "--screen-sweeps") {
        opt.screen_sweeps = std::stoi(need_val("--screen-sweeps"));
      } else if (arg == "--screen-fire") {
        opt.screen_fire = std::stoi(need_val("--screen-fire"));
      } else if (arg == "--final-fire") {
        opt.final_fire = std::stoi(need_val("--final-fire"));
      } else if (arg == "--tether-k") {
        opt.tether_k = std::stof(need_val("--tether-k"));
        opt.tether_k_explicit = true;
      } else if (arg == "--backbone-relax") {
        opt.backbone_relax = true;
      } else if (arg == "--seed") {
        opt.seed = std::stoull(need_val("--seed"));
      } else {
        throw std::invalid_argument("Unknown option: " + arg);
      }
    }

    if (opt.input_path.empty()) {
      throw std::invalid_argument("Input structure is required (--cif / --pdb or 'input =' in config).");
    }
    if (opt.data_dir.empty()) {
      opt.data_dir = protcad::ForceField::default_data_dir();
    }
    if (opt.backbone_relax && !opt.tether_k_explicit) {
      opt.tether_k = 1.0f;
    }
    opt.pool_size = std::max(1, opt.pool_size);
    opt.rounds    = std::max(0, opt.rounds);
    opt.min_hamming = std::max(1, opt.min_hamming);

    const bool has_rec = !opt.receptor_str.empty();
    const bool has_lig = !opt.ligand_str.empty();
    if (has_rec != has_lig) {
      throw std::invalid_argument("Both receptor and ligand must be specified together for binder design.");
    }
    const bool binder_mode = has_rec && has_lig;
    const float w_bind = binder_mode ? opt.w_bind : 0.0f;
    const float w_fold = (opt.w_fold >= 0.0f) ? opt.w_fold : (binder_mode ? 0.25f : 1.0f);

    std::string out_ext = ".pdb";
    if (opt.out_format == "cif" || opt.out_format == "mmcif") {
      out_ext = ".cif";
    } else if (opt.out_format == "pdb") {
      out_ext = ".pdb";
    } else {
      const auto dot = opt.input_path.find_last_of('.');
      if (dot != std::string::npos) {
        const std::string ext = to_lower(opt.input_path.substr(dot));
        if (ext == ".cif" || ext == ".mmcif") out_ext = ".cif";
      }
    }

    // Load forcefield & input structure
    const protcad::ForceField ff = protcad::ForceField::load(opt.data_dir);
    const protcad::SystemTopology wt_sys = protcad::StructureBuilder::load_pdb(opt.input_path, ff);

    // Resolve active chains
    std::vector<int> active_chains;
    if (!opt.chains_str.empty()) {
      active_chains = parse_chain_ids(wt_sys, opt.chains_str, "--chains");
    } else {
      for (int c = 0; c < wt_sys.n_chains; ++c) {
        bool has_poly = false;
        const auto& ch = wt_sys.chains[c];
        for (int r = ch.res_start; r < ch.res_start + ch.res_count; ++r) {
          if (!wt_sys.residues[r].is_het) {
            has_poly = true;
            break;
          }
        }
        if (has_poly) active_chains.push_back(c);
      }
    }
    if (active_chains.empty()) {
      throw std::runtime_error("No active protein chains found in structure.");
    }

    std::vector<int> rec_cids, lig_cids;
    uint64_t rec_mask = 0ULL, lig_mask = 0ULL;
    if (binder_mode) {
      rec_cids = parse_chain_ids(wt_sys, opt.receptor_str, "--receptor");
      lig_cids = parse_chain_ids(wt_sys, opt.ligand_str, "--ligand");
      rec_mask = chains_to_mask(rec_cids);
      lig_mask = chains_to_mask(lig_cids);
      if ((rec_mask & lig_mask) != 0ULL) {
        throw std::invalid_argument("receptor and ligand share one or more chains.");
      }
    }

    // Resolve frozen and active residue sets
    const std::set<int> frozen_res =
        parse_position_set(wt_sys, opt.freeze_str, active_chains, "--freeze");

    std::set<int> active_res_set;
    if (!opt.positions_str.empty()) {
      active_res_set = parse_position_set(wt_sys, opt.positions_str, active_chains, "--positions");
    } else if (binder_mode) {
      for (int rc : rec_cids) {
        for (int lc : lig_cids) {
          const auto iface = protcad::StructureBuilder::find_interface_residues(
              wt_sys, rc, lc, opt.pack_radius);
          for (int r : iface) {
            if (std::find(active_chains.begin(), active_chains.end(),
                          wt_sys.residues[r].chain_id) != active_chains.end()) {
              active_res_set.insert(r);
            }
          }
        }
      }
    } else {
      for (int cid : active_chains) {
        const auto& ch = wt_sys.chains[cid];
        for (int r = ch.res_start; r < ch.res_start + ch.res_count; ++r) {
          if (!wt_sys.residues[r].is_het) active_res_set.insert(r);
        }
      }
    }
    for (int fr : frozen_res) active_res_set.erase(fr);

    if (active_res_set.empty()) {
      throw std::runtime_error("No designable active positions after applying freeze/chain filters.");
    }

    // Initial GPU evaluation to obtain per-atom local dielectric eps_i on WT
    protcad::EnergyConfig score_cfg;
    score_cfg.vdw_mode = protcad::VdwMode::LJ_12_6;
    score_cfg.tether_k = 0.0f;
    score_cfg.frozen_dielectric = 0;

    protcad::GpuEnergyEngine engine;
    engine.upload_topology(wt_sys, 64);
    (void)engine.evaluate(score_cfg, 0);
    std::vector<float> wt_eps;
    engine.download_eps_local(wt_eps, 0);

    // Compute per-residue mean heavy-atom local dielectric
    std::vector<float> res_eps(static_cast<size_t>(wt_sys.n_residues), score_cfg.eps_in);
    double sum_eps_all = 0.0;
    int cnt_eps_all = 0;
    for (int r = 0; r < wt_sys.n_residues; ++r) {
      const auto& res = wt_sys.residues[r];
      double s = 0.0;
      int n = 0;
      for (int a = res.atom_start; a < res.atom_start + res.atom_count; ++a) {
        if (!wt_sys.is_hydrogen[a]) {
          s += wt_eps[a];
          ++n;
        }
      }
      res_eps[static_cast<size_t>(r)] = (n > 0) ? static_cast<float>(s / n) : score_cfg.eps_in;
      if (!res.is_het &&
          std::find(active_chains.begin(), active_chains.end(), res.chain_id) != active_chains.end()) {
        sum_eps_all += res_eps[static_cast<size_t>(r)];
        ++cnt_eps_all;
      }
    }
    const float eps_cutoff =
        (opt.eps_cutoff > 0.0f)
            ? opt.eps_cutoff
            : static_cast<float>((cnt_eps_all > 0) ? (sum_eps_all / cnt_eps_all) : 25.0);

    // Build DesignSite list (grouping corresponding positions across chains if --symmetric)
    std::vector<DesignSite> sites;
    if (opt.symmetric && active_chains.size() > 1) {
      const int primary_cid = active_chains[0];
      const auto& pchain = wt_sys.chains[primary_cid];
      for (int local = 0; local < pchain.res_count; ++local) {
        const int r0 = pchain.res_start + local;
        if (!active_res_set.count(r0)) continue;
        if (wt_sys.residues[r0].is_het || !is_canonical_aa1(wt_sys.residues[r0].aa1)) continue;

        DesignSite site;
        site.wt_aa = wt_sys.residues[r0].aa1;
        double eps_acc = 0.0;
        std::ostringstream lbl;
        for (size_t ci = 0; ci < active_chains.size(); ++ci) {
          const auto& ch = wt_sys.chains[active_chains[ci]];
          if (local >= ch.res_count) continue;
          const int rc = ch.res_start + local;
          if (wt_sys.residues[rc].is_het || frozen_res.count(rc)) continue;
          site.res_indices.push_back(rc);
          eps_acc += res_eps[static_cast<size_t>(rc)];
          if (ci > 0) lbl << "+";
          lbl << wt_sys.residues[rc].chain_char << ":" << wt_sys.residues[rc].pdb_resseq;
        }
        if (site.res_indices.empty()) continue;
        site.label = lbl.str();
        site.init_eps = static_cast<float>(eps_acc / static_cast<double>(site.res_indices.size()));
        sites.push_back(std::move(site));
      }
    } else {
      for (int r : active_res_set) {
        const auto& res = wt_sys.residues[r];
        if (res.is_het || !is_canonical_aa1(res.aa1)) continue;
        DesignSite site;
        site.res_indices = {r};
        site.label = std::string(1, res.chain_char) + ":" + std::to_string(res.pdb_resseq);
        if (res.icode != ' ') site.label.push_back(res.icode);
        site.wt_aa = res.aa1;
        site.init_eps = res_eps[static_cast<size_t>(r)];
        sites.push_back(std::move(site));
      }
    }

    if (sites.empty()) {
      throw std::runtime_error("No canonical amino-acid design sites found.");
    }

    // Assign allowed AAs per site (optionally filtered by local dielectric) & initialize PSSM logits
    const std::string hydro_set = kHydrophobicAA;
    const std::string polar_set = kPolarAA;
    for (auto& site : sites) {
      site.allowed_aas.clear();
      for (char c : opt.aa_alphabet) {
        if (opt.polarity_by_eps) {
          const bool buried = (site.init_eps < eps_cutoff);
          const bool ok = buried ? (hydro_set.find(c) != std::string::npos)
                                 : (polar_set.find(c) != std::string::npos);
          if (!ok && c != site.wt_aa) continue;
        }
        site.allowed_aas.push_back(c);
      }
      if (std::find(site.allowed_aas.begin(), site.allowed_aas.end(), site.wt_aa) ==
          site.allowed_aas.end()) {
        site.allowed_aas.push_back(site.wt_aa);
      }
      site.logits.fill(0.0);
      site.ema_dloss.fill(0.0);
      site.eval_count.fill(0);
      // Gentle WT prior so early sampling explores around WT without discarding good contacts
      const int wt_idx = aa1_to_idx(site.wt_aa);
      if (wt_idx >= 0) site.logits[static_cast<size_t>(wt_idx)] = 0.5;
    }

    // Compute exact Gly-X-Gly unfolded reference energies
    const auto t_ref0 = Clock::now();
    const std::array<double, 20> ref_e = compute_gxg_reference_energies(ff, score_cfg);
    const auto t_ref1 = Clock::now();

    std::printf("ProtCAD 4.0 Sequence Evolver (Pool Mirror Descent)\n");
    std::printf("  GPU          : %s\n", protcad::GpuEnergyEngine::device_name().c_str());
    std::printf("  Input        : %s (%d atoms, %d residues, %d chains)\n",
                opt.input_path.c_str(), wt_sys.n_atoms, wt_sys.n_residues, wt_sys.n_chains);
    std::printf("  Mode         : %s (w_fold=%.2f, w_bind=%.2f)%s\n",
                binder_mode ? "Binder + Stability" : "Fold Stability (Gly-X-Gly ref)",
                w_fold, w_bind, opt.symmetric ? " [SYMMETRIC]" : "");
    std::printf("  Design sites : %zu%s", sites.size(),
                opt.polarity_by_eps ? "" : "\n");
    if (opt.polarity_by_eps) {
      int n_bur = 0;
      for (const auto& s : sites) if (s.init_eps < eps_cutoff) ++n_bur;
      std::printf(" (polarity_by_eps: cutoff=%.2f -> %d buried, %zu exposed)\n",
                  eps_cutoff, n_bur, sites.size() - static_cast<size_t>(n_bur));
    }
    std::printf("  Pool/Rounds  : pool=%d, rounds=%d, sites/round=%s, cands/site=%s, min_hamming=%d\n",
                opt.pool_size, opt.rounds,
                opt.sites_per_round > 0 ? std::to_string(opt.sites_per_round).c_str() : "all",
                opt.candidates_per_site > 0 ? std::to_string(opt.candidates_per_site).c_str() : "all",
                opt.min_hamming);
    std::printf("  Relaxation   : pack_radius=%.1f A, screen=(%d sw, %d FIRE), final=%d FIRE, tether_k=%.2f\n",
                opt.pack_radius, opt.screen_sweeps, opt.screen_fire, opt.final_fire, opt.tether_k);
    std::printf("  Gly-X-Gly ref: computed 20 AAs in %.2f s\n", elapsed_s(t_ref0, t_ref1));
    std::printf("  Output dir   : %s (*%s, B-factor = local dielectric eps_i)\n\n",
                opt.out_dir.c_str(), out_ext.c_str());
    std::fflush(stdout);

    // Helper: evaluate & relax a candidate PoolMember (fast screen or full polish)
    size_t total_evals = 0;

    auto evaluate_member = [&](PoolMember& m,
                               const std::vector<int>& mutated_res,
                               bool full_polish) {
      engine.upload_topology(m.sys, 64);

      // Build packing shell around mutated residues (or all design sites if empty)
      std::vector<int> seed_res = mutated_res;
      if (seed_res.empty()) {
        for (const auto& s : sites) {
          for (int r : s.res_indices) seed_res.push_back(r);
        }
      }
      std::vector<int> pack_res;
      for (int r : protcad::StructureBuilder::find_neighbor_residues(m.sys, seed_res, opt.pack_radius)) {
        if (!m.sys.residues[r].is_het && !frozen_res.count(r)) {
          pack_res.push_back(r);
        }
      }

      const int n_sweeps = full_polish ? std::max(opt.screen_sweeps, 1) : opt.screen_sweeps;
      const int n_fire   = full_polish ? opt.final_fire : opt.screen_fire;

      if (!pack_res.empty() && n_sweeps > 0) {
        protcad::PackConfig pcfg;
        pcfg.n_sweeps = n_sweeps;
        pcfg.include_current = true;
        pcfg.use_soft_rep_first = true;
        pcfg.frozen_dielectric = !full_polish;
        protcad::GpuOptimizer::pack_rotamers(engine, m.sys, ff, pack_res, score_cfg, pcfg);
      }

      auto cur_e = engine.evaluate(score_cfg, 0);
      if (cur_e.clashes > 0 && n_fire > 0) {
        protcad::FireConfig soft_fc;
        soft_fc.max_steps = std::min(full_polish ? 35 : 12, n_fire);
        soft_fc.backbone_tether_k = opt.tether_k;
        soft_fc.use_soft_rep = true;
        protcad::GpuOptimizer::minimize_fire(engine, 1, score_cfg, soft_fc);
      }

      if (n_fire > 0) {
        protcad::FireConfig fc;
        fc.max_steps = n_fire;
        fc.backbone_tether_k = opt.tether_k;
        fc.use_soft_rep = false;
        protcad::GpuOptimizer::minimize_fire(engine, 1, score_cfg, fc);
      }

      const protcad::EnergyBreakdown eb = engine.evaluate(score_cfg, 0);
      engine.download_coords(m.sys.x, m.sys.y, m.sys.z, 0);
      engine.download_eps_local(m.eps_local, 0);

      m.e_folded = eb.total;
      m.clashes  = eb.clashes;
      m.dg_fold  = m.e_folded - compute_ref_sum(sites, m.seq, ref_e);
      m.dg_bind  = 0.0;
      if (binder_mode) {
        const auto bind_res = engine.evaluate_binding_batch(1, rec_mask, lig_mask, score_cfg);
        m.dg_bind = bind_res[0].binding.total;
      }
      m.loss = static_cast<double>(w_fold) * m.dg_fold + static_cast<double>(w_bind) * m.dg_bind;
      m.polished = full_polish;
      ++total_evals;
    };

    auto apply_seq_to_sys = [&](const protcad::SystemTopology& base_sys,
                                const std::string& from_seq,
                                const std::string& to_seq,
                                std::vector<int>& out_mut_res) -> protcad::SystemTopology {
      std::vector<protcad::MutationSpec> specs;
      out_mut_res.clear();
      for (size_t i = 0; i < sites.size(); ++i) {
        if (to_seq[i] != from_seq[i]) {
          for (int r : sites[i].res_indices) {
            specs.push_back({r, to_seq[i]});
            out_mut_res.push_back(r);
          }
        }
      }
      if (specs.empty()) return base_sys;
      return protcad::StructureBuilder::mutate(base_sys, ff, specs);
    };

    // Select diverse top-P elites (greedy by loss with min_hamming guard, backfilling if needed)
    auto select_diverse_pool = [&](std::vector<PoolMember>& candidates, int target_p) {
      std::sort(candidates.begin(), candidates.end(),
                [](const PoolMember& a, const PoolMember& b) { return a.loss < b.loss; });

      // Deduplicate exact sequences (keep best-scoring conformation)
      std::vector<PoolMember> unique_cands;
      std::set<std::string> seen_seq;
      for (auto& c : candidates) {
        if (!std::isfinite(c.loss)) continue;
        if (seen_seq.insert(c.seq).second) {
          unique_cands.push_back(std::move(c));
        }
      }

      std::vector<PoolMember> selected;
      std::vector<bool> used(unique_cands.size(), false);

      // Pass 1: enforce min_hamming diversity
      for (size_t i = 0; i < unique_cands.size() && static_cast<int>(selected.size()) < target_p; ++i) {
        bool diverse = true;
        for (const auto& s : selected) {
          if (seq_hamming(unique_cands[i].seq, s.seq) < opt.min_hamming) {
            diverse = false;
            break;
          }
        }
        if (diverse) {
          used[i] = true;
          selected.push_back(std::move(unique_cands[i]));
        }
      }

      // Pass 2: backfill with distinct sequences if fewer than target_p satisfied min_hamming
      for (size_t i = 0; i < unique_cands.size() && static_cast<int>(selected.size()) < target_p; ++i) {
        if (!used[i]) {
          selected.push_back(std::move(unique_cands[i]));
        }
      }
      return selected;
    };

    auto mean_pool_hamming = [](const std::vector<PoolMember>& pool) -> double {
      if (pool.size() < 2) return 0.0;
      double sum = 0.0;
      int cnt = 0;
      for (size_t i = 0; i < pool.size(); ++i) {
        for (size_t j = i + 1; j < pool.size(); ++j) {
          sum += static_cast<double>(seq_hamming(pool[i].seq, pool[j].seq));
          ++cnt;
        }
      }
      return (cnt > 0) ? (sum / cnt) : 0.0;
    };

    std::mt19937_64 rng(opt.seed);

    // ========================================================================
    // Round 0: Initialize pool (slot 0 = relaxed WT; slots 1..P-1 = diverse seeds)
    // ========================================================================
    std::string wt_seq(sites.size(), 'A');
    for (size_t i = 0; i < sites.size(); ++i) wt_seq[i] = sites[i].wt_aa;

    std::vector<PoolMember> pool;
    pool.reserve(static_cast<size_t>(opt.pool_size));

    PoolMember wt_member;
    wt_member.seq = wt_seq;
    wt_member.sys = wt_sys;
    evaluate_member(wt_member, {}, /*full_polish=*/true);
    const double wt_loss    = wt_member.loss;
    const double wt_dg_fold = wt_member.dg_fold;
    const double wt_dg_bind = wt_member.dg_bind;
    pool.push_back(wt_member);

    std::printf("  WT baseline  : loss=%8.2f  dG_fold=%8.2f  dG_bind=%7.2f  clashes=%d\n",
                wt_loss, wt_dg_fold, wt_dg_bind, wt_member.clashes);

    if (opt.pool_size > 1 && opt.seed_random > 0) {
      std::set<std::string> seed_seqs{wt_seq};
      int attempts = 0;
      while (static_cast<int>(pool.size()) < opt.pool_size && attempts < opt.pool_size * 10) {
        ++attempts;
        std::string s = wt_seq;
        const int n_mut = std::min(opt.seed_random, static_cast<int>(sites.size()));
        std::vector<size_t> order(sites.size());
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        for (int k = 0; k < n_mut; ++k) {
          const auto& site = sites[order[static_cast<size_t>(k)]];
          if (site.allowed_aas.size() <= 1) continue;
          std::uniform_int_distribution<size_t> dist(0, site.allowed_aas.size() - 1);
          s[order[static_cast<size_t>(k)]] = site.allowed_aas[dist(rng)];
        }
        if (!seed_seqs.insert(s).second) continue;

        PoolMember m;
        m.seq = s;
        std::vector<int> mut_res;
        m.sys = apply_seq_to_sys(wt_member.sys, wt_seq, s, mut_res);
        evaluate_member(m, mut_res, /*full_polish=*/false);
        pool.push_back(std::move(m));
      }
    }

    pool = select_diverse_pool(pool, opt.pool_size);

    // Prepare output directory and trajectory CSV
    fs::create_directories(opt.out_dir);
    std::ofstream traj_ofs(fs::path(opt.out_dir) / "trajectory.csv");
    traj_ofs << "round,best_loss,mean_loss,best_dG_fold,best_dG_bind,best_clashes,"
             << "mean_hamming,n_evals,elapsed_s,best_muts\n";

    auto log_round = [&](int round_idx) {
      double sum_loss = 0.0;
      for (const auto& m : pool) sum_loss += m.loss;
      const double mean_loss = sum_loss / static_cast<double>(pool.size());
      const double mh = mean_pool_hamming(pool);
      const double sec = elapsed_s(t_start, Clock::now());
      const auto& best = pool[0];
      const std::string best_muts = format_mutations(sites, best.seq);

      std::printf("  Round %2d/%-2d | best=%8.2f (d=%+6.2f) | mean=%8.2f | "
                  "dG_fold=%8.2f | dG_bind=%7.2f | cl=%d | ham=%.1f | evals=%zu | %.1fs\n",
                  round_idx, opt.rounds,
                  best.loss, best.loss - wt_loss, mean_loss,
                  best.dg_fold, best.dg_bind, best.clashes, mh, total_evals, sec);
      std::fflush(stdout);

      traj_ofs << round_idx << "," << std::fixed << std::setprecision(4)
               << best.loss << "," << mean_loss << ","
               << best.dg_fold << "," << best.dg_bind << ","
               << best.clashes << "," << std::setprecision(3) << mh << ","
               << total_evals << "," << std::setprecision(2) << sec << ","
               << "\"" << best_muts << "\"\n";
      traj_ofs.flush();
    };

    std::printf("\n");
    log_round(0);

    // ========================================================================
    // Main Evolution Loop: Local Mutation Gradient + Pool Mirror Descent
    // ========================================================================
    const int sites_per_round =
        (opt.sites_per_round <= 0 || opt.sites_per_round >= static_cast<int>(sites.size()))
            ? static_cast<int>(sites.size())
            : opt.sites_per_round;

    size_t site_cursor = 0;

    for (int round = 1; round <= opt.rounds; ++round) {
      // Accumulate pool-wide delta-loss measurements for PSSM mirror descent
      // grad_sum[site_idx][aa_idx], grad_cnt[site_idx][aa_idx]
      std::vector<std::array<double, 20>> grad_sum(sites.size());
      std::vector<std::array<int, 20>>    grad_cnt(sites.size());
      for (size_t i = 0; i < sites.size(); ++i) {
        grad_sum[i].fill(0.0);
        grad_cnt[i].fill(0);
      }

      std::vector<PoolMember> next_candidates = pool;
      // Avoid re-evaluating identical sequences in the same round
      std::unordered_map<std::string, double> round_cache;
      for (const auto& m : pool) round_cache[m.seq] = m.loss;

      // Pick which sites to scan this round (shuffled round-robin so every site gets covered evenly)
      std::vector<size_t> round_sites;
      if (sites_per_round == static_cast<int>(sites.size())) {
        round_sites.resize(sites.size());
        std::iota(round_sites.begin(), round_sites.end(), 0);
      } else {
        for (int k = 0; k < sites_per_round; ++k) {
          round_sites.push_back((site_cursor + static_cast<size_t>(k)) % sites.size());
        }
        site_cursor = (site_cursor + static_cast<size_t>(sites_per_round)) % sites.size();
      }

      for (size_t p_idx = 0; p_idx < pool.size(); ++p_idx) {
        const PoolMember& parent = pool[p_idx];

        // Collect all evaluated single-site mutants for this parent so we can take a clean step
        std::vector<PoolMember> parent_children;

        for (size_t s_idx : round_sites) {
          const DesignSite& site = sites[s_idx];
          const char cur_aa = parent.seq[s_idx];
          const int cur_aa_idx = aa1_to_idx(cur_aa);

          // Record current AA as zero delta reference for this parent
          if (cur_aa_idx >= 0) {
            grad_sum[s_idx][static_cast<size_t>(cur_aa_idx)] += 0.0;
            grad_cnt[s_idx][static_cast<size_t>(cur_aa_idx)] += 1;
          }

          // Choose which candidate AAs to test at this site
          std::vector<char> cand_aas;
          if (opt.candidates_per_site <= 0 ||
              opt.candidates_per_site >= static_cast<int>(site.allowed_aas.size())) {
            for (char c : site.allowed_aas) {
              if (c != cur_aa) cand_aas.push_back(c);
            }
          } else {
            // Sample top-K / PSSM-weighted AAs without replacement (half top-prob, half sampled)
            const auto probs = site.probs();
            std::vector<std::pair<double, char>> scored;
            for (size_t k = 0; k < site.allowed_aas.size(); ++k) {
              if (site.allowed_aas[k] != cur_aa) {
                scored.emplace_back(probs[k], site.allowed_aas[k]);
              }
            }
            std::sort(scored.begin(), scored.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            const int n_take = std::min(opt.candidates_per_site, static_cast<int>(scored.size()));
            const int n_top  = std::max(1, n_take / 2);
            for (int k = 0; k < n_top; ++k) cand_aas.push_back(scored[static_cast<size_t>(k)].second);
            // Sample remaining from tail weighted by PSSM probability + small exploration floor
            std::vector<std::pair<double, char>> tail(scored.begin() + n_top, scored.end());
            while (static_cast<int>(cand_aas.size()) < n_take && !tail.empty()) {
              std::vector<double> w(tail.size());
              for (size_t k = 0; k < tail.size(); ++k) w[k] = tail[k].first + 0.02;
              std::discrete_distribution<size_t> d(w.begin(), w.end());
              const size_t pick = d(rng);
              cand_aas.push_back(tail[pick].second);
              tail.erase(tail.begin() + static_cast<ptrdiff_t>(pick));
            }
          }

          for (char new_aa : cand_aas) {
            std::string child_seq = parent.seq;
            child_seq[s_idx] = new_aa;

            const int new_idx = aa1_to_idx(new_aa);
            auto cit = round_cache.find(child_seq);
            if (cit != round_cache.end()) {
              const double dloss = std::clamp(cit->second - parent.loss, -20.0, 20.0);
              if (new_idx >= 0) {
                grad_sum[s_idx][static_cast<size_t>(new_idx)] += dloss;
                grad_cnt[s_idx][static_cast<size_t>(new_idx)] += 1;
              }
              continue;
            }

            PoolMember child;
            child.seq = child_seq;
            std::vector<int> mut_res;
            child.sys = apply_seq_to_sys(parent.sys, parent.seq, child_seq, mut_res);
            evaluate_member(child, mut_res, /*full_polish=*/false);

            round_cache[child_seq] = child.loss;
            const double dloss = std::clamp(child.loss - parent.loss, -20.0, 20.0);
            if (new_idx >= 0) {
              grad_sum[s_idx][static_cast<size_t>(new_idx)] += dloss;
              grad_cnt[s_idx][static_cast<size_t>(new_idx)] += 1;
            }
            parent_children.push_back(std::move(child));
          }
        }

        // Advance this parent: keep steepest-descent child (plus a Boltzmann-sampled runner-up
        // when temp > 0 to maintain exploration across basins)
        if (!parent_children.empty()) {
          std::sort(parent_children.begin(), parent_children.end(),
                    [](const PoolMember& a, const PoolMember& b) { return a.loss < b.loss; });
          next_candidates.push_back(parent_children[0]);

          if (opt.temp > 1e-4f && parent_children.size() > 1) {
            const double min_l = parent_children[0].loss;
            std::vector<double> w(parent_children.size(), 0.0);
            for (size_t k = 1; k < parent_children.size(); ++k) {
              const double z = -(parent_children[k].loss - min_l) / static_cast<double>(opt.temp);
              w[k] = std::exp(std::max(z, -40.0));
            }
            const double wsum = std::accumulate(w.begin(), w.end(), 0.0);
            if (wsum > 0.0) {
              std::discrete_distribution<size_t> d(w.begin(), w.end());
              const size_t pick = d(rng);
              if (pick < parent_children.size()) {
                next_candidates.push_back(parent_children[pick]);
              }
            }
          }
        }
      }

      // ======================================================================
      // Pool-Level Entropic Mirror Descent Update on PSSM Logits theta_{i,a}
      // ======================================================================
      for (size_t s_idx = 0; s_idx < sites.size(); ++s_idx) {
        auto& site = sites[s_idx];
        double mean_delta = 0.0;
        int n_obs_aas = 0;
        std::array<double, 20> avg_d{};
        for (char c : site.allowed_aas) {
          const int a = aa1_to_idx(c);
          if (a >= 0 && grad_cnt[s_idx][static_cast<size_t>(a)] > 0) {
            avg_d[static_cast<size_t>(a)] =
                grad_sum[s_idx][static_cast<size_t>(a)] /
                static_cast<double>(grad_cnt[s_idx][static_cast<size_t>(a)]);
            mean_delta += avg_d[static_cast<size_t>(a)];
            ++n_obs_aas;
          }
        }
        if (n_obs_aas == 0) continue;
        mean_delta /= static_cast<double>(n_obs_aas);

        for (char c : site.allowed_aas) {
          const int a = aa1_to_idx(c);
          if (a < 0) continue;
          const size_t au = static_cast<size_t>(a);
          site.logits[au] *= (1.0 - static_cast<double>(opt.decay));
          if (grad_cnt[s_idx][au] > 0) {
            const double centered = avg_d[au] - mean_delta;
            site.logits[au] -= static_cast<double>(opt.eta) * centered;
            site.logits[au] = std::clamp(site.logits[au], -8.0, 8.0);

            const int prev_n = site.eval_count[au];
            const int add_n  = grad_cnt[s_idx][au];
            site.ema_dloss[au] = (prev_n == 0)
                                     ? avg_d[au]
                                     : (0.7 * site.ema_dloss[au] + 0.3 * avg_d[au]);
            site.eval_count[au] = prev_n + add_n;
          }
        }
      }

      // ======================================================================
      // Optional Crossover + PSSM-Sampled Recombination
      // ======================================================================
      if (opt.recombine_every > 0 && (round % opt.recombine_every == 0) && sites.size() >= 2) {
        const int n_recomb = std::max(2, opt.pool_size / 2);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        for (int rc = 0; rc < n_recomb; ++rc) {
          std::string recomb_seq = pool[0].seq;
          if (rc < n_recomb / 2 && pool.size() >= 2) {
            // Uniform crossover between two top pool parents
            std::uniform_int_distribution<size_t> pdist(0, pool.size() - 1);
            const size_t pa = pdist(rng);
            size_t pb = pdist(rng);
            if (pb == pa) pb = (pa + 1) % pool.size();
            for (size_t i = 0; i < sites.size(); ++i) {
              recomb_seq[i] = (u01(rng) < 0.5) ? pool[pa].seq[i] : pool[pb].seq[i];
            }
          } else {
            // Sample a multi-site jump directly from the learned PSSM around pool[0]
            for (size_t i = 0; i < sites.size(); ++i) {
              if (u01(rng) < 0.35) {
                const auto probs = sites[i].probs();
                std::discrete_distribution<size_t> d(probs.begin(), probs.end());
                recomb_seq[i] = sites[i].allowed_aas[d(rng)];
              }
            }
          }

          if (round_cache.count(recomb_seq)) continue;
          PoolMember rec;
          rec.seq = recomb_seq;
          std::vector<int> mut_res;
          rec.sys = apply_seq_to_sys(pool[0].sys, pool[0].seq, recomb_seq, mut_res);
          evaluate_member(rec, mut_res, /*full_polish=*/false);
          round_cache[recomb_seq] = rec.loss;
          next_candidates.push_back(std::move(rec));
        }
      }

      // Select top-P diverse elites & polish newly promoted members on the final round (or every 3 rounds)
      pool = select_diverse_pool(next_candidates, opt.pool_size);
      if (round == opt.rounds || (round % 3 == 0)) {
        for (auto& m : pool) {
          if (!m.polished) {
            evaluate_member(m, {}, /*full_polish=*/true);
          }
        }
        std::sort(pool.begin(), pool.end(),
                  [](const PoolMember& a, const PoolMember& b) { return a.loss < b.loss; });
      }

      log_round(round);
    }

    // Ensure every final pool member is fully polished before writing outputs
    for (auto& m : pool) {
      if (!m.polished) {
        evaluate_member(m, {}, /*full_polish=*/true);
      }
    }
    std::sort(pool.begin(), pool.end(),
              [](const PoolMember& a, const PoolMember& b) { return a.loss < b.loss; });

    // ========================================================================
    // Write Final Outputs: rank_XX.<cif|pdb>, population.faa, pssm.csv
    // ========================================================================
    std::ofstream faa_ofs(fs::path(opt.out_dir) / "population.faa");
    for (size_t i = 0; i < pool.size(); ++i) {
      const auto& m = pool[i];
      char fname[64];
      std::snprintf(fname, sizeof(fname), "rank_%02zu%s", i + 1, out_ext.c_str());
      const fs::path out_struct = fs::path(opt.out_dir) / fname;
      protcad::StructureBuilder::write_pdb(
          out_struct.string(), m.sys, nullptr, nullptr, nullptr, m.eps_local.data());

      faa_ofs << ">rank_" << std::setw(2) << std::setfill('0') << (i + 1)
              << " loss=" << std::fixed << std::setprecision(3) << m.loss
              << " dG_fold=" << m.dg_fold
              << " dG_bind=" << m.dg_bind
              << " clashes=" << m.clashes
              << " muts=" << format_mutations(sites, m.seq) << "\n"
              << full_active_sequence(m.sys, active_chains) << "\n";
    }

    std::ofstream pssm_ofs(fs::path(opt.out_dir) / "pssm.csv");
    pssm_ofs << "site,wt,init_eps,top_aa,top_prob,wt_prob";
    for (int a = 0; a < 20; ++a) pssm_ofs << ",P_" << kAllAA20[a];
    pssm_ofs << "\n";

    for (const auto& site : sites) {
      const auto probs = site.probs();
      std::array<double, 20> p20{};
      p20.fill(0.0);
      char top_aa = site.wt_aa;
      double top_p = -1.0;
      for (size_t k = 0; k < site.allowed_aas.size(); ++k) {
        const int a = aa1_to_idx(site.allowed_aas[k]);
        if (a >= 0) p20[static_cast<size_t>(a)] = probs[k];
        if (probs[k] > top_p) {
          top_p = probs[k];
          top_aa = site.allowed_aas[k];
        }
      }
      const int wt_i = aa1_to_idx(site.wt_aa);
      const double wt_p = (wt_i >= 0) ? p20[static_cast<size_t>(wt_i)] : 0.0;

      pssm_ofs << site.label << "," << site.wt_aa << ","
               << std::fixed << std::setprecision(2) << site.init_eps << ","
               << top_aa << "," << std::setprecision(4) << top_p << "," << wt_p;
      for (int a = 0; a < 20; ++a) {
        pssm_ofs << "," << std::setprecision(4) << p20[static_cast<size_t>(a)];
      }
      pssm_ofs << "\n";
    }

    std::printf("\n=== Final Top %zu Evolved Designs ===\n", pool.size());
    std::printf("  %-8s %10s %10s %10s %8s  %s\n",
                "Rank", "Loss", "dG_fold", "dG_bind", "Clashes", "Mutations");
    std::printf("  ------------------------------------------------------------------------\n");
    for (size_t i = 0; i < pool.size(); ++i) {
      const auto& m = pool[i];
      std::printf("  rank_%02zu  %10.2f %10.2f %10.2f %8d  %s\n",
                  i + 1, m.loss, m.dg_fold, m.dg_bind, m.clashes,
                  format_mutations(sites, m.seq).c_str());
    }
    std::printf("\nTotal evaluations: %zu in %.2f s\n", total_evals, elapsed_s(t_start, Clock::now()));
    std::printf("Outputs written to: %s/\n", opt.out_dir.c_str());
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }
}
