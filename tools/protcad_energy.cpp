#include "protcad/forcefield.hpp"
#include "protcad/gpu_energy.hpp"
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
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::string to_lower(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

void print_usage(const char* prog) {
  std::cerr
      << "Usage: " << prog << " --pdb <file> [options]\n"
      << "\n"
      << "Options:\n"
      << "  --data <dir>              Forcefield data directory (default: auto-detected)\n"
      << "  --pdb, --cif <file>       Input PDB or mmCIF (.pdb/.cif) file (required)\n"
      << "  --out <file>              Write PDB/mmCIF with local dielectric eps_i in B-factor\n"
      << "  --receptor <chains>       Receptor chain IDs, e.g. A or ABCD (optional)\n"
      << "  --ligand <chains>         Ligand chain IDs, e.g. B or E (optional)\n"
      << "  --vdw <lj|soft|softcore>  VDW potential mode (default: lj)\n"
      << "  --bench-batch <B>         Benchmark B parallel evaluations on GPU\n"
      << "  -h, --help                Show this help message\n";
}

protcad::VdwMode parse_vdw_mode(const std::string& raw) {
  const std::string s = to_lower(raw);
  if (s == "lj" || s == "lj_12_6") return protcad::VdwMode::LJ_12_6;
  if (s == "soft" || s == "soft_rep") return protcad::VdwMode::SOFT_REP;
  if (s == "softcore") return protcad::VdwMode::SOFTCORE;
  throw std::invalid_argument("Invalid --vdw mode '" + raw +
                              "' (expected: lj, soft, softcore)");
}

const char* vdw_mode_name(protcad::VdwMode m) {
  switch (m) {
    case protcad::VdwMode::LJ_12_6:  return "lj (LJ_12_6)";
    case protcad::VdwMode::SOFT_REP: return "soft (SOFT_REP)";
    case protcad::VdwMode::SOFTCORE: return "softcore (SOFTCORE)";
  }
  return "unknown";
}

uint64_t parse_chain_mask(const protcad::SystemTopology& sys,
                          const std::string& chains_str,
                          const char* label) {
  uint64_t mask = 0ULL;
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
    mask |= (1ULL << cid);
  }
  if (mask == 0ULL) {
    throw std::runtime_error(std::string(label) + ": no valid chains specified");
  }
  return mask;
}

void print_single_table(const protcad::EnergyBreakdown& e) {
  std::printf("%-16s %14s\n", "Term", "Energy (kcal/mol)");
  std::printf("---------------------------------\n");
  std::printf("%-16s %14.4f\n", "bond",          e.bond);
  std::printf("%-16s %14.4f\n", "angle",         e.angle);
  std::printf("%-16s %14.4f\n", "dihedral",      e.dihedral);
  std::printf("%-16s %14.4f\n", "improper",      e.improper);
  std::printf("%-16s %14.4f\n", "vdw",           e.vdw);
  std::printf("%-16s %14.4f\n", "elec",          e.elec);
  std::printf("%-16s %14.4f\n", "solv_polar",    e.solv_polar);
  std::printf("%-16s %14.4f\n", "solv_nonpolar", e.solv_nonpolar);
  std::printf("%-16s %14.4f\n", "solv_entropy",  e.solv_entropy);
  std::printf("%-16s %14.4f\n", "hbond",         e.hbond);
  std::printf("---------------------------------\n");
  std::printf("%-16s %14.4f\n", "total",         e.total);
  std::printf("%-16s %14d\n",   "clashes",       e.clashes);
}

void print_binding_table(const protcad::BindingEnergyResult& r) {
  std::printf("%-16s %13s %13s %13s %13s\n",
              "Term", "Complex", "Receptor", "Ligand", "Binding (dG)");
  std::printf("------------------------------------------------------------------------\n");
  auto row = [](const char* name, double c, double rec, double lig, double dg) {
    std::printf("%-16s %13.4f %13.4f %13.4f %13.4f\n", name, c, rec, lig, dg);
  };
  row("bond",          r.complex_e.bond,          r.receptor_e.bond,          r.ligand_e.bond,          r.binding.bond);
  row("angle",         r.complex_e.angle,         r.receptor_e.angle,         r.ligand_e.angle,         r.binding.angle);
  row("dihedral",      r.complex_e.dihedral,      r.receptor_e.dihedral,      r.ligand_e.dihedral,      r.binding.dihedral);
  row("improper",      r.complex_e.improper,      r.receptor_e.improper,      r.ligand_e.improper,      r.binding.improper);
  row("vdw",           r.complex_e.vdw,           r.receptor_e.vdw,           r.ligand_e.vdw,           r.binding.vdw);
  row("elec",          r.complex_e.elec,          r.receptor_e.elec,          r.ligand_e.elec,          r.binding.elec);
  row("solv_polar",    r.complex_e.solv_polar,    r.receptor_e.solv_polar,    r.ligand_e.solv_polar,    r.binding.solv_polar);
  row("solv_nonpolar", r.complex_e.solv_nonpolar, r.receptor_e.solv_nonpolar, r.ligand_e.solv_nonpolar, r.binding.solv_nonpolar);
  row("solv_entropy",  r.complex_e.solv_entropy,  r.receptor_e.solv_entropy,  r.ligand_e.solv_entropy,  r.binding.solv_entropy);
  row("hbond",         r.complex_e.hbond,         r.receptor_e.hbond,         r.ligand_e.hbond,         r.binding.hbond);
  std::printf("------------------------------------------------------------------------\n");
  row("total",         r.complex_e.total,         r.receptor_e.total,         r.ligand_e.total,         r.binding.total);
  std::printf("%-16s %13d %13d %13d %13d\n",
              "clashes",
              r.complex_e.clashes, r.receptor_e.clashes, r.ligand_e.clashes, r.binding.clashes);
}

}  // namespace

int main(int argc, char** argv) {
  std::string data_dir;
  std::string pdb_path;
  std::string out_path;
  std::string receptor_str;
  std::string ligand_str;
  std::string vdw_str = "lj";
  int bench_batch = 0;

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
      } else if (arg == "--vdw") {
        vdw_str = need_val("--vdw");
      } else if (arg == "--bench-batch") {
        bench_batch = std::stoi(need_val("--bench-batch"));
        if (bench_batch <= 0) {
          throw std::invalid_argument("--bench-batch must be > 0");
        }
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
      throw std::invalid_argument("Both --receptor and --ligand must be provided together for binding energy.");
    }

    if (data_dir.empty()) {
      data_dir = protcad::ForceField::default_data_dir();
    }

    const protcad::VdwMode vdw_mode = parse_vdw_mode(vdw_str);

    const auto t_load0 = Clock::now();
    const protcad::ForceField ff = protcad::ForceField::load(data_dir);
    const protcad::SystemTopology sys = protcad::StructureBuilder::load_pdb(pdb_path, ff);
    const auto t_load1 = Clock::now();

    std::string chain_list;
    for (const auto& c : sys.chains) {
      if (!chain_list.empty()) chain_list.push_back(',');
      chain_list.push_back(c.chain_char);
    }

    std::printf("ProtCAD Energy Evaluation\n");
    std::printf("  PDB      : %s\n", pdb_path.c_str());
    std::printf("  System   : %d atoms, %d residues, %d chains [%s]\n",
                sys.n_atoms, sys.n_residues, sys.n_chains, chain_list.c_str());
    std::printf("  VDW mode : %s\n", vdw_mode_name(vdw_mode));
    if (has_rec && has_lig) {
      std::printf("  Binding  : receptor=%s  ligand=%s\n",
                  receptor_str.c_str(), ligand_str.c_str());
    }
    std::printf("  Load time: %.2f ms\n\n", elapsed_ms(t_load0, t_load1));

    protcad::EnergyConfig cfg;
    cfg.vdw_mode = vdw_mode;
    cfg.tether_k = 0.0f;
    cfg.frozen_dielectric = 0;

    protcad::GpuEnergyEngine engine;
    engine.upload_topology(sys, std::max(1, bench_batch));

    uint64_t rec_mask = 0ULL;
    uint64_t lig_mask = 0ULL;

    if (has_rec && has_lig) {
      rec_mask = parse_chain_mask(sys, receptor_str, "--receptor");
      lig_mask = parse_chain_mask(sys, ligand_str, "--ligand");
      if ((rec_mask & lig_mask) != 0ULL) {
        throw std::invalid_argument("--receptor and --ligand share one or more chains.");
      }

      const auto t_gpu0 = Clock::now();
      const auto res = engine.evaluate_binding_batch(1, rec_mask, lig_mask, cfg);
      const auto t_gpu1 = Clock::now();

      print_binding_table(res[0]);
      std::printf("\nGPU time (binding: complex + receptor + ligand): %.3f ms\n",
                  elapsed_ms(t_gpu0, t_gpu1));
    } else {
      const auto t_gpu0 = Clock::now();
      const protcad::EnergyBreakdown eb = engine.evaluate(cfg, 0);
      const auto t_gpu1 = Clock::now();

      print_single_table(eb);
      std::printf("\nGPU time: %.3f ms\n", elapsed_ms(t_gpu0, t_gpu1));
    }

    if (!out_path.empty()) {
      if (has_rec && has_lig) {
        // Recompute full-system local dielectric (evaluate_binding_batch ends on ligand-only)
        (void)engine.evaluate(cfg, 0);
      }
      std::vector<float> eps_local;
      engine.download_eps_local(eps_local, 0);
      const std::filesystem::path p(out_path);
      if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
      }
      protcad::StructureBuilder::write_pdb(
          out_path, sys, nullptr, nullptr, nullptr, eps_local.data());
      std::printf("Wrote output: %s (B-factor = local dielectric eps_i)\n", out_path.c_str());
    }

    if (bench_batch > 0) {
      protcad::EnergyConfig bench_cfg = cfg;
      if (has_rec && has_lig) {
        bench_cfg.chain_mask = rec_mask | lig_mask;
      }

      engine.ensure_batch_capacity(bench_batch);
      engine.broadcast_slot0(bench_batch);

      // Warmup launch
      (void)engine.evaluate_batch(bench_batch, bench_cfg);

      int n_iters = 0;
      double total_ms = 0.0;
      double sample_total_e = 0.0;
      constexpr int kMinIters = 3;
      constexpr int kMaxIters = 20;
      constexpr double kTargetMs = 250.0;

      while (n_iters < kMinIters || (n_iters < kMaxIters && total_ms < kTargetMs)) {
        const auto tb0 = Clock::now();
        const auto batch_res = engine.evaluate_batch(bench_batch, bench_cfg);
        const auto tb1 = Clock::now();
        total_ms += elapsed_ms(tb0, tb1);
        sample_total_e = batch_res[0].total;
        ++n_iters;
      }

      const double ms_per_batch = total_ms / static_cast<double>(n_iters);
      const double us_per_conf  = (ms_per_batch * 1000.0) / static_cast<double>(bench_batch);
      const double conf_per_sec = (ms_per_batch > 0.0)
                                      ? (static_cast<double>(bench_batch) * 1000.0 / ms_per_batch)
                                      : 0.0;

      std::printf("\nGPU Batch Benchmark (B=%d, %d iters)\n", bench_batch, n_iters);
      std::printf("  ms/batch : %.3f ms\n", ms_per_batch);
      std::printf("  us/conf  : %.3f us\n", us_per_conf);
      std::printf("  conf/sec : %.1f conf/s\n", conf_per_sec);
      std::printf("  E_total  : %.4f kcal/mol (slot 0 check)\n", sample_total_e);
    }

    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }
}
