#include "protcad/forcefield.hpp"
#include "protcad/gpu_energy.hpp"
#include "protcad/gpu_optimizer.hpp"
#include "protcad/structure.hpp"
#include "protcad/types.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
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
  if (argc > 1 && argv[1] && argv[1][0] != '\0') return argv[1];
  if (const char* env = std::getenv("PROTCAD_DATA_DIR"); env && env[0] != '\0') return env;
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

std::string resolve_file(const std::string& data_dir, const std::string& rel_path) {
  const std::vector<fs::path> candidates = {
      fs::path(rel_path),
      fs::path(data_dir).parent_path() / rel_path,
      fs::path("..") / rel_path,
  };
  for (const auto& p : candidates) {
    if (fs::exists(p)) return p.string();
  }
  return "";
}

EnergyConfig zero_weights_cfg() {
  EnergyConfig cfg;
  cfg.w_bond          = 0.0f;
  cfg.w_angle         = 0.0f;
  cfg.w_dihedral      = 0.0f;
  cfg.w_improper      = 0.0f;
  cfg.w_vdw           = 0.0f;
  cfg.w_elec          = 0.0f;
  cfg.w_solv_polar    = 0.0f;
  cfg.w_solv_nonpolar = 0.0f;
  cfg.w_solv_entropy  = 0.0f;
  cfg.w_hbond         = 0.0f;
  cfg.tether_k        = 0.0f;
  return cfg;
}

// Pick 10 diverse active atoms on 1crn.pdb:
//  - 4 atoms of a strong interior H-bond (donor D, H, acceptor A, acceptor base B)
//  - 1 interior backbone CA
//  - 5 diverse sidechain atoms (charged, aromatic, hydrophobic, polar, disulfide S)
std::vector<int> select_diverse_atoms(const SystemTopology& sys) {
  std::vector<int> chosen;
  auto add_unique = [&](int idx) {
    if (idx < 0 || idx >= sys.n_atoms) return;
    if (std::find(chosen.begin(), chosen.end(), idx) == chosen.end()) {
      chosen.push_back(idx);
    }
  };

  // Find a strong active H-bond well inside [1.55, 2.55] A with strong alignment
  int best_d = -1, best_h = -1, best_a = -1, best_b = -1;
  double best_score = -1.0;
  for (const auto& don : sys.hb_donors) {
    const double dx_dh = sys.x[don.h_idx] - sys.x[don.d_idx];
    const double dy_dh = sys.y[don.h_idx] - sys.y[don.d_idx];
    const double dz_dh = sys.z[don.h_idx] - sys.z[don.d_idx];
    const double r_dh = std::sqrt(dx_dh * dx_dh + dy_dh * dy_dh + dz_dh * dz_dh);
    if (r_dh < 1e-6) continue;
    for (const auto& acc : sys.hb_acceptors) {
      if (don.res_idx == acc.res_idx || acc.b_idx < 0) continue;
      if (don.d_idx == acc.a_idx || don.d_idx == acc.b_idx ||
          don.h_idx == acc.a_idx || don.h_idx == acc.b_idx) continue;
      const double dx_ha = sys.x[acc.a_idx] - sys.x[don.h_idx];
      const double dy_ha = sys.y[acc.a_idx] - sys.y[don.h_idx];
      const double dz_ha = sys.z[acc.a_idx] - sys.z[don.h_idx];
      const double r_ha = std::sqrt(dx_ha * dx_ha + dy_ha * dy_ha + dz_ha * dz_ha);
      if (r_ha < 1.60 || r_ha > 2.45) continue;

      const double cD = (dx_dh * dx_ha + dy_dh * dy_ha + dz_dh * dz_ha) / (r_dh * r_ha);
      if (cD < 0.5) continue;

      const double dx_ab = sys.x[acc.b_idx] - sys.x[acc.a_idx];
      const double dy_ab = sys.y[acc.b_idx] - sys.y[acc.a_idx];
      const double dz_ab = sys.z[acc.b_idx] - sys.z[acc.a_idx];
      const double r_ab = std::sqrt(dx_ab * dx_ab + dy_ab * dy_ab + dz_ab * dz_ab);
      if (r_ab < 1e-6) continue;
      const double pA = (dx_ha * dx_ab + dy_ha * dy_ab + dz_ha * dz_ab) / (r_ha * r_ab);
      if (pA < 0.5) continue;

      const double score = cD * cD * pA * pA / (1.0 + std::fabs(r_ha - 1.92));
      if (score > best_score) {
        best_score = score;
        best_d = don.d_idx;
        best_h = don.h_idx;
        best_a = acc.a_idx;
        best_b = acc.b_idx;
      }
    }
  }
  add_unique(best_d);
  add_unique(best_h);
  add_unique(best_a);
  add_unique(best_b);

  auto find_first_atom = [&](const std::string& resname, const std::string& aname) -> int {
    for (int r = 1; r + 1 < sys.n_residues; ++r) {
      if (!resname.empty() && sys.residues[r].res_name != resname) continue;
      const auto& ri = sys.residues[r];
      for (int a = ri.atom_start; a < ri.atom_start + ri.atom_count; ++a) {
        if (sys.atom_name[a] == aname) return a;
      }
    }
    return -1;
  };

  add_unique(find_first_atom("ILE", "CA"));   // interior backbone CA
  add_unique(find_first_atom("ARG", "CZ"));   // charged guanidinium planar carbon (improper + elec)
  add_unique(find_first_atom("TYR", "CE1"));  // aromatic ring carbon (improper + vdw)
  add_unique(find_first_atom("LEU", "CG"));   // hydrophobic branched sidechain
  add_unique(find_first_atom("GLU", "CD"));   // negatively charged carboxylate (improper + elec)
  add_unique(find_first_atom("CYX", "SG"));   // disulfide sulfur

  // Fallback fill if any were missing
  for (int i = 0; i < sys.n_atoms && static_cast<int>(chosen.size()) < 10; i += 37) {
    add_unique(i);
  }
  if (chosen.size() > 10) chosen.resize(10);
  return chosen;
}

// ============================================================================
// 1. Finite-difference gradient verification for all 10 energy terms
// ============================================================================

struct FdCheckSpec {
  std::string name;
  EnergyConfig cfg;
  float h_step;
  bool displace_for_tether;
  double max_rel_l2;
  double max_abs_tol;
};

void test_finite_difference_gradients(const SystemTopology& sys, TestRunner& tr) {
  std::cout << "\n=== [1] Finite-Difference Gradient Verification (1crn.pdb, 10 diverse atoms) ===\n";

  const std::vector<int> atoms = select_diverse_atoms(sys);
  std::cout << "  Selected atoms: ";
  for (size_t k = 0; k < atoms.size(); ++k) {
    const int a = atoms[k];
    const auto& r = sys.residues[sys.res_idx[a]];
    if (k > 0) std::cout << ", ";
    std::cout << r.res_name << r.pdb_resseq << ":" << sys.atom_name[a] << "(" << a << ")";
  }
  std::cout << "\n\n";

  GpuEnergyEngine engine;
  engine.upload_topology(sys, 1);

  // Initial full pass to populate d_eps_local and d_free_frac for frozen_dielectric=1 tests
  EnergyConfig full_cfg;
  full_cfg.frozen_dielectric = 0;
  engine.evaluate(full_cfg, 0);

  std::vector<FdCheckSpec> specs;
  {
    EnergyConfig c = zero_weights_cfg();
    c.w_bond = 1.0f;
    c.frozen_dielectric = 1;
    specs.push_back({"bond", c, 1.0e-3f, false, 1.5e-2, 0.25});
  }
  {
    EnergyConfig c = zero_weights_cfg();
    c.w_angle = 1.0f;
    c.frozen_dielectric = 1;
    specs.push_back({"angle", c, 1.0e-3f, false, 1.5e-2, 0.25});
  }
  {
    EnergyConfig c = zero_weights_cfg();
    c.w_dihedral = 1.0f;
    c.frozen_dielectric = 1;
    specs.push_back({"dihedral", c, 1.5e-3f, false, 1.5e-2, 0.10});
  }
  {
    EnergyConfig c = zero_weights_cfg();
    c.w_improper = 1.0f;
    c.frozen_dielectric = 1;
    specs.push_back({"improper", c, 1.5e-3f, false, 1.5e-2, 0.10});
  }
  {
    EnergyConfig c = zero_weights_cfg();
    c.w_vdw = 1.0f;
    c.vdw_mode = VdwMode::LJ_12_6;
    c.frozen_dielectric = 1;
    specs.push_back({"vdw (LJ_12_6)", c, 1.5e-3f, false, 1.5e-2, 0.15});
  }
  {
    EnergyConfig c = zero_weights_cfg();
    c.w_vdw = 1.0f;
    c.vdw_mode = VdwMode::SOFT_REP;
    c.soft_rep_alpha = 0.92f;  // triggers linearized repulsive branch on 1crn.pdb close contacts
    c.frozen_dielectric = 1;
    specs.push_back({"vdw (SOFT_REP)", c, 1.5e-3f, false, 1.5e-2, 0.15});
  }
  {
    EnergyConfig c = zero_weights_cfg();
    c.w_vdw = 1.0f;
    c.vdw_mode = VdwMode::SOFTCORE;
    c.softcore_delta = 0.05f;
    c.frozen_dielectric = 1;
    specs.push_back({"vdw (SOFTCORE)", c, 1.5e-3f, false, 1.5e-2, 0.15});
  }
  {
    EnergyConfig c = zero_weights_cfg();
    c.w_elec = 1.0f;
    c.frozen_dielectric = 1;
    specs.push_back({"elec (frozen_eps)", c, 2.0e-3f, false, 1.5e-2, 0.10});
  }
  {
    EnergyConfig c = zero_weights_cfg();
    c.w_hbond = 1.0f;
    c.frozen_dielectric = 1;
    c.hbond_burial_weight = 0.0f;
    specs.push_back({"hbond (burial=0)", c, 1.5e-3f, false, 1.5e-2, 0.10});
  }
  {
    EnergyConfig c = zero_weights_cfg();
    c.tether_k = 5.0f;
    c.tether_backbone_only = 1;
    c.frozen_dielectric = 1;
    specs.push_back({"tether (k=5.0)", c, 2.0e-3f, true, 1.0e-2, 0.05});
  }

  std::cout << "  " << std::left << std::setw(20) << "Term"
            << std::right << std::setw(11) << "||F_ana||"
            << std::setw(11) << "||F_fd||"
            << std::setw(12) << "CosSim"
            << std::setw(12) << "MaxAbsErr"
            << std::setw(12) << "RelL2Err"
            << "   Status\n";
  std::cout << "  " << std::string(85, '-') << "\n";

  struct FdOutcome {
    std::string name;
    bool ok;
    std::string detail;
  };
  std::vector<FdOutcome> outcomes;

  for (const auto& sp : specs) {
    std::vector<float> hx = sys.x;
    std::vector<float> hy = sys.y;
    std::vector<float> hz = sys.z;
    if (sp.displace_for_tether) {
      for (int i = 0; i < sys.n_atoms; ++i) {
        hx[i] += 0.15f * std::sin(0.17f * static_cast<float>(i + 1));
        hy[i] -= 0.12f * std::cos(0.23f * static_cast<float>(i + 1));
        hz[i] += 0.18f * std::sin(0.31f * static_cast<float>(i + 1));
      }
    }

    // Analytical forces
    engine.upload_coords(hx.data(), hy.data(), hz.data(), 0, false);
    engine.launch_energy(1, sp.cfg, true);
    auto e0_vec = engine.fetch_energies(1);
    std::vector<float> fx, fy, fz;
    engine.download_forces(fx, fy, fz, 0);

    // Central finite differences on the 10 selected atoms (30 components)
    double dot_af = 0.0;
    double norm_a2 = 0.0;
    double norm_f2 = 0.0;
    double diff2 = 0.0;
    double max_abs = 0.0;

    std::vector<float> px = hx;
    std::vector<float> py = hy;
    std::vector<float> pz = hz;

    for (int a : atoms) {
      const float fa[3] = {fx[a], fy[a], fz[a]};
      float* coords[3] = {px.data(), py.data(), pz.data()};
      const float orig[3] = {hx[a], hy[a], hz[a]};

      for (int axis = 0; axis < 3; ++axis) {
        const float r_plus  = orig[axis] + sp.h_step;
        const float r_minus = orig[axis] - sp.h_step;
        const double denom  = static_cast<double>(r_plus) - static_cast<double>(r_minus);

        coords[axis][a] = r_plus;
        engine.upload_coords(px.data(), py.data(), pz.data(), 0, false);
        const double e_plus = engine.evaluate(sp.cfg, 0).total;

        coords[axis][a] = r_minus;
        engine.upload_coords(px.data(), py.data(), pz.data(), 0, false);
        const double e_minus = engine.evaluate(sp.cfg, 0).total;

        coords[axis][a] = orig[axis];

        const double f_fd  = -(e_plus - e_minus) / denom;
        const double f_ana = static_cast<double>(fa[axis]);
        const double err   = std::fabs(f_ana - f_fd);

        dot_af  += f_ana * f_fd;
        norm_a2 += f_ana * f_ana;
        norm_f2 += f_fd * f_fd;
        diff2   += err * err;
        if (err > max_abs) max_abs = err;
      }
    }

    const double norm_a = std::sqrt(norm_a2);
    const double norm_f = std::sqrt(norm_f2);
    const double cos_sim = (norm_a > 1e-12 && norm_f > 1e-12) ? (dot_af / (norm_a * norm_f)) : 0.0;
    const double rel_l2  = (norm_f > 1e-12) ? (std::sqrt(diff2) / norm_f) : std::sqrt(diff2);

    const bool ok = std::isfinite(e0_vec[0].total) && norm_f > 1e-3 &&
                    cos_sim > 0.999 && rel_l2 < sp.max_rel_l2 &&
                    max_abs < std::max(sp.max_abs_tol, 0.02 * norm_f);

    std::cout << "  " << std::left << std::setw(20) << sp.name
              << std::right << std::fixed << std::setprecision(3)
              << std::setw(11) << norm_a
              << std::setw(11) << norm_f
              << std::setprecision(6) << std::setw(12) << cos_sim
              << std::scientific << std::setprecision(2)
              << std::setw(12) << max_abs
              << std::setw(12) << rel_l2
              << "   " << (ok ? "PASS" : "FAIL") << "\n";

    std::ostringstream det;
    det << "cos=" << std::fixed << std::setprecision(6) << cos_sim
        << ", relL2=" << std::scientific << std::setprecision(2) << rel_l2
        << ", maxAbs=" << max_abs;
    outcomes.push_back({sp.name, ok, det.str()});
  }

  std::cout << "\n";
  for (const auto& o : outcomes) {
    tr.check(o.ok, "FD gradient check: " + o.name, o.detail);
  }
}

// ============================================================================
// 2. ProtCAD parity printout on 1crn.pdb
// ============================================================================

void test_continuum_lens_breakdown(const SystemTopology& sys, TestRunner& tr) {
  std::cout << "\n=== [2] ProtCAD 4.0 Continuum-Lens Energy Breakdown (1crn.pdb) ===\n";

  GpuEnergyEngine engine;
  engine.upload_topology(sys, 1);

  EnergyConfig cfg;
  cfg.frozen_dielectric = 0;
  const EnergyBreakdown e = engine.evaluate(cfg, 0);

  auto row = [](const char* label, double val) {
    std::cout << "  " << std::left << std::setw(18) << label
              << std::right << std::fixed << std::setprecision(2) << std::setw(12) << val << "\n";
  };

  std::cout << "  " << std::left << std::setw(18) << "Term"
            << std::right << std::setw(12) << "kcal/mol" << "\n";
  std::cout << "  " << std::string(32, '-') << "\n";
  row("bond",          e.bond);
  row("angle",         e.angle);
  row("dihedral",      e.dihedral);
  row("improper",      e.improper);
  row("vdw",           e.vdw);
  row("  vdw_atr",     e.vdw_atr);
  row("  vdw_rep",     e.vdw_rep);
  row("elec",          e.elec);
  row("solv_polar",    e.solv_polar);
  row("solv_nonpolar", e.solv_nonpolar);
  row("solv_entropy",  e.solv_entropy);
  row("hbond",         e.hbond);
  row("tether",        e.tether);
  std::cout << "  " << std::string(32, '-') << "\n";
  row("TOTAL",         e.total);
  std::cout << "  " << std::left << std::setw(18) << "clashes"
            << std::right << std::setw(12) << e.clashes << "\n";

  const bool finite_ok =
      std::isfinite(e.bond) && std::isfinite(e.angle) && std::isfinite(e.dihedral) &&
      std::isfinite(e.improper) && std::isfinite(e.vdw) && std::isfinite(e.elec) &&
      std::isfinite(e.solv_polar) && std::isfinite(e.solv_nonpolar) &&
      std::isfinite(e.solv_entropy) && std::isfinite(e.hbond) && std::isfinite(e.total);
  tr.check(finite_ok, "All 1CRN energy terms finite");

  std::vector<float> eps_local;
  engine.download_eps_local(eps_local, 0);
  float min_eps = 1e9f, max_eps = -1e9f;
  bool eps_valid = (static_cast<int>(eps_local.size()) == sys.n_atoms);
  for (float v : eps_local) {
    if (!std::isfinite(v) || v < cfg.eps_in - 1e-3f || v > cfg.eps_water + 1e-3f) {
      eps_valid = false;
      break;
    }
    min_eps = std::min(min_eps, v);
    max_eps = std::max(max_eps, v);
  }
  std::ostringstream eps_info;
  eps_info << std::fixed << std::setprecision(2) << "range=[" << min_eps << ", " << max_eps << "]";
  tr.check(eps_valid && min_eps < 20.0f && max_eps > 60.0f,
           "Per-atom local dielectric eps_i in [eps_in, eps_water] (buried < 20, exposed > 60)",
           eps_info.str());

  const bool signs_ok = (e.vdw < 0.0) && (e.vdw_atr < 0.0) && (e.vdw_rep >= 0.0) &&
                        (std::fabs((e.vdw_atr + e.vdw_rep) - e.vdw) < 1e-6) &&
                        (e.elec < 0.0) && (e.solv_polar < 0.0) &&
                        (e.solv_nonpolar < 0.0) && (e.solv_entropy > 0.0) && (e.hbond < 0.0);
  tr.check(signs_ok, "1CRN physical signs & exact split VDW (vdw = vdw_atr + vdw_rep)");
}

// ============================================================================
// 3. Batch invariance (B=1 vs B=64) & GPU throughput benchmark (B=1, 32, 128)
// ============================================================================

void test_batch_invariance_and_bench(const SystemTopology& sys, TestRunner& tr) {
  std::cout << "\n=== [3] Batch Invariance (B=1 vs B=64) & GPU Throughput (1crn.pdb) ===\n";

  GpuEnergyEngine engine;
  engine.upload_topology(sys, 128);

  EnergyConfig cfg;
  cfg.frozen_dielectric = 0;

  const EnergyBreakdown e1 = engine.evaluate(cfg, 0);
  engine.broadcast_slot0(64);
  const auto e64 = engine.evaluate_batch(64, cfg);

  double max_term_diff = 0.0;
  bool clashes_match = true;
  for (int b = 0; b < 64; ++b) {
    const auto& eb = e64[b];
    const double diffs[12] = {
        std::fabs(eb.bond - e1.bond),
        std::fabs(eb.angle - e1.angle),
        std::fabs(eb.dihedral - e1.dihedral),
        std::fabs(eb.improper - e1.improper),
        std::fabs(eb.vdw - e1.vdw),
        std::fabs(eb.elec - e1.elec),
        std::fabs(eb.solv_polar - e1.solv_polar),
        std::fabs(eb.solv_nonpolar - e1.solv_nonpolar),
        std::fabs(eb.solv_entropy - e1.solv_entropy),
        std::fabs(eb.hbond - e1.hbond),
        std::fabs(eb.tether - e1.tether),
        std::fabs(eb.total - e1.total),
    };
    for (double d : diffs) max_term_diff = std::max(max_term_diff, d);
    if (eb.clashes != e1.clashes) clashes_match = false;
  }

  std::ostringstream inv_info;
  inv_info << "max_diff=" << std::scientific << std::setprecision(2) << max_term_diff
           << " kcal/mol, clashes_match=" << (clashes_match ? "true" : "false");
  tr.check(max_term_diff < 1e-3 && clashes_match,
           "Batch invariance: B=64 matches B=1 across all 11 terms (< 1e-3 kcal/mol)",
           inv_info.str());

  // Throughput benchmark for B = 1, 32, 128
  std::cout << "\n  GPU Throughput Benchmark (1crn.pdb, " << sys.n_atoms << " atoms, full physics):\n";
  std::cout << "  " << std::left << std::setw(10) << "Batch B"
            << std::right << std::setw(14) << "ms / batch"
            << std::setw(16) << "us / conf"
            << std::setw(16) << "confs / sec\n";
  std::cout << "  " << std::string(56, '-') << "\n";

  const std::array<int, 3> batches = {1, 32, 128};
  for (int B : batches) {
    engine.broadcast_slot0(B);
    // Warmup
    for (int w = 0; w < 3; ++w) {
      engine.launch_energy(B, cfg, false);
    }
    engine.synchronize();

    const int n_iters = (B <= 32) ? 30 : 15;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < n_iters; ++it) {
      engine.launch_energy(B, cfg, false);
    }
    engine.synchronize();
    const auto t1 = std::chrono::steady_clock::now();

    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_per_batch = total_ms / static_cast<double>(n_iters);
    const double us_per_conf  = (ms_per_batch * 1000.0) / static_cast<double>(B);
    const double confs_per_s  = 1e6 / us_per_conf;

    std::cout << "  " << std::left << std::setw(10) << B
              << std::right << std::fixed << std::setprecision(3)
              << std::setw(14) << ms_per_batch
              << std::setprecision(2) << std::setw(16) << us_per_conf
              << std::setprecision(0) << std::setw(16) << confs_per_s << "\n";
  }
}

// ============================================================================
// 4. Optimizer verification on a clashed buried TRP mutant of 1crn.pdb
// ============================================================================

void test_optimizers(const SystemTopology& wt, const ForceField& ff, TestRunner& tr) {
  std::cout << "\n=== [4] GpuOptimizer Verification (buried TRP mutant on 1crn.pdb) ===\n";

  // Pick a buried hydrophobic-core residue (ALA 24 -> idx 23, or ALA 27 -> idx 26, or VAL 15 -> idx 14)
  // that creates significant steric clashes when mutated to TRP.
  const std::array<int, 4> candidates = {23, 26, 14, 8};
  int mut_res = 23;
  SystemTopology mut_sys;
  EnergyBreakdown init_e;

  EnergyConfig base_cfg;
  base_cfg.frozen_dielectric = 0;

  for (int cand : candidates) {
    SystemTopology tmp = StructureBuilder::mutate(wt, ff, {{cand, 'W'}});
    GpuEnergyEngine eng;
    eng.upload_topology(tmp, 1);
    const EnergyBreakdown e = eng.evaluate(base_cfg, 0);
    if (e.clashes > init_e.clashes || mut_sys.n_atoms == 0) {
      mut_res = cand;
      mut_sys = std::move(tmp);
      init_e = e;
    }
  }

  std::cout << "  Mutated buried residue idx=" << mut_res
            << " (" << wt.residues[mut_res].res_name << wt.residues[mut_res].pdb_resseq
            << " -> TRP): E_init=" << std::fixed << std::setprecision(2) << init_e.total
            << " kcal/mol, clashes=" << init_e.clashes << "\n";
  tr.check(init_e.clashes > 0, "Buried TRP mutation creates steric clashes",
           "clashes=" + std::to_string(init_e.clashes));

  const std::vector<int> pack_res =
      StructureBuilder::find_neighbor_residues(mut_sys, {mut_res}, 6.0f);

  // Collect chi rot_groups belonging to pack_res for torsion minimization
  std::vector<int> active_rot_groups;
  for (int r : pack_res) {
    const auto& ri = mut_sys.residues[r];
    for (int g = ri.rot_group_start; g < ri.rot_group_start + ri.rot_group_count; ++g) {
      if (mut_sys.rot_groups[g].chi_idx >= 0) {
        active_rot_groups.push_back(g);
      }
    }
  }

  // (a) pack_rotamers
  {
    GpuEnergyEngine eng;
    eng.upload_topology(mut_sys, 64);
    PackConfig pcfg;
    pcfg.n_sweeps = 2;
    pcfg.expand_subrotamers = true;
    const OptimizeSummary s =
        GpuOptimizer::pack_rotamers(eng, mut_sys, ff, pack_res, base_cfg, pcfg);
    std::ostringstream info;
    info << std::fixed << std::setprecision(2)
         << "E: " << s.initial_energy.total << " -> " << s.final_energy.total
         << ", clashes: " << s.initial_energy.clashes << " -> " << s.final_energy.clashes
         << " (" << s.elapsed_ms << " ms)";
    tr.check(s.final_energy.total < s.initial_energy.total &&
                 s.final_energy.clashes < s.initial_energy.clashes,
             "pack_rotamers strictly decreases energy and drops clashes", info.str());
  }

  // (b) minimize_torsion
  {
    GpuEnergyEngine eng;
    eng.upload_topology(mut_sys, 1);
    TorsionMinConfig tcfg;
    tcfg.max_steps = 60;
    const OptimizeSummary s =
        GpuOptimizer::minimize_torsion(eng, mut_sys, active_rot_groups, base_cfg, tcfg);
    std::ostringstream info;
    info << std::fixed << std::setprecision(2)
         << "E: " << s.initial_energy.total << " -> " << s.final_energy.total
         << ", clashes: " << s.initial_energy.clashes << " -> " << s.final_energy.clashes
         << ", steps=" << s.steps_taken << " (" << s.elapsed_ms << " ms)";
    tr.check(s.final_energy.total < s.initial_energy.total,
             "minimize_torsion strictly decreases energy", info.str());
  }

  // (c) minimize_fire
  {
    GpuEnergyEngine eng;
    eng.upload_topology(mut_sys, 1);
    FireConfig fcfg;
    fcfg.max_steps = 150;
    fcfg.backbone_tether_k = 5.0f;
    fcfg.use_soft_rep = false;
    const auto summaries = GpuOptimizer::minimize_fire(eng, 1, base_cfg, fcfg);
    const auto& s = summaries[0];
    std::ostringstream info;
    info << std::fixed << std::setprecision(2)
         << "E: " << s.initial_energy.total << " -> " << s.final_energy.total
         << ", clashes: " << s.initial_energy.clashes << " -> " << s.final_energy.clashes
         << ", steps=" << s.steps_taken << " (" << s.elapsed_ms << " ms)";
    tr.check(s.final_energy.total < s.initial_energy.total &&
                 s.final_energy.clashes < s.initial_energy.clashes,
             "minimize_fire strictly decreases energy and drops clashes", info.str());
  }

  // (d) relax_complex
  {
    GpuEnergyEngine eng;
    eng.upload_topology(mut_sys, 64);
    PackConfig pcfg;
    pcfg.n_sweeps = 2;
    FireConfig fcfg;
    fcfg.max_steps = 150;
    fcfg.backbone_tether_k = 5.0f;
    const OptimizeSummary s =
        GpuOptimizer::relax_complex(eng, mut_sys, ff, pack_res, base_cfg, pcfg, fcfg);
    std::ostringstream info;
    info << std::fixed << std::setprecision(2)
         << "E: " << s.initial_energy.total << " -> " << s.final_energy.total
         << ", clashes: " << s.initial_energy.clashes << " -> " << s.final_energy.clashes
         << " (" << s.elapsed_ms << " ms)";
    tr.check(s.final_energy.total < s.initial_energy.total &&
                 s.final_energy.clashes < s.initial_energy.clashes,
             "relax_complex strictly decreases energy and drops clashes", info.str());
  }
}

// ============================================================================
// 5. Full Exact Analytical Continuum-Lens Gradient & AtomicParamSet Verification
// ============================================================================

void test_continuum_lens_fd_and_param_sets(const SystemTopology& crn,
                                           const ForceField& ff,
                                           TestRunner& tr) {
  std::cout << "\n=== [5] Exact Continuum-Lens Solvation+Dielectric Gradient & AtomicParamSets ===\n";

  const std::vector<int> atoms = select_diverse_atoms(crn);
  GpuEnergyEngine eng;
  eng.upload_topology(crn, 1);

  EnergyConfig cfg = zero_weights_cfg();
  cfg.w_vdw             = 1.0f;
  cfg.w_vdw_atr         = 0.85f;
  cfg.w_vdw_rep         = 1.15f;
  cfg.w_elec            = 1.0f;
  cfg.w_solv_polar      = 1.0f;
  cfg.w_solv_nonpolar   = 1.0f;
  cfg.w_solv_entropy    = 1.0f;
  cfg.eps_in            = 4.0f;
  cfg.salt_kappa        = 0.127f;
  cfg.cavity_lambda     = 0.15f;
  cfg.np_scale          = 0.20f;
  cfg.apolar_q0         = 0.25f;
  cfg.frozen_dielectric = 0;

  eng.upload_coords(crn.x.data(), crn.y.data(), crn.z.data(), 0, false);
  eng.launch_energy(1, cfg, true);
  const EnergyBreakdown e0 = eng.fetch_energies(1)[0];
  std::vector<float> fx, fy, fz;
  eng.download_forces(fx, fy, fz, 0);

  double dot_af = 0.0, norm_a2 = 0.0, norm_f2 = 0.0, diff2 = 0.0, max_abs = 0.0;
  std::vector<float> px = crn.x, py = crn.y, pz = crn.z;
  const float h_step = 1.5e-3f;

  for (int a : atoms) {
    const float fa[3] = {fx[a], fy[a], fz[a]};
    float* coords[3] = {px.data(), py.data(), pz.data()};
    const float orig[3] = {crn.x[a], crn.y[a], crn.z[a]};
    for (int axis = 0; axis < 3; ++axis) {
      const float rp = orig[axis] + h_step;
      const float rm = orig[axis] - h_step;
      const double denom = static_cast<double>(rp) - static_cast<double>(rm);
      coords[axis][a] = rp;
      eng.upload_coords(px.data(), py.data(), pz.data(), 0, false);
      const double ep = eng.evaluate(cfg, 0).total;
      coords[axis][a] = rm;
      eng.upload_coords(px.data(), py.data(), pz.data(), 0, false);
      const double em = eng.evaluate(cfg, 0).total;
      coords[axis][a] = orig[axis];

      const double f_fd  = -(ep - em) / denom;
      const double f_ana = static_cast<double>(fa[axis]);
      const double err   = std::fabs(f_ana - f_fd);
      dot_af  += f_ana * f_fd;
      norm_a2 += f_ana * f_ana;
      norm_f2 += f_fd * f_fd;
      diff2   += err * err;
      if (err > max_abs) max_abs = err;
    }
  }

  const double norm_a = std::sqrt(norm_a2);
  const double norm_f = std::sqrt(norm_f2);
  const double cos_sim = (norm_a > 1e-12 && norm_f > 1e-12) ? (dot_af / (norm_a * norm_f)) : 1.0;
  const double rel_l2  = (norm_f > 1e-12) ? (std::sqrt(diff2) / norm_f) : std::sqrt(diff2);

  std::ostringstream det;
  det << std::fixed << std::setprecision(6) << "cos=" << cos_sim
      << ", relL2=" << std::scientific << std::setprecision(2) << rel_l2
      << ", maxAbs=" << max_abs << ", ||F_ana||=" << std::fixed << std::setprecision(3) << norm_a;
  tr.check(std::isfinite(e0.total) && cos_sim > 0.9999 && rel_l2 < 5e-3,
           "FD gradient check: ProtCAD 4.0 Continuum-Lens (exact lens + cavity-local-dielectric)",
           det.str());

  // Restore exact unperturbed 1CRN coordinates before evaluating the 5 AtomicParamSets
  eng.upload_coords(crn.x.data(), crn.y.data(), crn.z.data(), 0, false);

  // Multi-parameter-set matrix on 1crn.pdb (update_atomic_params parity vs fresh upload)
  const std::array<AtomicParamSet, 5> param_sets = {
      AtomicParamSet::AMBER_FF14SB,
      AtomicParamSet::AMBER_MDEC_075,
      AtomicParamSet::CHARMM36M,
      AtomicParamSet::OPLS_AA,
      AtomicParamSet::AMBER_BONDI,
  };
  SystemTopology work = crn;
  std::vector<EnergyBreakdown> by_ps;
  EnergyConfig eval_cfg;
  eval_cfg.w_rot_entropy = 1.0f;
  eval_cfg.frozen_dielectric = 0;

  bool all_ok = true;
  for (AtomicParamSet ps : param_sets) {
    ff.apply_atomic_param_set(work, ps);
    eng.update_atomic_params(work);
    const EnergyBreakdown eb = eng.evaluate(eval_cfg, 0);
    by_ps.push_back(eb);
    if (!std::isfinite(eb.total) || std::fabs((eb.vdw_atr + eb.vdw_rep) - eb.vdw) > 1e-5 ||
        eb.rot_entropy <= 0.0) {
      all_ok = false;
    }
  }
  tr.check(all_ok, "All 5 AtomicParamSets finite with consistent split VDW & rot_entropy on 1CRN");

  int distinct_pairs = 0;
  for (size_t i = 0; i < by_ps.size(); ++i) {
    for (size_t j = i + 1; j < by_ps.size(); ++j) {
      const double d = std::fabs(by_ps[i].vdw_atr - by_ps[j].vdw_atr) +
                       std::fabs(by_ps[i].vdw_rep - by_ps[j].vdw_rep) +
                       std::fabs(by_ps[i].elec - by_ps[j].elec);
      if (d > 1.0) ++distinct_pairs;
    }
  }
  GpuEnergyEngine fresh_eng;
  fresh_eng.upload_topology(work, 1);
  const EnergyBreakdown e_fresh = fresh_eng.evaluate(eval_cfg, 0);
  const double upd_err = std::fabs(e_fresh.total - by_ps.back().total);
  tr.check(distinct_pairs == 10 && upd_err < 1e-6,
           "update_atomic_params matches fresh upload & differentiates all 5 AtomicParamSets",
           "distinct=" + std::to_string(distinct_pairs) + "/10");
}

}  // namespace

int main(int argc, char** argv) {
  TestRunner tr;

  try {
    const std::string gpu_desc = GpuEnergyEngine::device_name();

    const std::string data_dir = resolve_data_dir(argc, argv);
    const std::string crn_pdb  = (argc > 2 && argv[2] && argv[2][0] != '\0')
                                     ? std::string(argv[2])
                                     : resolve_file(data_dir, "tests/data/1crn.pdb");
    if (crn_pdb.empty()) {
      throw std::runtime_error("Cannot locate tests/data/1crn.pdb");
    }

    std::cout << "protcad test_gpu_physics\n";
    std::cout << "  GPU:      " << gpu_desc << "\n";
    std::cout << "  data_dir: " << data_dir << "\n";
    std::cout << "  crn_pdb:  " << crn_pdb << "\n";

    ForceField ff = ForceField::load(data_dir);
    SystemTopology crn = StructureBuilder::load_pdb(crn_pdb, ff);

    test_finite_difference_gradients(crn, tr);
    test_continuum_lens_breakdown(crn, tr);
    test_batch_invariance_and_bench(crn, tr);
    test_optimizers(crn, ff, tr);
    test_continuum_lens_fd_and_param_sets(crn, ff, tr);
  } catch (const std::exception& ex) {
    std::cerr << "\n[FATAL EXCEPTION] " << ex.what() << "\n";
    return 1;
  }

  std::cout << "\n========================================\n";
  std::cout << "test_gpu_physics summary: " << tr.passed << " passed, " << tr.failed << " failed\n";
  std::cout << "========================================\n";
  return (tr.failed == 0) ? 0 : 1;
}
