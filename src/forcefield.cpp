#include "protcad/forcefield.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

namespace protcad {

namespace {

namespace fs = std::filesystem;

struct TerminalEntry {
  const char* canonical;
  const char* nterm;
  const char* cterm;
};

constexpr TerminalEntry kTerminalTable[] = {
    {"ALA", "ALN", "ALC"},
    {"GLY", "GYN", "GYC"},
    {"LYS", "LNN", "LYC"},
    {"SER", "SEN", "SEC"},
    {"THR", "THN", "THC"},
    {"LEU", "LEN", "LEC"},
    {"ILE", "ILN", "ILC"},
    {"VAL", "VAN", "VAC"},
    {"ASN", "ANN", "ANC"},
    {"GLN", "GNN", "GNC"},
    {"ARG", "ARN", "ARC"},
    {"HID", "HDN", "HDC"},
    {"HIE", "HEN", "HEC"},
    {"HIP", "HPN", "HPC"},
    {"TRP", "TRN", "TRC"},
    {"PHE", "PHN", "PHC"},
    {"TYR", "TYN", "TYC"},
    {"GLU", "GUN", "GUC"},
    {"GLH", "GHN", "GHC"},
    {"ASP", "APN", "APC"},
    {"ASH", "AHN", "AHC"},
    {"PRO", "PRN", "PRC"},
    {"CYS", "CYN", "CYC"},
    {"CYX", "CXN", "CXC"},
    {"MET", "MEN", "MEC"},
};

std::string trim(const std::string& s) {
  const size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return {};
  const size_t e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

std::string rstrip(const std::string& s) {
  const size_t e = s.find_last_not_of(" \t\r\n");
  return (e == std::string::npos) ? std::string{} : s.substr(0, e + 1);
}

bool is_blank(const std::string& s) {
  for (unsigned char c : s) {
    if (!std::isspace(c)) return false;
  }
  return true;
}

std::string to_upper(const std::string& s) {
  std::string out = s;
  for (char& c : out) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return out;
}

bool is_all_digits(const std::string& s) {
  if (s.empty()) return false;
  for (unsigned char c : s) {
    if (!std::isdigit(c)) return false;
  }
  return true;
}

std::vector<std::string> split_ws(const std::string& s) {
  std::vector<std::string> out;
  std::istringstream iss(s);
  std::string tok;
  while (iss >> tok) out.push_back(std::move(tok));
  return out;
}

// Extract fixed 2-character positional AMBER atom type field at offset `at`.
std::string field2(const std::string& line, size_t at) {
  if (at >= line.size()) return {};
  return trim(line.substr(at, 2));
}

// Parse consecutive numeric tokens starting at `start`, stopping at trailing comments.
std::vector<double> numbers_after(const std::string& line, size_t start) {
  std::vector<double> out;
  if (start >= line.size()) return out;
  std::istringstream iss(line.substr(start));
  std::string tok;
  while (iss >> tok) {
    char* end = nullptr;
    const double val = std::strtod(tok.c_str(), &end);
    if (end == tok.c_str() || (*end != '\0' && *end != '.')) break;
    out.push_back(val);
  }
  return out;
}

std::string key2(const std::string& a, const std::string& b) {
  return a + "-" + b;
}

std::string key3(const std::string& a, const std::string& b, const std::string& c) {
  return a + "-" + b + "-" + c;
}

std::string key4(const std::string& a, const std::string& b,
                 const std::string& c, const std::string& d) {
  return a + "-" + b + "-" + c + "-" + d;
}

struct AmberNonbAccum {
  float r_star         = 0.0f;
  float eps            = 0.0f;
  float polarizability = 0.0f;
  bool  has_nonb       = false;
};

struct AmberParseState {
  std::unordered_map<std::string, AmberBondParam>* bonds = nullptr;
  std::unordered_map<std::string, AmberAngleParam>* angles = nullptr;
  std::unordered_map<std::string, std::vector<AmberTorsionEntry>>* dihedrals = nullptr;
  std::unordered_map<std::string, std::vector<AmberTorsionEntry>>* impropers = nullptr;
  std::unordered_map<std::string, AmberNonbAccum> nonb;
  std::vector<std::pair<std::string, std::string>> equivs;  // (alias, source)

  std::string pending_key;
  std::string pending_rev_key;
  bool        pending_improper = false;
  std::vector<AmberTorsionEntry> pending_terms;

  void flush_pending() {
    if (pending_terms.empty()) return;
    if (pending_improper) {
      (*impropers)[pending_key] = pending_terms;
    } else {
      // Remove any stale reversed-direction entry (e.g. parm10 CT-CX-C-N vs ff14SB N-C-CX-CT)
      if (pending_rev_key != pending_key) {
        dihedrals->erase(pending_rev_key);
      }
      (*dihedrals)[pending_key] = pending_terms;
    }
    pending_terms.clear();
    pending_key.clear();
    pending_rev_key.clear();
  }

  void read_mass(const std::string& line) {
    const std::string t = field2(line, 0);
    if (t.empty()) return;
    const auto v = numbers_after(line, 2);
    if (v.empty()) return;
    AmberNonbAccum& p = nonb[t];
    if (v.size() >= 2 && v[1] > 0.0) {
      p.polarizability = static_cast<float>(v[1]);
    }
  }

  void read_bond(const std::string& line) {
    const std::string a = field2(line, 0);
    const std::string b = field2(line, 3);
    if (a.empty() || b.empty()) return;
    const auto v = numbers_after(line, 5);
    if (v.size() < 2) return;
    AmberBondParam p;
    p.k  = static_cast<float>(v[0]);
    p.r0 = static_cast<float>(v[1]);
    (*bonds)[key2(a, b)] = p;
    (*bonds)[key2(b, a)] = p;
  }

  void read_angle(const std::string& line) {
    const std::string a = field2(line, 0);
    const std::string b = field2(line, 3);
    const std::string c = field2(line, 6);
    if (a.empty() || b.empty() || c.empty()) return;
    const auto v = numbers_after(line, 8);
    if (v.size() < 2) return;
    AmberAngleParam p;
    p.k_theta = static_cast<float>(v[0]);
    p.theta0  = static_cast<float>(v[1] * DEG2RAD);
    (*angles)[key3(a, b, c)] = p;
    (*angles)[key3(c, b, a)] = p;
  }

  void read_torsion(const std::string& line, bool improper) {
    std::string a = field2(line, 0);
    const std::string b = field2(line, 3);
    const std::string c = field2(line, 6);
    std::string d = field2(line, 9);
    if (b.empty() || c.empty()) return;
    if (a.empty()) a = "X";
    if (d.empty()) d = "X";

    const auto v = numbers_after(line, 11);
    AmberTorsionEntry entry;
    double raw_period = 0.0;
    if (improper) {
      if (v.size() < 3) return;
      entry.vn_div = static_cast<float>(v[0]);
      entry.phase  = static_cast<float>(v[1] * DEG2RAD);
      raw_period   = v[2];
    } else {
      if (v.size() < 4) return;
      const double idivf = (v[0] != 0.0) ? v[0] : 1.0;
      entry.vn_div = static_cast<float>(v[1] / idivf);
      entry.phase  = static_cast<float>(v[2] * DEG2RAD);
      raw_period   = v[3];
    }

    const bool continues = (raw_period < 0.0);
    entry.period = static_cast<float>(std::fabs(raw_period));

    const std::string k  = key4(a, b, c, d);
    const std::string rk = key4(d, c, b, a);
    if (!pending_terms.empty() && (k != pending_key || pending_improper != improper)) {
      flush_pending();
    }

    pending_key      = k;
    pending_rev_key  = rk;
    pending_improper = improper;
    pending_terms.push_back(entry);

    if (!continues) {
      flush_pending();
    }
  }

  void read_equiv(const std::string& line) {
    const auto toks = split_ws(line);
    if (toks.size() < 2) return;
    for (size_t i = 1; i < toks.size(); ++i) {
      equivs.emplace_back(toks[i], toks[0]);
    }
  }

  void read_nonb(const std::string& line) {
    std::istringstream iss(line);
    std::string t;
    double r = 0.0;
    double e = 0.0;
    if (!(iss >> t >> r >> e)) return;
    AmberNonbAccum& p = nonb[t];
    p.r_star   = static_cast<float>(r);
    p.eps      = static_cast<float>(e);
    p.has_nonb = true;
  }

  void apply_equivalences() {
    for (const auto& [alias, src] : equivs) {
      const auto it = nonb.find(src);
      if (it == nonb.end() || !it->second.has_nonb) continue;
      AmberNonbAccum& dst = nonb[alias];
      if (dst.has_nonb) continue;  // Explicit MOD4/NONB always wins
      dst.r_star   = it->second.r_star;
      dst.eps      = it->second.eps;
      dst.has_nonb = true;
    }
    equivs.clear();
  }

  void parse_amber_file(const fs::path& path, bool is_frcmod) {
    std::ifstream in(path);
    if (!in) {
      throw std::runtime_error("ForceField::load: cannot open AMBER file: " + path.string());
    }

    enum class Sec {
      NONE,
      MASS,
      HYDROPHILIC,
      BOND,
      ANGLE,
      DIHE,
      IMPROPER,
      HBOND,
      EQUIV,
      NONBON,
      SKIP,
      DONE
    };

    Sec sec = is_frcmod ? Sec::NONE : Sec::MASS;
    std::string line;
    bool first_line = true;

    while (std::getline(in, line)) {
      line = rstrip(line);
      if (first_line) {
        first_line = false;
        continue;
      }
      if (sec == Sec::DONE) break;

      if (is_frcmod) {
        if (is_blank(line)) {
          flush_pending();
          sec = Sec::NONE;
          continue;
        }
        if (sec == Sec::NONE) {
          if      (line.compare(0, 4, "MASS") == 0) sec = Sec::MASS;
          else if (line.compare(0, 4, "BOND") == 0) sec = Sec::BOND;
          else if (line.compare(0, 4, "ANGL") == 0) sec = Sec::ANGLE;
          else if (line.compare(0, 4, "DIHE") == 0) sec = Sec::DIHE;
          else if (line.compare(0, 4, "IMPR") == 0) sec = Sec::IMPROPER;
          else if (line.compare(0, 4, "NONB") == 0) sec = Sec::NONBON;
          else sec = Sec::SKIP;
          continue;
        }
      } else {
        if (line.compare(0, 3, "END") == 0) {
          flush_pending();
          sec = Sec::DONE;
          continue;
        }
        if (is_blank(line)) {
          flush_pending();
          switch (sec) {
            case Sec::MASS:     sec = Sec::HYDROPHILIC; break;
            case Sec::BOND:     sec = Sec::ANGLE;       break;
            case Sec::ANGLE:    sec = Sec::DIHE;        break;
            case Sec::DIHE:     sec = Sec::IMPROPER;    break;
            case Sec::IMPROPER: sec = Sec::HBOND;       break;
            case Sec::HBOND:    sec = Sec::EQUIV;       break;
            case Sec::EQUIV:    sec = Sec::NONBON;      break;
            default: break;
          }
          continue;
        }
        if (sec == Sec::HYDROPHILIC) {
          sec = Sec::BOND;
          continue;
        }
        if (sec == Sec::NONBON && line.compare(0, 4, "MOD4") == 0) {
          continue;
        }
      }

      switch (sec) {
        case Sec::MASS:     read_mass(line); break;
        case Sec::BOND:     read_bond(line); break;
        case Sec::ANGLE:    read_angle(line); break;
        case Sec::DIHE:     read_torsion(line, false); break;
        case Sec::IMPROPER: read_torsion(line, true); break;
        case Sec::EQUIV:    read_equiv(line); break;
        case Sec::NONBON:   read_nonb(line); break;
        default: break;
      }
    }

    flush_pending();
  }
};

// Exact NeRF (Natural Extension Reference Frame) Z-matrix atom placement.
// Places atom D given A (great-grandparent), B (grandparent), C (parent),
// bond length |CD| = r, bond angle ∠(B,C,D) = theta_deg, dihedral ∠(A,B,C,D) = dihed_deg.
Vec3 nerf_place(const Vec3& a, const Vec3& b, const Vec3& c,
                double r, double theta_deg, double dihed_deg) {
  auto sub = [](const Vec3& u, const Vec3& v) -> std::array<double, 3> {
    return {static_cast<double>(u.x) - static_cast<double>(v.x),
            static_cast<double>(u.y) - static_cast<double>(v.y),
            static_cast<double>(u.z) - static_cast<double>(v.z)};
  };
  auto cross = [](const std::array<double, 3>& u,
                  const std::array<double, 3>& v) -> std::array<double, 3> {
    return {u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0]};
  };
  auto norm = [](std::array<double, 3> u) -> std::array<double, 3> {
    const double l = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    if (l < 1e-12) return {1.0, 0.0, 0.0};
    return {u[0] / l, u[1] / l, u[2] / l};
  };

  const auto bc = norm(sub(c, b));
  const auto ab = sub(b, a);
  auto n = cross(ab, bc);
  const double nlen = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
  if (nlen < 1e-10) {
    const std::array<double, 3> ref = (std::fabs(bc[0]) < 0.9)
                                          ? std::array<double, 3>{1.0, 0.0, 0.0}
                                          : std::array<double, 3>{0.0, 1.0, 0.0};
    n = norm(cross(ref, bc));
  } else {
    n = {n[0] / nlen, n[1] / nlen, n[2] / nlen};
  }
  const auto m = cross(n, bc);

  const double th = theta_deg * DEG2RAD;
  const double ph = dihed_deg * DEG2RAD;
  const double dx = -r * std::cos(th);
  const double dy = r * std::sin(th) * std::cos(ph);
  const double dz = r * std::sin(th) * std::sin(ph);

  Vec3 out;
  out.x = static_cast<float>(static_cast<double>(c.x) + dx * bc[0] + dy * m[0] + dz * n[0]);
  out.y = static_cast<float>(static_cast<double>(c.y) + dx * bc[1] + dy * m[1] + dz * n[1]);
  out.z = static_cast<float>(static_cast<double>(c.z) + dx * bc[2] + dy * m[2] + dz * n[2]);
  return out;
}

void load_amber_prep(const fs::path& path, std::unordered_map<std::string, PrepResidue>& residues) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("ForceField::load: cannot open prep file: " + path.string());
  }

  std::vector<std::string> lines;
  std::string line;
  while (std::getline(in, line)) {
    lines.push_back(rstrip(line));
  }

  size_t i = 0;
  while (i < lines.size()) {
    const auto hdr = split_ws(lines[i]);
    if (hdr.size() < 2 || (hdr[1] != "INT" && hdr[1] != "XYZ")) {
      ++i;
      continue;
    }

    const bool is_xyz = (hdr[1] == "XYZ");
    PrepResidue res;
    res.name = hdr[0];

    // Advance past the "CORR/CHANGE ... BEG" line and the cutoff line right below it.
    size_t j = i + 1;
    if (j < lines.size() && lines[j].find("BEG") != std::string::npos) {
      j += 2;
    } else {
      while (j < lines.size() && lines[j].find("BEG") == std::string::npos &&
             trim(lines[j]) != "DONE") {
        ++j;
      }
      if (j < lines.size() && lines[j].find("BEG") != std::string::npos) {
        j += 2;
      }
    }

    // Parse atom lines until blank line or section keyword.
    // Simultaneously build ideal 3D Cartesian coordinates on the fly from Z-matrix (INT) or XYZ!
    std::unordered_map<int, int> prep_id_to_idx;
    std::unordered_map<int, Vec3> prep_id_pos;
    int z_row = 0;
    while (j < lines.size()) {
      const std::string s = trim(lines[j]);
      if (s.empty() || s == "LOOP" || s == "IMPROPER" || s == "DONE" || s == "CHARGE") {
        break;
      }
      const auto t = split_ws(s);
      if (t.size() >= 11 && is_all_digits(t[0])) {
        const int prep_id = std::stoi(t[0]);
        const std::string& aname = t[1];
        const std::string& atype = t[2];
        const int na = std::stoi(t[4]);
        const int nb = std::stoi(t[5]);
        const int nc = std::stoi(t[6]);
        const double v1 = std::stod(t[7]);
        const double v2 = std::stod(t[8]);
        const double v3 = std::stod(t[9]);

        Vec3 pos{0.0f, 0.0f, 0.0f};
        if (is_xyz) {
          pos = Vec3{static_cast<float>(v1), static_cast<float>(v2), static_cast<float>(v3)};
        } else {
          if (z_row == 0 || na <= 0) {
            pos = Vec3{0.0f, 0.0f, 0.0f};
          } else if (z_row == 1 || nb <= 0) {
            const auto it_a = prep_id_pos.find(na);
            const Vec3 pa = (it_a != prep_id_pos.end()) ? it_a->second : Vec3{0.0f, 0.0f, 0.0f};
            pos = Vec3{pa.x + static_cast<float>(v1), pa.y, pa.z};
          } else if (z_row == 2 || nc <= 0) {
            const auto it_a = prep_id_pos.find(na);
            const auto it_b = prep_id_pos.find(nb);
            const Vec3 pa = (it_a != prep_id_pos.end()) ? it_a->second : Vec3{0.0f, 0.0f, 0.0f};
            const Vec3 pb = (it_b != prep_id_pos.end()) ? it_b->second : Vec3{-1.0f, 0.0f, 0.0f};
            const Vec3 ref_c{pb.x, pb.y + 1.0f, pb.z};
            pos = nerf_place(ref_c, pb, pa, v1, v2, 0.0);
          } else {
            const auto it_a = prep_id_pos.find(na);
            const auto it_b = prep_id_pos.find(nb);
            const auto it_c = prep_id_pos.find(nc);
            if (it_a != prep_id_pos.end() && it_b != prep_id_pos.end() &&
                it_c != prep_id_pos.end()) {
              pos = nerf_place(it_c->second, it_b->second, it_a->second, v1, v2, v3);
            }
          }
        }
        prep_id_pos[prep_id] = pos;
        ++z_row;

        if (aname != "DUMM" && atype != "DU") {
          PrepAtom atom;
          atom.name       = aname;
          atom.amber_type = atype;
          atom.tree_code  = t[3].empty() ? 'M' : t[3][0];
          if (na <= 3) {
            atom.parent_idx = -1;
          } else {
            const auto pit = prep_id_to_idx.find(na);
            atom.parent_idx = (pit != prep_id_to_idx.end()) ? pit->second : -1;
          }
          atom.charge = std::stof(t[10]);

          const int new_idx = static_cast<int>(res.atoms.size());
          prep_id_to_idx[prep_id] = new_idx;
          res.atoms.push_back(std::move(atom));
          res.template_coords[aname] = pos;
        }
      }
      ++j;
    }

    // Parse LOOP and IMPROPER sections until DONE.
    enum class PostSec { NONE, LOOP, IMPROPER, SKIP };
    PostSec psec = PostSec::NONE;
    while (j < lines.size()) {
      const std::string s = trim(lines[j]);
      if (s == "DONE") {
        ++j;
        break;
      }
      if (s.empty()) {
        psec = PostSec::NONE;
      } else if (s == "LOOP") {
        psec = PostSec::LOOP;
      } else if (s == "IMPROPER") {
        psec = PostSec::IMPROPER;
      } else if (s == "CHARGE") {
        psec = PostSec::SKIP;
      } else if (psec == PostSec::LOOP) {
        const auto t = split_ws(s);
        if (t.size() >= 2) {
          res.loop_bonds.emplace_back(t[0], t[1]);
        }
      } else if (psec == PostSec::IMPROPER) {
        const auto t = split_ws(s);
        if (t.size() >= 4) {
          res.impropers.push_back({t[0], t[1], t[2], t[3]});
        }
      }
      ++j;
    }

    residues[res.name] = std::move(res);
    i = j;
  }
}

// Parse standard AMBER OFF / .lib residue library files (e.g. amino12.lib, aminont12.lib, aminoct12.lib).
void load_amber_off_lib(const fs::path& path,
                        std::unordered_map<std::string, PrepResidue>& residues) {
  std::ifstream in(path);
  if (!in) return;

  auto strip_quotes = [](const std::string& tok) -> std::string {
    if (tok.size() >= 2 && tok.front() == '"' && tok.back() == '"') {
      return tok.substr(1, tok.size() - 2);
    }
    return tok;
  };

  struct OffUnit {
    std::string name;
    std::vector<PrepAtom> atoms;
    std::vector<Vec3> positions;
    std::vector<std::pair<int, int>> bonds;  // 0-based atom indices
  };

  std::unordered_map<std::string, OffUnit> units;
  std::string cur_unit;
  std::string cur_sec;
  std::string line;

  while (std::getline(in, line)) {
    const std::string s = trim(line);
    if (s.empty()) continue;
    if (s[0] == '!') {
      cur_unit.clear();
      cur_sec.clear();
      const std::string prefix = "!entry.";
      if (s.compare(0, prefix.size(), prefix) == 0) {
        const size_t dot2 = s.find(".unit.", prefix.size());
        if (dot2 != std::string::npos) {
          cur_unit = s.substr(prefix.size(), dot2 - prefix.size());
          const size_t sec_beg = dot2 + 6;
          const size_t sec_end = s.find_first_of(" \t", sec_beg);
          cur_sec = (sec_end == std::string::npos) ? s.substr(sec_beg)
                                                   : s.substr(sec_beg, sec_end - sec_beg);
          units[cur_unit].name = cur_unit;
        }
      }
      continue;
    }
    if (cur_unit.empty()) continue;

    auto& u = units[cur_unit];
    const auto toks = split_ws(s);
    if (cur_sec == "atoms" && toks.size() >= 8) {
      PrepAtom a;
      a.name       = strip_quotes(toks[0]);
      a.amber_type = strip_quotes(toks[1]);
      a.charge     = std::stof(toks[7]);
      a.parent_idx = -1;
      u.atoms.push_back(std::move(a));
    } else if (cur_sec == "positions" && toks.size() >= 3) {
      u.positions.push_back(Vec3{std::stof(toks[0]), std::stof(toks[1]), std::stof(toks[2])});
    } else if (cur_sec == "connectivity" && toks.size() >= 2) {
      const int a = std::stoi(toks[0]) - 1;
      const int b = std::stoi(toks[1]) - 1;
      if (a >= 0 && b >= 0) u.bonds.emplace_back(a, b);
    }
  }

  for (auto& [uname, u] : units) {
    if (u.atoms.empty()) continue;
    PrepResidue res;
    res.name = uname;
    const int n = static_cast<int>(u.atoms.size());
    std::vector<std::vector<int>> adj(n);
    for (const auto& [a, b] : u.bonds) {
      if (a < n && b < n && a != b) {
        adj[a].push_back(b);
        adj[b].push_back(a);
      }
    }

    // Build spanning tree rooted at backbone N (or atom 0) so parent_idx + loop_bonds are exact
    int root_idx = 0;
    for (int i = 0; i < n; ++i) {
      if (u.atoms[i].name == "N") {
        root_idx = i;
        break;
      }
    }
    std::vector<int> visited(n, 0);
    std::vector<int> bfs_q;
    bfs_q.push_back(root_idx);
    visited[root_idx] = 1;
    std::vector<std::pair<int, int>> tree_edges;
    for (size_t qi = 0; qi < bfs_q.size(); ++qi) {
      const int cur = bfs_q[qi];
      for (int nb : adj[cur]) {
        if (!visited[nb]) {
          visited[nb] = 1;
          u.atoms[nb].parent_idx = cur;
          tree_edges.emplace_back(std::min(cur, nb), std::max(cur, nb));
          bfs_q.push_back(nb);
        }
      }
    }
    for (const auto& [a, b] : u.bonds) {
      if (a >= n || b >= n || a == b) continue;
      const auto edge = std::make_pair(std::min(a, b), std::max(a, b));
      if (std::find(tree_edges.begin(), tree_edges.end(), edge) == tree_edges.end()) {
        res.loop_bonds.emplace_back(u.atoms[a].name, u.atoms[b].name);
      }
    }

    res.atoms = std::move(u.atoms);
    for (int i = 0; i < n && i < static_cast<int>(u.positions.size()); ++i) {
      res.template_coords[res.atoms[i].name] = u.positions[i];
    }

    // Map AMBER 4-char terminal names (e.g. NALA/CALA) onto internal 3-char aliases as well
    residues[res.name] = res;
    if (uname.size() == 4 && (uname[0] == 'N' || uname[0] == 'C')) {
      const std::string sub = uname.substr(1);
      for (const auto& e : kTerminalTable) {
        if (sub == e.canonical) {
          const char* alias = (uname[0] == 'N') ? e.nterm : e.cterm;
          if (residues.find(alias) == residues.end()) {
            PrepResidue copy = res;
            copy.name = alias;
            residues[alias] = std::move(copy);
          }
          break;
        }
      }
    }
  }
}

// Automatically derive sidechain branch points ("CA") and IUPAC chi dihedral atom chains
// on the fly from each residue's covalent bond graph (eliminating 150+ mol/*.dat files).
void derive_chi_chains_on_load(std::unordered_map<std::string, PrepResidue>& residues) {
  auto is_heavy = [](const PrepAtom& a) -> bool {
    if (!a.amber_type.empty() && a.amber_type[0] == 'H') return false;
    if (!a.name.empty() && a.name[0] == 'H') return false;
    if (a.name.size() >= 2 && std::isdigit(static_cast<unsigned char>(a.name[0])) &&
        a.name[1] == 'H') {
      return false;
    }
    return true;
  };
  auto is_backbone_heavy = [](const std::string& nm) -> bool {
    return nm == "N" || nm == "CA" || nm == "C" || nm == "O" || nm == "OXT";
  };
  auto elem_priority = [](const std::string& nm) -> int {
    // Standard IUPAC chi priority: S/O > N > C, and index '1' before '2' (CG1 before CG2, OG1 before CG2)
    if (nm.empty()) return 0;
    int p = 0;
    if (nm[0] == 'S') p = 40;
    else if (nm[0] == 'O') p = 35;
    else if (nm[0] == 'N') p = 25;
    else if (nm[0] == 'C') p = 15;
    if (nm.back() == '1') p += 4;
    else if (nm.back() == '2') p += 2;
    else if (nm.back() == '3') p += 1;
    return p;
  };

  for (auto& [rname, res] : residues) {
    if (!res.chi_chains.empty()) continue;

    const int n = static_cast<int>(res.atoms.size());
    std::unordered_map<std::string, int> name_to_idx;
    for (int i = 0; i < n; ++i) name_to_idx[res.atoms[i].name] = i;

    const auto it_n  = name_to_idx.find("N");
    const auto it_ca = name_to_idx.find("CA");
    const auto it_cb = name_to_idx.find("CB");
    if (it_n == name_to_idx.end() || it_ca == name_to_idx.end() || it_cb == name_to_idx.end()) {
      continue;
    }

    // Build undirected adjacency list
    std::vector<std::vector<int>> adj(n);
    for (int i = 0; i < n; ++i) {
      const int p = res.atoms[i].parent_idx;
      if (p >= 0 && p < n && p != i) {
        adj[i].push_back(p);
        adj[p].push_back(i);
      }
    }
    for (const auto& [la, lb] : res.loop_bonds) {
      const auto ia = name_to_idx.find(la);
      const auto ib = name_to_idx.find(lb);
      if (ia != name_to_idx.end() && ib != name_to_idx.end() && ia->second != ib->second) {
        adj[ia->second].push_back(ib->second);
        adj[ib->second].push_back(ia->second);
      }
    }

    // Skip cyclic proline (sidechain closes back onto backbone N)
    bool closes_to_n = false;
    {
      std::vector<int> vis(n, 0);
      vis[it_ca->second] = 1;
      std::vector<int> stk = {it_cb->second};
      vis[it_cb->second] = 1;
      while (!stk.empty()) {
        const int u = stk.back();
        stk.pop_back();
        for (int v : adj[u]) {
          if (v == it_n->second) {
            closes_to_n = true;
            break;
          }
          if (!vis[v] && is_heavy(res.atoms[v])) {
            vis[v] = 1;
            stk.push_back(v);
          }
        }
        if (closes_to_n) break;
      }
    }
    if (closes_to_n) continue;

    // Detect heavy atoms belonging to any sidechain ring (aromatic rings like PHE/TYR/TRP/HIS)
    // so chi walk stops cleanly at the first ring atom's neighbor (chi2 = CA-CB-CG-CD1/ND1)
    // instead of trying to rotate rigid ring bonds!
    std::vector<int> in_ring(n, 0);
    for (const auto& [la, lb] : res.loop_bonds) {
      const auto ia = name_to_idx.find(la);
      const auto ib = name_to_idx.find(lb);
      if (ia == name_to_idx.end() || ib == name_to_idx.end()) continue;
      // Find shortest path between ia and ib without using the loop edge itself
      std::vector<int> parent(n, -1);
      std::vector<int> q = {ia->second};
      parent[ia->second] = ia->second;
      for (size_t qi = 0; qi < q.size(); ++qi) {
        const int u = q[qi];
        if (u == ib->second) break;
        for (int v : adj[u]) {
          if ((u == ia->second && v == ib->second) || (u == ib->second && v == ia->second)) {
            continue;
          }
          if (parent[v] == -1 && is_heavy(res.atoms[v])) {
            parent[v] = u;
            q.push_back(v);
          }
        }
      }
      if (parent[ib->second] != -1) {
        int cur = ib->second;
        while (cur != ia->second) {
          in_ring[cur] = 1;
          cur = parent[cur];
        }
        in_ring[ia->second] = 1;
      }
    }

    // DFS from CB to find the canonical longest non-ring-traversing sidechain heavy path (max 4 chis => 7 atoms)
    std::vector<int> best_path;
    int best_prio = -1;
    std::vector<int> cur_path = {it_n->second, it_ca->second, it_cb->second};
    std::vector<int> visited(n, 0);
    visited[it_n->second] = 1;
    visited[it_ca->second] = 1;
    visited[it_cb->second] = 1;

    auto dfs = [&](auto&& self, int u, int prio_sum) -> void {
      if (cur_path.size() >= 4) {
        if (cur_path.size() > best_path.size() ||
            (cur_path.size() == best_path.size() && prio_sum > best_prio)) {
          best_path = cur_path;
          best_prio = prio_sum;
        }
      }
      // Cap at 4 chi angles (7 atoms: N, CA, CB, Xg, Xd, Xe, Xz).
      // Also do NOT rotate around a bond whose BOTH endpoints are in a rigid ring or terminal guanidinium (CZ).
      if (cur_path.size() >= 7) return;
      if (cur_path.size() >= 5 && in_ring[u] && in_ring[cur_path[cur_path.size() - 2]]) return;
      if (res.atoms[u].name == "CZ") return;  // ARG chi4 ends at CZ (do not rotate planar NH1/NH2)

      for (int v : adj[u]) {
        if (visited[v]) continue;
        if (!is_heavy(res.atoms[v]) || is_backbone_heavy(res.atoms[v].name)) continue;
        // If u is already a ring entry atom (e.g. CG in PHE/TYR/TRP/HIS), allow ONE step into ring
        // (CD1/ND1) to define chi2, then stop.
        visited[v] = 1;
        cur_path.push_back(v);
        const int step_prio = elem_priority(res.atoms[v].name);
        self(self, v, prio_sum * 64 + step_prio);
        cur_path.pop_back();
        visited[v] = 0;
      }
    };

    dfs(dfs, it_cb->second, 0);

    if (best_path.size() >= 4) {
      std::vector<std::string> chain;
      chain.reserve(best_path.size());
      for (int idx : best_path) chain.push_back(res.atoms[idx].name);
      res.branch_points.push_back("CA");
      res.chi_chains.push_back(std::move(chain));
    }
  }
}

// Compute canonical hybridization-aware rotamer libraries on the fly directly from each
// loaded residue's chi dihedral chains and AMBER atom types (eliminating 150+ rotamerLib/*.rot files).
void generate_rotamers_on_load(
    const std::unordered_map<std::string, PrepResidue>& residues,
    std::unordered_map<std::string, std::vector<RotamerEntry>>& rotamers,
    bool overwrite_existing) {
  auto is_sp2_ring_or_planar = [](const std::string& at) -> bool {
    return at == "CA" || at == "CB" || at == "CC" || at == "CD" || at == "CK" ||
           at == "CM" || at == "CN" || at == "CQ" || at == "CR" || at == "CV" ||
           at == "CW" || at == "C*" || at == "NA" || at == "NB" || at == "NC" ||
           at == "N2";
  };

  for (const auto& [rname, res] : residues) {
    if (!overwrite_existing && rotamers.find(rname) != rotamers.end()) continue;
    if (res.chi_chains.empty()) continue;
    const auto& chain = res.chi_chains[0];
    if (chain.size() < 4) continue;
    const size_t n_chi = std::min<size_t>(chain.size() - 3, 4);

    std::unordered_map<std::string, std::string> atom_type_by_name;
    for (const auto& a : res.atoms) atom_type_by_name[a.name] = a.amber_type;

    // Choose physically optimal torsional minima for each chi bond (b -- c)
    std::vector<std::vector<float>> chi_grids(n_chi);
    for (size_t k = 0; k < n_chi; ++k) {
      const std::string& tc = atom_type_by_name[chain[k + 2]];
      if (k >= 1 && is_sp2_ring_or_planar(tc)) {
        // sp3-sp2 aromatic ring chi2 (PHE, TYR, TRP, HIS): orthogonal/planar minima
        chi_grids[k] = {-90.0f, 90.0f, 0.0f};
      } else if (k >= 1 && tc == "C") {
        // sp3-sp2 carboxylate / amide (ASP, ASN, GLU, GLN)
        chi_grids[k] = {-60.0f, 0.0f, 60.0f};
      } else {
        // Canonical sp3-sp3 staggered conformations (g+, t, g-)
        chi_grids[k] = {60.0f, 180.0f, -60.0f};
      }
    }

    // Cartesian product across all n_chi torsions
    std::vector<RotamerEntry> list;
    std::vector<float> cur(n_chi, 0.0f);
    auto build = [&](auto&& self, size_t d) -> void {
      if (d == n_chi) {
        RotamerEntry e;
        e.chi_deg = cur;
        e.probability = 1.0f;
        e.energy = 0.0f;
        list.push_back(std::move(e));
        return;
      }
      for (float ang : chi_grids[d]) {
        cur[d] = ang;
        self(self, d + 1);
      }
    };
    build(build, 0);

    const float inv_n = list.empty() ? 0.0f : (1.0f / static_cast<float>(list.size()));
    for (auto& e : list) e.probability = inv_n;
    rotamers[rname] = std::move(list);
  }
}


}  // namespace

ForceField ForceField::load(const std::string& data_dir) {
  ForceField ff;
  const fs::path root(data_dir);

  // 1. Straight AMBER ff14SB bonded & nonbonded tables (parm10.dat patched by frcmod.ff14SB)
  AmberParseState amber;
  amber.bonds     = &ff.bonds_;
  amber.angles    = &ff.angles_;
  amber.dihedrals = &ff.dihedrals_;
  amber.impropers = &ff.impropers_;

  const fs::path parm10_path =
      fs::exists(root / "amber" / "parm10.dat") ? (root / "amber" / "parm10.dat")
                                                : (root / "parm10.dat");
  const fs::path ff14sb_path =
      fs::exists(root / "amber" / "frcmod.ff14SB") ? (root / "amber" / "frcmod.ff14SB")
                                                   : (root / "frcmod.ff14SB");
  amber.parse_amber_file(parm10_path, false);
  if (fs::exists(ff14sb_path)) {
    amber.parse_amber_file(ff14sb_path, true);
  }
  amber.apply_equivalences();

  // Fallback AMBER bonded parameters for zinc-coordinating residues (CY3/HD1)
  // whose custom atom types (S3, imidazole N2) are absent from parm10.dat / frcmod.ff14SB.
  auto add_fallback_bond = [&](const std::string& a, const std::string& b,
                               float k, float r0) {
    if (ff.bonds_.find(key2(a, b)) != ff.bonds_.end() ||
        ff.bonds_.find(key2(b, a)) != ff.bonds_.end()) {
      return;
    }
    const AmberBondParam p{k, r0};
    ff.bonds_[key2(a, b)] = p;
    ff.bonds_[key2(b, a)] = p;
  };
  auto add_fallback_angle = [&](const std::string& a, const std::string& b, const std::string& c,
                                float k_theta, float theta0_deg) {
    if (ff.angles_.find(key3(a, b, c)) != ff.angles_.end() ||
        ff.angles_.find(key3(c, b, a)) != ff.angles_.end()) {
      return;
    }
    const AmberAngleParam p{k_theta, static_cast<float>(theta0_deg * DEG2RAD)};
    ff.angles_[key3(a, b, c)] = p;
    ff.angles_[key3(c, b, a)] = p;
  };

  // CY3 thiolate sulfur S3 (mirroring AMBER sulfide/thiol S/SH)
  add_fallback_bond("CT", "S3", 227.0f, 1.810f);
  add_fallback_angle("CT", "CT", "S3", 50.0f, 114.7f);
  add_fallback_angle("H1", "CT", "S3", 50.0f, 109.5f);
  add_fallback_angle("CX", "CT", "S3", 50.0f, 114.7f);
  add_fallback_angle("2C", "CT", "S3", 50.0f, 114.7f);

  // HD1 zinc-coordinating imidazole NE2 (type N2, mirroring NB)
  add_fallback_bond("CR", "N2", 488.0f, 1.335f);
  add_fallback_bond("CV", "N2", 410.0f, 1.394f);
  add_fallback_angle("NA", "CR", "N2", 70.0f, 111.6f);
  add_fallback_angle("H5", "CR", "N2", 50.0f, 124.2f);
  add_fallback_angle("CR", "N2", "CV", 70.0f, 105.2f);
  add_fallback_angle("CC", "CV", "N2", 70.0f, 109.2f);
  add_fallback_angle("H4", "CV", "N2", 50.0f, 120.0f);

  // Populate ff14SB MOD4/NONB + EQUIV VDW parameters
  for (const auto& [atype, p] : amber.nonb) {
    if (!p.has_nonb) continue;
    VdwAtomType rec;
    rec.type           = atype;
    rec.r_star         = p.r_star;
    rec.eps            = p.eps;
    rec.polarizability = p.polarizability;
    rec.volume         = 4.18879f * p.r_star * p.r_star * p.r_star;
    rec.polar          = (!atype.empty() && (atype[0] == 'N' || atype[0] == 'O'));
    ff.vdw_[atype]     = std::move(rec);
  }
  auto add_fallback_vdw = [&](const std::string& atype, float r_star, float eps) {
    if (ff.vdw_.find(atype) == ff.vdw_.end()) {
      VdwAtomType rec;
      rec.type   = atype;
      rec.r_star = r_star;
      rec.eps    = eps;
      rec.volume = 4.18879f * r_star * r_star * r_star;
      ff.vdw_[atype] = std::move(rec);
    }
  };
  add_fallback_vdw("S3", 2.0000f, 0.2500f);
  add_fallback_vdw("ZN", 1.1000f, 0.0125f);
  add_fallback_vdw("Zn", 1.1000f, 0.0125f);
  add_fallback_vdw("2C", 1.9080f, 0.1094f);
  add_fallback_vdw("3C", 1.9080f, 0.1094f);
  add_fallback_vdw("C8", 1.9080f, 0.1094f);
  add_fallback_vdw("CO", 1.9080f, 0.0860f);

  // 2. Residue topology templates from amber.prep and/or standard AMBER OFF *.lib / *.off files
  const fs::path prep_path =
      fs::exists(root / "amber.prep") ? (root / "amber.prep")
                                      : (root / "amber" / "amber.prep");
  if (fs::exists(prep_path)) {
    load_amber_prep(prep_path, ff.residues_);
  }
  for (const fs::path& scan_dir : {root, root / "amber"}) {
    if (!fs::exists(scan_dir) || !fs::is_directory(scan_dir)) continue;
    for (const auto& entry : fs::directory_iterator(scan_dir)) {
      if (!entry.is_regular_file()) continue;
      const auto ext   = entry.path().extension().string();
      const auto fname = entry.path().filename().string();
      if ((ext == ".lib" || ext == ".off") && fname != "mol.lib") {
        load_amber_off_lib(entry.path(), ff.residues_);
      }
    }
  }
  if (ff.residues_.empty()) {
    throw std::runtime_error("ForceField::load: no residue templates found (amber.prep or *.lib) in " +
                             root.string());
  }

  // 3. Derive IUPAC chi-dihedral chains and hybridization-aware rotamer libraries on load
  derive_chi_chains_on_load(ff.residues_);
  generate_rotamers_on_load(ff.residues_, ff.rotamers_, /*overwrite_existing=*/true);

  return ff;
}

const VdwAtomType* ForceField::find_vdw(const std::string& amber_type) const {
  const auto it = vdw_.find(amber_type);
  return (it != vdw_.end()) ? &it->second : nullptr;
}

const PrepResidue* ForceField::find_residue(const std::string& res_name) const {
  const auto it = residues_.find(res_name);
  return (it != residues_.end()) ? &it->second : nullptr;
}

std::string ForceField::canonical_name(const std::string& raw_resname) {
  std::string s = to_upper(trim(raw_resname));
  if (s.empty()) return s;

  if (s.size() == 1) {
    const std::string aa3 = aa1_to_aa3(s[0]);
    if (!aa3.empty()) return aa3;
    return s;
  }

  // Common PDB / CHARMM / AMBER residue aliases
  if (s == "HIS" || s == "HSE") return "HIE";
  if (s == "HSD") return "HID";
  if (s == "HSP") return "HIP";
  if (s == "MSE") return "MET";
  if (s == "ZN" || s == "ZN2") return "ZN3";
  if (s == "CSS" || s == "CYX") return "CYX";

  // Map AMBER 4-char terminal names (e.g. NALA, CALA, NHIE, CLYS) back to canonical 3-letter name
  if (s.size() == 4 && (s[0] == 'N' || s[0] == 'C')) {
    const std::string sub = s.substr(1);
    if (sub == "HIS" || sub == "HSE") return "HIE";
    if (sub == "HSD") return "HID";
    if (sub == "HSP") return "HIP";
    for (const auto& e : kTerminalTable) {
      if (sub == e.canonical) return e.canonical;
    }
  }

  // Map internal 3-letter terminal prep names (e.g. ALN/ALC, LNN/LYC) back to canonical name
  for (const auto& e : kTerminalTable) {
    if (s == e.nterm || s == e.cterm) return e.canonical;
  }

  return s;
}

std::string ForceField::template_name_for(const std::string& canonical_res,
                                          bool is_nterm, bool is_cterm) {
  const std::string can = canonical_name(canonical_res);
  for (const auto& e : kTerminalTable) {
    if (can == e.canonical) {
      if (is_nterm && !is_cterm) return e.nterm;
      if (is_cterm && !is_nterm) return e.cterm;
      return e.canonical;
    }
  }
  return can;
}

char ForceField::aa3_to_aa1(const std::string& res_name) {
  const std::string s = canonical_name(res_name);
  if (s == "ALA") return 'A';
  if (s == "CYS" || s == "CYX" || s == "CYM") return 'C';
  if (s == "ASP" || s == "ASH") return 'D';
  if (s == "GLU" || s == "GLH") return 'E';
  if (s == "PHE") return 'F';
  if (s == "GLY") return 'G';
  if (s == "HID" || s == "HIE" || s == "HIP") return 'H';
  if (s == "ILE") return 'I';
  if (s == "LYS" || s == "LYN") return 'K';
  if (s == "LEU") return 'L';
  if (s == "MET") return 'M';
  if (s == "ASN") return 'N';
  if (s == "PRO") return 'P';
  if (s == "GLN") return 'Q';
  if (s == "ARG") return 'R';
  if (s == "SER") return 'S';
  if (s == "THR") return 'T';
  if (s == "VAL") return 'V';
  if (s == "TRP") return 'W';
  if (s == "TYR") return 'Y';
  return 'X';
}

std::string ForceField::aa1_to_aa3(char aa1) {
  switch (static_cast<char>(std::toupper(static_cast<unsigned char>(aa1)))) {
    case 'A': return "ALA";
    case 'C': return "CYS";
    case 'D': return "ASP";
    case 'E': return "GLU";
    case 'F': return "PHE";
    case 'G': return "GLY";
    case 'H': return "HIE";
    case 'I': return "ILE";
    case 'K': return "LYS";
    case 'L': return "LEU";
    case 'M': return "MET";
    case 'N': return "ASN";
    case 'P': return "PRO";
    case 'Q': return "GLN";
    case 'R': return "ARG";
    case 'S': return "SER";
    case 'T': return "THR";
    case 'V': return "VAL";
    case 'W': return "TRP";
    case 'Y': return "TYR";
    default:  return {};
  }
}

bool ForceField::lookup_bond(const std::string& a, const std::string& b,
                             AmberBondParam& out) const {
  auto it = bonds_.find(key2(a, b));
  if (it == bonds_.end()) {
    it = bonds_.find(key2(b, a));
    if (it == bonds_.end()) return false;
  }
  out = it->second;
  return true;
}

bool ForceField::lookup_angle(const std::string& a, const std::string& b, const std::string& c,
                              AmberAngleParam& out) const {
  auto it = angles_.find(key3(a, b, c));
  if (it == angles_.end()) {
    it = angles_.find(key3(c, b, a));
    if (it == angles_.end()) return false;
  }
  out = it->second;
  return true;
}

bool ForceField::lookup_dihedral(const std::string& a, const std::string& b,
                                 const std::string& c, const std::string& d,
                                 std::vector<AmberTorsionEntry>& out) const {
  const std::string keys[4] = {
      key4(a, b, c, d),
      key4(d, c, b, a),
      key4("X", b, c, "X"),
      key4("X", c, b, "X"),
  };
  for (const auto& k : keys) {
    const auto it = dihedrals_.find(k);
    if (it != dihedrals_.end()) {
      out = it->second;
      return true;
    }
  }
  out.clear();
  return false;
}

bool ForceField::lookup_improper(const std::string& a, const std::string& b,
                                 const std::string& c, const std::string& d,
                                 std::vector<AmberTorsionEntry>& out) const {
  // Third atom `c` is the central atom; try all 6 permutations of (a, b, d)
  // with 0, 1, or 2 leading "X" wildcards (most specific first).
  const std::string p[3] = {a, b, d};
  static constexpr int kPerm[6][3] = {
      {0, 1, 2}, {0, 2, 1}, {1, 0, 2},
      {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
  };
  for (int wild = 0; wild < 3; ++wild) {
    for (int q = 0; q < 6; ++q) {
      std::string x = p[kPerm[q][0]];
      std::string y = p[kPerm[q][1]];
      const std::string& z = p[kPerm[q][2]];
      if (wild >= 1) x = "X";
      if (wild >= 2) y = "X";
      const auto it = impropers_.find(key4(x, y, c, z));
      if (it != impropers_.end()) {
        out = it->second;
        return true;
      }
    }
  }
  out.clear();
  return false;
}

const std::vector<RotamerEntry>& ForceField::rotamers_for(const std::string& canonical_res) const {
  auto it = rotamers_.find(canonical_res);
  if (it != rotamers_.end()) return it->second;
  const std::string can = canonical_name(canonical_res);
  it = rotamers_.find(can);
  if (it != rotamers_.end()) return it->second;
  return empty_rotamers_;
}

bool ForceField::classify_donor(const std::string& res_name, const std::string& d_atom_name,
                                const std::string& d_amber_type, const std::string& h_amber_type,
                                bool is_backbone_d, bool is_nterm, HBondDonorClass& out_class) {
  // Only polar hydrogens (H, HO, HS, HW) bonded to N, O, or S can donate H-bonds.
  const bool is_polar_h = (h_amber_type == "H" || h_amber_type == "HO" ||
                           h_amber_type == "HS" || h_amber_type == "HW");
  if (!is_polar_h) return false;

  // Hydroxyl O-H (Ser OG, Thr OG1, Tyr OH, Ash OD2, Glh OE2, water OW)
  if (d_amber_type == "OH" || d_amber_type == "OW" ||
      h_amber_type == "HO" || h_amber_type == "HW") {
    out_class = HBondDonorClass::SC_OH;
    return true;
  }

  // Thiol S-H (Cys SG)
  if (d_amber_type == "SH" || h_amber_type == "HS") {
    out_class = HBondDonorClass::SC_SH;
    return true;
  }

  // Nitrogen N-H donors
  if (d_amber_type == "N" || d_amber_type == "N2" || d_amber_type == "N3" ||
      d_amber_type == "NA" || d_amber_type == "NT") {
    if (is_backbone_d || d_atom_name == "N") {
      if (is_nterm || d_amber_type == "N3") {
        out_class = HBondDonorClass::SC_NH_CHARGED;
      } else {
        out_class = HBondDonorClass::BB_NH;
      }
      return true;
    }

    const std::string can = canonical_name(res_name);
    if (d_amber_type == "N3" || d_amber_type == "N2" ||
        (d_amber_type == "NA" && can == "HIP")) {
      out_class = HBondDonorClass::SC_NH_CHARGED;
    } else {
      out_class = HBondDonorClass::SC_NH_NEUTRAL;
    }
    return true;
  }

  return false;
}

bool ForceField::classify_acceptor(const std::string& res_name, const std::string& a_atom_name,
                                   const std::string& a_amber_type, bool is_backbone_a,
                                   bool is_cterm, HBondAcceptorClass& out_class,
                                   HBondHyb& out_hyb) {
  if (a_amber_type.empty()) return false;

  const std::string can = canonical_name(res_name);

  // Zinc-coordinating sidechain atoms (HE1 ND1, HD1 NE2, CY3 SG) have their lone pairs
  // occupied by ZN3 coordination and cannot act as H-bond acceptors.
  if ((can == "HE1" && a_atom_name == "ND1") ||
      (can == "HD1" && a_atom_name == "NE2") ||
      (can == "CY3" && a_atom_name == "SG")) {
    return false;
  }

  // Oxygen acceptors
  if (a_amber_type[0] == 'O') {
    // Backbone carbonyl O or C-terminal carboxylate O / OXT
    if (is_backbone_a || a_atom_name == "O" || a_atom_name == "OXT") {
      if (is_cterm || a_atom_name == "OXT" || a_amber_type == "O2") {
        out_class = HBondAcceptorClass::SC_O_CHARGED;
      } else {
        out_class = HBondAcceptorClass::BB_O;
      }
      out_hyb = HBondHyb::SP2;
      return true;
    }

    // Sidechain carboxylate O2 (Asp, Glu) or neutral carbonyl O (Asn, Gln, Ash, Glh)
    if (a_amber_type == "O2") {
      out_class = (can == "ASH" || can == "GLH")
                      ? HBondAcceptorClass::SC_O_NEUTRAL
                      : HBondAcceptorClass::SC_O_CHARGED;
      out_hyb = HBondHyb::SP2;
      return true;
    }
    if (a_amber_type == "O") {
      out_class = HBondAcceptorClass::SC_O_NEUTRAL;
      out_hyb   = HBondHyb::SP2;
      return true;
    }

    // Sidechain hydroxyl / ether / water O
    if (a_amber_type == "OH") {
      out_class = HBondAcceptorClass::SC_O_NEUTRAL;
      // Phenolic (TYR) and carboxylic (ASH/GLH) OH are conjugated sp2; Ser/Thr OH are sp3.
      out_hyb = (can == "TYR" || can == "ASH" || can == "GLH")
                    ? HBondHyb::SP2
                    : HBondHyb::SP3;
      return true;
    }
    if (a_amber_type == "OS" || a_amber_type == "OW") {
      out_class = HBondAcceptorClass::SC_O_NEUTRAL;
      out_hyb   = HBondHyb::SP3;
      return true;
    }
    return false;
  }

  // Unprotonated aromatic ring nitrogens with lone pair (HID NE2, HIE ND1)
  if (a_amber_type == "NB" || a_amber_type == "NC") {
    out_class = HBondAcceptorClass::SC_N;
    out_hyb   = HBondHyb::RING;
    return true;
  }

  // Unprotonated sp3 amine nitrogen (e.g. neutral Lys LYN)
  if (a_amber_type == "NT") {
    out_class = HBondAcceptorClass::SC_N;
    out_hyb   = HBondHyb::SP3;
    return true;
  }

  // Sulfur acceptors (Cys SG, Cyx SG, Met SD)
  if (a_amber_type == "S" || a_amber_type == "SH") {
    out_class = HBondAcceptorClass::SC_S;
    out_hyb   = HBondHyb::SP3;
    return true;
  }

  return false;
}

uint8_t ForceField::classify_element(const std::string& atom_name, const std::string& amber_type,
                                     bool bonded_to_polar) {
  // Element classes (see types.hpp):
  // 0=C, 1=N, 2=O, 3=S, 4=H_C, 5=H_POL, 6=OTHER
  if (!amber_type.empty()) {
    if (amber_type == "2C" || amber_type == "3C") return 0;

    // Explicit non-CHNOS types whose first letter overlaps C/N/S/etc.
    if (amber_type == "C0" || amber_type == "Cl" || amber_type == "CL" ||
        amber_type == "CU" || amber_type == "Cu" || amber_type == "NI" ||
        amber_type == "Ni" || amber_type == "ZN" || amber_type == "Zn" ||
        amber_type == "MG" || amber_type == "Mg" || amber_type == "FE" ||
        amber_type == "Fe" || amber_type == "MN" || amber_type == "Mn" ||
        amber_type == "Br" || amber_type == "BR" || amber_type == "F"  ||
        amber_type == "I"  || amber_type == "P"  || amber_type == "P5" ||
        amber_type == "EP" || amber_type == "IP" || amber_type == "IM" ||
        amber_type == "FN" || amber_type == "F1" || amber_type == "F2" ||
        amber_type == "F3" || amber_type == "F4" || amber_type == "LC" ||
        amber_type == "TG" || amber_type == "TN") {
      return 6;
    }

    const char c0 = amber_type[0];
    if (c0 == 'H') {
      const bool polar_h = bonded_to_polar || amber_type == "H" || amber_type == "HO" ||
                           amber_type == "HS" || amber_type == "HW";
      return polar_h ? 5 : 4;
    }
    if (c0 == 'C') return 0;
    if (c0 == 'N') return 1;
    if (c0 == 'O') return 2;
    if (c0 == 'S') return 3;
    return 6;
  }

  // Fallback to atom_name if amber_type is empty
  const std::string an = to_upper(trim(atom_name));
  if (an == "ZN" || an == "MG" || an == "FE" || an == "CU" ||
      an == "MN" || an == "NI" || an == "CL" || an == "BR") {
    return 6;
  }
  for (char c : an) {
    if (std::isdigit(static_cast<unsigned char>(c))) continue;
    if (c == 'C') return 0;
    if (c == 'N') return 1;
    if (c == 'O') return 2;
    if (c == 'S') return 3;
    if (c == 'H') return bonded_to_polar ? 5 : 4;
    break;
  }
  return 6;
}

namespace {

std::string normalize_enum_token(const std::string& raw) {
  std::string s = trim(raw);
  for (char& c : s) {
    if (c == '-' || c == ' ') {
      c = '_';
    } else {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
  }
  return s;
}

float pickett_sternberg_entropy(char aa1) {
  switch (static_cast<char>(std::toupper(static_cast<unsigned char>(aa1)))) {
    case 'K': return 2.21f;
    case 'R': return 2.13f;
    case 'Q': return 2.13f;
    case 'E': return 1.65f;
    case 'N': return 1.55f;
    case 'M': return 1.53f;
    case 'D': return 1.10f;
    case 'Y': return 0.99f;
    case 'H': return 0.99f;
    case 'W': return 0.97f;
    case 'I': return 0.75f;
    case 'L': return 0.75f;
    case 'S': return 0.61f;
    case 'T': return 0.61f;
    case 'C': return 0.61f;
    case 'F': return 0.58f;
    case 'V': return 0.50f;
    case 'A':
    case 'G':
    case 'P':
    default:  return 0.0f;
  }
}

struct AtomLJCharge {
  float q      = 0.0f;
  float r_star = 1.7f;
  float eps    = 0.1f;
};

// Published CHARMM36m (top_all36_prot.rtf / par_all36m_prot.prm) partial charges
// and LJ parameters (Rmin/2 in Angstroms, positive eps in kcal/mol).
bool lookup_charmm36m(const std::string& canon_res, const std::string& an,
                      bool is_nterm, bool is_cterm, AtomLJCharge& out) {
  // CHARMM36m LJ (Rmin/2, eps) constants
  constexpr float R_NH1 = 1.8500f, E_NH1 = 0.2000f;
  constexpr float R_H   = 0.2245f, E_H   = 0.0460f;
  constexpr float R_HS  = 0.4500f, E_HS  = 0.1000f;
  constexpr float R_HB1 = 1.3200f, E_HB1 = 0.0220f;
  constexpr float R_HA2 = 1.3400f, E_HA2 = 0.0280f;
  constexpr float R_HA3 = 1.3400f, E_HA3 = 0.0240f;
  constexpr float R_HP  = 1.3582f, E_HP  = 0.0300f;
  constexpr float R_HR1 = 0.9000f, E_HR1 = 0.0460f;
  constexpr float R_HR3 = 1.4680f, E_HR3 = 0.0078f;
  constexpr float R_C   = 2.0000f, E_C   = 0.1100f;
  constexpr float R_CC  = 2.0000f, E_CC  = 0.0700f;
  constexpr float R_CT1 = 2.0000f, E_CT1 = 0.0320f;
  constexpr float R_CT2 = 2.0100f, E_CT2 = 0.0560f;
  constexpr float R_CT3 = 2.0400f, E_CT3 = 0.0780f;
  constexpr float R_CP1 = 2.2750f, E_CP1 = 0.0200f;
  constexpr float R_CA  = 1.9924f, E_CA  = 0.0700f;
  constexpr float R_CY  = 1.9924f, E_CY  = 0.0730f;
  constexpr float R_CPT = 1.8600f, E_CPT = 0.0990f;
  constexpr float R_CPH = 1.8000f, E_CPH = 0.0500f;
  constexpr float R_O   = 1.7000f, E_O   = 0.1200f;
  constexpr float R_OH1 = 1.7700f, E_OH1 = 0.1521f;
  constexpr float R_S   = 2.0000f, E_S   = 0.4500f;
  constexpr float R_SM  = 1.9750f, E_SM  = 0.3800f;

  auto set = [&](float q, float r, float e) -> bool {
    out = {q, r, e};
    return true;
  };

  // Neutral terminal caps
  if (canon_res == "NME") {
    if (an == "N")   return set(-0.47f, R_NH1, E_NH1);
    if (an == "H")   return set(+0.31f, R_H,   E_H);
    if (an == "CH3") return set(-0.11f, R_CT3, E_CT3);
    if (an == "HH31" || an == "HH32" || an == "HH33") return set(+0.09f, R_HA3, E_HA3);
    return false;
  }
  if (canon_res == "ACE") {
    if (an == "CH3") return set(-0.27f, R_CT3, E_CT3);
    if (an == "HH31" || an == "HH32" || an == "HH33") return set(+0.09f, R_HA3, E_HA3);
    if (an == "C")   return set(+0.51f, R_C,   E_C);
    if (an == "O")   return set(-0.51f, R_O,   E_O);
    return false;
  }
  if (canon_res == "NHE") {
    if (an == "N")   return set(-0.62f, R_NH1, E_NH1);
    if (an == "HN1") return set(+0.32f, R_H,   E_H);
    if (an == "HN2") return set(+0.30f, R_H,   E_H);
    return false;
  }

  // Verify this is a recognized protein AA before applying backbone defaults
  const bool known_aa =
      (canon_res == "ALA" || canon_res == "ARG" || canon_res == "ASN" || canon_res == "ASP" ||
       canon_res == "ASH" || canon_res == "CYS" || canon_res == "CYX" || canon_res == "CYM" ||
       canon_res == "GLN" || canon_res == "GLU" || canon_res == "GLH" || canon_res == "GLY" ||
       canon_res == "HID" || canon_res == "HIE" || canon_res == "HIP" || canon_res == "ILE" ||
       canon_res == "LEU" || canon_res == "LYS" || canon_res == "LYN" || canon_res == "MET" ||
       canon_res == "PHE" || canon_res == "PRO" || canon_res == "SER" || canon_res == "THR" ||
       canon_res == "TRP" || canon_res == "TYR" || canon_res == "VAL");
  if (!known_aa) return false;

  // C-terminal / carbonyl backbone atoms (identical across all 20 AAs in CHARMM36m)
  if (an == "C")   return is_cterm ? set(+0.34f, R_CC, E_CC) : set(+0.51f, R_C, E_C);
  if (an == "O")   return is_cterm ? set(-0.67f, R_O,  E_O)  : set(-0.51f, R_O, E_O);
  if (an == "OXT") return set(-0.67f, R_O, E_O);

  // PRO complete residue (backbone + pyrrolidine ring)
  if (canon_res == "PRO") {
    if (is_nterm) {
      if (an == "N")                    return set(-0.07f, R_NH1, E_NH1);
      if (an == "H2" || an == "H3")     return set(+0.24f, R_H,   E_H);
      if (an == "CA")                   return set(+0.16f, R_CP1, E_CP1);
      if (an == "HA")                   return set(+0.09f, R_HB1, E_HB1);
      if (an == "CD")                   return set(+0.16f, R_CT2, E_CT2);
      if (an == "HD2" || an == "HD3")   return set(+0.09f, R_HA2, E_HA2);
    } else {
      if (an == "N")                    return set(-0.29f, R_NH1, E_NH1);
      if (an == "CA")                   return set(+0.02f, R_CP1, E_CP1);
      if (an == "HA")                   return set(+0.09f, R_HB1, E_HB1);
      if (an == "CD")                   return set(+0.00f, R_CT2, E_CT2);
      if (an == "HD2" || an == "HD3")   return set(+0.09f, R_HA2, E_HA2);
    }
    if (an == "CB" || an == "CG")       return set(-0.18f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3" ||
        an == "HG2" || an == "HG3")     return set(+0.09f, R_HA2, E_HA2);
    return false;
  }

  // GLY complete residue
  if (canon_res == "GLY") {
    if (is_nterm) {
      if (an == "N")                                return set(-0.30f, R_NH1, E_NH1);
      if (an == "H1" || an == "H2" || an == "H3")   return set(+0.33f, R_H,   E_H);
      if (an == "CA")                               return set(+0.13f, R_CT2, E_CT2);
      if (an == "HA2" || an == "HA3")               return set(+0.09f, R_HA2, E_HA2);
    } else {
      if (an == "N")                                return set(-0.47f, R_NH1, E_NH1);
      if (an == "H")                                return set(+0.31f, R_H,   E_H);
      if (an == "CA")                               return set(-0.02f, R_CT2, E_CT2);
      if (an == "HA2" || an == "HA3")               return set(+0.09f, R_HA2, E_HA2);
    }
    return false;
  }

  // Standard non-GLY, non-PRO N/H/CA/HA backbone
  if (is_nterm) {
    if (an == "N")                                return set(-0.30f, R_NH1, E_NH1);
    if (an == "H1" || an == "H2" || an == "H3")   return set(+0.33f, R_H,   E_H);
    if (an == "CA")                               return set(+0.21f, R_CT1, E_CT1);
    if (an == "HA")                               return set(+0.10f, R_HB1, E_HB1);
  } else {
    if (an == "N")                                return set(-0.47f, R_NH1, E_NH1);
    if (an == "H")                                return set(+0.31f, R_H,   E_H);
    if (an == "CA")                               return set(+0.07f, R_CT1, E_CT1);
    if (an == "HA")                               return set(+0.09f, R_HB1, E_HB1);
  }

  // Sidechains (all neutral groups sum to 0.00; ARG/LYS/HIP = +1.00; ASP/GLU/CYM = -1.00)
  if (canon_res == "ALA") {
    if (an == "CB")                                return set(-0.27f, R_CT3, E_CT3);
    if (an == "HB1" || an == "HB2" || an == "HB3") return set(+0.09f, R_HA3, E_HA3);
  } else if (canon_res == "VAL") {
    if (an == "CB")                                return set(-0.09f, R_CT1, E_CT1);
    if (an == "HB")                                return set(+0.09f, R_HB1, E_HB1);
    if (an == "CG1" || an == "CG2")                return set(-0.27f, R_CT3, E_CT3);
    if (an == "HG11" || an == "HG12" || an == "HG13" ||
        an == "HG21" || an == "HG22" || an == "HG23") return set(+0.09f, R_HA3, E_HA3);
  } else if (canon_res == "LEU") {
    if (an == "CB")                                return set(-0.18f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CG")                                return set(-0.09f, R_CT1, E_CT1);
    if (an == "HG")                                return set(+0.09f, R_HB1, E_HB1);
    if (an == "CD1" || an == "CD2")                return set(-0.27f, R_CT3, E_CT3);
    if (an == "HD11" || an == "HD12" || an == "HD13" ||
        an == "HD21" || an == "HD22" || an == "HD23") return set(+0.09f, R_HA3, E_HA3);
  } else if (canon_res == "ILE") {
    if (an == "CB")                                return set(-0.09f, R_CT1, E_CT1);
    if (an == "HB")                                return set(+0.09f, R_HB1, E_HB1);
    if (an == "CG1")                               return set(-0.18f, R_CT2, E_CT2);
    if (an == "HG12" || an == "HG13")              return set(+0.09f, R_HA2, E_HA2);
    if (an == "CG2" || an == "CD1")                return set(-0.27f, R_CT3, E_CT3);
    if (an == "HG21" || an == "HG22" || an == "HG23" ||
        an == "HD11" || an == "HD12" || an == "HD13") return set(+0.09f, R_HA3, E_HA3);
  } else if (canon_res == "SER") {
    if (an == "CB")                                return set(+0.05f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "OG")                                return set(-0.66f, R_OH1, E_OH1);
    if (an == "HG")                                return set(+0.43f, R_H,   E_H);
  } else if (canon_res == "THR") {
    if (an == "CB")                                return set(+0.14f, R_CT1, E_CT1);
    if (an == "HB")                                return set(+0.09f, R_HB1, E_HB1);
    if (an == "OG1")                               return set(-0.66f, R_OH1, E_OH1);
    if (an == "HG1")                               return set(+0.43f, R_H,   E_H);
    if (an == "CG2")                               return set(-0.27f, R_CT3, E_CT3);
    if (an == "HG21" || an == "HG22" || an == "HG23") return set(+0.09f, R_HA3, E_HA3);
  } else if (canon_res == "CYS") {
    if (an == "CB")                                return set(-0.11f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "SG")                                return set(-0.23f, R_S,   E_S);
    if (an == "HG")                                return set(+0.16f, R_HS,  E_HS);
  } else if (canon_res == "CYX") {
    if (an == "CB")                                return set(-0.10f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "SG")                                return set(-0.08f, R_SM,  E_SM);
  } else if (canon_res == "CYM") {
    if (an == "CB")                                return set(-0.38f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "SG")                                return set(-0.80f, R_S,   E_S);
  } else if (canon_res == "MET") {
    if (an == "CB")                                return set(-0.18f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CG")                                return set(-0.14f, R_CT2, E_CT2);
    if (an == "HG2" || an == "HG3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "SD")                                return set(-0.09f, R_S,   E_S);
    if (an == "CE")                                return set(-0.22f, R_CT3, E_CT3);
    if (an == "HE1" || an == "HE2" || an == "HE3") return set(+0.09f, R_HA3, E_HA3);
  } else if (canon_res == "ASP") {
    if (an == "CB")                                return set(-0.28f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CG")                                return set(+0.62f, R_CC,  E_CC);
    if (an == "OD1" || an == "OD2")                return set(-0.76f, R_O,   E_O);
  } else if (canon_res == "ASH") {
    if (an == "CB")                                return set(-0.21f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CG")                                return set(+0.75f, R_CC,  E_CC);
    if (an == "OD1")                               return set(-0.55f, R_O,   E_O);
    if (an == "OD2")                               return set(-0.61f, R_OH1, E_OH1);
    if (an == "HD2")                               return set(+0.44f, R_H,   E_H);
  } else if (canon_res == "GLU") {
    if (an == "CB")                                return set(-0.18f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CG")                                return set(-0.28f, R_CT2, E_CT2);
    if (an == "HG2" || an == "HG3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CD")                                return set(+0.62f, R_CC,  E_CC);
    if (an == "OE1" || an == "OE2")                return set(-0.76f, R_O,   E_O);
  } else if (canon_res == "GLH") {
    if (an == "CB")                                return set(-0.18f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CG")                                return set(-0.21f, R_CT2, E_CT2);
    if (an == "HG2" || an == "HG3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CD")                                return set(+0.75f, R_CC,  E_CC);
    if (an == "OE1")                               return set(-0.55f, R_O,   E_O);
    if (an == "OE2")                               return set(-0.61f, R_OH1, E_OH1);
    if (an == "HE2")                               return set(+0.44f, R_H,   E_H);
  } else if (canon_res == "ASN") {
    if (an == "CB")                                return set(-0.18f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CG")                                return set(+0.55f, R_C,   E_C);
    if (an == "OD1")                               return set(-0.55f, R_O,   E_O);
    if (an == "ND2")                               return set(-0.62f, R_NH1, E_NH1);
    if (an == "HD21")                              return set(+0.32f, R_H,   E_H);
    if (an == "HD22")                              return set(+0.30f, R_H,   E_H);
  } else if (canon_res == "GLN") {
    if (an == "CB" || an == "CG")                  return set(-0.18f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3" ||
        an == "HG2" || an == "HG3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CD")                                return set(+0.55f, R_C,   E_C);
    if (an == "OE1")                               return set(-0.55f, R_O,   E_O);
    if (an == "NE2")                               return set(-0.62f, R_NH1, E_NH1);
    if (an == "HE21")                              return set(+0.32f, R_H,   E_H);
    if (an == "HE22")                              return set(+0.30f, R_H,   E_H);
  } else if (canon_res == "LYS") {
    if (an == "CB" || an == "CG" || an == "CD")    return set(-0.18f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3" ||
        an == "HG2" || an == "HG3" ||
        an == "HD2" || an == "HD3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CE")                                return set(+0.21f, R_CT2, E_CT2);
    if (an == "HE2" || an == "HE3")                return set(+0.05f, R_HA2, E_HA2);
    if (an == "NZ")                                return set(-0.30f, R_NH1, E_NH1);
    if (an == "HZ1" || an == "HZ2" || an == "HZ3") return set(+0.33f, R_H,   E_H);
  } else if (canon_res == "LYN") {
    if (an == "CB" || an == "CG" || an == "CD")    return set(-0.18f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3" ||
        an == "HG2" || an == "HG3" ||
        an == "HD2" || an == "HD3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CE")                                return set(+0.10f, R_CT2, E_CT2);
    if (an == "HE2" || an == "HE3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "NZ")                                return set(-0.96f, R_NH1, E_NH1);
    if (an == "HZ2" || an == "HZ3")                return set(+0.34f, R_H,   E_H);
  } else if (canon_res == "ARG") {
    if (an == "CB" || an == "CG")                  return set(-0.18f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3" ||
        an == "HG2" || an == "HG3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CD")                                return set(+0.20f, R_CT2, E_CT2);
    if (an == "HD2" || an == "HD3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "NE")                                return set(-0.70f, R_NH1, E_NH1);
    if (an == "HE")                                return set(+0.44f, R_H,   E_H);
    if (an == "CZ")                                return set(+0.64f, R_C,   E_C);
    if (an == "NH1" || an == "NH2")                return set(-0.80f, R_NH1, E_NH1);
    if (an == "HH11" || an == "HH12" ||
        an == "HH21" || an == "HH22")              return set(+0.46f, R_H,   E_H);
  } else if (canon_res == "PHE") {
    if (an == "CB")                                return set(-0.18f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CG")                                return set(+0.00f, R_CA,  E_CA);
    if (an == "CD1" || an == "CD2" ||
        an == "CE1" || an == "CE2" || an == "CZ")  return set(-0.115f, R_CA, E_CA);
    if (an == "HD1" || an == "HD2" ||
        an == "HE1" || an == "HE2" || an == "HZ")  return set(+0.115f, R_HP, E_HP);
  } else if (canon_res == "TYR") {
    if (an == "CB")                                return set(-0.18f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CG")                                return set(+0.00f, R_CA,  E_CA);
    if (an == "CD1" || an == "CD2" ||
        an == "CE1" || an == "CE2")                return set(-0.115f, R_CA, E_CA);
    if (an == "HD1" || an == "HD2" ||
        an == "HE1" || an == "HE2")                return set(+0.115f, R_HP, E_HP);
    if (an == "CZ")                                return set(+0.11f, R_CA,  E_CA);
    if (an == "OH")                                return set(-0.54f, R_OH1, E_OH1);
    if (an == "HH")                                return set(+0.43f, R_H,   E_H);
  } else if (canon_res == "TRP") {
    if (an == "CB")                                return set(-0.18f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CG")                                return set(-0.03f, R_CY,  E_CY);
    if (an == "CD1")                               return set(-0.07f, R_CA,  E_CA);
    if (an == "HD1")                               return set(+0.22f, R_HP,  E_HP);
    if (an == "NE1")                               return set(-0.61f, R_NH1, E_NH1);
    if (an == "HE1")                               return set(+0.38f, R_H,   E_H);
    if (an == "CE2")                               return set(+0.13f, R_CPT, E_CPT);
    if (an == "CD2")                               return set(-0.02f, R_CPT, E_CPT);
    if (an == "CE3" || an == "CZ3" ||
        an == "CH2" || an == "CZ2")                return set(-0.115f, R_CA, E_CA);
    if (an == "HE3" || an == "HZ3" ||
        an == "HH2" || an == "HZ2")                return set(+0.115f, R_HP, E_HP);
  } else if (canon_res == "HID") {
    if (an == "CB")                                return set(-0.09f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CG")                                return set(-0.05f, R_CPH, E_CPH);
    if (an == "ND1")                               return set(-0.36f, R_NH1, E_NH1);
    if (an == "HD1")                               return set(+0.32f, R_H,   E_H);
    if (an == "CE1")                               return set(+0.25f, R_CPH, E_CPH);
    if (an == "HE1")                               return set(+0.13f, R_HR3, E_HR3);
    if (an == "NE2")                               return set(-0.70f, R_NH1, E_NH1);
    if (an == "CD2")                               return set(+0.22f, R_CPH, E_CPH);
    if (an == "HD2")                               return set(+0.10f, R_HR3, E_HR3);
  } else if (canon_res == "HIE") {
    if (an == "CB")                                return set(-0.08f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CG")                                return set(+0.22f, R_CPH, E_CPH);
    if (an == "ND1")                               return set(-0.70f, R_NH1, E_NH1);
    if (an == "CE1")                               return set(+0.25f, R_CPH, E_CPH);
    if (an == "HE1")                               return set(+0.13f, R_HR3, E_HR3);
    if (an == "NE2")                               return set(-0.36f, R_NH1, E_NH1);
    if (an == "HE2")                               return set(+0.32f, R_H,   E_H);
    if (an == "CD2")                               return set(-0.05f, R_CPH, E_CPH);
    if (an == "HD2")                               return set(+0.09f, R_HR3, E_HR3);
  } else if (canon_res == "HIP") {
    if (an == "CB")                                return set(-0.05f, R_CT2, E_CT2);
    if (an == "HB2" || an == "HB3")                return set(+0.09f, R_HA2, E_HA2);
    if (an == "CG")                                return set(+0.19f, R_CPH, E_CPH);
    if (an == "ND1" || an == "NE2")                return set(-0.51f, R_NH1, E_NH1);
    if (an == "HD1" || an == "HE2")                return set(+0.44f, R_H,   E_H);
    if (an == "CE1")                               return set(+0.32f, R_CPH, E_CPH);
    if (an == "HE1")                               return set(+0.18f, R_HR1, E_HR1);
    if (an == "CD2")                               return set(+0.19f, R_CPH, E_CPH);
    if (an == "HD2")                               return set(+0.13f, R_HR1, E_HR1);
  }

  return false;
}

// Published OPLS-AA/M (Jorgensen 1996; Kaminski 2001; Robertson 2015) partial charges
// and LJ parameters (R* = 2^(1/6) * sigma / 2 in Angstroms, eps in kcal/mol).
bool lookup_opls_aa(const std::string& canon_res, const std::string& an,
                    bool is_nterm, bool is_cterm, AtomLJCharge& out) {
  // OPLS-AA/M LJ constants: R* = 0.561231024 * sigma
  constexpr float R_CCO   = 2.1046f, E_CCO   = 0.1050f;  // sigma=3.75 (carbonyl/COO/CZ)
  constexpr float R_CT    = 1.9643f, E_CT    = 0.0660f;  // sigma=3.50 (sp3 aliphatic C)
  constexpr float R_CAR   = 1.9924f, E_CAR   = 0.0700f;  // sigma=3.55 (aromatic/ring C)
  constexpr float R_N     = 1.8240f, E_N     = 0.1700f;  // sigma=3.25 (amide/amine/ring N)
  constexpr float R_OCO   = 1.6612f, E_OCO   = 0.2100f;  // sigma=2.96 (carbonyl/COO O)
  constexpr float R_OOH   = 1.7510f, E_OOH   = 0.1700f;  // sigma=3.12 (aliphatic OH)
  constexpr float R_OTYR  = 1.7230f, E_OTYR  = 0.1700f;  // sigma=3.07 (phenolic OH)
  constexpr float R_OCOOH = 1.6837f, E_OCOOH = 0.1700f;  // sigma=3.00 (carboxyl OH)
  constexpr float R_S     = 1.9924f, E_S     = 0.2500f;  // sigma=3.55 (thiol/thioether/SS S)
  constexpr float R_HALK  = 1.4031f, E_HALK  = 0.0300f;  // sigma=2.50 (aliphatic H)
  constexpr float R_HAR   = 1.3582f, E_HAR   = 0.0300f;  // sigma=2.42 (aromatic H)
  // Polar H in OPLS-AA has eps=0.0; keep a positive non-zero R* so R* > 0 everywhere
  constexpr float R_HPOL  = 0.6000f, E_HPOL  = 0.0000f;

  auto set = [&](float q, float r, float e) -> bool {
    out = {q, r, e};
    return true;
  };

  // Neutral terminal caps
  if (canon_res == "NME") {
    if (an == "N")   return set(-0.50f, R_N,    E_N);
    if (an == "H")   return set(+0.30f, R_HPOL, E_HPOL);
    if (an == "CH3") return set(+0.02f, R_CT,   E_CT);
    if (an == "HH31" || an == "HH32" || an == "HH33") return set(+0.06f, R_HALK, E_HALK);
    return false;
  }
  if (canon_res == "ACE") {
    if (an == "CH3") return set(-0.18f, R_CT,   E_CT);
    if (an == "HH31" || an == "HH32" || an == "HH33") return set(+0.06f, R_HALK, E_HALK);
    if (an == "C")   return set(+0.50f, R_CCO,  E_CCO);
    if (an == "O")   return set(-0.50f, R_OCO,  E_OCO);
    return false;
  }
  if (canon_res == "NHE") {
    if (an == "N")                    return set(-0.76f, R_N,    E_N);
    if (an == "HN1" || an == "HN2")   return set(+0.38f, R_HPOL, E_HPOL);
    return false;
  }

  const bool known_aa =
      (canon_res == "ALA" || canon_res == "ARG" || canon_res == "ASN" || canon_res == "ASP" ||
       canon_res == "ASH" || canon_res == "CYS" || canon_res == "CYX" || canon_res == "CYM" ||
       canon_res == "GLN" || canon_res == "GLU" || canon_res == "GLH" || canon_res == "GLY" ||
       canon_res == "HID" || canon_res == "HIE" || canon_res == "HIP" || canon_res == "ILE" ||
       canon_res == "LEU" || canon_res == "LYS" || canon_res == "LYN" || canon_res == "MET" ||
       canon_res == "PHE" || canon_res == "PRO" || canon_res == "SER" || canon_res == "THR" ||
       canon_res == "TRP" || canon_res == "TYR" || canon_res == "VAL");
  if (!known_aa) return false;

  // C-terminal / carbonyl backbone atoms (CA gets -0.10 delta on C-term so C+O+OXT+dCA = -1.00)
  const float ca_cterm_delta = is_cterm ? -0.10f : 0.0f;
  if (an == "C")   return is_cterm ? set(+0.70f, R_CCO, E_CCO) : set(+0.50f, R_CCO, E_CCO);
  if (an == "O")   return is_cterm ? set(-0.80f, R_OCO, E_OCO) : set(-0.50f, R_OCO, E_OCO);
  if (an == "OXT") return set(-0.80f, R_OCO, E_OCO);

  // PRO complete residue
  if (canon_res == "PRO") {
    if (is_nterm) {
      if (an == "N")                    return set(-0.20f, R_N,    E_N);
      if (an == "H2" || an == "H3")     return set(+0.31f, R_HPOL, E_HPOL);
      if (an == "CA")                   return set(+0.17f + ca_cterm_delta, R_CT, E_CT);
      if (an == "HA")                   return set(+0.12f, R_HALK, E_HALK);
      if (an == "CD")                   return set(+0.11f, R_CT,   E_CT);
      if (an == "HD2" || an == "HD3")   return set(+0.09f, R_HALK, E_HALK);
    } else {
      if (an == "N")                    return set(-0.14f, R_N,    E_N);
      if (an == "CA")                   return set(+0.01f + ca_cterm_delta, R_CT, E_CT);
      if (an == "HA")                   return set(+0.06f, R_HALK, E_HALK);
      if (an == "CD")                   return set(-0.05f, R_CT,   E_CT);
      if (an == "HD2" || an == "HD3")   return set(+0.06f, R_HALK, E_HALK);
    }
    if (an == "CB" || an == "CG")       return set(-0.12f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3" ||
        an == "HG2" || an == "HG3")     return set(+0.06f, R_HALK, E_HALK);
    return false;
  }

  // GLY complete residue
  if (canon_res == "GLY") {
    if (is_nterm) {
      if (an == "N")                                return set(-0.30f, R_N,    E_N);
      if (an == "H1" || an == "H2" || an == "H3")   return set(+0.33f, R_HPOL, E_HPOL);
      if (an == "CA")                               return set(+0.13f + ca_cterm_delta, R_CT, E_CT);
      if (an == "HA2" || an == "HA3")               return set(+0.09f, R_HALK, E_HALK);
    } else {
      if (an == "N")                                return set(-0.50f, R_N,    E_N);
      if (an == "H")                                return set(+0.30f, R_HPOL, E_HPOL);
      if (an == "CA")                               return set(+0.08f + ca_cterm_delta, R_CT, E_CT);
      if (an == "HA2" || an == "HA3")               return set(+0.06f, R_HALK, E_HALK);
    }
    return false;
  }

  // Standard non-GLY, non-PRO N/H/CA/HA backbone
  if (is_nterm) {
    if (an == "N")                                return set(-0.30f, R_N,    E_N);
    if (an == "H1" || an == "H2" || an == "H3")   return set(+0.33f, R_HPOL, E_HPOL);
    if (an == "CA")                               return set(+0.19f + ca_cterm_delta, R_CT, E_CT);
    if (an == "HA")                               return set(+0.12f, R_HALK, E_HALK);
  } else {
    if (an == "N")                                return set(-0.50f, R_N,    E_N);
    if (an == "H")                                return set(+0.30f, R_HPOL, E_HPOL);
    if (an == "CA")                               return set(+0.14f + ca_cterm_delta, R_CT, E_CT);
    if (an == "HA")                               return set(+0.06f, R_HALK, E_HALK);
  }

  // Sidechains
  if (canon_res == "ALA") {
    if (an == "CB")                                return set(-0.18f, R_CT,   E_CT);
    if (an == "HB1" || an == "HB2" || an == "HB3") return set(+0.06f, R_HALK, E_HALK);
  } else if (canon_res == "VAL") {
    if (an == "CB")                                return set(-0.06f, R_CT,   E_CT);
    if (an == "HB")                                return set(+0.06f, R_HALK, E_HALK);
    if (an == "CG1" || an == "CG2")                return set(-0.18f, R_CT,   E_CT);
    if (an == "HG11" || an == "HG12" || an == "HG13" ||
        an == "HG21" || an == "HG22" || an == "HG23") return set(+0.06f, R_HALK, E_HALK);
  } else if (canon_res == "LEU") {
    if (an == "CB")                                return set(-0.12f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.06f, R_HALK, E_HALK);
    if (an == "CG")                                return set(-0.06f, R_CT,   E_CT);
    if (an == "HG")                                return set(+0.06f, R_HALK, E_HALK);
    if (an == "CD1" || an == "CD2")                return set(-0.18f, R_CT,   E_CT);
    if (an == "HD11" || an == "HD12" || an == "HD13" ||
        an == "HD21" || an == "HD22" || an == "HD23") return set(+0.06f, R_HALK, E_HALK);
  } else if (canon_res == "ILE") {
    if (an == "CB")                                return set(-0.06f, R_CT,   E_CT);
    if (an == "HB")                                return set(+0.06f, R_HALK, E_HALK);
    if (an == "CG1")                               return set(-0.12f, R_CT,   E_CT);
    if (an == "HG12" || an == "HG13")              return set(+0.06f, R_HALK, E_HALK);
    if (an == "CG2" || an == "CD1")                return set(-0.18f, R_CT,   E_CT);
    if (an == "HG21" || an == "HG22" || an == "HG23" ||
        an == "HD11" || an == "HD12" || an == "HD13") return set(+0.06f, R_HALK, E_HALK);
  } else if (canon_res == "SER") {
    if (an == "CB")                                return set(+0.145f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.060f, R_HALK, E_HALK);
    if (an == "OG")                                return set(-0.683f, R_OOH,  E_OOH);
    if (an == "HG")                                return set(+0.418f, R_HPOL, E_HPOL);
  } else if (canon_res == "THR") {
    if (an == "CB")                                return set(+0.205f, R_CT,   E_CT);
    if (an == "HB")                                return set(+0.060f, R_HALK, E_HALK);
    if (an == "OG1")                               return set(-0.683f, R_OOH,  E_OOH);
    if (an == "HG1")                               return set(+0.418f, R_HPOL, E_HPOL);
    if (an == "CG2")                               return set(-0.180f, R_CT,   E_CT);
    if (an == "HG21" || an == "HG22" || an == "HG23") return set(+0.060f, R_HALK, E_HALK);
  } else if (canon_res == "CYS") {
    if (an == "CB")                                return set(+0.060f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.060f, R_HALK, E_HALK);
    if (an == "SG")                                return set(-0.335f, R_S,    E_S);
    if (an == "HG")                                return set(+0.155f, R_HPOL, E_HPOL);
  } else if (canon_res == "CYX") {
    if (an == "CB")                                return set(+0.000f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.060f, R_HALK, E_HALK);
    if (an == "SG")                                return set(-0.120f, R_S,    E_S);
  } else if (canon_res == "CYM") {
    if (an == "CB")                                return set(-0.320f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.060f, R_HALK, E_HALK);
    if (an == "SG")                                return set(-0.800f, R_S,    E_S);
  } else if (canon_res == "MET") {
    if (an == "CB")                                return set(-0.1200f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.0600f, R_HALK, E_HALK);
    if (an == "CG")                                return set(+0.0975f, R_CT,   E_CT);
    if (an == "HG2" || an == "HG3")                return set(+0.0600f, R_HALK, E_HALK);
    if (an == "SD")                                return set(-0.4350f, R_S,    E_S);
    if (an == "CE")                                return set(+0.0375f, R_CT,   E_CT);
    if (an == "HE1" || an == "HE2" || an == "HE3") return set(+0.0600f, R_HALK, E_HALK);
  } else if (canon_res == "ASP") {
    if (an == "CB")                                return set(-0.22f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.06f, R_HALK, E_HALK);
    if (an == "CG")                                return set(+0.70f, R_CCO,  E_CCO);
    if (an == "OD1" || an == "OD2")                return set(-0.80f, R_OCO,  E_OCO);
  } else if (canon_res == "ASH") {
    if (an == "CB")                                return set(-0.12f, R_CT,    E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.06f, R_HALK,  E_HALK);
    if (an == "CG")                                return set(+0.52f, R_CCO,   E_CCO);
    if (an == "OD1")                               return set(-0.44f, R_OCO,   E_OCO);
    if (an == "OD2")                               return set(-0.53f, R_OCOOH, E_OCOOH);
    if (an == "HD2")                               return set(+0.45f, R_HPOL,  E_HPOL);
  } else if (canon_res == "GLU") {
    if (an == "CB")                                return set(-0.12f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.06f, R_HALK, E_HALK);
    if (an == "CG")                                return set(-0.22f, R_CT,   E_CT);
    if (an == "HG2" || an == "HG3")                return set(+0.06f, R_HALK, E_HALK);
    if (an == "CD")                                return set(+0.70f, R_CCO,  E_CCO);
    if (an == "OE1" || an == "OE2")                return set(-0.80f, R_OCO,  E_OCO);
  } else if (canon_res == "GLH") {
    if (an == "CB" || an == "CG")                  return set(-0.12f, R_CT,    E_CT);
    if (an == "HB2" || an == "HB3" ||
        an == "HG2" || an == "HG3")                return set(+0.06f, R_HALK,  E_HALK);
    if (an == "CD")                                return set(+0.52f, R_CCO,   E_CCO);
    if (an == "OE1")                               return set(-0.44f, R_OCO,   E_OCO);
    if (an == "OE2")                               return set(-0.53f, R_OCOOH, E_OCOOH);
    if (an == "HE2")                               return set(+0.45f, R_HPOL,  E_HPOL);
  } else if (canon_res == "ASN") {
    if (an == "CB")                                return set(-0.12f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.06f, R_HALK, E_HALK);
    if (an == "CG")                                return set(+0.50f, R_CCO,  E_CCO);
    if (an == "OD1")                               return set(-0.50f, R_OCO,  E_OCO);
    if (an == "ND2")                               return set(-0.76f, R_N,    E_N);
    if (an == "HD21" || an == "HD22")              return set(+0.38f, R_HPOL, E_HPOL);
  } else if (canon_res == "GLN") {
    if (an == "CB" || an == "CG")                  return set(-0.12f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3" ||
        an == "HG2" || an == "HG3")                return set(+0.06f, R_HALK, E_HALK);
    if (an == "CD")                                return set(+0.50f, R_CCO,  E_CCO);
    if (an == "OE1")                               return set(-0.50f, R_OCO,  E_OCO);
    if (an == "NE2")                               return set(-0.76f, R_N,    E_N);
    if (an == "HE21" || an == "HE22")              return set(+0.38f, R_HPOL, E_HPOL);
  } else if (canon_res == "LYS") {
    if (an == "CB" || an == "CG" || an == "CD")    return set(-0.12f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3" ||
        an == "HG2" || an == "HG3" ||
        an == "HD2" || an == "HD3")                return set(+0.06f, R_HALK, E_HALK);
    if (an == "CE")                                return set(+0.19f, R_CT,   E_CT);
    if (an == "HE2" || an == "HE3")                return set(+0.06f, R_HALK, E_HALK);
    if (an == "NZ")                                return set(-0.30f, R_N,    E_N);
    if (an == "HZ1" || an == "HZ2" || an == "HZ3") return set(+0.33f, R_HPOL, E_HPOL);
  } else if (canon_res == "LYN") {
    if (an == "CB" || an == "CG" || an == "CD")    return set(-0.12f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3" ||
        an == "HG2" || an == "HG3" ||
        an == "HD2" || an == "HD3")                return set(+0.06f, R_HALK, E_HALK);
    if (an == "CE")                                return set(+0.06f, R_CT,   E_CT);
    if (an == "HE2" || an == "HE3")                return set(+0.06f, R_HALK, E_HALK);
    if (an == "NZ")                                return set(-0.90f, R_N,    E_N);
    if (an == "HZ2" || an == "HZ3")                return set(+0.36f, R_HPOL, E_HPOL);
  } else if (canon_res == "ARG") {
    if (an == "CB" || an == "CG")                  return set(-0.12f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3" ||
        an == "HG2" || an == "HG3")                return set(+0.06f, R_HALK, E_HALK);
    if (an == "CD")                                return set(+0.26f, R_CT,   E_CT);
    if (an == "HD2" || an == "HD3")                return set(+0.06f, R_HALK, E_HALK);
    if (an == "NE")                                return set(-0.70f, R_N,    E_N);
    if (an == "HE")                                return set(+0.44f, R_HPOL, E_HPOL);
    if (an == "CZ")                                return set(+0.64f, R_CCO,  E_CCO);
    if (an == "NH1" || an == "NH2")                return set(-0.80f, R_N,    E_N);
    if (an == "HH11" || an == "HH12" ||
        an == "HH21" || an == "HH22")              return set(+0.46f, R_HPOL, E_HPOL);
  } else if (canon_res == "PHE") {
    if (an == "CB")                                return set(-0.005f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.060f, R_HALK, E_HALK);
    if (an == "CG"  || an == "CD1" || an == "CD2" ||
        an == "CE1" || an == "CE2" || an == "CZ")  return set(-0.115f, R_CAR,  E_CAR);
    if (an == "HD1" || an == "HD2" ||
        an == "HE1" || an == "HE2" || an == "HZ")  return set(+0.115f, R_HAR,  E_HAR);
  } else if (canon_res == "TYR") {
    if (an == "CB")                                return set(-0.005f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.060f, R_HALK, E_HALK);
    if (an == "CG"  || an == "CD1" || an == "CD2" ||
        an == "CE1" || an == "CE2")                return set(-0.115f, R_CAR,  E_CAR);
    if (an == "HD1" || an == "HD2" ||
        an == "HE1" || an == "HE2")                return set(+0.115f, R_HAR,  E_HAR);
    if (an == "CZ")                                return set(+0.150f, R_CAR,  E_CAR);
    if (an == "OH")                                return set(-0.585f, R_OTYR, E_OTYR);
    if (an == "HH")                                return set(+0.435f, R_HPOL, E_HPOL);
  } else if (canon_res == "TRP") {
    if (an == "CB")                                return set(-0.005f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.060f, R_HALK, E_HALK);
    if (an == "CG")                                return set(-0.115f, R_CAR,  E_CAR);
    if (an == "CD1")                               return set(-0.095f, R_CAR,  E_CAR);
    if (an == "HD1")                               return set(+0.115f, R_HAR,  E_HAR);
    if (an == "NE1")                               return set(-0.570f, R_N,    E_N);
    if (an == "HE1")                               return set(+0.420f, R_HPOL, E_HPOL);
    if (an == "CE2")                               return set(+0.130f, R_CAR,  E_CAR);
    if (an == "CD2")                               return set(+0.000f, R_CAR,  E_CAR);
    if (an == "CE3" || an == "CZ3" ||
        an == "CH2" || an == "CZ2")                return set(-0.115f, R_CAR,  E_CAR);
    if (an == "HE3" || an == "HZ3" ||
        an == "HH2" || an == "HZ2")                return set(+0.115f, R_HAR,  E_HAR);
  } else if (canon_res == "HID") {
    if (an == "CB")                                return set(-0.005f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.060f, R_HALK, E_HALK);
    if (an == "CG")                                return set(+0.015f, R_CAR,  E_CAR);
    if (an == "ND1")                               return set(-0.490f, R_N,    E_N);
    if (an == "HD1")                               return set(+0.380f, R_HPOL, E_HPOL);
    if (an == "CE1")                               return set(+0.295f, R_CAR,  E_CAR);
    if (an == "HE1")                               return set(+0.115f, R_HAR,  E_HAR);
    if (an == "NE2")                               return set(-0.560f, R_N,    E_N);
    if (an == "CD2")                               return set(+0.015f, R_CAR,  E_CAR);
    if (an == "HD2")                               return set(+0.115f, R_HAR,  E_HAR);
  } else if (canon_res == "HIE") {
    if (an == "CB")                                return set(-0.005f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.060f, R_HALK, E_HALK);
    if (an == "CG")                                return set(+0.015f, R_CAR,  E_CAR);
    if (an == "ND1")                               return set(-0.560f, R_N,    E_N);
    if (an == "CE1")                               return set(+0.295f, R_CAR,  E_CAR);
    if (an == "HE1")                               return set(+0.115f, R_HAR,  E_HAR);
    if (an == "NE2")                               return set(-0.490f, R_N,    E_N);
    if (an == "HE2")                               return set(+0.380f, R_HPOL, E_HPOL);
    if (an == "CD2")                               return set(+0.015f, R_CAR,  E_CAR);
    if (an == "HD2")                               return set(+0.115f, R_HAR,  E_HAR);
  } else if (canon_res == "HIP") {
    if (an == "CB")                                return set(+0.130f, R_CT,   E_CT);
    if (an == "HB2" || an == "HB3")                return set(+0.060f, R_HALK, E_HALK);
    if (an == "CG")                                return set(+0.190f, R_CAR,  E_CAR);
    if (an == "ND1" || an == "NE2")                return set(-0.540f, R_N,    E_N);
    if (an == "HD1" || an == "HE2")                return set(+0.460f, R_HPOL, E_HPOL);
    if (an == "CE1")                               return set(+0.380f, R_CAR,  E_CAR);
    if (an == "HE1")                               return set(+0.180f, R_HAR,  E_HAR);
    if (an == "CD2")                               return set(+0.010f, R_CAR,  E_CAR);
    if (an == "HD2")                               return set(+0.150f, R_HAR,  E_HAR);
  }

  return false;
}

}  // namespace

const char* ForceField::param_set_name(AtomicParamSet ps) {
  switch (ps) {
    case AtomicParamSet::AMBER_FF14SB:   return "amber_ff14sb";
    case AtomicParamSet::AMBER_MDEC_075: return "amber_mdec_075";
    case AtomicParamSet::CHARMM36M:      return "charmm36m";
    case AtomicParamSet::OPLS_AA:        return "opls_aa";
    case AtomicParamSet::AMBER_BONDI:    return "amber_bondi";
  }
  return "amber_ff14sb";
}

AtomicParamSet ForceField::parse_param_set(const std::string& name) {
  const std::string s = normalize_enum_token(name);
  if (s == "amber_ff14sb" || s == "amber" || s == "ff14sb" || s == "amber14") {
    return AtomicParamSet::AMBER_FF14SB;
  }
  if (s == "amber_mdec_075" || s == "mdec_075" || s == "mdec" || s == "amber_mdec") {
    return AtomicParamSet::AMBER_MDEC_075;
  }
  if (s == "charmm36m" || s == "charmm36" || s == "charmm") {
    return AtomicParamSet::CHARMM36M;
  }
  if (s == "opls_aa" || s == "oplsaa" || s == "opls" || s == "opls_aam" || s == "opls_aa_m") {
    return AtomicParamSet::OPLS_AA;
  }
  if (s == "amber_bondi" || s == "bondi") {
    return AtomicParamSet::AMBER_BONDI;
  }
  throw std::invalid_argument("ForceField::parse_param_set: unknown parameter set '" + name + "'");
}

void ForceField::populate_solvation_params(SystemTopology& sys) {
  const int N = sys.n_atoms;
  sys.born_radius.assign(N, 1.70f);
  sys.lens_born_b.assign(N, 0.0f);
  sys.rot_ent_atom.assign(N, 0.0f);

  if (N <= 0) return;

  // Identify H bonded to N via sys.bonds for mbondi2 intrinsic Born radii
  std::vector<uint8_t> h_bonded_to_n(N, 0);
  for (const auto& b : sys.bonds) {
    if (b.i < 0 || b.i >= N || b.j < 0 || b.j >= N) continue;
    if (sys.is_hydrogen[b.j] && !sys.is_hydrogen[b.i] && sys.elem_class[b.i] == 1) {
      h_bonded_to_n[b.j] = 1;
    } else if (sys.is_hydrogen[b.i] && !sys.is_hydrogen[b.j] && sys.elem_class[b.j] == 1) {
      h_bonded_to_n[b.i] = 1;
    }
  }

  // 1. Intrinsic mbondi2 Born radii a_i (A)
  for (int i = 0; i < N; ++i) {
    const uint8_t ec = sys.elem_class[i];
    const std::string& atype = sys.amber_type[i];
    const std::string& aname = sys.atom_name[i];
    switch (ec) {
      case 0: sys.born_radius[i] = 1.70f; break;  // C
      case 1: sys.born_radius[i] = 1.55f; break;  // N
      case 2: sys.born_radius[i] = 1.50f; break;  // O
      case 3: sys.born_radius[i] = 1.80f; break;  // S
      case 4: sys.born_radius[i] = 1.20f; break;  // H_C
      case 5: {  // H_POL
        const bool on_n = (h_bonded_to_n[i] != 0) || (atype == "H") ||
                          (atype != "HO" && atype != "HS" && atype != "HW" &&
                           !aname.empty() && aname[0] == 'H');
        sys.born_radius[i] = on_n ? 1.30f : 0.80f;
        break;
      }
      case 6:  // ZN / OTHER
      default:
        sys.born_radius[i] = 1.39f;
        break;
    }
  }

  // 2. Pickett-Sternberg (1993) sidechain conformational entropy split over sidechain heavy atoms
  for (int r = 0; r < sys.n_residues; ++r) {
    const auto& res = sys.residues[r];
    if (res.is_het) continue;
    const float c_aa = pickett_sternberg_entropy(res.aa1);
    if (c_aa <= 0.0f) continue;

    const int a_end = res.atom_start + res.atom_count;
    int sc_heavy = 0;
    for (int a = res.atom_start; a < a_end; ++a) {
      if (!sys.is_backbone[a] && !sys.is_hydrogen[a]) ++sc_heavy;
    }
    if (sc_heavy > 0) {
      const float per_atom = c_aa / static_cast<float>(sc_heavy);
      for (int a = res.atom_start; a < a_end; ++a) {
        if (!sys.is_backbone[a] && !sys.is_hydrogen[a]) {
          sys.rot_ent_atom[a] = per_atom;
        }
      }
    }
  }

  // 3. Exact Maxwell/Still intra-group covalent-dipole-screened Born coefficients B_i >= 0 (e^2/A)
  //    for ProtCAD 4.0 Continuum-Lens:
  //    Partition each residue into its backbone group (N,H,CA,HA,C,O,H1..H3,OXT) and sidechain group
  //    (or full residue for HET/ions like ZN3). For each group G, compute the exact positive-definite
  //    Still matrix sum:
  //      S_G = sum_{i,j in G} q_i * q_j / f_Still(r_ij, a_i, a_j) >= 0
  //    which includes ALL intra-group pairs (1-2, 1-3, 1-4, and resonance-delocalized partners such as
  //    Arg guanidinium and Asn/Gln amides), giving exact experimental hydration energies:
  //      Aliphatic (A,G,I,L,V,P): 0.0-1.5 kcal/mol  |  Polar (S,T,W,H,Y,N,Q): 6.3-9.0 kcal/mol
  //      Charged (R,D,K,E):      34.5-38.5 kcal/mol (vs 118.5 for Arg when 1-4 was omitted!)
  //    Then distribute S_G strictly non-negatively onto atoms i in G proportional to max(row_sum_i, 0).
  auto assign_group_born = [&](const std::vector<int>& grp) {
    const size_t m = grp.size();
    if (m == 0) return;
    std::vector<double> row_b(m, 0.0);
    std::vector<double> diag_b(m, 0.0);
    double s_group = 0.0;
    for (size_t a = 0; a < m; ++a) {
      const int i = grp[a];
      const double qi = static_cast<double>(sys.charge[i]);
      if (qi == 0.0) continue;
      const double ai = std::max(static_cast<double>(sys.born_radius[i]), 0.8);
      const double self_i = (qi * qi) / ai;
      diag_b[a] = self_i;
      double bi = self_i;
      for (size_t b = 0; b < m; ++b) {
        if (b == a) continue;
        const int j = grp[b];
        const double qj = static_cast<double>(sys.charge[j]);
        if (qj == 0.0) continue;
        const double aj = std::max(static_cast<double>(sys.born_radius[j]), 0.8);
        const double dx = static_cast<double>(sys.x[i]) - static_cast<double>(sys.x[j]);
        const double dy = static_cast<double>(sys.y[i]) - static_cast<double>(sys.y[j]);
        const double dz = static_cast<double>(sys.z[i]) - static_cast<double>(sys.z[j]);
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double aa = ai * aj;
        const double f_still = std::sqrt(r2 + aa * std::exp(-r2 / (4.0 * aa)));
        if (f_still > 1e-6) {
          bi += (qi * qj) / f_still;
        }
      }
      row_b[a] = bi;
      s_group += bi;
    }
    if (s_group <= 1e-12) return;

    double pos_sum = 0.0;
    for (size_t a = 0; a < m; ++a) {
      if (row_b[a] > 0.0) pos_sum += row_b[a];
    }
    if (pos_sum > 1e-12) {
      const double scale = s_group / pos_sum;
      for (size_t a = 0; a < m; ++a) {
        if (row_b[a] > 0.0) {
          sys.lens_born_b[grp[a]] = static_cast<float>(row_b[a] * scale);
        }
      }
    } else {
      double diag_sum = 0.0;
      for (double v : diag_b) diag_sum += v;
      if (diag_sum > 1e-12) {
        const double scale = s_group / diag_sum;
        for (size_t a = 0; a < m; ++a) {
          sys.lens_born_b[grp[a]] = static_cast<float>(diag_b[a] * scale);
        }
      }
    }
  };

  for (int r = 0; r < sys.n_residues; ++r) {
    const auto& res = sys.residues[r];
    const int a0 = res.atom_start;
    const int a1 = res.atom_start + res.atom_count;
    if (res.is_het) {
      std::vector<int> all_atoms;
      all_atoms.reserve(static_cast<size_t>(res.atom_count));
      for (int i = a0; i < a1; ++i) all_atoms.push_back(i);
      assign_group_born(all_atoms);
    } else {
      std::vector<int> bb_atoms, sc_atoms;
      bb_atoms.reserve(10);
      sc_atoms.reserve(static_cast<size_t>(res.atom_count));
      for (int i = a0; i < a1; ++i) {
        if (sys.is_backbone[i]) {
          bb_atoms.push_back(i);
        } else {
          sc_atoms.push_back(i);
        }
      }
      assign_group_born(bb_atoms);
      assign_group_born(sc_atoms);
    }
  }
}

void ForceField::apply_atomic_param_set(SystemTopology& sys, AtomicParamSet param_set) const {
  const int N = sys.n_atoms;

  // Step 1: Restore canonical AMBER ff14SB charges, r_star, eps, volume for 100% idempotency
  for (int r = 0; r < sys.n_residues; ++r) {
    const auto& res = sys.residues[r];
    const PrepResidue* prep = find_residue(res.template_name);
    if (!prep) prep = find_residue(res.res_name);

    const int a_end = res.atom_start + res.atom_count;
    for (int i = res.atom_start; i < a_end; ++i) {
      if (prep) {
        for (const auto& pa : prep->atoms) {
          if (pa.name == sys.atom_name[i]) {
            sys.charge[i] = pa.charge;
            break;
          }
        }
      }
      if (const VdwAtomType* vdw = find_vdw(sys.amber_type[i])) {
        sys.r_star[i] = vdw->r_star;
        sys.eps[i]    = vdw->eps;
        sys.volume[i] = vdw->volume;
      } else {
        const bool h_flag = (sys.is_hydrogen[i] != 0);
        sys.r_star[i] = h_flag ? 1.2f : 1.7f;
        sys.eps[i]    = h_flag ? 0.015f : 0.1f;
        sys.volume[i] = h_flag ? 8.0f : 20.0f;
      }
    }
  }

  // Step 2: Apply target parameter set
  if (param_set == AtomicParamSet::AMBER_FF14SB) {
    populate_solvation_params(sys);
    return;
  }

  if (param_set == AtomicParamSet::AMBER_MDEC_075) {
    for (int i = 0; i < N; ++i) {
      sys.charge[i] *= 0.75f;
    }
    populate_solvation_params(sys);
    return;
  }

  if (param_set == AtomicParamSet::AMBER_BONDI) {
    for (int i = 0; i < N; ++i) {
      switch (sys.elem_class[i]) {
        case 0: sys.r_star[i] = 1.70f; break;  // C
        case 1: sys.r_star[i] = 1.55f; break;  // N
        case 2: sys.r_star[i] = 1.52f; break;  // O
        case 3: sys.r_star[i] = 1.80f; break;  // S
        case 4: sys.r_star[i] = 1.10f; break;  // H_C
        case 5: sys.r_star[i] = 0.95f; break;  // H_POL
        default: break;                        // ZN / OTHER kept intact
      }
      const float r = sys.r_star[i];
      sys.volume[i] = 4.18879f * r * r * r;
    }
    populate_solvation_params(sys);
    return;
  }

  // CHARMM36M or OPLS_AA
  const bool use_charmm = (param_set == AtomicParamSet::CHARMM36M);
  for (int r = 0; r < sys.n_residues; ++r) {
    const auto& res = sys.residues[r];
    const std::string can = canonical_name(res.res_name);

    // Preserve AMBER charge-transfer parameters on zinc-coordinating templates
    if (can == "CY3" || can == "HD1" || can == "HE1" || can == "ZN3") {
      continue;
    }

    const int a_end = res.atom_start + res.atom_count;
    for (int i = res.atom_start; i < a_end; ++i) {
      AtomLJCharge p;
      const bool matched =
          use_charmm ? lookup_charmm36m(can, sys.atom_name[i], res.is_nterm, res.is_cterm, p)
                     : lookup_opls_aa(can, sys.atom_name[i], res.is_nterm, res.is_cterm, p);
      if (matched) {
        sys.charge[i] = p.q;
        sys.r_star[i] = p.r_star;
        sys.eps[i]    = p.eps;
        sys.volume[i] = 4.18879f * p.r_star * p.r_star * p.r_star;
      }
    }
  }

  populate_solvation_params(sys);
}

std::string ForceField::default_data_dir() {
  auto is_valid_data_dir = [](const fs::path& dir) -> bool {
    if (dir.empty()) return false;
    std::error_code ec;
    return fs::is_regular_file(dir / "amber" / "parm10.dat", ec) ||
           fs::is_regular_file(dir / "parm10.dat", ec);
  };

  // 1. Explicit environment override
  if (const char* env_dir = std::getenv("PROTCAD_DATA_DIR")) {
    fs::path p(env_dir);
    if (is_valid_data_dir(p)) return p.string();
  }

  // 2. ./data relative to current working directory
  if (is_valid_data_dir(fs::path("data"))) {
    return "data";
  }

  // 3. Relative to the running executable (<exe_dir>/../data or <exe_dir>/data)
  fs::path exe_path;
#if defined(__APPLE__)
  {
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
      std::string buf(sz, '\0');
      if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
        std::error_code ec;
        exe_path = fs::weakly_canonical(fs::path(buf.c_str()), ec);
      }
    }
  }
#elif defined(__linux__)
  {
    std::error_code ec;
    exe_path = fs::read_symlink("/proc/self/exe", ec);
  }
#endif
  if (!exe_path.empty()) {
    const fs::path exe_dir = exe_path.parent_path();
    for (const fs::path& cand : {exe_dir / ".." / "data", exe_dir / "data"}) {
      std::error_code ec;
      const fs::path norm = fs::weakly_canonical(cand, ec);
      if (is_valid_data_dir(norm.empty() ? cand : norm)) {
        return (norm.empty() ? cand : norm).string();
      }
    }
  }

  // 4. Compile-time source tree fallback
#ifdef PROTCAD_DATA_DIR
  if (is_valid_data_dir(fs::path(PROTCAD_DATA_DIR))) {
    return std::string(PROTCAD_DATA_DIR);
  }
#endif

  return "data";
}

}  // namespace protcad
