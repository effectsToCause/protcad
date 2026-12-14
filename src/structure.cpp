#include "protcad/structure.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace protcad {

namespace {

// ============================================================================
// Double-precision 3D vector & Horn's quaternion Kabsch rigid-body alignment
// ============================================================================

struct DVec3 {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;

  DVec3 operator+(const DVec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  DVec3 operator-(const DVec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  DVec3 operator*(double s) const { return {x * s, y * s, z * s}; }
  DVec3 operator/(double s) const { return {x / s, y / s, z / s}; }
};

inline double dot(const DVec3& a, const DVec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline DVec3 cross(const DVec3& a, const DVec3& b) {
  return {a.y * b.z - a.z * b.y,
          a.z * b.x - a.x * b.z,
          a.x * b.y - a.y * b.x};
}

inline double norm2(const DVec3& a) { return dot(a, a); }
inline double norm(const DVec3& a) { return std::sqrt(norm2(a)); }

inline DVec3 normalize(const DVec3& a) {
  double n = norm(a);
  if (n < 1e-12) return {0.0, 0.0, 0.0};
  return a / n;
}

inline DVec3 to_dvec3(const Vec3& v) { return {v.x, v.y, v.z}; }

struct RigidTransform {
  double R[3][3] = {{1.0, 0.0, 0.0},
                    {0.0, 1.0, 0.0},
                    {0.0, 0.0, 1.0}};
  DVec3 t{0.0, 0.0, 0.0};

  DVec3 rotate(const DVec3& p) const {
    return {R[0][0] * p.x + R[0][1] * p.y + R[0][2] * p.z,
            R[1][0] * p.x + R[1][1] * p.y + R[1][2] * p.z,
            R[2][0] * p.x + R[2][1] * p.y + R[2][2] * p.z};
  }

  DVec3 apply(const DVec3& p) const { return rotate(p) + t; }
};

// Build proper rotation matrix R (det = +1) from unit quaternion q = (q0, qx, qy, qz)
void quat_to_matrix(double q0, double qx, double qy, double qz, double R[3][3]) {
  const double n = std::sqrt(q0 * q0 + qx * qx + qy * qy + qz * qz);
  if (n < 1e-15) {
    R[0][0] = 1.0; R[0][1] = 0.0; R[0][2] = 0.0;
    R[1][0] = 0.0; R[1][1] = 1.0; R[1][2] = 0.0;
    R[2][0] = 0.0; R[2][1] = 0.0; R[2][2] = 1.0;
    return;
  }
  q0 /= n; qx /= n; qy /= n; qz /= n;
  const double q00 = q0 * q0, qxx = qx * qx, qyy = qy * qy, qzz = qz * qz;
  const double qxy = qx * qy, qxz = qx * qz, qyz = qy * qz;
  const double q0x = q0 * qx, q0y = q0 * qy, q0z = q0 * qz;

  R[0][0] = q00 + qxx - qyy - qzz;
  R[0][1] = 2.0 * (qxy - q0z);
  R[0][2] = 2.0 * (qxz + q0y);

  R[1][0] = 2.0 * (qxy + q0z);
  R[1][1] = q00 - qxx + qyy - qzz;
  R[1][2] = 2.0 * (qyz - q0x);

  R[2][0] = 2.0 * (qxz - q0y);
  R[2][1] = 2.0 * (qyz + q0x);
  R[2][2] = q00 - qxx - qyy + qzz;
}

// Symmetric 4x4 cyclic Jacobi eigensolver: returns eigenvector of largest eigenvalue.
void largest_eigenvector_4x4(double A[4][4], double eigvec[4]) {
  double V[4][4] = {
      {1.0, 0.0, 0.0, 0.0},
      {0.0, 1.0, 0.0, 0.0},
      {0.0, 0.0, 1.0, 0.0},
      {0.0, 0.0, 0.0, 1.0},
  };

  for (int sweep = 0; sweep < 50; ++sweep) {
    double off_max = 0.0;
    for (int p = 0; p < 4; ++p) {
      for (int q = p + 1; q < 4; ++q) {
        off_max = std::max(off_max, std::fabs(A[p][q]));
      }
    }
    if (off_max < 1e-14) break;

    for (int p = 0; p < 4; ++p) {
      for (int q = p + 1; q < 4; ++q) {
        const double apq = A[p][q];
        if (std::fabs(apq) < 1e-15) continue;

        const double app = A[p][p];
        const double aqq = A[q][q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
                             ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                             : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = 0.0;
        A[q][p] = 0.0;

        for (int r = 0; r < 4; ++r) {
          if (r == p || r == q) continue;
          const double arp = A[r][p];
          const double arq = A[r][q];
          A[r][p] = A[p][r] = c * arp - s * arq;
          A[r][q] = A[q][r] = s * arp + c * arq;
        }
        for (int r = 0; r < 4; ++r) {
          const double vrp = V[r][p];
          const double vrq = V[r][q];
          V[r][p] = c * vrp - s * vrq;
          V[r][q] = s * vrp + c * vrq;
        }
      }
    }
  }

  int best = 0;
  for (int k = 1; k < 4; ++k) {
    if (A[k][k] > A[best][best]) best = k;
  }
  for (int r = 0; r < 4; ++r) eigvec[r] = V[r][best];
}

// Compute optimal proper rigid transform (R, t) minimizing sum_k ||R * src[k] + t - dst[k]||^2.
// Uses Horn's quaternion method (4x4 Davenport/Horn matrix), guaranteed det(R) = +1.
RigidTransform fit_rigid_transform(const std::vector<DVec3>& src,
                                   const std::vector<DVec3>& dst) {
  RigidTransform xf;
  const size_t n = std::min(src.size(), dst.size());
  if (n == 0) return xf;

  DVec3 p_bar{0.0, 0.0, 0.0};
  DVec3 q_bar{0.0, 0.0, 0.0};
  for (size_t k = 0; k < n; ++k) {
    p_bar = p_bar + src[k];
    q_bar = q_bar + dst[k];
  }
  p_bar = p_bar / static_cast<double>(n);
  q_bar = q_bar / static_cast<double>(n);

  if (n == 1) {
    xf.t = q_bar - p_bar;
    return xf;
  }

  if (n == 2) {
    DVec3 u = src[1] - src[0];
    DVec3 v = dst[1] - dst[0];
    double nu = norm(u);
    double nv = norm(v);
    if (nu > 1e-10 && nv > 1e-10) {
      u = u / nu;
      v = v / nv;
      double c = std::clamp(dot(u, v), -1.0, 1.0);
      DVec3 w = cross(u, v);
      double nw = norm(w);
      if (nw > 1e-12) {
        DVec3 axis = w / nw;
        double half = 0.5 * std::atan2(nw, c);
        double sh = std::sin(half);
        quat_to_matrix(std::cos(half), axis.x * sh, axis.y * sh, axis.z * sh, xf.R);
      } else if (c < 0.0) {
        // 180-degree rotation around any unit vector orthogonal to u
        DVec3 orth = (std::fabs(u.x) < 0.9) ? cross(u, {1.0, 0.0, 0.0})
                                            : cross(u, {0.0, 1.0, 0.0});
        orth = normalize(orth);
        quat_to_matrix(0.0, orth.x, orth.y, orth.z, xf.R);
      }
    }
    xf.t = q_bar - xf.rotate(p_bar);
    return xf;
  }

  // Cross-covariance S_ab = sum_k (p'_k)_a * (q'_k)_b
  double Sxx = 0.0, Sxy = 0.0, Sxz = 0.0;
  double Syx = 0.0, Syy = 0.0, Syz = 0.0;
  double Szx = 0.0, Szy = 0.0, Szz = 0.0;
  for (size_t k = 0; k < n; ++k) {
    const DVec3 p = src[k] - p_bar;
    const DVec3 q = dst[k] - q_bar;
    Sxx += p.x * q.x; Sxy += p.x * q.y; Sxz += p.x * q.z;
    Syx += p.y * q.x; Syy += p.y * q.y; Syz += p.y * q.z;
    Szx += p.z * q.x; Szy += p.z * q.y; Szz += p.z * q.z;
  }

  double N[4][4] = {
      {Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx},
      {Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz},
      {Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy},
      {Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz},
  };

  double q[4] = {1.0, 0.0, 0.0, 0.0};
  largest_eigenvector_4x4(N, q);
  quat_to_matrix(q[0], q[1], q[2], q[3], xf.R);
  xf.t = q_bar - xf.rotate(p_bar);
  return xf;
}

// ============================================================================
// String & PDB parsing helpers
// ============================================================================

std::string trim(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::string to_upper(std::string s) {
  for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return s;
}

bool parse_double_safe(const std::string& s, double& out) {
  std::string t = trim(s);
  if (t.empty()) return false;
  try {
    size_t pos = 0;
    out = std::stod(t, &pos);
    return pos > 0;
  } catch (...) {
    return false;
  }
}

bool parse_int_safe(const std::string& s, int& out) {
  std::string t = trim(s);
  if (t.empty()) return false;
  try {
    size_t pos = 0;
    out = std::stoi(t, &pos);
    return pos > 0;
  } catch (...) {
    return false;
  }
}

bool is_water_name(const std::string& r) {
  return r == "HOH" || r == "WAT" || r == "DOD" || r == "TIP" ||
         r == "TIP3" || r == "SOL" || r == "H2O";
}

bool is_zinc_name(const std::string& r) {
  return r == "ZN" || r == "ZN2" || r == "ZN3";
}

bool is_cap_name(const std::string& r) {
  return r == "NME" || r == "ACE" || r == "NHE";
}

// Polymeric polypeptide residues (standard AAs plus zinc-coordinating CY3/HD1/HE1).
// Note: ForceField::aa3_to_aa1("CY3"/"HD1"/"HE1") intentionally remains 'X' so external
// CHAIN@IDX:AA1 sequence indexing stays invariant while peptide connectivity and backbone
// flagging still treat these residues as part of the polymer chain.
bool is_polymeric_resname(const std::string& r) {
  return ForceField::aa3_to_aa1(r) != 'X' ||
         r == "CY3" || r == "HD1" || r == "HE1";
}

bool is_hydrogen_atom(const std::string& atom_name, const std::string& amber_type) {
  if (!amber_type.empty() && amber_type[0] == 'H') return true;
  if (!atom_name.empty() && atom_name[0] == 'H') return true;
  if (atom_name.size() >= 2 && std::isdigit(static_cast<unsigned char>(atom_name[0])) &&
      atom_name[1] == 'H') {
    return true;
  }
  return false;
}

bool is_backbone_atom_name(const std::string& name, bool has_backbone) {
  if (!has_backbone) return false;
  return name == "N" || name == "CA" || name == "C" || name == "O" ||
         name == "H" || name == "OXT" || name == "HA" ||
         name == "HA2" || name == "HA3" ||
         name == "H1" || name == "H2" || name == "H3";
}

bool is_all_digits(const std::string& s) {
  if (s.empty()) return false;
  for (char c : s) {
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
  }
  return true;
}

std::string normalize_resname(const std::string& raw) {
  std::string u = to_upper(trim(raw));
  if (is_zinc_name(u)) return "ZN3";
  if (u == "HIS" || u == "HSE") return "HIE";
  if (u == "HSD") return "HID";
  if (u == "HSP") return "HIP";
  if (u == "MSE") return "MET";
  std::string canon = ForceField::canonical_name(u);
  if (!canon.empty()) return canon;
  return u;
}

// Normalize a PDB atom name to match the target PrepResidue's atom naming.
std::string normalize_atom_name(const std::string& raw_name,
                                const std::string& orig_resname,
                                const std::string& canon_resname,
                                const PrepResidue& prep) {
  auto has_atom = [&](const std::string& cand) {
    for (const auto& a : prep.atoms) {
      if (a.name == cand) return true;
    }
    return false;
  };

  std::string name = to_upper(trim(raw_name));
  if (has_atom(name)) return name;

  // Selenomethionine SE -> SD
  if (orig_resname == "MSE" && name == "SE" && has_atom("SD")) return "SD";
  // ILE delta carbon alias CD -> CD1 (or CD1 -> CD if template uses CD)
  if (canon_resname == "ILE") {
    if (name == "CD" && has_atom("CD1")) return "CD1";
    if (name == "CD1" && has_atom("CD")) return "CD";
  }
  // Zinc ion atom name
  if (canon_resname == "ZN3" && (name == "ZN3" || name == "ZN2") && has_atom("ZN")) {
    return "ZN";
  }
  // Common backbone & terminal oxygen aliases
  if ((name == "OT1" || name == "OCT1" || name == "O1") && has_atom("O")) return "O";
  if ((name == "OT2" || name == "OCT2" || name == "O2") && has_atom("OXT")) return "OXT";
  // Common hydrogen aliases
  if (name == "HN" && has_atom("H")) return "H";
  if ((name == "HT1" || name == "1H") && has_atom("H1")) return "H1";
  if ((name == "HT2" || name == "2H") && has_atom("H2")) return "H2";
  if ((name == "HT3" || name == "3H") && has_atom("H3")) return "H3";
  if ((name == "HN1" || name == "HT1") && canon_resname == "PRO" && has_atom("H2")) return "H2";
  if ((name == "HN2" || name == "HT2") && canon_resname == "PRO" && has_atom("H3")) return "H3";
  if (name == "HG1" && has_atom("HG")) return "HG";

  // PDB v2 -> v3 hydrogen rotation: e.g. 1HB -> HB1
  if (name.size() >= 2 && std::isdigit(static_cast<unsigned char>(name[0])) && name[1] == 'H') {
    std::string rot = name.substr(1) + name[0];
    if (has_atom(rot)) return rot;
  }
  return name;
}

int find_atom_in_residue(const SystemTopology& sys, int res_idx, const std::string& name) {
  const auto& res = sys.residues[res_idx];
  const int end = res.atom_start + res.atom_count;
  for (int i = res.atom_start; i < end; ++i) {
    if (sys.atom_name[i] == name) return i;
  }
  return -1;
}

float atom_dist(const SystemTopology& sys, int i, int j) {
  const float dx = sys.x[i] - sys.x[j];
  const float dy = sys.y[i] - sys.y[j];
  const float dz = sys.z[i] - sys.z[j];
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

// Check whether 3+ points span a non-degenerate plane (at least one triangle with area > tol).
bool anchors_non_collinear(const std::vector<DVec3>& pts) {
  if (pts.size() < 3) return false;
  for (size_t i = 0; i < pts.size(); ++i) {
    for (size_t j = i + 1; j < pts.size(); ++j) {
      DVec3 u = pts[j] - pts[i];
      for (size_t k = j + 1; k < pts.size(); ++k) {
        DVec3 v = pts[k] - pts[i];
        if (norm2(cross(u, v)) > 1e-4) return true;
      }
    }
  }
  return false;
}

// Build local covalent adjacency list for a single PrepResidue (0..M-1)
std::vector<std::vector<int>> build_prep_adj(const PrepResidue& prep) {
  const int m = static_cast<int>(prep.atoms.size());
  std::vector<std::vector<int>> adj(m);
  std::unordered_map<std::string, int> name_to_idx;
  name_to_idx.reserve(m * 2);
  for (int i = 0; i < m; ++i) {
    name_to_idx[prep.atoms[i].name] = i;
  }
  auto add_edge = [&](int u, int v) {
    if (u < 0 || v < 0 || u >= m || v >= m || u == v) return;
    if (std::find(adj[u].begin(), adj[u].end(), v) == adj[u].end()) {
      adj[u].push_back(v);
      adj[v].push_back(u);
    }
  };
  for (int i = 0; i < m; ++i) {
    if (prep.atoms[i].parent_idx >= 0 && prep.atoms[i].parent_idx < m) {
      add_edge(i, prep.atoms[i].parent_idx);
    }
  }
  for (const auto& lb : prep.loop_bonds) {
    auto it_a = name_to_idx.find(lb.first);
    auto it_b = name_to_idx.find(lb.second);
    if (it_a != name_to_idx.end() && it_b != name_to_idx.end()) {
      add_edge(it_a->second, it_b->second);
    }
  }
  return adj;
}

// Fallback geometric placement if an atom is absent from prep.template_coords (e.g. ACE hydrogens)
DVec3 fallback_place_from_parent(int atom_idx,
                                 const std::vector<std::vector<int>>& adj,
                                 const std::vector<bool>& placed,
                                 const std::vector<DVec3>& coords,
                                 bool is_h) {
  const double bond_len = is_h ? 1.09 : 1.50;
  int parent = -1;
  for (int nb : adj[atom_idx]) {
    if (placed[nb]) {
      parent = nb;
      break;
    }
  }
  if (parent < 0) return {0.0, 0.0, 0.0};

  // Collect unit vectors from parent to already-placed neighbors of parent
  std::vector<DVec3> dirs;
  for (int nb : adj[parent]) {
    if (nb != atom_idx && placed[nb]) {
      DVec3 d = normalize(coords[nb] - coords[parent]);
      if (norm2(d) > 1e-8) dirs.push_back(d);
    }
  }

  DVec3 out_dir{1.0, 0.0, 0.0};
  if (dirs.empty()) {
    out_dir = {1.0, 0.0, 0.0};
  } else if (dirs.size() == 1) {
    // Place at ~109.5 deg from the single existing bond
    DVec3 u = dirs[0];
    DVec3 ref = (std::fabs(u.x) < 0.8) ? DVec3{1.0, 0.0, 0.0} : DVec3{0.0, 1.0, 0.0};
    DVec3 perp = normalize(cross(u, ref));
    out_dir = normalize(u * (-1.0 / 3.0) + perp * (std::sqrt(8.0) / 3.0));
  } else if (dirs.size() == 2) {
    DVec3 bis = normalize(dirs[0] + dirs[1]);
    DVec3 perp = normalize(cross(dirs[0], dirs[1]));
    if (norm2(perp) < 1e-8) perp = {0.0, 0.0, 1.0};
    out_dir = normalize(bis * (-0.57735) + perp * 0.81650);
  } else {
    DVec3 sum{0.0, 0.0, 0.0};
    for (const auto& d : dirs) sum = sum + d;
    out_dir = normalize(sum * (-1.0));
    if (norm2(out_dir) < 1e-8) out_dir = {0.0, 0.0, 1.0};
  }
  return coords[parent] + out_dir * bond_len;
}

// Reconstruct all missing atoms (heavy first in BFS order, then hydrogens) for one residue
// using local parent-frame Horn/Kabsch alignment so sidechain H's match crystal sidechain chi angles.
void reconstruct_residue_coords(const PrepResidue& prep,
                                std::vector<DVec3>& coords,
                                std::vector<bool>& placed,
                                bool has_prev_c,
                                const DVec3& prev_c_pos,
                                bool is_nterm) {
  const int m = static_cast<int>(prep.atoms.size());
  if (m == 0) return;

  const auto adj = build_prep_adj(prep);

  std::vector<bool> is_h(m, false);
  std::vector<bool> has_tmpl(m, false);
  std::vector<DVec3> tmpl(m);
  for (int i = 0; i < m; ++i) {
    is_h[i] = is_hydrogen_atom(prep.atoms[i].name, prep.atoms[i].amber_type);
    auto it = prep.template_coords.find(prep.atoms[i].name);
    if (it != prep.template_coords.end()) {
      has_tmpl[i] = true;
      tmpl[i] = to_dvec3(it->second);
    }
  }

  // Helper: place target atom `target` using local BFS anchors around its closest placed parent
  auto place_with_local_frame = [&](int target, bool heavy_anchors_only) {
    if (!has_tmpl[target]) {
      coords[target] = fallback_place_from_parent(target, adj, placed, coords, is_h[target]);
      placed[target] = true;
      return;
    }

    // Find a placed covalently bonded neighbor (parent) to anchor translation for exact bond length
    int anchor_parent = -1;
    for (int nb : adj[target]) {
      if (placed[nb] && has_tmpl[nb] && (!heavy_anchors_only || !is_h[nb])) {
        anchor_parent = nb;
        break;
      }
    }
    if (anchor_parent < 0) {
      for (int nb : adj[target]) {
        if (placed[nb] && has_tmpl[nb]) {
          anchor_parent = nb;
          break;
        }
      }
    }

    // BFS outward from anchor_parent (or target) to gather >= 3 non-collinear placed anchors
    std::vector<int> dist(m, -1);
    std::queue<int> q;
    int start = (anchor_parent >= 0) ? anchor_parent : target;
    dist[start] = 0;
    q.push(start);

    std::vector<int> anchors;
    std::vector<DVec3> src_pts;
    std::vector<DVec3> dst_pts;

    int cur_depth = 0;
    while (!q.empty()) {
      int u = q.front();
      if (dist[u] > cur_depth) {
        // Check if anchors collected up to cur_depth are already >= 3 and non-collinear
        if (anchors.size() >= 3 && anchors_non_collinear(src_pts)) break;
        cur_depth = dist[u];
      }
      q.pop();

      if (u != target && placed[u] && has_tmpl[u] && (!heavy_anchors_only || !is_h[u])) {
        anchors.push_back(u);
        src_pts.push_back(tmpl[u]);
        dst_pts.push_back(coords[u]);
      }

      for (int nb : adj[u]) {
        if (dist[nb] < 0) {
          dist[nb] = dist[u] + 1;
          q.push(nb);
        }
      }
    }

    // If heavy_anchors_only yielded < 3 anchors (e.g. NME has only 2 heavy atoms), allow placed H too
    if (heavy_anchors_only && anchors.size() < 3) {
      for (int i = 0; i < m; ++i) {
        if (i != target && placed[i] && has_tmpl[i] && is_h[i]) {
          anchors.push_back(i);
          src_pts.push_back(tmpl[i]);
          dst_pts.push_back(coords[i]);
        }
      }
    }

    if (anchors.empty()) {
      coords[target] = tmpl[target];
      placed[target] = true;
      return;
    }

    RigidTransform xf = fit_rigid_transform(src_pts, dst_pts);
    if (anchor_parent >= 0) {
      // Pin translation at anchor_parent so the bond length (parent -> target) is 100% exact
      coords[target] = coords[anchor_parent] + xf.rotate(tmpl[target] - tmpl[anchor_parent]);
    } else {
      coords[target] = xf.apply(tmpl[target]);
    }
    placed[target] = true;
  };

  // Pass 1: Reconstruct missing HEAVY atoms in BFS topological order outward from placed heavy atoms
  for (;;) {
    int next_heavy = -1;
    // Prefer a missing heavy atom directly bonded to an already-placed heavy atom
    for (int i = 0; i < m; ++i) {
      if (placed[i] || is_h[i]) continue;
      bool has_placed_nb = false;
      for (int nb : adj[i]) {
        if (placed[nb] && !is_h[nb]) {
          has_placed_nb = true;
          break;
        }
      }
      if (has_placed_nb) {
        next_heavy = i;
        break;
      }
    }
    if (next_heavy < 0) {
      // Fallback: any remaining unplaced heavy atom (e.g. disconnected fragment)
      for (int i = 0; i < m; ++i) {
        if (!placed[i] && !is_h[i]) {
          next_heavy = i;
          break;
        }
      }
    }
    if (next_heavy < 0) break;
    place_with_local_frame(next_heavy, true);
  }

  // Pass 2a: Place backbone amide H in exact C(prev)-N-CA (or C(prev)-N-CH3 for NME) peptide plane
  if (!is_nterm && has_prev_c) {
    for (int i = 0; i < m; ++i) {
      if (placed[i] || !is_h[i] || prep.atoms[i].name != "H") continue;
      // Check bonded to N
      int n_idx = -1;
      for (int nb : adj[i]) {
        if (prep.atoms[nb].name == "N" && placed[nb]) {
          n_idx = nb;
          break;
        }
      }
      if (n_idx < 0) continue;
      // Find the heavy atom bonded to N in this residue (CA for AA, CH3 for NME)
      int ca_idx = -1;
      for (int nb : adj[n_idx]) {
        if (!is_h[nb] && placed[nb]) {
          ca_idx = nb;
          break;
        }
      }
      if (ca_idx < 0) continue;

      DVec3 u1 = normalize(prev_c_pos - coords[n_idx]);
      DVec3 u2 = normalize(coords[ca_idx] - coords[n_idx]);
      DVec3 bis = (u1 + u2) * (-1.0);
      if (norm2(bis) > 1e-6) {
        double nh_len = 1.01;
        if (has_tmpl[i] && has_tmpl[n_idx]) {
          double tlen = norm(tmpl[i] - tmpl[n_idx]);
          if (tlen > 0.8 && tlen < 1.2) nh_len = tlen;
        }
        coords[i] = coords[n_idx] + normalize(bis) * nh_len;
        placed[i] = true;
      }
    }
  }

  // Pass 2b: Reconstruct all remaining missing HYDROGEN atoms using local heavy parent frame
  for (int i = 0; i < m; ++i) {
    if (placed[i] || !is_h[i]) continue;
    place_with_local_frame(i, true);
  }
}

void append_residue_atoms(SystemTopology& sys,
                          const PrepResidue& prep,
                          const std::vector<DVec3>& coords,
                          const ForceField& ff,
                          int res_idx,
                          int chain_id,
                          bool has_backbone) {
  for (size_t i = 0; i < prep.atoms.size(); ++i) {
    const auto& pa = prep.atoms[i];
    const bool h_flag = is_hydrogen_atom(pa.name, pa.amber_type);
    const bool bb_flag = is_backbone_atom_name(pa.name, has_backbone);

    float r_star = h_flag ? 1.2f : 1.7f;
    float eps    = h_flag ? 0.015f : 0.1f;
    float vol    = h_flag ? 8.0f : 20.0f;
    if (const VdwAtomType* vdw = ff.find_vdw(pa.amber_type)) {
      r_star = vdw->r_star;
      eps    = vdw->eps;
      vol    = vdw->volume;
    }

    sys.x.push_back(static_cast<float>(coords[i].x));
    sys.y.push_back(static_cast<float>(coords[i].y));
    sys.z.push_back(static_cast<float>(coords[i].z));
    sys.r_star.push_back(r_star);
    sys.eps.push_back(eps);
    sys.charge.push_back(pa.charge);
    sys.volume.push_back(vol);
    sys.res_idx.push_back(res_idx);
    sys.chain_id.push_back(chain_id);
    sys.is_backbone.push_back(bb_flag ? 1 : 0);
    sys.is_hydrogen.push_back(h_flag ? 1 : 0);
    sys.elem_class.push_back(ForceField::classify_element(pa.name, pa.amber_type, false));
    sys.atom_name.push_back(pa.name);
    sys.amber_type.push_back(pa.amber_type);
  }
}

// Determine 2-char right-aligned PDB element symbol for write_pdb
std::string pdb_element_symbol(const std::string& atom_name, const std::string& amber_type) {
  std::string at = to_upper(amber_type);
  if (at == "ZN" || at == "MG" || at == "FE" || at == "NI" || at == "CU" || at == "MN" ||
      at == "CL" || at == "BR") {
    return at;
  }
  if (!atom_name.empty()) {
    if (atom_name.size() >= 2 && std::isdigit(static_cast<unsigned char>(atom_name[0])) &&
        atom_name[1] == 'H') {
      return "H";
    }
    char c = static_cast<char>(std::toupper(static_cast<unsigned char>(atom_name[0])));
    if (c == 'C' || c == 'N' || c == 'O' || c == 'S' || c == 'H' || c == 'P' || c == 'F' ||
        c == 'I') {
      return std::string(1, c);
    }
  }
  if (!at.empty()) return at.substr(0, std::min<size_t>(2, at.size()));
  return "C";
}

// Format 4-char PDB atom name column (cols 13-16)
std::string format_pdb_atom_name(const std::string& name, const std::string& elem) {
  if (name.size() >= 4) return name.substr(0, 4);
  if (elem.size() == 2) {
    // 2-letter elements (ZN, FE, MG, ...) start in col 13 (index 0 of 4-char field)
    std::string out = name;
    while (out.size() < 4) out.push_back(' ');
    return out;
  }
  // 1-letter elements start in col 14 (leading space)
  std::string out = " " + name;
  while (out.size() < 4) out.push_back(' ');
  return out;
}

struct ParsedAtom {
  std::string raw_name;
  char alt_loc = ' ';
  double occupancy = 1.0;
  DVec3 pos;
  bool is_hetatm = false;
};

struct ParsedResidue {
  char chain_char = 'A';
  int resseq = 0;
  char icode = ' ';
  std::string raw_resname;
  std::string canon_resname;
  bool is_hetatm_record = false;
  bool is_protein_aa = false;
  bool is_cap = false;
  bool is_het = false;
  bool is_nterm = false;
  bool is_cterm = false;
  // Deduplicated by raw_name (highest occupancy altLoc wins)
  std::unordered_map<std::string, ParsedAtom> atoms;
};

bool has_mmcif_extension(const std::string& path) {
  const auto dot = path.find_last_of('.');
  if (dot == std::string::npos) return false;
  const std::string ext = to_upper(path.substr(dot));
  return ext == ".CIF" || ext == ".MMCIF";
}

bool looks_like_mmcif(std::ifstream& ifs) {
  const auto start_pos = ifs.tellg();
  std::string line;
  bool is_cif = false;
  int checked = 0;
  while (checked < 64 && std::getline(ifs, line)) {
    const std::string t = trim(line);
    if (t.empty() || t[0] == '#') continue;
    ++checked;
    const std::string tu = to_upper(t);
    if (tu.compare(0, 5, "DATA_") == 0 || tu == "LOOP_" ||
        tu.compare(0, 11, "_ATOM_SITE.") == 0) {
      is_cif = true;
      break;
    }
    if (tu.compare(0, 6, "ATOM  ") == 0 || tu.compare(0, 6, "HETATM") == 0 ||
        tu.compare(0, 6, "HEADER") == 0 || tu.compare(0, 6, "REMARK") == 0 ||
        tu.compare(0, 5, "MODEL") == 0 || tu.compare(0, 6, "CRYST1") == 0) {
      is_cif = false;
      break;
    }
  }
  ifs.clear();
  ifs.seekg(start_pos);
  return is_cif;
}

bool is_cif_null(const std::string& tok) {
  return tok.empty() || tok == "." || tok == "?";
}

// Tokenize a single mmCIF data line (outside semicolon multiline blocks).
// Handles single-quoted, double-quoted, and unquoted tokens plus '#' comments.
void tokenize_cif_line(const std::string& line, std::vector<std::string>& out) {
  const size_t n = line.size();
  size_t i = 0;
  while (i < n) {
    while (i < n && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (i >= n) break;
    if (line[i] == '#') break;

    if (line[i] == '\'' || line[i] == '"') {
      const char q = line[i++];
      const size_t start = i;
      while (i < n) {
        if (line[i] == q && (i + 1 == n || std::isspace(static_cast<unsigned char>(line[i + 1])))) {
          break;
        }
        ++i;
      }
      out.emplace_back(line.substr(start, i - start));
      if (i < n && line[i] == q) ++i;
    } else {
      const size_t start = i;
      while (i < n && !std::isspace(static_cast<unsigned char>(line[i]))) ++i;
      out.emplace_back(line.substr(start, i - start));
    }
  }
}

std::string format_cif_token(const std::string& s) {
  if (s.empty()) return "?";
  bool needs_quote = false;
  bool has_single  = false;
  bool has_double  = false;
  for (char c : s) {
    if (std::isspace(static_cast<unsigned char>(c)) || c == '#' || c == ';' || c == '_') {
      needs_quote = true;
    }
    if (c == '\'') {
      has_single = true;
      needs_quote = true;
    }
    if (c == '"') {
      has_double = true;
      needs_quote = true;
    }
  }
  if (!needs_quote) return s;
  if (!has_double) return "\"" + s + "\"";
  if (!has_single) return "'" + s + "'";
  return "\"" + s + "\"";
}

}  // namespace

// ============================================================================
// StructureBuilder::load_pdb (auto-detects PDB and mmCIF)
// ============================================================================

SystemTopology StructureBuilder::load_pdb(const std::string& pdb_path,
                                          const ForceField& ff,
                                          const PdbLoadOptions& opts) {
  std::ifstream ifs(pdb_path);
  if (!ifs.is_open()) {
    throw std::runtime_error("StructureBuilder::load_pdb: cannot open structure file: " + pdb_path);
  }

  // Track residues keyed by (chain_char, resseq, icode), preserving first-seen order
  struct ResKey {
    char chain;
    int resseq;
    char icode;
    bool operator==(const ResKey& o) const {
      return chain == o.chain && resseq == o.resseq && icode == o.icode;
    }
  };
  struct ResKeyHash {
    size_t operator()(const ResKey& k) const {
      size_t h = static_cast<size_t>(static_cast<unsigned char>(k.chain));
      h = h * 1315423911u ^ static_cast<size_t>(k.resseq);
      h = h * 1315423911u ^ static_cast<size_t>(static_cast<unsigned char>(k.icode));
      return h;
    }
  };

  std::vector<ParsedResidue> parsed_residues;
  std::unordered_map<ResKey, size_t, ResKeyHash> res_lookup;
  // Track preferred residue name & best occupancy per ResKey (for microheterogeneity altLocs)
  std::vector<std::pair<char, double>> res_best_alt;

  bool saw_atom = false;

  auto record_atom = [&](bool is_hetatm,
                         char chain_char,
                         const std::string& raw_res,
                         int resseq,
                         char icode,
                         char alt_loc,
                         const std::string& raw_atom,
                         double x, double y, double z,
                         double occ) {
    if (!opts.keep_chains.empty() && opts.keep_chains.find(chain_char) == std::string::npos) {
      return;
    }
    if (raw_res.empty() || raw_atom.empty()) return;
    if (opts.strip_waters && is_water_name(raw_res)) return;
    if (is_zinc_name(raw_res) && !opts.keep_zinc) return;

    const std::string canon_res = normalize_resname(raw_res);

    // Skip unknown residues not in ForceField
    const bool has_template =
        (ff.find_residue(canon_res) != nullptr) ||
        (ff.find_residue(ForceField::template_name_for(canon_res, false, false)) != nullptr);
    if (!has_template) return;

    saw_atom = true;

    ResKey key{chain_char, resseq, icode};
    auto it = res_lookup.find(key);
    size_t idx = 0;
    if (it == res_lookup.end()) {
      idx = parsed_residues.size();
      res_lookup[key] = idx;
      ParsedResidue pr;
      pr.chain_char = chain_char;
      pr.resseq = resseq;
      pr.icode = icode;
      pr.raw_resname = raw_res;
      pr.canon_resname = canon_res;
      pr.is_hetatm_record = is_hetatm;
      parsed_residues.push_back(std::move(pr));
      res_best_alt.emplace_back(alt_loc, occ);
    } else {
      idx = it->second;
      // Handle microheterogeneity (different resName on altLoc B vs A)
      if (parsed_residues[idx].raw_resname != raw_res) {
        const auto [best_alt, best_occ] = res_best_alt[idx];
        bool take_new = false;
        if (occ > best_occ + 1e-6) {
          take_new = true;
        } else if (std::fabs(occ - best_occ) <= 1e-6 && alt_loc == ' ' && best_alt != ' ') {
          take_new = true;
        }
        if (take_new) {
          parsed_residues[idx].raw_resname = raw_res;
          parsed_residues[idx].canon_resname = canon_res;
          parsed_residues[idx].is_hetatm_record = is_hetatm;
          parsed_residues[idx].atoms.clear();
          res_best_alt[idx] = {alt_loc, occ};
        } else {
          return;
        }
      }
    }

    auto& amap = parsed_residues[idx].atoms;
    auto ait = amap.find(raw_atom);
    if (ait == amap.end()) {
      amap[raw_atom] = ParsedAtom{raw_atom, alt_loc, occ, {x, y, z}, is_hetatm};
    } else {
      // Keep blank altLoc over non-blank, otherwise highest occupancy (tie-break: lower altLoc char)
      const ParsedAtom& cur = ait->second;
      bool replace = false;
      if (alt_loc == ' ' && cur.alt_loc != ' ') {
        replace = true;
      } else if (cur.alt_loc == ' ' && alt_loc != ' ') {
        replace = false;
      } else if (occ > cur.occupancy + 1e-6) {
        replace = true;
      } else if (std::fabs(occ - cur.occupancy) <= 1e-6 && alt_loc < cur.alt_loc) {
        replace = true;
      }
      if (replace) {
        ait->second = ParsedAtom{raw_atom, alt_loc, occ, {x, y, z}, is_hetatm};
      }
    }
  };

  const bool is_mmcif = has_mmcif_extension(pdb_path) || looks_like_mmcif(ifs);

  if (is_mmcif) {
    // Parse PDBx/mmCIF _atom_site loop (first model only, matching PDB ENDMDL semantics)
    std::string line;
    bool in_semicolon_block = false;
    bool in_loop_header     = false;
    bool in_atom_site_data  = false;

    std::vector<std::string> loop_tags;
    int col_group      = -1;
    int col_auth_atom  = -1, col_label_atom  = -1;
    int col_auth_comp  = -1, col_label_comp  = -1;
    int col_auth_asym  = -1, col_label_asym  = -1;
    int col_auth_seq   = -1, col_label_seq   = -1;
    int col_ins_code   = -1;
    int col_alt_id     = -1;
    int col_x          = -1, col_y = -1, col_z = -1;
    int col_occ        = -1;
    int col_model      = -1;

    std::vector<std::string> row_tokens;
    std::vector<std::string> line_tokens;
    std::string first_model_id;
    int fallback_het_resseq = 1;

    auto init_atom_site_columns = [&]() {
      col_group = col_auth_atom = col_label_atom = -1;
      col_auth_comp = col_label_comp = -1;
      col_auth_asym = col_label_asym = -1;
      col_auth_seq = col_label_seq = -1;
      col_ins_code = col_alt_id = -1;
      col_x = col_y = col_z = col_occ = col_model = -1;

      for (int c = 0; c < static_cast<int>(loop_tags.size()); ++c) {
        const std::string& tag = loop_tags[c];
        if      (tag == "_atom_site.group_PDB")          col_group      = c;
        else if (tag == "_atom_site.auth_atom_id")       col_auth_atom  = c;
        else if (tag == "_atom_site.label_atom_id")      col_label_atom = c;
        else if (tag == "_atom_site.auth_comp_id")       col_auth_comp  = c;
        else if (tag == "_atom_site.label_comp_id")      col_label_comp = c;
        else if (tag == "_atom_site.auth_asym_id")       col_auth_asym  = c;
        else if (tag == "_atom_site.label_asym_id")      col_label_asym = c;
        else if (tag == "_atom_site.auth_seq_id")        col_auth_seq   = c;
        else if (tag == "_atom_site.label_seq_id")       col_label_seq  = c;
        else if (tag == "_atom_site.pdbx_PDB_ins_code")  col_ins_code   = c;
        else if (tag == "_atom_site.label_alt_id")       col_alt_id     = c;
        else if (tag == "_atom_site.Cartn_x")            col_x          = c;
        else if (tag == "_atom_site.Cartn_y")            col_y          = c;
        else if (tag == "_atom_site.Cartn_z")            col_z          = c;
        else if (tag == "_atom_site.occupancy")          col_occ        = c;
        else if (tag == "_atom_site.pdbx_PDB_model_num") col_model      = c;
      }
    };

    auto process_atom_site_row = [&](const std::vector<std::string>& row) {
      if (col_x < 0 || col_y < 0 || col_z < 0) return;

      // Only keep the first model (matches PDB ENDMDL)
      if (col_model >= 0 && !is_cif_null(row[col_model])) {
        if (first_model_id.empty()) {
          first_model_id = row[col_model];
        } else if (row[col_model] != first_model_id) {
          return;
        }
      }

      bool is_hetatm = false;
      if (col_group >= 0) {
        const std::string grp = to_upper(row[col_group]);
        if (grp == "HETATM") {
          is_hetatm = true;
        } else if (grp != "ATOM") {
          return;
        }
      }

      auto pick_str = [&](int primary, int secondary) -> std::string {
        if (primary >= 0 && !is_cif_null(row[primary])) return row[primary];
        if (secondary >= 0 && !is_cif_null(row[secondary])) return row[secondary];
        return "";
      };

      const std::string raw_atom = to_upper(pick_str(col_auth_atom, col_label_atom));
      const std::string raw_res  = to_upper(pick_str(col_auth_comp, col_label_comp));
      const std::string asym_str = pick_str(col_auth_asym, col_label_asym);
      const char chain_char = asym_str.empty() ? ' ' : asym_str[0];

      int resseq = 0;
      const std::string seq_str = pick_str(col_auth_seq, col_label_seq);
      if (!parse_int_safe(seq_str, resseq)) {
        if (is_hetatm) {
          resseq = fallback_het_resseq++;
        } else {
          return;
        }
      }

      char icode = ' ';
      if (col_ins_code >= 0 && !is_cif_null(row[col_ins_code])) {
        icode = row[col_ins_code][0];
      }

      char alt_loc = ' ';
      if (col_alt_id >= 0 && !is_cif_null(row[col_alt_id])) {
        alt_loc = row[col_alt_id][0];
      }

      double x = 0.0, y = 0.0, z = 0.0;
      if (!parse_double_safe(row[col_x], x) ||
          !parse_double_safe(row[col_y], y) ||
          !parse_double_safe(row[col_z], z)) {
        return;
      }

      double occ = 1.0;
      if (col_occ >= 0 && !is_cif_null(row[col_occ])) {
        double parsed_occ = 1.0;
        if (parse_double_safe(row[col_occ], parsed_occ)) occ = parsed_occ;
      }

      record_atom(is_hetatm, chain_char, raw_res, resseq, icode, alt_loc, raw_atom, x, y, z, occ);
    };

    while (std::getline(ifs, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();

      if (in_semicolon_block) {
        if (!line.empty() && line[0] == ';') {
          in_semicolon_block = false;
        }
        continue;
      }
      if (!line.empty() && line[0] == ';') {
        in_semicolon_block = true;
        continue;
      }

      const std::string t = trim(line);
      if (t.empty() || t[0] == '#') continue;

      const std::string tu = to_upper(t);
      const bool is_block_kw =
          (tu == "LOOP_" || tu.compare(0, 5, "DATA_") == 0 ||
           tu.compare(0, 5, "SAVE_") == 0 || tu == "STOP_");

      if (in_atom_site_data) {
        if (is_block_kw || t[0] == '_') {
          in_atom_site_data = false;
          row_tokens.clear();
          if (saw_atom) break;
        } else {
          line_tokens.clear();
          tokenize_cif_line(t, line_tokens);
          const size_t ncols = loop_tags.size();
          for (std::string& tok : line_tokens) {
            row_tokens.push_back(std::move(tok));
            if (row_tokens.size() == ncols) {
              process_atom_site_row(row_tokens);
              row_tokens.clear();
            }
          }
          continue;
        }
      }

      if (tu == "LOOP_") {
        in_loop_header = true;
        loop_tags.clear();
        continue;
      }

      if (in_loop_header) {
        if (t[0] == '_') {
          // Strip any trailing comment/whitespace from tag name
          size_t end_tag = 0;
          while (end_tag < t.size() && !std::isspace(static_cast<unsigned char>(t[end_tag]))) {
            ++end_tag;
          }
          loop_tags.push_back(t.substr(0, end_tag));
          continue;
        } else {
          in_loop_header = false;
          if (!loop_tags.empty() && loop_tags[0].compare(0, 11, "_atom_site.") == 0) {
            init_atom_site_columns();
            in_atom_site_data = true;
            row_tokens.clear();
            if (is_block_kw) {
              in_atom_site_data = false;
              continue;
            }
            line_tokens.clear();
            tokenize_cif_line(t, line_tokens);
            const size_t ncols = loop_tags.size();
            for (std::string& tok : line_tokens) {
              row_tokens.push_back(std::move(tok));
              if (row_tokens.size() == ncols) {
                process_atom_site_row(row_tokens);
                row_tokens.clear();
              }
            }
          }
        }
      }
    }
  } else {
    // Parse standard fixed-width PDB ATOM / HETATM records
    std::string line;
    while (std::getline(ifs, line)) {
      if (line.size() >= 6 && line.compare(0, 6, "ENDMDL") == 0) {
        if (saw_atom) break;
        continue;
      }
      if (line.size() >= 3 && line.compare(0, 3, "END") == 0 &&
          (line.size() == 3 || std::isspace(static_cast<unsigned char>(line[3])))) {
        if (saw_atom) break;
        continue;
      }
      if (line.size() < 54) continue;

      const bool is_atom   = (line.compare(0, 6, "ATOM  ") == 0);
      const bool is_hetatm = (line.compare(0, 6, "HETATM") == 0);
      if (!is_atom && !is_hetatm) continue;

      const char chain_char = line[21];
      const std::string raw_res = to_upper(trim(line.substr(17, 3)));
      int resseq = 0;
      if (!parse_int_safe(line.substr(22, 4), resseq)) continue;
      const char icode = line[26];
      const char alt_loc = line[16];
      const std::string raw_atom = to_upper(trim(line.substr(12, 4)));

      double x = 0.0, y = 0.0, z = 0.0;
      if (!parse_double_safe(line.substr(30, 8), x) ||
          !parse_double_safe(line.substr(38, 8), y) ||
          !parse_double_safe(line.substr(46, 8), z)) {
        continue;
      }
      double occ = 1.0;
      if (line.size() >= 60) {
        double parsed_occ = 1.0;
        if (parse_double_safe(line.substr(54, 6), parsed_occ)) occ = parsed_occ;
      }

      record_atom(is_hetatm, chain_char, raw_res, resseq, icode, alt_loc, raw_atom, x, y, z, occ);
    }
  }

  // Classify each parsed residue (protein AA vs cap vs HET/ion)
  for (auto& pr : parsed_residues) {
    const char aa1 = ForceField::aa3_to_aa1(pr.canon_resname);
    pr.is_cap = is_cap_name(pr.canon_resname);
    pr.is_protein_aa = (aa1 != 'X' && !pr.is_cap);
    pr.is_het = (!pr.is_protein_aa && !pr.is_cap);
  }

  // Group residues by chain_char in order of first appearance (so ChainInfo ranges are contiguous,
  // and chain-associated HETATMs like bound ZN3 remain grouped with their host chain).
  std::vector<char> chain_order;
  std::unordered_map<char, std::vector<ParsedResidue>> by_chain;
  for (auto& pr : parsed_residues) {
    if (by_chain.find(pr.chain_char) == by_chain.end()) {
      chain_order.push_back(pr.chain_char);
    }
    by_chain[pr.chain_char].push_back(std::move(pr));
  }

  std::vector<ParsedResidue> ordered;
  ordered.reserve(parsed_residues.size());
  for (char ch : chain_order) {
    auto& vec = by_chain[ch];
    // Detect true chain termini among protein residues in this chain
    int first_prot = -1;
    int last_prot = -1;
    for (int i = 0; i < static_cast<int>(vec.size()); ++i) {
      if (vec[i].is_protein_aa) {
        if (first_prot < 0) first_prot = i;
        last_prot = i;
      }
    }
    if (first_prot >= 0) {
      // Check if preceded by ACE cap
      bool capped_n = (first_prot > 0 && vec[first_prot - 1].canon_resname == "ACE");
      // Check if followed by NME/NHE cap
      bool capped_c = (last_prot + 1 < static_cast<int>(vec.size()) &&
                       (vec[last_prot + 1].canon_resname == "NME" ||
                        vec[last_prot + 1].canon_resname == "NHE"));

      if (first_prot == last_prot) {
        // Single-residue protein chain: amber.prep has separate N-term and C-term templates
        bool has_oxt = (vec[first_prot].atoms.count("OXT") > 0 ||
                        vec[first_prot].atoms.count("OT2") > 0);
        if (!capped_n && !capped_c) {
          if (has_oxt) {
            vec[first_prot].is_cterm = true;
          } else {
            vec[first_prot].is_nterm = true;
          }
        } else if (!capped_n && capped_c) {
          vec[first_prot].is_nterm = true;
        } else if (capped_n && !capped_c) {
          vec[first_prot].is_cterm = true;
        }
      } else {
        if (!capped_n) vec[first_prot].is_nterm = true;
        if (!capped_c) vec[last_prot].is_cterm = true;
      }
    }
    for (auto& pr : vec) ordered.push_back(std::move(pr));
  }

  // Detect disulfides: CYS SG - SG < 2.3 A -> convert both to CYX
  if (opts.detect_disulfides) {
    std::vector<std::pair<size_t, DVec3>> cys_sgs;
    for (size_t i = 0; i < ordered.size(); ++i) {
      if (ordered[i].canon_resname != "CYS") continue;
      auto it = ordered[i].atoms.find("SG");
      if (it != ordered[i].atoms.end()) {
        cys_sgs.emplace_back(i, it->second.pos);
      }
    }
    std::vector<bool> paired(cys_sgs.size(), false);
    for (size_t a = 0; a < cys_sgs.size(); ++a) {
      if (paired[a]) continue;
      size_t best_b = cys_sgs.size();
      double best_d = 2.3;
      for (size_t b = a + 1; b < cys_sgs.size(); ++b) {
        if (paired[b]) continue;
        double d = norm(cys_sgs[a].second - cys_sgs[b].second);
        if (d < best_d) {
          best_d = d;
          best_b = b;
        }
      }
      if (best_b < cys_sgs.size()) {
        paired[a] = true;
        paired[best_b] = true;
        ordered[cys_sgs[a].first].canon_resname = "CYX";
        ordered[cys_sgs[best_b].first].canon_resname = "CYX";
      }
    }
  }

  // Build SystemTopology chains, residues, and reconstructed atom coordinates
  SystemTopology sys;
  std::unordered_map<char, int> chain_char_to_id;
  for (size_t c = 0; c < chain_order.size(); ++c) {
    ChainInfo ci;
    ci.chain_char = chain_order[c];
    ci.chain_id = static_cast<int>(c);
    sys.chains.push_back(ci);
    chain_char_to_id[chain_order[c]] = static_cast<int>(c);
  }

  // Track previous residue's C coordinate (for exact peptide-plane backbone H placement)
  bool prev_has_c = false;
  DVec3 prev_c_pos{0.0, 0.0, 0.0};
  int prev_chain_id = -1;
  bool prev_is_cterm = false;
  bool prev_can_peptide = false;

  for (const auto& pr : ordered) {
    const int cid = chain_char_to_id.at(pr.chain_char);

    std::string tmpl_name = pr.canon_resname;
    const PrepResidue* prep = nullptr;
    if (pr.is_protein_aa) {
      tmpl_name = ForceField::template_name_for(pr.canon_resname, pr.is_nterm, pr.is_cterm);
      prep = ff.find_residue(tmpl_name);
    }
    if (!prep) {
      tmpl_name = pr.canon_resname;
      prep = ff.find_residue(tmpl_name);
    }
    if (!prep) continue;

    const int m = static_cast<int>(prep->atoms.size());
    std::unordered_map<std::string, int> tmpl_idx;
    tmpl_idx.reserve(m * 2);
    for (int i = 0; i < m; ++i) tmpl_idx[prep->atoms[i].name] = i;

    std::vector<DVec3> coords(m);
    std::vector<bool> placed(m, false);

    for (const auto& [raw_an, pa] : pr.atoms) {
      std::string norm_an = normalize_atom_name(raw_an, pr.raw_resname, pr.canon_resname, *prep);
      auto it = tmpl_idx.find(norm_an);
      if (it == tmpl_idx.end()) continue;
      int ti = it->second;
      bool h_flag = is_hydrogen_atom(prep->atoms[ti].name, prep->atoms[ti].amber_type);
      if (opts.rebuild_hydrogens && h_flag) continue;
      coords[ti] = pa.pos;
      placed[ti] = true;
    }

    const bool curr_can_peptide = is_polymeric_resname(pr.canon_resname) || pr.is_cap;

    // Check if peptide-bonded to previous residue's C (within 2.2 A, same chain, no break)
    bool bonded_to_prev_c = false;
    if (prev_has_c && cid == prev_chain_id && !pr.is_nterm && !prev_is_cterm &&
        curr_can_peptide && prev_can_peptide) {
      auto it_n = tmpl_idx.find("N");
      if (it_n != tmpl_idx.end() && placed[it_n->second]) {
        if (norm(prev_c_pos - coords[it_n->second]) < 2.2) {
          bonded_to_prev_c = true;
        }
      }
    }

    reconstruct_residue_coords(*prep, coords, placed, bonded_to_prev_c, prev_c_pos, pr.is_nterm);

    const int r_idx = static_cast<int>(sys.residues.size());
    const int atom_start = static_cast<int>(sys.x.size());

    ResidueInfo ri;
    ri.res_name      = pr.canon_resname;
    ri.template_name = prep->name;
    ri.aa1           = pr.is_protein_aa ? ForceField::aa3_to_aa1(pr.canon_resname) : 'X';
    ri.chain_char    = pr.chain_char;
    ri.pdb_resseq    = pr.resseq;
    ri.icode         = pr.icode;
    ri.chain_id      = cid;
    ri.atom_start    = atom_start;
    ri.atom_count    = m;
    ri.is_nterm      = pr.is_nterm;
    ri.is_cterm      = pr.is_cterm;
    ri.is_het        = pr.is_het;
    sys.residues.push_back(std::move(ri));

    append_residue_atoms(sys, *prep, coords, ff, r_idx, cid, curr_can_peptide);

    // Update prev C tracker
    auto it_c = tmpl_idx.find("C");
    if (it_c != tmpl_idx.end() && placed[it_c->second]) {
      prev_has_c = true;
      prev_c_pos = coords[it_c->second];
    } else {
      prev_has_c = false;
    }
    prev_chain_id    = cid;
    prev_is_cterm    = pr.is_cterm;
    prev_can_peptide = curr_can_peptide;
  }

  // Finalize ChainInfo contiguous ranges (pruning any empty chains)
  std::vector<ChainInfo> final_chains;
  std::vector<int> old_to_new_cid(sys.chains.size(), -1);
  for (int r = 0; r < static_cast<int>(sys.residues.size()); ++r) {
    int ocid = sys.residues[r].chain_id;
    if (old_to_new_cid[ocid] < 0) {
      int ncid = static_cast<int>(final_chains.size());
      old_to_new_cid[ocid] = ncid;
      ChainInfo ci;
      ci.chain_char = sys.chains[ocid].chain_char;
      ci.chain_id   = ncid;
      ci.res_start  = r;
      ci.res_count  = 0;
      ci.atom_start = sys.residues[r].atom_start;
      ci.atom_count = 0;
      final_chains.push_back(ci);
    }
    int ncid = old_to_new_cid[ocid];
    sys.residues[r].chain_id = ncid;
    final_chains[ncid].res_count += 1;
    final_chains[ncid].atom_count += sys.residues[r].atom_count;
  }
  for (int i = 0; i < static_cast<int>(sys.chain_id.size()); ++i) {
    sys.chain_id[i] = old_to_new_cid[sys.chain_id[i]];
  }
  sys.chains = std::move(final_chains);

  sys.n_atoms    = static_cast<int>(sys.x.size());
  sys.n_residues = static_cast<int>(sys.residues.size());
  sys.n_chains   = static_cast<int>(sys.chains.size());

  rebuild_topology_terms(sys, ff);
  return sys;
}

// ============================================================================
// StructureBuilder::rebuild_topology_terms
// ============================================================================

void StructureBuilder::rebuild_topology_terms(SystemTopology& sys, const ForceField& ff) {
  sys.n_atoms    = static_cast<int>(sys.x.size());
  sys.n_residues = static_cast<int>(sys.residues.size());
  sys.n_chains   = static_cast<int>(sys.chains.size());

  const int N = sys.n_atoms;
  const int R = sys.n_residues;

  std::vector<std::vector<int>> adj(N);
  auto add_bond = [&](int u, int v) {
    if (u < 0 || v < 0 || u >= N || v >= N || u == v) return;
    if (std::find(adj[u].begin(), adj[u].end(), v) == adj[u].end()) {
      adj[u].push_back(v);
      adj[v].push_back(u);
    }
  };

  // (a) Intra-residue parent links and (b) ring-closure loop_bonds
  for (int r = 0; r < R; ++r) {
    const auto& res = sys.residues[r];
    const PrepResidue* prep = ff.find_residue(res.template_name);
    if (!prep) prep = ff.find_residue(res.res_name);
    if (!prep) continue;

    std::unordered_map<std::string, int> name_to_global;
    name_to_global.reserve(static_cast<size_t>(res.atom_count) * 2 + 1);
    for (int i = res.atom_start; i < res.atom_start + res.atom_count; ++i) {
      name_to_global[sys.atom_name[i]] = i;
    }

    for (size_t i = 0; i < prep->atoms.size(); ++i) {
      int pidx = prep->atoms[i].parent_idx;
      if (pidx < 0 || pidx >= static_cast<int>(prep->atoms.size())) continue;
      auto it_u = name_to_global.find(prep->atoms[i].name);
      auto it_v = name_to_global.find(prep->atoms[pidx].name);
      if (it_u != name_to_global.end() && it_v != name_to_global.end()) {
        add_bond(it_u->second, it_v->second);
      }
    }

    for (const auto& lb : prep->loop_bonds) {
      auto it_u = name_to_global.find(lb.first);
      auto it_v = name_to_global.find(lb.second);
      if (it_u != name_to_global.end() && it_v != name_to_global.end()) {
        add_bond(it_u->second, it_v->second);
      }
    }
  }

  // (c) Peptide bonds C(r-1) - N(r) respecting chain IDs, termini, and chain breaks (< 2.2 A)
  std::vector<bool> has_prev_peptide(R, false);
  std::vector<bool> has_next_peptide(R, false);
  for (int r = 1; r < R; ++r) {
    const auto& prev = sys.residues[r - 1];
    const auto& curr = sys.residues[r];
    if (prev.chain_id != curr.chain_id) continue;
    if (prev.is_cterm || curr.is_nterm) continue;
    const bool prev_poly = is_polymeric_resname(prev.res_name) || is_cap_name(prev.res_name);
    const bool curr_poly = is_polymeric_resname(curr.res_name) || is_cap_name(curr.res_name);
    if (!prev_poly || !curr_poly) continue;

    const int c_prev = find_atom_in_residue(sys, r - 1, "C");
    const int n_curr = find_atom_in_residue(sys, r, "N");
    if (c_prev >= 0 && n_curr >= 0 && atom_dist(sys, c_prev, n_curr) < 2.2f) {
      add_bond(c_prev, n_curr);
      has_prev_peptide[r] = true;
      has_next_peptide[r - 1] = true;
    }
  }

  // (d) Disulfide bonds SG - SG between CYX residues (< 2.5 A)
  std::vector<int> cyx_sgs;
  for (int r = 0; r < R; ++r) {
    const auto& res = sys.residues[r];
    if (res.res_name == "CYX" || res.template_name == "CYX" ||
        res.template_name == "CXN" || res.template_name == "CXC") {
      int sg = find_atom_in_residue(sys, r, "SG");
      if (sg >= 0) cyx_sgs.push_back(sg);
    }
  }
  std::vector<bool> sg_paired(cyx_sgs.size(), false);
  for (size_t a = 0; a < cyx_sgs.size(); ++a) {
    if (sg_paired[a]) continue;
    size_t best_b = cyx_sgs.size();
    float best_d = 2.5f;
    for (size_t b = a + 1; b < cyx_sgs.size(); ++b) {
      if (sg_paired[b]) continue;
      float d = atom_dist(sys, cyx_sgs[a], cyx_sgs[b]);
      if (d < best_d) {
        best_d = d;
        best_b = b;
      }
    }
    if (best_b < cyx_sgs.size()) {
      sg_paired[a] = true;
      sg_paired[best_b] = true;
      add_bond(cyx_sgs[a], cyx_sgs[best_b]);
    }
  }

  // Sort adjacency lists ascending for canonical term ordering
  for (int i = 0; i < N; ++i) {
    std::sort(adj[i].begin(), adj[i].end());
    adj[i].erase(std::unique(adj[i].begin(), adj[i].end()), adj[i].end());
  }

  // Refresh elem_class using actual covalent connectivity (distinguishes H_C vs H_POL)
  sys.elem_class.resize(N);
  for (int i = 0; i < N; ++i) {
    bool bonded_to_polar = false;
    for (int nb : adj[i]) {
      if (sys.is_hydrogen[nb]) continue;
      char c = !sys.amber_type[nb].empty() ? sys.amber_type[nb][0]
                                           : (!sys.atom_name[nb].empty() ? sys.atom_name[nb][0] : 'C');
      if (c == 'N' || c == 'O' || c == 'S') {
        bonded_to_polar = true;
        break;
      }
    }
    sys.elem_class[i] = ForceField::classify_element(sys.atom_name[i], sys.amber_type[i],
                                                     bonded_to_polar);
  }

  // 1. Bonds: every unique edge (i < j)
  sys.bonds.clear();
  for (int i = 0; i < N; ++i) {
    for (int j : adj[i]) {
      if (j <= i) continue;
      AmberBondParam bp;
      if (ff.lookup_bond(sys.amber_type[i], sys.amber_type[j], bp)) {
        sys.bonds.push_back(BondTerm{i, j, bp.k, bp.r0});
      }
    }
  }

  // 2. Angles: every unique 1-2-3 path (i, j, k) with i < k
  sys.angles.clear();
  for (int j = 0; j < N; ++j) {
    const auto& nbs = adj[j];
    for (size_t a = 0; a < nbs.size(); ++a) {
      for (size_t b = a + 1; b < nbs.size(); ++b) {
        const int i = nbs[a];
        const int k = nbs[b];
        AmberAngleParam ap;
        if (ff.lookup_angle(sys.amber_type[i], sys.amber_type[j], sys.amber_type[k], ap)) {
          sys.angles.push_back(AngleTerm{i, j, k, ap.k_theta, ap.theta0});
        }
      }
    }
  }

  // 3. Proper dihedrals: every unique 1-2-3-4 simple path with central bond j < k
  sys.dihedrals.clear();
  std::vector<AmberTorsionEntry> tors_buf;
  for (int j = 0; j < N; ++j) {
    for (int k : adj[j]) {
      if (k <= j) continue;
      for (int i : adj[j]) {
        if (i == k) continue;
        for (int l : adj[k]) {
          if (l == j || l == i) continue;
          tors_buf.clear();
          if (ff.lookup_dihedral(sys.amber_type[i], sys.amber_type[j],
                                 sys.amber_type[k], sys.amber_type[l], tors_buf)) {
            for (const auto& e : tors_buf) {
              if (std::fabs(e.vn_div) < 1e-8f) continue;
              sys.dihedrals.push_back(TorsionTerm{i, j, k, l, e.vn_div, e.period, e.phase});
            }
          }
        }
      }
    }
  }

  // 4. Improper dihedrals from PrepResidue::impropers (resolving -M / +M across peptide bonds)
  sys.impropers.clear();
  for (int r = 0; r < R; ++r) {
    const auto& res = sys.residues[r];
    const PrepResidue* prep = ff.find_residue(res.template_name);
    if (!prep) prep = ff.find_residue(res.res_name);
    if (!prep) continue;

    for (const auto& imp : prep->impropers) {
      int idx[4] = {-1, -1, -1, -1};
      bool ok = true;
      for (int t = 0; t < 4; ++t) {
        if (imp[t] == "-M") {
          if (has_prev_peptide[r]) idx[t] = find_atom_in_residue(sys, r - 1, "C");
        } else if (imp[t] == "+M") {
          if (has_next_peptide[r]) idx[t] = find_atom_in_residue(sys, r + 1, "N");
        } else {
          idx[t] = find_atom_in_residue(sys, r, imp[t]);
        }
        if (idx[t] < 0) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      if (idx[0] == idx[1] || idx[0] == idx[2] || idx[0] == idx[3] ||
          idx[1] == idx[2] || idx[1] == idx[3] || idx[2] == idx[3]) {
        continue;
      }

      tors_buf.clear();
      if (ff.lookup_improper(sys.amber_type[idx[0]], sys.amber_type[idx[1]],
                             sys.amber_type[idx[2]], sys.amber_type[idx[3]], tors_buf)) {
        for (const auto& e : tors_buf) {
          if (std::fabs(e.vn_div) < 1e-8f) continue;
          sys.impropers.push_back(
              TorsionTerm{idx[0], idx[1], idx[2], idx[3], e.vn_div, e.period, e.phase});
        }
      }
    }
  }

  // 5. Exclusions CSR: BFS depth 1 & 2 -> EXCL_12_13, depth 3 (not 1/2) -> EXCL_14
  sys.excl_offset.assign(N + 1, 0);
  sys.excl_partner.clear();
  sys.excl_type.clear();
  sys.excl_partner.reserve(static_cast<size_t>(N) * 16);
  sys.excl_type.reserve(static_cast<size_t>(N) * 16);

  std::vector<int> stamp(N, 0);
  std::vector<uint8_t> dist_arr(N, 0);
  std::vector<int> bfs_nodes;
  std::vector<std::pair<int, uint8_t>> partners;

  for (int i = 0; i < N; ++i) {
    const int cur_stamp = i + 1;
    stamp[i] = cur_stamp;
    dist_arr[i] = 0;
    bfs_nodes.clear();
    bfs_nodes.push_back(i);
    partners.clear();

    size_t head = 0;
    while (head < bfs_nodes.size()) {
      const int u = bfs_nodes[head++];
      const uint8_t du = dist_arr[u];
      if (du >= 3) continue;
      for (int v : adj[u]) {
        if (stamp[v] == cur_stamp) continue;
        stamp[v] = cur_stamp;
        const uint8_t dv = static_cast<uint8_t>(du + 1);
        dist_arr[v] = dv;
        partners.emplace_back(v, (dv <= 2) ? EXCL_12_13 : EXCL_14);
        if (dv < 3) bfs_nodes.push_back(v);
      }
    }

    std::sort(partners.begin(), partners.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [p, t] : partners) {
      sys.excl_partner.push_back(p);
      sys.excl_type.push_back(t);
    }
    sys.excl_offset[i + 1] = static_cast<int>(sys.excl_partner.size());
  }

  // 6. H-bond donors & acceptors
  sys.hb_donors.clear();
  sys.hb_acceptors.clear();
  for (int d = 0; d < N; ++d) {
    if (sys.is_hydrogen[d]) continue;
    const auto& res = sys.residues[sys.res_idx[d]];

    // Donors: covalent edge (d, h) where h is hydrogen
    for (int h : adj[d]) {
      if (!sys.is_hydrogen[h]) continue;
      HBondDonorClass d_class = HBondDonorClass::BB_NH;
      if (ForceField::classify_donor(res.res_name, sys.atom_name[d], sys.amber_type[d],
                                     sys.amber_type[h], sys.is_backbone[d] != 0, res.is_nterm,
                                     d_class)) {
        sys.hb_donors.push_back(
            HBondDonor{d, h, sys.chain_id[d], sys.res_idx[d], static_cast<uint8_t>(d_class)});
      }
    }

    // Acceptors: heavy atom d with covalently bonded heavy base atom b
    HBondAcceptorClass a_class = HBondAcceptorClass::BB_O;
    HBondHyb hyb = HBondHyb::SP2;
    if (ForceField::classify_acceptor(res.res_name, sys.atom_name[d], sys.amber_type[d],
                                      sys.is_backbone[d] != 0, res.is_cterm, a_class, hyb)) {
      int base = -1;
      // Prefer "C" for carbonyl O / OXT, otherwise first heavy neighbor
      for (int nb : adj[d]) {
        if (sys.is_hydrogen[nb]) continue;
        if (sys.atom_name[nb] == "C") {
          base = nb;
          break;
        }
        if (base < 0) base = nb;
      }
      if (base < 0 && !adj[d].empty()) base = adj[d][0];
      if (base >= 0 && base != d) {
        sys.hb_acceptors.push_back(
            HBondAcceptor{d, base, sys.chain_id[d], sys.res_idx[d],
                          static_cast<uint8_t>(a_class), static_cast<uint8_t>(hyb)});
      }
    }
  }

  // 7. Kinematic sidechain RotGroups from PrepResidue::chi_chains
  sys.rot_groups.clear();
  sys.rot_members.clear();

  std::vector<int> rot_stamp(N, 0);
  int cur_rot_stamp = 0;

  for (int r = 0; r < R; ++r) {
    auto& res = sys.residues[r];
    res.rot_group_start = static_cast<int>(sys.rot_groups.size());
    res.rot_group_count = 0;
    res.phi_group = -1;
    res.psi_group = -1;

    if (res.is_het || res.res_name == "PRO" || res.aa1 == 'X') continue;

    const PrepResidue* prep = ff.find_residue(res.template_name);
    if (!prep || prep->chi_chains.empty()) {
      prep = ff.find_residue(res.res_name);
    }
    if (!prep || prep->chi_chains.empty()) continue;

    int chi_counter = 0;
    for (const auto& raw_chain : prep->chi_chains) {
      size_t start_off = 0;
      if (!raw_chain.empty() && is_all_digits(raw_chain[0]) &&
          find_atom_in_residue(sys, r, raw_chain[0]) < 0) {
        start_off = 1;
      }
      if (raw_chain.size() < start_off + 4) continue;

      for (size_t k = start_off; k + 3 < raw_chain.size(); ++k) {
        const int atom_i = find_atom_in_residue(sys, r, raw_chain[k]);
        const int axis_a = find_atom_in_residue(sys, r, raw_chain[k + 1]);
        const int axis_b = find_atom_in_residue(sys, r, raw_chain[k + 2]);
        const int atom_l = find_atom_in_residue(sys, r, raw_chain[k + 3]);
        if (atom_i < 0 || axis_a < 0 || axis_b < 0 || atom_l < 0) continue;

        // BFS from axis_b without crossing edge (axis_b, axis_a).
        // Abort if ring closure reaches axis_a, backbone (N/CA/C), or another residue (disulfide).
        ++cur_rot_stamp;
        rot_stamp[axis_b] = cur_rot_stamp;
        std::vector<int> q;
        q.push_back(axis_b);
        std::vector<int> members;
        bool invalid_ring_or_crosslink = false;

        for (size_t qh = 0; qh < q.size() && !invalid_ring_or_crosslink; ++qh) {
          const int u = q[qh];
          for (int v : adj[u]) {
            if (u == axis_b && v == axis_a) continue;
            if (v == axis_a) {
              invalid_ring_or_crosslink = true;
              break;
            }
            if (sys.res_idx[v] != r) {
              invalid_ring_or_crosslink = true;
              break;
            }
            if (sys.atom_name[v] == "N" || sys.atom_name[v] == "CA" || sys.atom_name[v] == "C") {
              invalid_ring_or_crosslink = true;
              break;
            }
            if (rot_stamp[v] == cur_rot_stamp) continue;
            rot_stamp[v] = cur_rot_stamp;
            q.push_back(v);
            members.push_back(v);
          }
        }

        if (invalid_ring_or_crosslink || members.empty()) continue;

        std::sort(members.begin(), members.end());
        RotGroup rg;
        rg.axis_a       = axis_a;
        rg.axis_b       = axis_b;
        rg.res_idx      = r;
        rg.chi_idx      = chi_counter++;
        rg.atom_i       = atom_i;
        rg.atom_l       = atom_l;
        rg.member_start = static_cast<int>(sys.rot_members.size());
        rg.member_count = static_cast<int>(members.size());

        sys.rot_members.insert(sys.rot_members.end(), members.begin(), members.end());
        sys.rot_groups.push_back(rg);
        res.rot_group_count += 1;
      }
    }
  }

  // 8. Populate GB-OBC2 (mbondi2), Shrake-Rupley SASA, Lazaridis-Karplus EEF1,
  //    and Pickett-Sternberg sidechain entropy parameters
  ForceField::populate_solvation_params(sys);
}

// ============================================================================
// StructureBuilder::mutate
// ============================================================================

SystemTopology StructureBuilder::mutate(const SystemTopology& src,
                                        const ForceField& ff,
                                        const std::vector<MutationSpec>& mutations) {
  std::unordered_map<int, char> mut_map;
  mut_map.reserve(mutations.size() * 2 + 1);
  for (const auto& m : mutations) {
    if (m.res_idx < 0 || m.res_idx >= src.n_residues) {
      throw std::out_of_range("StructureBuilder::mutate: res_idx out of range: " +
                              std::to_string(m.res_idx));
    }
    mut_map[m.res_idx] = static_cast<char>(std::toupper(static_cast<unsigned char>(m.new_aa1)));
  }

  SystemTopology dst;
  dst.chains = src.chains;
  dst.residues.reserve(src.n_residues);
  dst.x.reserve(src.n_atoms + 64);
  dst.y.reserve(src.n_atoms + 64);
  dst.z.reserve(src.n_atoms + 64);
  dst.r_star.reserve(src.n_atoms + 64);
  dst.eps.reserve(src.n_atoms + 64);
  dst.charge.reserve(src.n_atoms + 64);
  dst.volume.reserve(src.n_atoms + 64);
  dst.res_idx.reserve(src.n_atoms + 64);
  dst.chain_id.reserve(src.n_atoms + 64);
  dst.is_backbone.reserve(src.n_atoms + 64);
  dst.is_hydrogen.reserve(src.n_atoms + 64);
  dst.elem_class.reserve(src.n_atoms + 64);
  dst.atom_name.reserve(src.n_atoms + 64);
  dst.amber_type.reserve(src.n_atoms + 64);

  for (int r = 0; r < src.n_residues; ++r) {
    const auto& old_res = src.residues[r];
    const int new_atom_start = static_cast<int>(dst.x.size());

    auto mit = mut_map.find(r);
    if (mit == mut_map.end()) {
      // Unmutated residue: copy exact atoms and coordinates verbatim
      ResidueInfo ri = old_res;
      ri.atom_start = new_atom_start;
      dst.residues.push_back(std::move(ri));

      const int old_end = old_res.atom_start + old_res.atom_count;
      for (int i = old_res.atom_start; i < old_end; ++i) {
        dst.x.push_back(src.x[i]);
        dst.y.push_back(src.y[i]);
        dst.z.push_back(src.z[i]);
        dst.r_star.push_back(src.r_star[i]);
        dst.eps.push_back(src.eps[i]);
        dst.charge.push_back(src.charge[i]);
        dst.volume.push_back(src.volume[i]);
        dst.res_idx.push_back(r);
        dst.chain_id.push_back(old_res.chain_id);
        dst.is_backbone.push_back(src.is_backbone[i]);
        dst.is_hydrogen.push_back(src.is_hydrogen[i]);
        dst.elem_class.push_back(src.elem_class[i]);
        dst.atom_name.push_back(src.atom_name[i]);
        dst.amber_type.push_back(src.amber_type[i]);
      }
      continue;
    }

    const std::string raw3 = ForceField::aa1_to_aa3(mit->second);
    if (raw3.empty()) {
      throw std::runtime_error(std::string("StructureBuilder::mutate: invalid AA1 '") +
                               mit->second + "'");
    }
    const std::string canon = normalize_resname(raw3);
    std::string tmpl_name = ForceField::template_name_for(canon, old_res.is_nterm, old_res.is_cterm);
    const PrepResidue* prep = ff.find_residue(tmpl_name);
    if (!prep) prep = ff.find_residue(canon);
    if (!prep) {
      throw std::runtime_error("StructureBuilder::mutate: template not found for " + tmpl_name);
    }

    // Gather old residue atom coordinates
    std::unordered_map<std::string, DVec3> old_coords;
    const int old_end = old_res.atom_start + old_res.atom_count;
    for (int i = old_res.atom_start; i < old_end; ++i) {
      old_coords[src.atom_name[i]] = {src.x[i], src.y[i], src.z[i]};
    }

    // Align new template onto rigid backbone triangle (N, CA, C) so CA-CB chirality & angles
    // are not distorted by crystal vs template psi (O orientation). Fall back to adding O if < 3.
    std::vector<DVec3> src_pts;
    std::vector<DVec3> dst_pts;
    for (const char* an : {"N", "CA", "C"}) {
      auto it_old = old_coords.find(an);
      auto it_tmp = prep->template_coords.find(an);
      if (it_old != old_coords.end() && it_tmp != prep->template_coords.end()) {
        src_pts.push_back(to_dvec3(it_tmp->second));
        dst_pts.push_back(it_old->second);
      }
    }
    if (src_pts.size() < 3) {
      auto it_old = old_coords.find("O");
      auto it_tmp = prep->template_coords.find("O");
      if (it_old != old_coords.end() && it_tmp != prep->template_coords.end()) {
        src_pts.push_back(to_dvec3(it_tmp->second));
        dst_pts.push_back(it_old->second);
      }
    }

    const RigidTransform xf = fit_rigid_transform(src_pts, dst_pts);

    const bool has_ca_anchor = (old_coords.count("CA") > 0 && prep->template_coords.count("CA") > 0);
    const DVec3 old_ca = has_ca_anchor ? old_coords.at("CA") : DVec3{};
    const DVec3 tmp_ca = has_ca_anchor ? to_dvec3(prep->template_coords.at("CA")) : DVec3{};

    const int m = static_cast<int>(prep->atoms.size());
    std::vector<DVec3> new_coords(m);
    std::vector<bool> placed(m, false);

    // Preserve exact backbone heavy atoms (N, CA, C, O, OXT) and backbone amide H (unless PRO)
    auto preserve_if_present = [&](const std::string& an) -> bool {
      if (an == "N" || an == "CA" || an == "C" || an == "O") return true;
      if (old_res.is_cterm && an == "OXT") return true;
      if (canon != "PRO" && an == "H") return true;
      return false;
    };

    for (int i = 0; i < m; ++i) {
      const std::string& an = prep->atoms[i].name;
      if (preserve_if_present(an)) {
        auto it_old = old_coords.find(an);
        if (it_old != old_coords.end()) {
          new_coords[i] = it_old->second;
          placed[i] = true;
          continue;
        }
      }
      // Place sidechain and newly needed atoms from aligned template
      auto it_tmp = prep->template_coords.find(an);
      if (it_tmp != prep->template_coords.end()) {
        if (has_ca_anchor && an != "H" && an != "H1" && an != "H2" && an != "H3") {
          // Anchor sidechain at exact old CA for exact CA-CB / CA-HA bond length
          new_coords[i] = old_ca + xf.rotate(to_dvec3(it_tmp->second) - tmp_ca);
          placed[i] = true;
        } else if (!old_res.is_nterm && an == "H") {
          // Defer backbone amide H (e.g. PRO -> non-PRO) to exact peptide-plane placement below
          placed[i] = false;
        } else {
          new_coords[i] = xf.apply(to_dvec3(it_tmp->second));
          placed[i] = true;
        }
      }
    }

    // Reconstruct any remaining unplaced atoms (e.g. backbone H when mutating PRO -> non-PRO,
    // or N-term H1/H2/H3 anchored to exact old N)
    bool has_prev_c = false;
    DVec3 prev_c_pos{0.0, 0.0, 0.0};
    if (r > 0 && !old_res.is_nterm && src.residues[r - 1].chain_id == old_res.chain_id &&
        !src.residues[r - 1].is_cterm &&
        (is_polymeric_resname(src.residues[r - 1].res_name) ||
         is_cap_name(src.residues[r - 1].res_name))) {
      int c_prev = find_atom_in_residue(src, r - 1, "C");
      int n_curr = find_atom_in_residue(src, r, "N");
      if (c_prev >= 0 && n_curr >= 0 && atom_dist(src, c_prev, n_curr) < 2.2f) {
        has_prev_c = true;
        prev_c_pos = {src.x[c_prev], src.y[c_prev], src.z[c_prev]};
      }
    }

    // Re-anchor N-term H1/H2/H3 locally onto exact N frame if N was preserved
    if (old_res.is_nterm) {
      for (int i = 0; i < m; ++i) {
        const std::string& an = prep->atoms[i].name;
        if (an == "H1" || an == "H2" || an == "H3") placed[i] = false;
      }
    }

    bool any_unplaced = false;
    for (bool p : placed) {
      if (!p) {
        any_unplaced = true;
        break;
      }
    }
    if (any_unplaced) {
      reconstruct_residue_coords(*prep, new_coords, placed, has_prev_c, prev_c_pos,
                                 old_res.is_nterm);
    }

    ResidueInfo ri;
    ri.res_name      = canon;
    ri.template_name = prep->name;
    ri.aa1           = ForceField::aa3_to_aa1(canon);
    ri.chain_char    = old_res.chain_char;
    ri.pdb_resseq    = old_res.pdb_resseq;
    ri.icode         = old_res.icode;
    ri.chain_id      = old_res.chain_id;
    ri.atom_start    = new_atom_start;
    ri.atom_count    = m;
    ri.is_nterm      = old_res.is_nterm;
    ri.is_cterm      = old_res.is_cterm;
    ri.is_het        = false;
    dst.residues.push_back(std::move(ri));

    append_residue_atoms(dst, *prep, new_coords, ff, r, old_res.chain_id, true);
  }

  // Recompute ChainInfo atom ranges
  for (auto& ci : dst.chains) {
    ci.atom_start = 0;
    ci.atom_count = 0;
    if (ci.res_count > 0) {
      ci.atom_start = dst.residues[ci.res_start].atom_start;
      for (int r = ci.res_start; r < ci.res_start + ci.res_count; ++r) {
        ci.atom_count += dst.residues[r].atom_count;
      }
    }
  }

  dst.n_atoms    = static_cast<int>(dst.x.size());
  dst.n_residues = static_cast<int>(dst.residues.size());
  dst.n_chains   = static_cast<int>(dst.chains.size());

  rebuild_topology_terms(dst, ff);
  return dst;
}

// ============================================================================
// StructureBuilder::truncate_chain
// ============================================================================

SystemTopology StructureBuilder::truncate_chain(const SystemTopology& src,
                                                const ForceField& ff,
                                                int chain_id,
                                                int max_protein_res,
                                                bool use_nme_cap) {
  if (chain_id < 0 || chain_id >= src.n_chains) {
    throw std::out_of_range("StructureBuilder::truncate_chain: chain_id out of range: " +
                            std::to_string(chain_id));
  }
  if (max_protein_res <= 0) {
    throw std::invalid_argument("StructureBuilder::truncate_chain: max_protein_res must be >= 1");
  }

  const ChainInfo& target_chain = src.chains[chain_id];
  const int target_res_end = target_chain.res_start + target_chain.res_count;

  std::vector<int> poly_res;
  poly_res.reserve(static_cast<size_t>(target_chain.res_count));
  for (int r = target_chain.res_start; r < target_res_end; ++r) {
    const auto& res = src.residues[r];
    if (is_polymeric_resname(res.res_name) && !is_cap_name(res.res_name)) {
      poly_res.push_back(r);
    }
  }
  if (poly_res.empty()) {
    return src;
  }

  const int n_poly = static_cast<int>(poly_res.size());
  const int k = std::min(n_poly, max_protein_res);
  const int last_kept_src_r = poly_res[static_cast<size_t>(k - 1)];

  SystemTopology out;
  out.chains.reserve(src.chains.size());
  out.residues.reserve(src.residues.size() + 1);
  const size_t est_atoms = static_cast<size_t>(src.n_atoms) + 16;
  out.x.reserve(est_atoms);
  out.y.reserve(est_atoms);
  out.z.reserve(est_atoms);
  out.r_star.reserve(est_atoms);
  out.eps.reserve(est_atoms);
  out.charge.reserve(est_atoms);
  out.volume.reserve(est_atoms);
  out.res_idx.reserve(est_atoms);
  out.chain_id.reserve(est_atoms);
  out.is_backbone.reserve(est_atoms);
  out.is_hydrogen.reserve(est_atoms);
  out.elem_class.reserve(est_atoms);
  out.atom_name.reserve(est_atoms);
  out.amber_type.reserve(est_atoms);

  auto copy_residue_verbatim = [&](int src_r) {
    const auto& old_res = src.residues[src_r];
    const int new_r = static_cast<int>(out.residues.size());
    const int new_atom_start = static_cast<int>(out.x.size());

    ResidueInfo ri = old_res;
    ri.atom_start = new_atom_start;
    out.residues.push_back(std::move(ri));

    const int old_end = old_res.atom_start + old_res.atom_count;
    for (int i = old_res.atom_start; i < old_end; ++i) {
      out.x.push_back(src.x[i]);
      out.y.push_back(src.y[i]);
      out.z.push_back(src.z[i]);
      out.r_star.push_back(src.r_star[i]);
      out.eps.push_back(src.eps[i]);
      out.charge.push_back(src.charge[i]);
      out.volume.push_back(src.volume[i]);
      out.res_idx.push_back(new_r);
      out.chain_id.push_back(old_res.chain_id);
      out.is_backbone.push_back(src.is_backbone[i]);
      out.is_hydrogen.push_back(src.is_hydrogen[i]);
      out.elem_class.push_back(src.elem_class[i]);
      out.atom_name.push_back(src.atom_name[i]);
      out.amber_type.push_back(src.amber_type[i]);
    }
  };

  for (int c = 0; c < src.n_chains; ++c) {
    const auto& sc = src.chains[c];
    ChainInfo ci;
    ci.chain_char = sc.chain_char;
    ci.chain_id   = c;
    ci.res_start  = static_cast<int>(out.residues.size());
    ci.atom_start = static_cast<int>(out.x.size());

    if (c != chain_id) {
      const int c_end = sc.res_start + sc.res_count;
      for (int r = sc.res_start; r < c_end; ++r) {
        copy_residue_verbatim(r);
      }
    } else {
      // 1. Copy leading caps (e.g. ACE) and residues 0 .. k-2 verbatim
      for (int r = target_chain.res_start; r < last_kept_src_r; ++r) {
        copy_residue_verbatim(r);
      }

      // 2. Convert new last polymeric residue (index k-1) to C-term or internal template
      const auto& old_last = src.residues[last_kept_src_r];
      const bool target_is_nterm = old_last.is_nterm;
      const bool target_is_cterm = use_nme_cap ? false : (!target_is_nterm);
      const std::string canon = normalize_resname(old_last.res_name);

      std::string tmpl_name =
          ForceField::template_name_for(canon, target_is_nterm, target_is_cterm);
      const PrepResidue* prep = ff.find_residue(tmpl_name);
      if (!prep) {
        tmpl_name = canon;
        prep = ff.find_residue(tmpl_name);
      }
      if (!prep) {
        throw std::runtime_error("StructureBuilder::truncate_chain: template not found for " +
                                 tmpl_name);
      }

      if (old_last.is_nterm == target_is_nterm &&
          old_last.is_cterm == target_is_cterm &&
          old_last.template_name == prep->name) {
        copy_residue_verbatim(last_kept_src_r);
      } else {
        std::unordered_map<std::string, DVec3> old_heavy;
        const int old_end = old_last.atom_start + old_last.atom_count;
        for (int i = old_last.atom_start; i < old_end; ++i) {
          if (!src.is_hydrogen[i]) {
            old_heavy[src.atom_name[i]] = {src.x[i], src.y[i], src.z[i]};
          }
        }

        const int m = static_cast<int>(prep->atoms.size());
        std::vector<DVec3> coords(m);
        std::vector<bool> placed(m, false);
        int n_local_idx = -1;
        for (int i = 0; i < m; ++i) {
          const auto& pa = prep->atoms[i];
          if (pa.name == "N") n_local_idx = i;
          if (!is_hydrogen_atom(pa.name, pa.amber_type)) {
            auto it = old_heavy.find(pa.name);
            if (it != old_heavy.end()) {
              coords[i] = it->second;
              placed[i] = true;
            }
          }
        }

        // Check peptide bond to previous residue on this chain for exact amide H placement
        bool has_prev_c = false;
        DVec3 prev_c_pos{0.0, 0.0, 0.0};
        if (static_cast<int>(out.residues.size()) > ci.res_start && !target_is_nterm) {
          const int prev_out_r = static_cast<int>(out.residues.size()) - 1;
          const auto& prev_res = out.residues[prev_out_r];
          if (!prev_res.is_cterm &&
              (is_polymeric_resname(prev_res.res_name) || is_cap_name(prev_res.res_name))) {
            const int c_prev = find_atom_in_residue(out, prev_out_r, "C");
            if (c_prev >= 0 && n_local_idx >= 0 && placed[n_local_idx]) {
              DVec3 cp{out.x[c_prev], out.y[c_prev], out.z[c_prev]};
              if (norm(cp - coords[n_local_idx]) < 2.2) {
                has_prev_c = true;
                prev_c_pos = cp;
              }
            }
          }
        }

        reconstruct_residue_coords(*prep, coords, placed, has_prev_c, prev_c_pos,
                                   target_is_nterm);

        const int new_r = static_cast<int>(out.residues.size());
        const int new_atom_start = static_cast<int>(out.x.size());

        ResidueInfo ri;
        ri.res_name      = canon;
        ri.template_name = prep->name;
        ri.aa1           = old_last.aa1;
        ri.chain_char    = old_last.chain_char;
        ri.pdb_resseq    = old_last.pdb_resseq;
        ri.icode         = old_last.icode;
        ri.chain_id      = chain_id;
        ri.atom_start    = new_atom_start;
        ri.atom_count    = m;
        ri.is_nterm      = target_is_nterm;
        ri.is_cterm      = target_is_cterm;
        ri.is_het        = false;
        out.residues.push_back(std::move(ri));

        append_residue_atoms(out, *prep, coords, ff, new_r, chain_id, true);
      }

      // 3. Optionally append neutral N-methyl amide (NME) cap
      if (use_nme_cap) {
        const PrepResidue* nme_prep = ff.find_residue("NME");
        if (!nme_prep) {
          throw std::runtime_error("StructureBuilder::truncate_chain: NME template not found");
        }

        const int last_out_r = static_cast<int>(out.residues.size()) - 1;
        const int c_idx  = find_atom_in_residue(out, last_out_r, "C");
        const int ca_idx = find_atom_in_residue(out, last_out_r, "CA");
        const int o_idx  = find_atom_in_residue(out, last_out_r, "O");
        if (c_idx < 0 || ca_idx < 0 || o_idx < 0) {
          throw std::runtime_error(
              "StructureBuilder::truncate_chain: last residue missing CA/C/O for NME cap");
        }

        const DVec3 pos_CA{out.x[ca_idx], out.y[ca_idx], out.z[ca_idx]};
        const DVec3 pos_C{out.x[c_idx], out.y[c_idx], out.z[c_idx]};
        const DVec3 pos_O{out.x[o_idx], out.y[o_idx], out.z[o_idx]};

        DVec3 pos_N{0.0, 0.0, 0.0};
        DVec3 pos_CH3{0.0, 0.0, 0.0};
        bool have_nme_heavy = false;

        // Reuse crystal N / CA (or existing NME N / CH3) from immediately following residue if valid
        const int next_src_r = last_kept_src_r + 1;
        if (next_src_r < target_res_end) {
          const auto& next_res = src.residues[next_src_r];
          if (is_polymeric_resname(next_res.res_name) || next_res.res_name == "NME") {
            const int n_next = find_atom_in_residue(src, next_src_r, "N");
            int ch3_next = find_atom_in_residue(src, next_src_r, "CH3");
            if (ch3_next < 0) ch3_next = find_atom_in_residue(src, next_src_r, "CA");
            if (ch3_next < 0 && next_res.res_name == "NME") {
              ch3_next = find_atom_in_residue(src, next_src_r, "C");
            }
            if (n_next >= 0 && ch3_next >= 0) {
              const DVec3 cand_N{src.x[n_next], src.y[n_next], src.z[n_next]};
              const DVec3 cand_CH3{src.x[ch3_next], src.y[ch3_next], src.z[ch3_next]};
              const double d_cn = norm(cand_N - pos_C);
              const double d_nch3 = norm(cand_CH3 - cand_N);
              if (d_cn > 0.8 && d_cn < 2.2 && d_nch3 > 0.9 && d_nch3 < 2.1) {
                pos_N = cand_N;
                pos_CH3 = cand_CH3;
                have_nme_heavy = true;
              }
            }
          }
        }

        // Otherwise build ideal trans-peptide geometry from last residue's (CA, C, O):
        //   C-N = 1.335 A, angle CA-C-N = 116.2 deg, planar opposite O
        //   N-CH3 = 1.449 A, angle C-N-CH3 = 121.9 deg, trans CA-C-N-CH3 = 180 deg
        if (!have_nme_heavy) {
          const DVec3 u_CA = normalize(pos_CA - pos_C);
          const DVec3 u_O  = normalize(pos_O - pos_C);
          DVec3 v_O_perp = u_O - u_CA * dot(u_O, u_CA);
          DVec3 e_perp;
          if (norm2(v_O_perp) > 1e-10) {
            e_perp = normalize(v_O_perp * (-1.0));
          } else {
            DVec3 ref = (std::fabs(u_CA.x) < 0.8) ? DVec3{1.0, 0.0, 0.0} : DVec3{0.0, 1.0, 0.0};
            e_perp = normalize(cross(u_CA, ref));
          }

          constexpr double kBondCN = 1.335;
          constexpr double kAngleCACN = 116.2 * DEG2RAD;
          const DVec3 u_N = u_CA * std::cos(kAngleCACN) + e_perp * std::sin(kAngleCACN);
          pos_N = pos_C + u_N * kBondCN;

          const DVec3 e_NC = u_N * (-1.0);
          const DVec3 v_CA_perp = u_CA - u_N * dot(u_CA, u_N);
          const DVec3 e_trans = normalize(v_CA_perp * (-1.0));
          constexpr double kBondNCH3 = 1.449;
          constexpr double kAngleCNCH3 = 121.9 * DEG2RAD;
          const DVec3 u_NCH3 = e_NC * std::cos(kAngleCNCH3) + e_trans * std::sin(kAngleCNCH3);
          pos_CH3 = pos_N + u_NCH3 * kBondNCH3;
        }

        const int nm = static_cast<int>(nme_prep->atoms.size());
        std::vector<DVec3> nme_coords(nm);
        std::vector<bool> nme_placed(nm, false);
        for (int i = 0; i < nm; ++i) {
          const std::string& an = nme_prep->atoms[i].name;
          if (an == "N") {
            nme_coords[i] = pos_N;
            nme_placed[i] = true;
          } else if (an == "CH3") {
            nme_coords[i] = pos_CH3;
            nme_placed[i] = true;
          }
        }

        reconstruct_residue_coords(*nme_prep, nme_coords, nme_placed,
                                   /*has_prev_c=*/true, pos_C, /*is_nterm=*/false);

        const int nme_r = static_cast<int>(out.residues.size());
        const int nme_atom_start = static_cast<int>(out.x.size());

        ResidueInfo nme_ri;
        nme_ri.res_name      = "NME";
        nme_ri.template_name = nme_prep->name;
        nme_ri.aa1           = 'X';
        nme_ri.chain_char    = target_chain.chain_char;
        nme_ri.pdb_resseq    = old_last.pdb_resseq + 1;
        nme_ri.icode         = ' ';
        nme_ri.chain_id      = chain_id;
        nme_ri.atom_start    = nme_atom_start;
        nme_ri.atom_count    = nm;
        nme_ri.is_nterm      = false;
        nme_ri.is_cterm      = false;
        nme_ri.is_het        = true;
        out.residues.push_back(std::move(nme_ri));

        append_residue_atoms(out, *nme_prep, nme_coords, ff, nme_r, chain_id, true);
      }

      // 4. Preserve any non-polymeric, non-cap HETATMs (e.g. bound ZN3) that followed on this chain
      for (int r = last_kept_src_r + 1; r < target_res_end; ++r) {
        const auto& res = src.residues[r];
        if (!is_polymeric_resname(res.res_name) && !is_cap_name(res.res_name)) {
          copy_residue_verbatim(r);
        }
      }
    }

    ci.res_count  = static_cast<int>(out.residues.size()) - ci.res_start;
    ci.atom_count = static_cast<int>(out.x.size()) - ci.atom_start;
    out.chains.push_back(ci);
  }

  out.n_atoms    = static_cast<int>(out.x.size());
  out.n_residues = static_cast<int>(out.residues.size());
  out.n_chains   = static_cast<int>(out.chains.size());

  rebuild_topology_terms(out, ff);
  return out;
}

// ============================================================================
// Dihedral math & CPU kinematic rotations
// ============================================================================

float StructureBuilder::compute_dihedral_rad(const SystemTopology& sys,
                                             int i, int j, int k, int l) {
  const DVec3 ri{sys.x[i], sys.y[i], sys.z[i]};
  const DVec3 rj{sys.x[j], sys.y[j], sys.z[j]};
  const DVec3 rk{sys.x[k], sys.y[k], sys.z[k]};
  const DVec3 rl{sys.x[l], sys.y[l], sys.z[l]};

  const DVec3 b1 = rj - ri;
  const DVec3 b2 = rk - rj;
  const DVec3 b3 = rl - rk;

  const double b2_len = norm(b2);
  if (b2_len < 1e-12) return 0.0f;

  const DVec3 n1 = cross(b1, b2);
  const DVec3 n2 = cross(b2, b3);
  const DVec3 u2 = b2 / b2_len;

  const double x = dot(n1, n2);
  const double y = dot(cross(n1, n2), u2);
  return static_cast<float>(std::atan2(y, x));
}

void StructureBuilder::rotate_group_cpu(SystemTopology& sys, int group_idx, float delta_rad) {
  if (group_idx < 0 || group_idx >= static_cast<int>(sys.rot_groups.size())) return;
  if (std::fabs(delta_rad) < 1e-12f) return;

  const RotGroup& g = sys.rot_groups[group_idx];
  const DVec3 pa{sys.x[g.axis_a], sys.y[g.axis_a], sys.z[g.axis_a]};
  const DVec3 pb{sys.x[g.axis_b], sys.y[g.axis_b], sys.z[g.axis_b]};
  const DVec3 u = normalize(pb - pa);
  if (norm2(u) < 1e-12) return;

  const double c   = std::cos(static_cast<double>(delta_rad));
  const double s   = std::sin(static_cast<double>(delta_rad));
  const double omc = 1.0 - c;

  const int end = g.member_start + g.member_count;
  for (int m = g.member_start; m < end; ++m) {
    const int idx = sys.rot_members[m];
    const DVec3 v{sys.x[idx] - pb.x, sys.y[idx] - pb.y, sys.z[idx] - pb.z};
    const double uv = dot(u, v);
    const DVec3 uxv = cross(u, v);
    const DVec3 vr = v * c + uxv * s + u * (uv * omc);
    sys.x[idx] = static_cast<float>(pb.x + vr.x);
    sys.y[idx] = static_cast<float>(pb.y + vr.y);
    sys.z[idx] = static_cast<float>(pb.z + vr.z);
  }
}

void StructureBuilder::set_chi_deg_cpu(SystemTopology& sys,
                                       int res_idx, int chi_idx, float target_deg) {
  if (res_idx < 0 || res_idx >= sys.n_residues) return;
  const auto& res = sys.residues[res_idx];
  const int g_end = res.rot_group_start + res.rot_group_count;
  for (int g_idx = res.rot_group_start; g_idx < g_end; ++g_idx) {
    const auto& g = sys.rot_groups[g_idx];
    if (g.chi_idx != chi_idx) continue;
    const double cur = static_cast<double>(
        compute_dihedral_rad(sys, g.atom_i, g.axis_a, g.axis_b, g.atom_l));
    double delta = static_cast<double>(target_deg) * DEG2RAD - cur;
    while (delta > PI) delta -= 2.0 * PI;
    while (delta < -PI) delta += 2.0 * PI;
    rotate_group_cpu(sys, g_idx, static_cast<float>(delta));
    return;
  }
}

// ============================================================================
// StructureBuilder::write_pdb
// ============================================================================

void StructureBuilder::write_pdb(const std::string& pdb_path,
                                 const SystemTopology& sys,
                                 const float* custom_x,
                                 const float* custom_y,
                                 const float* custom_z,
                                 const float* custom_bfactor) {
  if (has_mmcif_extension(pdb_path)) {
    write_cif(pdb_path, sys, custom_x, custom_y, custom_z, custom_bfactor);
    return;
  }

  std::ofstream ofs(pdb_path);
  if (!ofs.is_open()) {
    throw std::runtime_error("StructureBuilder::write_pdb: cannot open output file: " + pdb_path);
  }

  const float* px = custom_x ? custom_x : sys.x.data();
  const float* py = custom_y ? custom_y : sys.y.data();
  const float* pz = custom_z ? custom_z : sys.z.data();

  int serial = 1;
  char buf[128];

  for (const auto& chain : sys.chains) {
    bool had_protein = false;
    int last_prot_resseq = 0;
    char last_prot_icode = ' ';
    std::string last_prot_resname;

    const int r_end = chain.res_start + chain.res_count;
    for (int r = chain.res_start; r < r_end; ++r) {
      const auto& res = sys.residues[r];
      const bool is_poly_or_cap =
          !res.is_het || is_polymeric_resname(res.res_name) || is_cap_name(res.res_name);
      const char* rec = is_poly_or_cap ? "ATOM  " : "HETATM";
      std::string rname = res.res_name.substr(0, std::min<size_t>(3, res.res_name.size()));

      const int a_end = res.atom_start + res.atom_count;
      for (int a = res.atom_start; a < a_end; ++a) {
        const std::string elem = pdb_element_symbol(sys.atom_name[a], sys.amber_type[a]);
        const std::string aname4 = format_pdb_atom_name(sys.atom_name[a], elem);
        const double bfac = custom_bfactor ? static_cast<double>(custom_bfactor[a]) : 0.0;
        std::snprintf(buf, sizeof(buf),
                      "%-6s%5d %-4s %3s %c%4d%c   %8.3f%8.3f%8.3f%6.2f%6.2f          %2s\n",
                      rec, serial % 100000, aname4.c_str(), rname.c_str(),
                      res.chain_char, res.pdb_resseq % 10000, res.icode,
                      static_cast<double>(px[a]), static_cast<double>(py[a]),
                      static_cast<double>(pz[a]), 1.0, bfac, elem.c_str());
        ofs << buf;
        ++serial;
      }

      if (is_poly_or_cap) {
        had_protein = true;
        last_prot_resseq = res.pdb_resseq;
        last_prot_icode = res.icode;
        last_prot_resname = rname;
      }
    }

    if (had_protein) {
      std::snprintf(buf, sizeof(buf), "TER   %5d      %3s %c%4d%c\n",
                    serial % 100000, last_prot_resname.c_str(),
                    chain.chain_char, last_prot_resseq % 10000, last_prot_icode);
      ofs << buf;
      ++serial;
    }
  }

  ofs << "END\n";
}

// ============================================================================
// StructureBuilder::write_cif
// ============================================================================

void StructureBuilder::write_cif(const std::string& cif_path,
                                 const SystemTopology& sys,
                                 const float* custom_x,
                                 const float* custom_y,
                                 const float* custom_z,
                                 const float* custom_bfactor) {
  std::ofstream ofs(cif_path);
  if (!ofs.is_open()) {
    throw std::runtime_error("StructureBuilder::write_cif: cannot open output file: " + cif_path);
  }

  const float* px = custom_x ? custom_x : sys.x.data();
  const float* py = custom_y ? custom_y : sys.y.data();
  const float* pz = custom_z ? custom_z : sys.z.data();

  ofs << "data_protcad\n"
      << "#\n"
      << "loop_\n"
      << "_atom_site.group_PDB\n"
      << "_atom_site.id\n"
      << "_atom_site.type_symbol\n"
      << "_atom_site.label_atom_id\n"
      << "_atom_site.label_alt_id\n"
      << "_atom_site.label_comp_id\n"
      << "_atom_site.label_asym_id\n"
      << "_atom_site.label_entity_id\n"
      << "_atom_site.label_seq_id\n"
      << "_atom_site.pdbx_PDB_ins_code\n"
      << "_atom_site.Cartn_x\n"
      << "_atom_site.Cartn_y\n"
      << "_atom_site.Cartn_z\n"
      << "_atom_site.occupancy\n"
      << "_atom_site.B_iso_or_equiv\n"
      << "_atom_site.auth_seq_id\n"
      << "_atom_site.auth_comp_id\n"
      << "_atom_site.auth_asym_id\n"
      << "_atom_site.auth_atom_id\n"
      << "_atom_site.pdbx_PDB_model_num\n";

  int serial = 1;
  int entity_id = 0;
  char buf[256];

  for (const auto& chain : sys.chains) {
    ++entity_id;
    int label_seq = 0;
    const std::string asym = (chain.chain_char == ' ' || chain.chain_char == '\0')
                                 ? std::string("A")
                                 : std::string(1, chain.chain_char);

    const int r_end = chain.res_start + chain.res_count;
    for (int r = chain.res_start; r < r_end; ++r) {
      const auto& res = sys.residues[r];
      const bool is_poly_or_cap =
          !res.is_het || is_polymeric_resname(res.res_name) || is_cap_name(res.res_name);
      const char* grp = is_poly_or_cap ? "ATOM" : "HETATM";
      if (is_poly_or_cap) ++label_seq;

      const std::string lseq_str = is_poly_or_cap ? std::to_string(label_seq) : ".";
      const std::string comp = format_cif_token(res.res_name);
      const std::string ins  = (res.icode == ' ' || res.icode == '\0')
                                   ? std::string("?")
                                   : std::string(1, res.icode);

      const int a_end = res.atom_start + res.atom_count;
      for (int a = res.atom_start; a < a_end; ++a) {
        const std::string elem  = trim(pdb_element_symbol(sys.atom_name[a], sys.amber_type[a]));
        const std::string aname = format_cif_token(sys.atom_name[a]);
        const double bfac = custom_bfactor ? static_cast<double>(custom_bfactor[a]) : 0.0;
        std::snprintf(buf, sizeof(buf),
                      "%-6s %-6d %-2s %-5s . %-4s %-2s %-2d %-5s %-1s "
                      "%8.3f %8.3f %8.3f %5.2f %6.2f %-5d %-4s %-2s %-5s 1\n",
                      grp, serial, elem.c_str(), aname.c_str(),
                      comp.c_str(), asym.c_str(), entity_id, lseq_str.c_str(), ins.c_str(),
                      static_cast<double>(px[a]), static_cast<double>(py[a]),
                      static_cast<double>(pz[a]), 1.0, bfac,
                      res.pdb_resseq, comp.c_str(), asym.c_str(), aname.c_str());
        ofs << buf;
        ++serial;
      }
    }
  }

  ofs << "#\n";
}

// ============================================================================
// Neighborhood, interface, chain & sequence queries
// ============================================================================

std::vector<int> StructureBuilder::find_neighbor_residues(const SystemTopology& sys,
                                                          const std::vector<int>& seed_residues,
                                                          float cutoff_A) {
  std::vector<int> result;
  if (seed_residues.empty() || sys.n_residues == 0) return result;

  const float cutoff2 = cutoff_A * cutoff_A;

  // Collect heavy atom indices of all valid seed residues
  std::vector<int> seed_atoms;
  std::vector<uint8_t> is_neighbor(sys.n_residues, 0);
  for (int r : seed_residues) {
    if (r < 0 || r >= sys.n_residues) continue;
    is_neighbor[r] = 1;
    const auto& res = sys.residues[r];
    const int end = res.atom_start + res.atom_count;
    bool added_heavy = false;
    for (int a = res.atom_start; a < end; ++a) {
      if (!sys.is_hydrogen[a]) {
        seed_atoms.push_back(a);
        added_heavy = true;
      }
    }
    if (!added_heavy) {
      for (int a = res.atom_start; a < end; ++a) seed_atoms.push_back(a);
    }
  }

  for (int r = 0; r < sys.n_residues; ++r) {
    if (is_neighbor[r]) continue;
    const auto& res = sys.residues[r];
    const int end = res.atom_start + res.atom_count;
    bool close = false;
    for (int a = res.atom_start; a < end && !close; ++a) {
      if (sys.is_hydrogen[a]) continue;
      const float ax = sys.x[a], ay = sys.y[a], az = sys.z[a];
      for (int sa : seed_atoms) {
        const float dx = ax - sys.x[sa];
        const float dy = ay - sys.y[sa];
        const float dz = az - sys.z[sa];
        if (dx * dx + dy * dy + dz * dz <= cutoff2) {
          close = true;
          break;
        }
      }
    }
    if (close) is_neighbor[r] = 1;
  }

  for (int r = 0; r < sys.n_residues; ++r) {
    if (is_neighbor[r]) result.push_back(r);
  }
  return result;
}

std::vector<int> StructureBuilder::find_interface_residues(const SystemTopology& sys,
                                                           int chain_a, int chain_b,
                                                           float cutoff_A) {
  std::vector<int> result;
  if (chain_a < 0 || chain_a >= sys.n_chains ||
      chain_b < 0 || chain_b >= sys.n_chains ||
      chain_a == chain_b) {
    return result;
  }

  const float cutoff2 = cutoff_A * cutoff_A;
  const auto& ca = sys.chains[chain_a];
  const auto& cb = sys.chains[chain_b];

  std::vector<uint8_t> mark(sys.n_residues, 0);

  for (int ra = ca.res_start; ra < ca.res_start + ca.res_count; ++ra) {
    const auto& resa = sys.residues[ra];
    const int a_end = resa.atom_start + resa.atom_count;
    for (int rb = cb.res_start; rb < cb.res_start + cb.res_count; ++rb) {
      const auto& resb = sys.residues[rb];
      const int b_end = resb.atom_start + resb.atom_count;
      bool contact = false;
      for (int ia = resa.atom_start; ia < a_end && !contact; ++ia) {
        if (sys.is_hydrogen[ia]) continue;
        const float ax = sys.x[ia], ay = sys.y[ia], az = sys.z[ia];
        for (int ib = resb.atom_start; ib < b_end; ++ib) {
          if (sys.is_hydrogen[ib]) continue;
          const float dx = ax - sys.x[ib];
          const float dy = ay - sys.y[ib];
          const float dz = az - sys.z[ib];
          if (dx * dx + dy * dy + dz * dz <= cutoff2) {
            contact = true;
            break;
          }
        }
      }
      if (contact) {
        mark[ra] = 1;
        mark[rb] = 1;
      }
    }
  }

  for (int r = 0; r < sys.n_residues; ++r) {
    if (mark[r]) result.push_back(r);
  }
  return result;
}

int StructureBuilder::find_chain_id(const SystemTopology& sys, char chain_char) {
  for (const auto& c : sys.chains) {
    if (c.chain_char == chain_char) return c.chain_id;
  }
  return -1;
}

std::string StructureBuilder::chain_sequence(const SystemTopology& sys, int chain_id) {
  if (chain_id < 0 || chain_id >= sys.n_chains) return "";
  const auto& c = sys.chains[chain_id];
  std::string seq;
  seq.reserve(static_cast<size_t>(c.res_count));
  for (int r = c.res_start; r < c.res_start + c.res_count; ++r) {
    const auto& res = sys.residues[r];
    if (res.is_het || res.aa1 == 'X') continue;
    seq.push_back(res.aa1);
  }
  return seq;
}

}  // namespace protcad
