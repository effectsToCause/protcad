# ProtCAD 4.0

**ProtCAD 4.0** is a standalone C++20 batched protein physics and structure-optimization engine with native **CUDA** (Linux / NVIDIA) and **Metal** (macOS / Apple Silicon) GPU backends, implementing the **Unified Continuum-Lens Forcefield** on top of a **native AMBER ff14SB** topology and parameter loader.

It is designed for high-throughput, GPU-resident protein energy evaluation, point/combinatorial mutagenesis, sidechain rotamer packing, continuous Cartesian and torsional minimization, parallel simulated annealing, and multi-conformer Boltzmann binding free-energy ($\Delta G_{\text{bind}}$ / $\Delta\Delta G$) calculations.

---

## Key Capabilities

- **Single unified physics engine**: Self-consistent linear local-dielectric continuum-lens electrostatics, finite-protein cavity screening, exposure-gated linearized Poisson–Boltzmann salt screening, exact intra-group Still Born polar solvation, apolarity-gated nonpolar dispersion/hydrophobic entropy, AMBER ff14SB bonded terms, split van der Waals, and explicit 4-body directional hydrogen bonds.
- **Exact analytical gradients**: Full $O(N^2)$ three-pass analytical forces including many-body solvent-occlusion and local-dielectric derivatives ($\text{CosSim} \ge 0.999999$ against central finite differences across all energy terms).
- **Native 3-file AMBER loader**: Reads straight AMBER files (`data/amber/parm10.dat`, `data/amber/frcmod.ff14SB`, `data/amber.prep`) directly and derives 3D Z-matrix coordinates via NeRF placement, IUPAC $\chi$-chains, and hybridization-aware rotamer libraries on load—no legacy custom topology or rotamer files required.
- **Swappable published atomic parameter sets**: Runtime switching across `AMBER_FF14SB`, `AMBER_MDEC_075`, `CHARMM36M`, `OPLS_AA`, and `AMBER_BONDI` via `ForceField::apply_atomic_param_set()` and `GpuEnergyEngine::update_atomic_params()`.
- **Batched GPU execution**: Evaluates and relaxes $B = 1 \dots 256+$ conformations simultaneously in a single GPU stream with bit-consistent `B=1` vs `B=64` parity (`< 3e-13 kcal/mol` difference).

---

## Build & Run Instructions

### Prerequisites

CMake automatically selects the GPU backend via `PROTCAD_BACKEND` (`AUTO` by default: **Metal** on macOS, **CUDA** on Linux; override with `-DPROTCAD_BACKEND=CUDA` or `-DPROTCAD_BACKEND=METAL`).

**Linux (CUDA backend):**
- **Compiler**: C++20 compiler (GCC 11+ or Clang 15+)
- **CUDA Toolkit**: 11.8+ (tested with CUDA 12.6, driver 13.0)
- **Build tools**: CMake ≥ 3.24, Ninja (recommended) or Make
- **GPU**: Any recent NVIDIA GPU (Pascal `sm_61` through Hopper `sm_90` native SASS, plus `compute_90` PTX JIT forward-compatibility for Blackwell and newer GPUs)

**macOS (Metal backend):**
- **Hardware**: Apple Silicon Mac (M1–M5 family; tested on Apple M5 Pro with Metal 3.2 unified memory)
- **Toolchain**: Xcode Command Line Tools (`xcode-select --install`) — Metal shaders are embedded at build time and compiled in-process via `MTLDevice newLibraryWithSource:`, so no separate Xcode Metal Toolchain download is required
- **Build tools**: CMake ≥ 3.24, Ninja (recommended) or Make (`brew install cmake ninja`)

### Building

#### Linux (CUDA, auto-detected)

```bash
# Default multi-architecture build (optimal native SASS for sm_61/70/75/80/86/89/90 + sm_90 PTX)
cmake -B build -G Ninja
cmake --build build -j $(nproc)
```

For faster local builds targeting only the NVIDIA GPU installed on your machine:

```bash
cmake -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build -j $(nproc)
```

*(Note: On Linux systems with glibc ≥ 2.41 and CUDA < 12.8, `CMakeLists.txt` automatically applies the bundled `include/protcad/cuda_glibc_compat` header shim to resolve the C23 `cospi`/`sinpi`/`rsqrt` `noexcept` conflict.)*

#### macOS (Metal, auto-detected)

```bash
cmake -B build -G Ninja
cmake --build build -j $(sysctl -n hw.ncpu)
```

*(If both Xcode and Command Line Tools are installed with mismatched SDK versions, pass `DEVELOPER_DIR=/Library/Developer/CommandLineTools` to `cmake`.)*

### Running the Test Suite

```bash
ctest --test-dir build --output-on-failure -V
```

To pin execution to a specific NVIDIA GPU on Linux (e.g., device 1):

```bash
CUDA_VISIBLE_DEVICES=1 ctest --test-dir build --output-on-failure -V
```

The test suite verifies:
1. **`cuda_smoke` / `metal_smoke`**: GPU device enumeration, compute kernel dispatch, and atomic accumulation.
2. **`test_core`** (73 checks): Native AMBER ff14SB loader, NeRF Z-matrix geometry, IUPAC $\chi$-chains, hybridization rotamers, PDB loading/hydrogen rebuilding/disulfide detection (`tests/data/1crn.pdb`), mutagenesis, chain truncation (`cterm` and `nme` caps), exact CPU Rodrigues dihedral rotation, all 5 `AtomicParamSet`s, and the intra-group Still Born hydration hierarchy.
3. **`test_gpu_physics`** (21 checks): Central finite-difference gradient verification ($\text{CosSim} = 1.000000$ for bonds, angles, dihedrals, impropers, LJ/soft-rep/softcore VDW, H-bonds, tethers; $\text{CosSim} = 0.999999$ for the full coupled continuum-lens Hamiltonian), `B=1` vs `B=64` batch invariance, batched GPU throughput benchmark, `GpuOptimizer` clash resolution (`pack_rotamers`, `minimize_torsion`, `minimize_fire`, `relax_complex`), and runtime parameter-set switching.

### Command-Line Tools

#### 1. `protcad_energy` — Single-Structure, Binding, and Batched Throughput Evaluation

```bash
# Evaluate full energy breakdown on Crambin (1crn.pdb)
./build/protcad_energy --pdb tests/data/1crn.pdb

# Evaluate protein-ligand binding energy (ΔE = E_complex - E_receptor - E_ligand)
./build/protcad_energy --pdb complex.pdb --receptor A --ligand B

# Benchmark 128 parallel conformations on GPU
./build/protcad_energy --pdb tests/data/1crn.pdb --bench-batch 128
```

#### 2. `protcad_optimize` — Mutagenesis, Rotamer Packing & Continuous Relaxation

```bash
# Mutate buried Ala9 -> Trp in 1crn.pdb, pack neighbors (6.5 A), and FIRE-minimize
./build/protcad_optimize \
  --pdb tests/data/1crn.pdb \
  --mutate A:9:W \
  --pack-radius 6.5 \
  --sweeps 2 \
  --fire-steps 150 \
  --tether-k 5.0 \
  --out /tmp/1crn_A9W_relaxed.pdb

# Relax a receptor-ligand complex with parallel simulated annealing replicas
./build/protcad_optimize \
  --pdb complex.pdb \
  --receptor A --ligand B \
  --mutate A:42:Y;B@0:F \
  --sa-replicas 16 \
  --out /tmp/complex_relaxed.pdb
```

Mutation syntax accepts semicolon- or comma-separated specs:
- `A:42:V` — chain `A`, PDB residue number `42` → Valine
- `B@0:I` — chain `B`, 0-based chain residue index `0` → Isoleucine

#### 3. `protcad_batch_bench` — Manifest-Driven Batch Scoring & Ensemble $\Delta\Delta G$

```bash
./build/protcad_batch_bench \
  --manifest tasks.csv \
  --out results.csv \
  --mode relax \
  --ensemble-k 16 \
  --relax-unbound-lig
```

Manifest CSV columns: `task_id,template_pdb,receptor_chains,ligand_chain,receptor_mutations,ligand_mutations`. Use `--help` on any binary for full option listings.

#### 4. `protcad_evolve` — Pool-Level Mutation Gradient Descent (Sequence Design)

```bash
# Generate a documented starter config file (evolve.in) in the current directory
protcad_evolve --init

# Run sequence evolution from config file (with optional CLI overrides)
protcad_evolve evolve.in --cif input.cif --rounds 10 --pool 8

# Pure CLI example: dielectric-guided monomer stability design on selected sites
protcad_evolve --cif input.cif --positions A:10-25 --polarity-by-eps --pool 8 --rounds 10 --out-dir evolve_out
```

Uses exact on-the-fly **Gly–X–Gly unfolded tripeptide reference energies** for $\Delta G_{\text{fold}}$ (plus optional multi-state $\Delta G_{\text{bind}}$ when `--receptor`/`--ligand` are set), 2-stage fast screening → full elite polishing, entropic mirror descent on the shared per-position PSSM, and `--symmetric` homomer linking. Writes `rank_01..P.<cif|pdb>` (with per-atom local dielectric $\varepsilon_i$ in B-factor), `population.faa`, `pssm.csv`, and `trajectory.csv`.

### C++20 Library API Example

```cpp
#include "protcad/forcefield.hpp"
#include "protcad/structure.hpp"
#include "protcad/gpu_energy.hpp"
#include "protcad/gpu_optimizer.hpp"

int main() {
  using namespace protcad;

  ForceField ff = ForceField::load("data");
  SystemTopology sys = StructureBuilder::load_pdb("tests/data/1crn.pdb", ff);

  GpuEnergyEngine engine;
  engine.upload_topology(sys, /*max_batch=*/64);

  EnergyConfig cfg;  // Defaults: eps_in=4.0, cavity_lambda=0.15, salt_kappa=0.127
  EnergyBreakdown e = engine.evaluate(cfg, /*batch_idx=*/0);

  // Evaluate 64 conformations simultaneously on GPU
  engine.broadcast_slot0(64);
  std::vector<EnergyBreakdown> batch_e = engine.evaluate_batch(64, cfg);
  return 0;
}
```

---

## GPU Parallelization & Performance

### Architecture & Key Speedups

1. **Warp-Aligned Batched SoA Layout (`[B, stride]`)**  
   All per-atom coordinates, forces, local dielectrics, and solvent exposures are stored in Structure-of-Arrays (SoA) buffers padded to 32-atom warps (`stride = ceil(N / 32) * 32`). Every kernel indexes conformation `b = blockIdx.y` in parallel, eliminating host launch overhead and saturating all streaming multiprocessors (SMs) even for small proteins ($N \approx 500\text{–}3000$ atoms).

2. **32×32 Shared-Memory Tiling with Warp-Level AABB Culling**  
   `k_tile_bboxes` computes a per-tile axis-aligned bounding box (AABB) for each 32-atom warp tile across all $B$ conformations. Both the continuum-lens occlusion pass (`k_lens_occlusion`, short range $\approx 8\;\text{\AA}$) and the nonbonded pair pass (`k_lens_nonbonded`, $12\;\text{\AA}$ cutoff) reject non-interacting 32×32 tile pairs before loading tile coordinates into shared memory. Active tiles stream neighbor atoms once per 32 threads via coalesced loads and accumulate per-term energies using warp shuffle reductions (`__shfl_down_sync`) into FP64 global accumulators—yielding deterministic parity (`max_diff = 2.84e-13 kcal/mol` between `B=1` and `B=64`).

3. **Exact $O(N^2)$ Three-Pass Factorization of Many-Body Solvation & Dielectric Forces**  
   Because both polar/nonpolar solvation and pairwise cavity-screened electrostatics depend on each atom's many-body solvent exposure $f_i(\mathbf{r}_1, \dots, \mathbf{r}_N)$, naive differentiation would require an $O(N^3)$ triple loop. ProtCAD 4.0 factors the exact chain rule into three $O(N^2)$ tiled passes:
   - **Pass 1 (`k_lens_occlusion`)**: Accumulates total lens occlusion $\text{occ}_i$, computes $f_i$, $\varepsilon_i(f_i)$, $\partial f_i / \partial \text{occ}_i$, solvation energies, and $\partial E_{\text{solv}} / \partial f_i$.
   - **Pass 2 (`k_lens_nonbonded`)**: Evaluates split VDW + cavity-screened electrostatics, accumulates direct pairwise forces $-\nabla_{\mathbf{r}_i} E_{\text{nb}}$, and folds pairwise electrostatic sensitivity $\sum_j \partial E_{\text{elec}, ij} / \partial f_i$ into the scalar adjoint $\partial E / \partial \text{occ}_i = (\partial E_{\text{solv}} / \partial f_i + \partial E_{\text{elec}} / \partial f_i)\,(\partial f_i / \partial \text{occ}_i)$.
   - **Pass 3 (`k_lens_forces`)**: Sweeps short-range overlapping lens pairs ($\le 8\;\text{\AA}$) once to apply exact Newton's 3rd-law analytical lens-volume derivatives $-\left[(\partial E / \partial \text{occ}_i)\,\partial V_{\text{lens}, ij}/\partial r_{ij} + (\partial E / \partial \text{occ}_j)\,\partial V_{\text{lens}, ji}/\partial r_{ij}\right]\hat{\mathbf{r}}_{ij}$ with zero `atomicAdd` contention on per-atom force outputs.

4. **GPU-Resident Batched Optimization Kernels**  
   - **Batched ICM rotamer packing (`pack_rotamers`)**: Uploads all discrete rotamers of a residue into batch slots $0 \dots R-1$ via GPU Rodrigues dihedral rotations (`k_rotate_dihedral`), evaluates all $R$ candidates in a single parallel batch, and selects the minimum-energy state directly on device.
   - **Batched FIRE & Torsional Minimization (`minimize_fire`, `minimize_torsion`)**: Runs adaptive-timestep Fast Inertial Relaxation Engine (FIRE) updates simultaneously across $K$ independent conformations with fused velocity/force-dot-product reductions on GPU.
   - **GPU Parallel Simulated Annealing & Ensemble $\Delta G_{\text{bind}}$ (`sample_sa_replicas`, `compute_ensemble_binding`)**: Evolves $K$ independent Monte Carlo / FIRE replicas in parallel across batch slots to compute Boltzmann-weighted complex, receptor, and ligand conformational free energies and unbound strain.

### Measured Performance

Benchmarked running full ProtCAD 4.0 Continuum-Lens physics on Crambin (`tests/data/1crn.pdb`, 642 atoms, 46 residues):

| GPU / Backend | Workload | Batch Size $B$ | Time / Batch | Time / Conformation | Throughput | Batch Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Apple M5 Pro** (Metal, 16 GPU cores, unified memory) | Full energy evaluation (`1crn.pdb`) | 1 | 0.576 ms | 575.7 µs | 1,737 confs/s | 1.0× |
| **Apple M5 Pro** (Metal) | Full energy evaluation (`1crn.pdb`) | 32 | 0.939 ms | 29.3 µs | 34,085 confs/s | 19.6× |
| **Apple M5 Pro** (Metal) | Full energy evaluation (`1crn.pdb`) | 128 | 3.148 ms | 24.6 µs | **40,666 confs/s** | **23.4×** |
| **Apple M5 Pro** (Metal) | Buried `A9W` + 2-sweep packing + 150-step FIRE | 1 (batched rotamers) | 111.3 ms | — | $E$: $1.15\times 10^7 \to 95.7$ kcal/mol | — |
| **NVIDIA Quadro P2200** (CUDA, Pascal `sm_61`, 10 SMs) | Full energy evaluation (`1crn.pdb`) | 1 | 1.124 ms | 1124.5 µs | 889 confs/s | 1.0× |
| **NVIDIA Quadro P2200** (CUDA) | Full energy evaluation (`1crn.pdb`) | 32 | 2.647 ms | 82.7 µs | 12,090 confs/s | 13.6× |
| **NVIDIA Quadro P2200** (CUDA) | Full energy evaluation (`1crn.pdb`) | 128 | 7.940 ms | 62.0 µs | 16,120 confs/s | 18.1× |
| **NVIDIA Quadro P2200** (CUDA) | Buried `A9W` + 2-sweep packing + 150-step FIRE | 1 (batched rotamers) | 211.1 ms | — | $E$: $1.15\times 10^7 \to 94.4$ kcal/mol | — |

On Metal, all energy terms match CUDA to `< 1e-4 kcal/mol` with exact `0.00e+00` batch invariance (`B=1` vs `B=64`) using double-float (`df64`) arithmetic and wait-free 64-bit fixed-point (`2^24`) energy accumulators. Modern NVIDIA desktop/datacenter GPUs (RTX 3090 / 4090 / A100 / H100) scale linearly with SM count and memory bandwidth for batched workloads.

---

## Forcefield Method Description (ProtCAD 4.0 Unified Continuum-Lens)

The total potential energy of a molecular system with atomic coordinates $\{\mathbf{r}_i\}_{i=1}^N$ is decomposed into bonded, nonbonded, implicit solvation, hydrogen-bonding, and optional entropy/restraint terms:

$$E_{\text{total}} = E_{\text{bond}} + E_{\text{angle}} + E_{\text{dihed}} + E_{\text{improp}} + E_{\text{vdw}} + E_{\text{elec}} + E_{\text{solv,pol}} + E_{\text{solv,np}} + E_{\text{solv,ent}} + E_{\text{hbond}} + E_{\text{rot}} + E_{\text{tether}}$$

Every term is differentiable with exact analytical forces $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E_{\text{total}}$ (with optional `w_rot_entropy` evaluated as a post-hoc scoring term).

### 1. Bonded Potential (Native AMBER ff14SB)

All covalent topology terms are loaded directly from standard AMBER parameter files (`parm10.dat`, `frcmod.ff14SB`, `amber.prep`) with automatic disulfide (`CYX`) detection and Kabsch/NeRF placement for missing heavy atoms and hydrogens:

- **Bond stretching**: $E_{\text{bond}} = w_{\text{bond}} \sum_{(i,j)} k_b (r_{ij} - r_0)^2$
- **Angle bending**: $E_{\text{angle}} = w_{\text{angle}} \sum_{(i,j,k)} k_\theta (\theta_{ijk} - \theta_0)^2$
- **Proper & improper torsions**: $E_{\text{tors}} = w_{\text{tors}} \sum_{(i,j,k,l)} \sum_m \frac{V_m}{2}\big[1 + \cos(n_m \phi_{ijkl} - \gamma_m)\big]$, differentiated via singularity-free Blondel–Karplus gradients.

1–2 and 1–3 bonded pairs are excluded from nonbonded interactions; 1–4 pairs are scaled by AMBER factors $s_{\text{vdw},14} = 0.5$ and $s_{\text{elec},14} = 1 / 1.2 \approx 0.8333$.

### 2. Split van der Waals Potential

Nonbonded steric interactions use Lorentz–Berthelot combining rules ($R^*_{ij} = s_R (R^*_i + R^*_j)$, $\epsilon_{ij} = \sqrt{\epsilon_i \epsilon_j}$, default $s_R = 1.0$) with a $C^2$ cubic switching function $S_{\text{sw}}(r)$ from $r_{\text{on}} = 10.0\;\text{\AA}$ to $r_{\text{cut}} = 12.0\;\text{\AA}$:

$$u(r) = \frac{r_{\text{cut}}^2 - r^2}{r_{\text{cut}}^2 - r_{\text{on}}^2}, \qquad S_{\text{sw}}(r) = u^2(3 - 2u) \quad (r_{\text{on}} < r < r_{\text{cut}})$$

The Lennard-Jones 12–6 energy is split cleanly at the minimum $r = R^*_{ij}$ into independently weightable attractive and repulsive components ($E_{\text{vdw}} = w_{\text{atr}} E_{\text{atr}} + w_{\text{rep}} E_{\text{rep}}$, default $w_{\text{atr}} = w_{\text{rep}} = 1.0$):
- For $r \ge R^*_{ij}$: purely attractive $E_{\text{atr}} = \epsilon_{ij}\big[(R^*_{ij}/r)^{12} - 2(R^*_{ij}/r)^6\big] S_{\text{sw}}(r)$, $E_{\text{rep}} = 0$.
- For $r < R^*_{ij}$ (WCA decomposition): $E_{\text{atr}} = -\epsilon_{ij} S_{\text{sw}}(r)$ and $E_{\text{rep}} = \epsilon_{ij}\big[(R^*_{ij}/r)^{12} - 2(R^*_{ij}/r)^6 + 1\big] S_{\text{sw}}(r)$.

Two smooth relaxation modes are also supported:
- **`SOFT_REP`**: Linearizes the repulsive wall below $r = \alpha R^*_{ij}$ ($\alpha = 0.85$) while preserving $C^1$ continuity, preventing numerical overflow during initial clash relief.
- **`SOFTCORE`**: Regularizes the short-range divergence via $\rho^6 = \big[(r / R^*_{ij})^2 + \delta\big]^3$ ($\delta = 0.05$).

### 3. Smooth Continuum-Lens Solvent Exposure

Each atom $i$ carries a first-solvation-shell sphere of radius $R_i^{\text{shell}} = R_i^* + R_{\text{probe}}$ ($R_{\text{probe}} = 1.4\;\text{\AA}$). The geometric volume occluded from atom $i$'s solvation shell by every other atom $j$ is computed analytically via the exact sphere–sphere lens intersection volume $V_{\text{lens}}(r_{ij};\, R_i^{\text{shell}},\, R_j^*)$:

$$\text{occ}_i = \sum_{j \neq i} V_{\text{lens}}\!\big(r_{ij};\, R_i^{\text{shell}},\, R_j^*\big)$$

With $V_i^{\text{shell}} = \frac{4}{3}\pi (R_i^{\text{shell}})^3$, $V_i^{\text{self}} = \frac{4}{3}\pi (R_i^*)^3$, and empirical pairwise-overlap packing correction $s_{\text{occ}} = 0.80$, the smooth fractional solvent exposure $f_i \in [0, 1]$ is:

$$V_{i,\max}^{\text{free}} = V_i^{\text{shell}} - s_{\text{occ}} V_i^{\text{self}}, \qquad f_i = \operatorname{clip}\!\left(\frac{V_i^{\text{shell}} - s_{\text{occ}}(\text{occ}_i + V_i^{\text{self}})}{V_{i,\max}^{\text{free}}},\; 0,\; 1\right)$$

Because $V_{\text{lens}}(r; R_1, R_2)$ is $C^1$-smooth everywhere on $(|R_1 - R_2|,\, R_1 + R_2)$ with a simple closed-form radial derivative $\partial V_{\text{lens}}/\partial r$, $f_i$ provides an analytic, grid-free burial coordinate with zero surface-dot discretization noise.

### 4. Self-Consistent Linear Local Dielectric & Finite-Protein Cavity-Screened Electrostatics

Each atom's local dielectric constant interpolates linearly between the protein interior ($\varepsilon_{\text{in}} = 4.0$) and bulk water ($\varepsilon_w = 78.4$) according to its solvent exposure $f_i$:

$$\varepsilon_i(f_i) = \varepsilon_{\text{in}} + (\varepsilon_w - \varepsilon_{\text{in}}) f_i$$

For a pair of charges $(q_i, q_j)$ separated by distance $r_{ij}$ with mean exposure $\bar{f}_{ij} = \frac{1}{2}(f_i + f_j)$, electric field lines penetrate progressively further into the surrounding high-dielectric solvent as $r_{ij}$ approaches the finite protein cavity scale $1/\lambda$ ($\lambda = 0.15\;\text{\AA}^{-1}$). This finite-protein cavity screening is captured by the smooth $C^2$ radial envelope $\phi(x)$:

$$\phi(x) = e^{-x}\!\left(1 + x + \tfrac{1}{2}x^2\right), \qquad F_{ij}(r_{ij}, f_i, f_j) = 1 - (1 - \bar{f}_{ij})\,\phi(\lambda r_{ij})$$

giving the pairwise effective dielectric $\varepsilon_{\text{eff}}$ and exposure-gated linearized Poisson–Boltzmann (LPB) salt-screened Coulomb energy ($\kappa = 0.127\;\text{\AA}^{-1}$ at 150 mM monovalent salt, $k_e = 332.0637\;\text{kcal}\cdot\text{\AA}/(\text{mol}\cdot e^2)$):

$$\varepsilon_{\text{eff}}(r_{ij}, f_i, f_j) = \varepsilon_{\text{in}} + (\varepsilon_w - \varepsilon_{\text{in}}) F_{ij}$$

$$E_{\text{elec}, ij} = w_{\text{elec}} s_{14} \frac{k_e q_i q_j}{\varepsilon_{\text{eff}} \, r_{ij}} \exp\!\big(-\kappa F_{ij} r_{ij}\big)\, S_{\text{sw}}(r_{ij})$$

Physical limiting behavior:
- **Short-range buried pair** ($\bar{f}_{ij} \to 0,\; \lambda r_{ij} \ll 1$): $F_{ij} \to 0 \implies \varepsilon_{\text{eff}} \to \varepsilon_{\text{in}} = 4.0$, zero interior salt screening.
- **Solvent-exposed pair** ($\bar{f}_{ij} \to 1$): $F_{ij} \to 1 \implies \varepsilon_{\text{eff}} \to \varepsilon_w = 78.4$, full bulk Debye–Hückel salt screening $e^{-\kappa r_{ij}}$.
- **Long-range buried pair** ($\lambda r_{ij} \gg 1$): $\phi(\lambda r_{ij}) \to 0 \implies \varepsilon_{\text{eff}} \to \varepsilon_w$, capturing solvent field-line bypass around a finite-sized protein.

### 5. Coupled Born Polar Solvation with Exact Intra-Group Still Matrix

Every atom's polar desolvation energy is evaluated in the **exact same self-consistent local dielectric** $\varepsilon_i(f_i)$ used for pairwise electrostatics:

$$E_{\text{solv,pol}, i} = -\frac{1}{2}\, w_{\text{pol}} k_e B_i \left(\frac{1}{\varepsilon_{\text{in}}} - \frac{\exp(-\kappa a_i f_i)}{\varepsilon_i(f_i)}\right)$$

where $a_i$ is atom $i$'s intrinsic Bondi Born radius (scaled for hydrogen/heavy atoms) and $B_i \ge 0$ is its exact intra-group Still effective Born weight.

In naive single-atom Born models ($B_i = q_i^2 / a_i$), resonance-delocalized multi-center functional groups such as the arginine guanidinium cation suffer severe overcounting of self-energy (predicting $> 115\;\text{kcal/mol}$ instead of $\sim 35\;\text{kcal/mol}$ because opposing $q_a q_b < 0$ cross-terms within the covalently rigid group are ignored). ProtCAD 4.0 resolves this by computing the exact positive-definite intra-group Still matrix separately for each residue's **backbone group** and **sidechain group** $G$ in its ideal template geometry:

$$S_G = \sum_{a, b \in G} \frac{q_a q_b}{\sqrt{r_{ab}^2 + a_a a_b \exp\!\left(-r_{ab}^2 / (4 a_a a_b)\right)}} \ge 0, \qquad B_i = \frac{q_i^2 / a_i}{\sum_{k \in G} q_k^2 / a_k}\, S_G$$

This guarantees $\sum_{i \in G} B_i = S_G$ while preserving local exposure weighting per atom and reproducing the physical hydration hierarchy across all 20 amino acids (e.g., sidechain transfer at $\varepsilon_{\text{in}} = 2 \to 78.4$: Leu $0.7$, Asn $8.8$, Arg $34.5$, Asp $36.4$, Lys $37.4$, Glu $38.5\;\text{kcal/mol}$). Furthermore, $E_{\text{solv,pol}, i} = 0$ identically at $f_i = 0$ (buried reference) and equals the exact LPB Born transfer energy at $f_i = 1$ (bulk water).

### 6. Nonpolar Dispersion & Hydrophobic Water-Ordering Entropy

Let $C_i^{\text{wat}} = V_{i,\max}^{\text{free}} / V_w$ be the first-shell water capacity of atom $i$ ($V_w = 29.89\;\text{\AA}^3$, $\epsilon_w = 0.1554\;\text{kcal/mol}$ for TIP3P water) and $\alpha_{\text{np}} = 0.20$ the overlap-normalization prefactor:

- **Atom–water van der Waals dispersion**:
  $$E_{\text{solv,np}, i} = -w_{\text{np}}\, \alpha_{\text{np}} \sqrt{\epsilon_i \epsilon_w}\, C_i^{\text{wat}} f_i$$
- **Apolarity-gated hydrophobic clathrate water-ordering entropy**:
  $$E_{\text{solv,ent}, i} = w_{\text{ent}}\, \alpha_{\text{np}} (k_B T \ln 2)\, \exp\!\left(-\frac{q_i^2}{q_0^2}\right) C_i^{\text{wat}} f_i \qquad (q_0 = 0.25\,e,\; T = 298.15\;\text{K})$$

The Gaussian charge gate $\exp(-(q_i / q_0)^2)$ smoothly focuses the hydrophobic clathrate penalty onto apolar aliphatic/aromatic groups ($|q_i| \ll q_0$) while suppressing it on strongly polar and charged atoms ($|q_i| \gg q_0$).

### 7. Explicit Directional Hydrogen Bonds

Explicit 4-body hydrogen bonds are evaluated between heavy-atom donor–hydrogen pairs $(D\text{–}H)$ and acceptor–base pairs $(A\text{–}B)$ separated by at least 4 covalent bonds:

$$E_{\text{hbond}} = w_{\text{hb}}\, e_0 \left[5\left(\frac{r_0}{r_{HA}}\right)^{12} - 6\left(\frac{r_0}{r_{HA}}\right)^{10}\right] S_{\text{hb}}(r_{HA})\, \cos^2(\theta_{DHA})\, \cos^2(\theta_{HAB})\, \big(1 + c_{\text{bur}}(1 - \bar{f}_{DA})\big)$$

with class-dependent equilibrium parameters $(r_0, e_0)$ for backbone–backbone, neutral sidechain, and charged pairs, a $C^1$-continuous linear repulsive core below $r_{\min}$, smooth Hermite cutoff switching $S_{\text{hb}}(r_{HA})$, angular cutoffs ($\cos\theta > 0$), optional burial enhancement $c_{\text{bur}}$, and exact 4-body analytical forces distributed across atoms $D, H, A, B$.

### 8. Optional Terms & Parameter Sets

- **Sidechain burial conformational entropy (`w_rot_entropy`, default `0.0`)**: Pickett–Sternberg residue conformational entropy distributed across sidechain heavy atoms, scaled by burial $(1 - f_i)$.
- **Harmonic coordinate tethers (`tether_k`, default `0.0`)**: $E_{\text{tether}} = \frac{1}{2} k_{\text{tether}} \sum_i \|\mathbf{r}_i - \mathbf{r}_i^{\text{ref}}\|^2$ (all-atom or backbone-only during relaxation).
- **Swappable published `AtomicParamSet`s**: `AMBER_FF14SB` (default), `AMBER_MDEC_075` (Leontyev–Stuchebrukhov 0.75× electronic continuum charge scaling), `CHARMM36M`, `OPLS_AA`, and `AMBER_BONDI`.

---

## Repository Structure

```text
protcad/
├── CMakeLists.txt             # Auto-detecting C++20 CUDA / Metal build configuration
├── cmake/
│   └── embed_metal.cmake      # Build-time Metal shader source embedding script
├── data/
│   ├── amber/
│   │   ├── parm10.dat         # Standard AMBER parm10 bonded & VDW parameters
│   │   └── frcmod.ff14SB      # AMBER ff14SB backbone/sidechain torsion overrides
│   └── amber.prep             # AMBER residue topology, Z-matrix & partial charges
├── include/protcad/
│   ├── types.hpp              # Core data structures, EnergyConfig & EnergyBreakdown
│   ├── forcefield.hpp         # Native AMBER loader & AtomicParamSet API
│   ├── structure.hpp          # PDB parser, Kabsch rebuild, mutagenesis, truncation
│   ├── gpu_energy.hpp         # GpuEnergyEngine batched GPU interface (CUDA & Metal)
│   ├── gpu_optimizer.hpp      # Rotamer packing, FIRE, torsion min, SA, ensemble dG
│   └── cuda_glibc_compat/     # Linux glibc >= 2.41 / CUDA < 12.8 compat shim
├── src/
│   ├── forcefield.cpp         # AMBER parser, NeRF Z-matrix, Still matrix, rotamers
│   └── structure.cpp          # PDB I/O, exclusions, disulfides, H-bond classification
├── kernels/
│   ├── energy_kernels.cu      # Continuum-lens, tiled nonbonded, bonded & H-bond CUDA kernels
│   ├── optimizer_kernels.cu   # GPU Rodrigues rotation, packing, FIRE, SA & ensemble CUDA kernels
│   └── metal/
│       ├── metal_common.hpp       # Shared Metal runtime, PSO cache & unified-memory state
│       ├── energy_kernels.metal   # MSL 3.2 energy & analytical force kernels (df64 + i64 atomics)
│       ├── optimizer_kernels.metal# MSL 3.2 rotamer packing, FIRE, torsion & SA kernels
│       ├── energy_metal.mm        # Objective-C++ GpuEnergyEngine implementation
│       └── optimizer_metal.mm     # Objective-C++ GpuOptimizer implementation
├── tools/
│   ├── protcad_energy.cpp     # CLI energy & throughput evaluator
│   ├── protcad_optimize.cpp   # CLI mutagenesis, rotamer packing & relaxation tool
│   ├── protcad_batch_bench.cpp# CLI manifest-driven batch & ensemble ddG runner
│   └── protcad_evolve.cpp     # CLI pool mirror-descent sequence evolver
└── tests/
    ├── cuda_smoke.cu          # CUDA device/kernel smoke test
    ├── metal_smoke.mm         # Metal device/kernel smoke test
    ├── test_core.cpp          # CPU topology, native AMBER & Still hierarchy tests
    ├── test_gpu_physics.cpp   # Analytical vs FD gradient, batch parity & optimizer tests
    └── data/1crn.pdb          # Crambin crystal structure test fixture
```

---

## Citation / License

ProtCAD 4.0 builds on the ProtCAD protein design framework developed in the Nanda Lab (Rutgers University) and standard AMBER ff14SB parameters (Maier et al., *J. Chem. Theory Comput.* 2015, 11, 3696–3713).
