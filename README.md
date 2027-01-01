# mlip-toolkit

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![ASE](https://img.shields.io/badge/built%20on-ASE-orange.svg)](https://wiki.fysik.dtu.dk/ase/)
[![MACE](https://img.shields.io/badge/MLIP-MACE%20%7C%20CHGNet-green.svg)](https://github.com/ACEsuit/mace)

A configuration-driven Python package for running machine-learned interatomic potential (MLIP) molecular dynamics and quantitatively validating the resulting trajectories against ab initio molecular dynamics (AIMD) references.

Ab initio MD is the standard method for studying ion transport in candidate solid-state electrolytes, but it costs on the order of weeks of compute and hundreds of dollars per system. Foundation MLIPs such as MACE-MP-0 run the same dynamics in minutes on a single GPU, and can be fine-tuned on a modest amount of AIMD data when their accuracy is not sufficient. `mlip-toolkit` provides the infrastructure to determine, quantitatively and reproducibly, where that substitution is valid — and where it is not.

The package was developed to benchmark MACE against AIMD on solid-state sodium ionic conductors, with particular attention to hydridic systems, where hydrogen's low mass and high vibrational frequencies make dynamics especially difficult to reproduce.

---

## Contents

- [Key results](#key-results)
- [Features](#features)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Running on an HPC cluster](#running-on-an-hpc-cluster)
- [Validation metrics](#validation-metrics)
- [Implementation notes](#implementation-notes)
- [Benchmark results](#benchmark-results)
- [Known limitations and ongoing work](#known-limitations-and-ongoing-work)
- [Repository layout](#repository-layout)
- [Roadmap](#roadmap)
- [Citation and references](#citation-and-references)

---

## Key results

Fine-tuning MACE-MP `medium-0b2` on 2,000 AIMD frames of a mixed sodium *closo*-borohydride (Na₈B₄₄H₄₄):

- **Forces.** RMSE on held-out 700 K frames falls from 148.2 to 16.5 meV/Å.
- **Vibrations.** The main cage peak moves from 25.6 to 27.0 THz, compared with 27.2 THz in AIMD.
- **Stability.** Hydrogen loss during MD was traced to a 2 fs time step. It occurred in 4 of 4 fine-tuned 50 ps runs at 2 fs and in 0 of 4 at 1 fs.
- **Na diffusion.** Not yet resolved. The two models differ by about a factor of four, and new AIMD reference runs are in progress.

![Predicted force vs. AIMD force](docs/figures/force_parity.png)

Force components predicted by (a) MACE and (b) fine-tuned MACE against AIMD on held-out 700 K frames (also shown as Figure 1). Details are in [Benchmark results](#benchmark-results).

---

## Features

- **One interface for every job** — relaxation, MLIP molecular dynamics, validation, trajectory health checks, diffusion with statistical errors, NEB barriers, and MACE fine-tuning, all driven by JSON configuration files with no code changes required.
- **Multiple MLIP backends** — MACE (including multi-head foundation models) and CHGNet, selectable by a single config field. CHGNet is imported lazily and is not a hard dependency.
- **Distribution-aware validation** — agreement between MLIP and AIMD trajectories is scored with Earth Mover's Distance across nine independently toggleable observables, rather than pointwise error metrics that are sensitive to trajectory phase alignment.
- **Two independent diffusion estimators** — Einstein-relation (MSD) and Green–Kubo (VACF integral) diffusion coefficients, enabling cross-validation of transport properties that neither method establishes alone.
- **Reproducibility by construction** — every run is fully specified by its JSON config, with RNG seeds locked across `random`, `numpy`, `torch`, and CUDA.
- **HPC-ready** — a single batch-dispatchable entry point designed for Slurm-scheduled GPU jobs.

---

## Installation

```bash
git clone https://github.com/arehartn/mlip-toolkit.git
cd mlip-toolkit
pip install -e .
```

This installs `numpy`, `scipy`, `pandas`, `matplotlib`, `spglib`, `ase`, and `mace-torch`, along with the `md-run` dispatcher and one command per job type (`md-sim`, `md-relax`, `md-validate`, `md-static`, `md-health`, `md-diffusion`, `md-neb`, `md-finetune`).

To run the tests (about 25 s on a CPU, no model download): `pip install -e .[test]` and `pytest`.

On a shared cluster, install into a dedicated conda environment rather than the base environment, as GPU-enabled PyTorch and MACE builds are large and version-sensitive:

```bash
module load miniconda3
conda create -n mace_env_gpu python=3.10 -y
conda activate mace_env_gpu
pip install -e .
```

CHGNet support requires `pip install chgnet` (or `pip install -e .[chgnet]`); it is only imported when `model_type` is set to `chgnet`.

---

## Quick start

Each job is defined by a single JSON file containing a top-level `"job"` field. Create a working directory, place one config in it, and invoke the dispatcher:

```bash
mkdir my_run && cd my_run
cp /path/to/mlip-toolkit/examples/nbh_700K.json .
# edit input_structure, temp_kelvin, model_variant, etc.
md-run          # same as: python /path/to/mlip-toolkit/examples/run_all.py
```

`md-run` collects every `*.json` in the current directory, reads each file's `"job"` field, and dispatches to the corresponding routine:

| `"job"` value | Routine invoked | Primary outputs |
|---|---|---|
| `"relaxation"` | `md_sim.relaxation.run` | Relaxed structure |
| `"md"` | `md_sim.run_simulation.run` | `.traj` trajectory, summary CSV, per-atom CSV |
| `"validation"` | `md_sim.validation.run` | Scalar metrics CSV, raw distributions CSV, plots |
| `"static"` | `md_sim.static_validation.run` | Relaxed structures, static metrics CSV, bond-by-bond CSV, phonon DOS |
| `"health"` | `md_sim.health.run` | Broken bonds, per-element temperature, and time-step check for any trajectories |
| `"timestep"` | `md_sim.health.run_timestep_test` | NVE energy drift at several time steps |
| `"diffusion"` | `md_sim.diffusion.run` | Diffusion coefficients with errors, per group of independent runs |
| `"neb"` | `md_sim.neb.run` | Climbing-image NEB path and barrier |
| `"finetune"` | `md_sim.finetune.run` | Training data, fine-tuned MACE model, errors on held-out frames |

A template for each of these is in [`examples/jobs/`](examples/jobs).

Individual entry points are also available for single jobs:

```bash
md-relax   --config relax.json
md-sim     --config md.json
md-validate --config validation.json
md-static   --config static.json
```

or from Python:

```python
from md_sim.run_simulation import run
run(config_path="md.json")
```

### Typical directory structure

Molecular dynamics and validation are separate jobs, linked by relative paths. A validation config references the MD outputs from its parent directory:

```
run_2/
├── large-0b2_nbh.json           # "job": "md"
├── mace_large-0b2_traj.traj     # MD outputs
├── mace_large-0b2_summary.csv
├── mace_large-0b2_detailed.csv
└── validation/
    └── nbh_large0b2_val.json    # "job": "validation" → ../mace_large-0b2_traj.traj
```

Run the dispatcher once in `run_2/`, then again in `validation/` after the MD job completes.

---

## Configuration

All behavior is controlled through JSON configs loaded by `md_sim/config.py`. Keys designated as paths are coerced to `pathlib.Path` objects, and all `run_*`, `plot_*`, and `make_plots` flags are coerced to booleans. Use JSON-native `true`/`false`, not Python literals.

Configs are not schema-validated: an unrecognized key is silently ignored and the corresponding default is used. Verify key spelling against a known-good config if a setting does not appear to take effect.

The package ships default configs at `md_sim/configs/simulation.json` and `md_sim/configs/relaxation.json`, used only when an entry point is invoked without `--config`. These are generic fallbacks. Production runs should begin from a complete worked example such as `examples/nbh_700K.json`, copied and modified — the resulting file serves as a self-contained record of the parameters that produced a given result.

### Selected configuration keys

**Molecular dynamics** (`"job": "md"`)

| Key | Description |
|---|---|
| `input_structure` | Path to the input structure (e.g. POSCAR) |
| `model_type` | `"mace"` or `"chgnet"` |
| `model_variant` | Foundation model name (`"medium-0b2"`, `"large-0b2"`) or path to a fine-tuned model |
| `head` | Output head for multi-head MACE models (e.g. `"mp_pbe_refit_add"`) |
| `device` | `"cpu"` or `"cuda"` |
| `seed` | RNG seed, locked across `random`, `numpy`, `torch`, CUDA |
| `temp_kelvin`, `dt_fs`, `friction`, `n_steps` | Langevin dynamics parameters |
| `log_interval` | Frames between logged steps |
| `stationary`, `fix_com`, `zero_rotation` | Momentum and drift constraints |
| `run_validation` | Chain directly into validation on MD completion |

**Relaxation** (`"job": "relaxation"`)

| Key | Description |
|---|---|
| `fmax`, `max_steps` | Convergence criteria |
| `relax_cell` | Relax cell degrees of freedom via `FrechetCellFilter` |
| `optimizer` | `"lbfgs"` or `"precon_lbfgs"` |

**Validation** (`"job": "validation"`)

| Key | Description |
|---|---|
| `reference_traj_file` | AIMD reference trajectory |
| `trajectory_file`, `summary_csv`, `atoms_csv` | MLIP run outputs under evaluation |
| `validation_burn_in_frames` | Equilibration frames discarded from both trajectories |
| `run_energy`, `run_forces`, `run_rdf`, `run_adf`, `run_cv`, `run_msd`, `run_green_kubo`, `run_vacf`, `run_vdos` | Per-metric toggles |
| `aimd_dt_fs`, `aimd_log_interval` | Overrides for references logged at a different cadence than the MLIP run |
| `validation_output_csv` | Destination for scalar metrics |
| `run_snapshot_errors`, `snapshot_stride`, `snapshot_max_frames` | MLIP single points on reference frames: energy / force / stress MAE and RMSE, per-element force errors; feeds the parity plots. Uses `model_type` / `model_variant` / `device` / `head` from the same config |
| `structure_frame_stride` | Use every Nth frame for RDF / ADF / partial RDF / partial ADF (default 1) |
| `run_partial_rdf`, `partial_rdf_pairs` | Partial *g*<sub>ab</sub>(r); all element pairs unless pairs are listed, e.g. `[["Na","Na"],["Na","B"],["B","H"]]` |
| `run_partial_adf`, `partial_adf_triplets`, `partial_adf_rcut` | Angle distributions for specific a–center–b triplets, e.g. `[["H","B","H"]]`; both neighbours must be within `partial_adf_rcut` of the center (an optional 4th entry overrides it per triplet) |
| `diffusion_elements` | Species for MSD and Green–Kubo diffusion, e.g. `["Na"]`, so immobile species don't dilute the mobile-ion D |
| `gk_max_lag_frac`, `gk_plateau_frac` | Green–Kubo running integral is taken up to this fraction of the trajectory; D is its mean over the last `gk_plateau_frac` of that window |
| `vacf_compare_max_fs` | Max lag for VACF RMSE/MAE (default: half the shorter trajectory) |
| `run_element_msd`, `run_element_vacf`, `run_element_vdos` | Per-element MSD + Green–Kubo for every element (overrides `diffusion_elements`), VACF, VDOS |
| `run_vdos_peaks`, `vdos_peak_*` | VDOS peak detection and matching (smoothing, prominence, max frequency, tolerance) |

**Health and static checks inside a validation config**

Static validation no longer needs its own file. Set `run_static` in a `"job": "validation"` config and put its settings in a `static` block. The model and device are inherited, and the results are added to the same CSV with a `Static_` prefix.

```json
{
  "job": "validation",
  "model_type": "mace", "model_variant": "medium-0b2", "device": "cuda",
  "run_health_checks": true,
  "bond_pairs": [["B", "H"], ["B", "B"]],
  "run_static": true,
  "static": {"input_structure": "POSCAR", "reference_structure": "POSCAR_dft_relaxed"}
}
```

Leave out the two trajectory files to run only the static part. [`validation_all_in_one.json`](examples/jobs/validation_all_in_one.json) is a full example.

| Key | Description |
|---|---|
| `run_health_checks` | Check both trajectories; results get a `Health_Ref_` / `Health_Pred_` prefix |
| `bond_pairs` | Covalent bonds to watch, e.g. `[["B","H"]]`. Leave out ionic contacts such as Na–H |
| `bond_reference_structure` | Relaxed structure that defines the bonds (same atom order); default: first frame |
| `bond_tolerance_A`, `bond_min_duration_fs` | A bond is broken when it is off by more than 0.5 Å for most of 200 fs |
| `run_static`, `static` | Run static validation with the settings in the `static` block (keys below) |

**Repeats** — add `"seeds": [1212, 1213, 1214]` to an `"md"` config to run independent repeats, each with its own output files.

**Diffusion** (`"job": "diffusion"`)

| Key | Description |
|---|---|
| `groups` | `{label: [trajectories]}`, or `{label: {"trajectories": [...], "dt_fs": ..., "log_interval": ..., "burn_in_frames": ...}}` |
| `diffusion_element`, `msd_fit_ps` | Mobile species and MSD fit window, e.g. `"Na"` and `[1, 5]` |
| `hop_distance_A` | Distance between neighbouring ion sites, for the single-run error estimate |

**NEB** (`"job": "neb"`): `initial_structure`, `final_structure`, `n_images`, `fmax`, `climb`, `relax_endpoints`.

**Fine-tuning** (`"job": "finetune"`): `training_data` (`{name: OUTCAR or trajectory}`), `foundation_model`, `bond_pairs`, `split_fractions`, `split_gap_ps`, `n_train`, `epochs`, `learning_rate`, `extra_training_args`. Set `run_training` to `false` to build and inspect the data first. Resubmitting the same job continues from the last checkpoint.

**Static validation** (`"job": "static"`, or the `static` block above)

| Key | Description |
|---|---|
| `input_structure` | Starting structure for the MLIP relaxations |
| `reference_structure` | Reference (DFT-relaxed) structure; defaults to `input_structure` |
| `run_relax_energy` | Fixed- and variable-cell relaxation energies; ΔE(fixed − variable) |
| `run_lattice` | Lattice parameters and volume vs. reference |
| `run_position_rmsd` | Atomic position RMSD (total and per element) |
| `run_bond_lengths`, `bond_cutoff_mult` | Bond-by-bond lengths grouped by element pair |
| `run_space_group`, `symprec_list` | Space group (spglib) at several tolerances |
| `run_phonon_dos`, `phonon_*` | Harmonic phonon DOS via finite displacements; imaginary modes; optional `reference_phonon_dos_file` |

Any config may set `make_plots: true` alongside individual `plot_*` flags to emit thermodynamic traces, RDF/ADF overlays, VACF/VDOS overlays, energy and force parity plots, and velocity histograms, styled via the `plot_style` block.

---

## Running on an HPC cluster

`run_all.py` is designed to be the sole command in a batch script. The example below targets the Ohio Supercomputer Center's Cardinal cluster; account, module, and environment names are installation-specific and should be substituted accordingly.

```bash
#!/bin/bash
#SBATCH --job-name=MD_job
#SBATCH --account=<your-project-account>
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --output=job_%j.log

module purge
module load miniconda3/24.1.2-py310
conda activate mace_env_gpu

python /path/to/mlip-toolkit/examples/run_all.py > job.log
```

Submit from the directory containing the job's config:

```bash
cd run_2/
sbatch submit_osc_job.sh
```

The same script serves both MD and validation stages without modification, since the dispatcher acts on whichever config is present in the working directory.

---

## Validation metrics

`md_sim/validation.py` computes structural, thermodynamic, and dynamical observables from a reference/prediction trajectory pair and scores agreement using Earth Mover's Distance (Wasserstein distance). Comparing full distributions rather than pointwise values makes the metrics robust to frame misalignment between independently generated trajectories.

| Category | Observables |
|---|---|
| Snapshot accuracy | Energy (raw and offset-removed), force and stress errors of MLIP single points on the reference configurations; per-element force errors; force direction cosine |
| Energetics | Potential energy fluctuation distributions (each run's mean removed; the mean offset is reported separately) and kinetic energy distributions; heat capacity error from energy variance |
| Forces | Force-magnitude distribution |
| Structure | Radial distribution function *g(r)*; angular distribution function; partial RDFs (e.g. Na–Na, Na–B, B–H) and triplet ADFs (e.g. H–B–H) |
| Transport | Mean squared displacement → Einstein diffusion coefficient; Green–Kubo diffusion coefficient (running-integral plateau); both optionally for selected species only (`diffusion_elements`) |
| Vibrational | Velocity autocorrelation function (pointwise RMSE/MAE of C(t)/C(0)); vibrational density of states; VDOS peak positions |
| Element-resolved | Partial RDFs for every element pair (first-peak position and EMD); per-element MSD, Green–Kubo, VACF, VDOS |

`md_sim/static_validation.py` covers the 0 K side: MLIP forces and pressure at the reference geometry, fixed- and variable-cell relaxations, lattice parameters, position RMSD, bond lengths, space group, and the harmonic phonon DOS with an imaginary-mode check.

Each metric is independently toggleable. In addition to scalar scores, the underlying distributions are written to a `*_RAW_DATA.csv` companion file for downstream analysis and custom plotting.

---

## Implementation notes

Several details in the validation pipeline address failure modes that are easy to encounter and difficult to detect:

- **Kinetic energy extraction.** AIMD trajectories frequently contain missing, zeroed, or unit-inconsistent velocities. Velocity-derived kinetic energy is cross-checked against trajectory metadata and an equipartition estimate (3/2 *N* k_B*T*) before being accepted, with explicit warnings on fallback rather than silent propagation of invalid values.
- **Velocity reconstruction.** Where stored velocities are unusable, velocities are recovered by central-difference differentiation of periodic-boundary-unwrapped positions, with center-of-mass drift removed prior to VACF and VDOS computation.
- **MSD fitting window.** Mean squared displacement is computed from unwrapped, centre-of-mass-corrected coordinates over multiple time origins. The log-log slope α of MSD vs. *t* over the fit window is reported (`MSD_alpha_*`); D is only meaningful where α ≈ 1. The diffusion coefficient is fit to the central 25–75% of the curve, excluding the short-time ballistic regime and the long-time tail where few time origins contribute.
- **Green–Kubo diffusion.** *D* = (1/3*N*) ∫₀^∞ ⟨Σᵢ **v**ᵢ(0)·**v**ᵢ(*t*)⟩ d*t*. The running integral is taken over the full VACF, including its negative backscattering lobes, up to `gk_max_lag_frac` of the trajectory; *D* is the mean of the running integral over its plateau, and the std over that window is reported (`GK_plateau_std_*`) as a convergence check. Stopping at the first zero crossing, as earlier versions did, keeps only the positive vibrational lobe and gives a spurious nonzero *D* for a crystal. The running integral is saved to the raw-data CSV.
- **VDOS.** The vibrational density of states is the Fourier (cosine) transform of the Hann-windowed normalized VACF, *g*(ω) = ∫ *C*(*t*) cos(ω*t*) d*t*, not its squared modulus, so relative peak heights are not exaggerated. It is compared as a normalized spectral distribution.
- **VACF comparison.** C(t) goes negative, which EMD cannot handle, so VACFs are compared pointwise (RMSE and MAE of C(t)/C(0)) on a common lag grid.
- **Energy offset.** DFT and MLIP absolute energies differ by a constant, so potential-energy distributions are compared after subtracting each run's mean (`EMD_Epot_fluct_*`); the offset itself is `Epot_mean_offset_eV_atom`.
- **Stored velocity units.** ASE-written trajectories store velocities in Å per ASE time unit, while many AIMD converters write Å/fs. Both interpretations are tested against position-derived velocities and the one that matches is used.
- **Timestep reconciliation.** `aimd_dt_fs` and `aimd_log_interval` permit comparison of trajectories logged at differing intervals without manual resampling.
- **Bond stability.** A bond counts as broken when it is more than 0.5 Å from its equilibrium length, the criterion of Fu et al. [2]. Fu et al. stop at the first crossing. Cage B–B bonds can cross for a few tens of femtoseconds and return, so the toolkit also requires the deviation to persist for most of 200 fs and counts brief crossings separately. `bond_min_duration_fs: 0` gives the original rule.
- **Temperature per element.** Kinetic temperatures are computed for each element, with the degrees of freedom removed by fixing the center of mass taken into account. A global thermostat can hold the overall temperature while one species is far from it [3, 4].
- **Time step.** The highest peak of the vibrational spectrum gives the number of steps per period; fewer than 10, a common rule of thumb, is flagged. The `"timestep"` job tests energy conservation directly.
- **Diffusion errors.** Several runs give a mean and standard error, following best-practice recommendations [5]. For a single run, the relative error is estimated from the number of effective ion hops, 3.43/√*N*<sub>eff</sub> + 0.04 (He et al. [6]). Finite-size effects are not corrected.
- **Barriers.** NEB uses improved tangents [7], a climbing image [8], and an IDPP starting path [9]. Unconverged barriers are flagged.
- **Fine-tuning.** Training, validation, and test frames are separate blocks in time with a gap between them, because neighbouring MD frames are nearly identical and a random split would leak test data. Training uses MACE's naive protocol, which suits a single system. MACE recommends multihead replay when the model must stay general.
- **Unwrapping.** Positions are unwrapped in fractional coordinates for any cell shape. Versions before this one were wrong for non-orthogonal cells, which affected MSD, and velocities derived from positions.
- **RDF normalization.** *g(r)* is normalized against ideal-gas pair counts only; additional normalization by number density is a common error that flattens the resulting distribution.

---

## Benchmark results

MACE simulations were performed at the Ohio Supercomputer Center. Trajectories are compared against independent AIMD references (VASP, PBE) at the same temperature and time step unless noted. The 20 ps NBH references use a Nosé–Hoover thermostat, and the MACE runs use a Langevin thermostat.

Systems studied:

- **NBH** — Na₂B₁₀H₁₀, Na₂B₁₂H₁₂, and a mixed phase, at 700 K and 800 K. Selected as a demanding test case: hydrogen's low mass and high vibrational frequencies stress the MLIP's ability to reproduce dynamics.
- **NNOC** — NaNbOCl₄, experimentally synthesized and computationally derived lowest-energy structures, at 500 K. Serves as a hydrogen-free reference point.

### Fine-tuning MACE on a mixed sodium *closo*-borohydride, 700 K

**System.** Na₈B₄₄H₄₄ (96 atoms; two B₁₀H₁₀ and two B₁₂H₁₂ cages in a 10.145 Å cubic cell).

**Model.** MACE-MP `medium-0b2`, fine-tuned for 60 epochs on 2,000 VASP/PBE frames: 1,000 from a 700 K and 1,000 from a 600 K AIMD trajectory (20 ps each, 2 fs time step). Training, validation, and test frames are separated in time, and no frame in which a hydrogen has left its cage is included. The fine-tuned model covers only H, B, and Na.

#### Force and energy accuracy

**Table 1.** Force and energy errors on held-out AIMD frames (101 at 700 K, 100 at 600 K). The held-out frames come from later parts of the same two trajectories used for training.

| Metric | MACE, 700 K | Fine-tuned, 700 K | MACE, 600 K | Fine-tuned, 600 K |
|---|---|---|---|---|
| Force RMSE, all (meV/Å) | 148.2 | 16.5 | 143.3 | 17.6 |
| Force RMSE, Na (meV/Å) | 96.6 | 12.5 | 99.5 | 12.5 |
| Force RMSE, B (meV/Å) | 205.2 | 21.1 | 198.2 | 23.0 |
| Force RMSE, H (meV/Å) | 64.1 | 10.8 | 60.8 | 10.9 |
| Force parity slope | 0.929 | 1.000 | 0.929 | 1.000 |
| Energy MAE, offset removed (meV/atom) | 1.38 | 0.19 | 1.52 | 0.19 |

![Predicted force vs. AIMD force](docs/figures/force_parity.png)

**Figure 1.** Force components predicted by (a) MACE medium-0b2 and (b) fine-tuned MACE against AIMD, for 101 later frames of the 700 K trajectory that were held out of training. Dashed line: y = x. Errors are listed in Table 1.

#### Structure and vibrations

Trajectories are compared with the 700 K AIMD over 13.2 ps, using a 2 fs time step throughout. The last column of Tables 2 and 4 compares the first and second halves of the AIMD trajectory and indicates the sampling noise.

**Table 2.** Vibrational agreement with the 700 K AIMD (lower is better). Ranges cover three fine-tuned runs.

| Metric | MACE | Fine-tuned MACE (mean of 3 runs) | AIMD, first vs. second half |
|---|---|---|---|
| VDOS EMD (THz) | 1.89 | 1.28 (0.86–2.08) | 1.02 |
| VDOS EMD above 10 THz (THz) | 2.23 | 1.41 (0.97–2.25) | 0.30 |
| VACF RMSE | 0.043 | 0.013 (0.012–0.014) | 0.016 |

**Table 3.** VDOS peak positions and low-frequency spectral weight.

| Quantity | AIMD | MACE | Fine-tuned MACE |
|---|---|---|---|
| Main cage peak (THz) | 27.2 | 25.6 | 27.0 |
| B–H stretch peak (THz) | 77.4 | 78.2 | 78.0 |
| Spectral weight below 10 THz (%) | 5.7 | 4.4 | 4.7 |

![VDOS vs. frequency](docs/figures/vdos_overlay.png)

**Figure 2.** Vibrational density of states at 700 K for (a) MACE and (b) fine-tuned MACE (mean of 3 runs) against AIMD. All runs use a 2 fs time step. The fine-tuned model was trained on frames from this AIMD trajectory. EMD values are listed in Table 2.

**Table 4.** RDF EMD against the 700 K AIMD, in 10⁻³ Å, for distances up to 5 Å (lower is better).

| Pair | MACE | Fine-tuned MACE (mean of 3 runs) | AIMD, first vs. second half |
|---|---|---|---|
| All | 4.8 | 2.6 (2.1–3.1) | 3.1 |
| B–H | 5.6 | 3.4 (3.0–3.9) | 3.8 |
| B–B | 7.4 | 3.6 (3.2–4.2) | 2.9 |
| H–H | 8.1 | 5.2 (4.3–6.5) | 7.9 |
| Na–H | 26.6 | 18.7 (12.6–22.3) | 9.7 |
| Na–B | 7.7 | 16.8 (13.6–21.3) | 13.6 |
| Na–Na | 35.6 | 58.5 (45.7–65.6) | 56.9 |

![Partial g(r) vs. distance](docs/figures/partial_rdf.png)

**Figure 3.** Partial radial distribution functions at 700 K. EMD values are listed in Table 4.

Fine-tuning corrects the main cage vibration and brings the VACF and the intra-cage structure close to the sampling noise of the reference. The VDOS EMD improves on average, but one of the three runs scores worse than the foundation model. Na–B and Na–Na agreement does not improve.

#### Time step

With a 2 fs time step, a B–H bond oscillation can grow until the hydrogen leaves its cage. This occurred in all four 50 ps fine-tuned runs and at 17.67 ps in the 700 K reference AIMD. With a 1 fs time step, none of eight 50 ps runs (four per model) lost a hydrogen.

![B-H distance vs. time](docs/figures/bh_bond_breaking.png)

**Figure 4.** Distance from one hydrogen to its nearest boron in the 120 fs before it leaves its cage, for (a–d) four fine-tuned MACE runs and (e) the reference AIMD, all with a 2 fs time step. Dashed line: 1.75 Å, taken as a broken bond.

![Total energy change and B-H distance vs. time](docs/figures/timestep_energy_conservation.png)

**Figure 5.** Constant-energy (NVE) restart from just before the event in run 2, using the same model with 2 fs and 1 fs steps. (a) Total energy rises by 4.4 eV at 2 fs and stays within 0.06 eV at 1 fs. (b) Distance from the same hydrogen to its nearest boron.

#### Sodium diffusion (in progress)

The 700 K AIMD is not a reliable reference for Na diffusion: its Na atoms were far above the set temperature for roughly the first 10 ps, although the overall temperature was close to the set point.

![Na temperature vs. time](docs/figures/na_temperature.png)

**Figure 6.** Kinetic temperature of the Na atoms (1 ps running average). In the reference AIMD, Na averages 1175 K over the first 3 ps and 732 K after 10.2 ps. Thin lines: 1 fs MACE runs. Dashed line: 700 K set point.

**Table 5.** Na diffusion coefficient at 700 K from four independent 50 ps runs per model (1 fs time step; MSD fit over 1–5 ps).

| Model | Mean *D* (10⁻⁹ m²/s) | Range (10⁻⁹ m²/s) |
|---|---|---|
| MACE `medium-0b2` | 3.59 | 2.99–4.75 |
| Fine-tuned MACE | 0.94 | 0.65–1.28 |

The two models differ by about a factor of four, and the present data do not establish which is correct. Three independent 50 ps AIMD runs with a 1 fs time step and a Langevin thermostat are under way to provide a reference.

### Initial survey (MACE-MP-0b2)

The survey and follow-up below predate the pipeline fixes listed under [Known limitations](#known-limitations-and-ongoing-work). The 20 ps NBH rows use the 700 K AIMD reference discussed above.

| System | Friction | *E*_pot EMD (eV/atom) | *E*_kin EMD (eV/atom) | RDF EMD (Å) | ADF EMD (°) | VDOS EMD (THz) | *C*_v error (eV/K/atom) |
|---|---|---|---|---|---|---|---|
| NBH 700 K, 20 ps | 0.01 | 0.00656 | 1.28 | 0.0042 | 0.26 | 0.64 | 0.00038 |
| NBH 700 K, 20 ps | 0.25 | 0.00444 | 1.28 | 0.0043 | 0.31 | 2.42 | 0.00038 |
| NBH 700 K, 1 ps | 0.01 | 0.01594 | 162.33 | 0.0116 | 0.11 | 131.43 | 0.00006 |
| NBH 700 K, 1 ps | 0.25 | 0.00460 | 162.32 | 0.0124 | 0.39 | 126.65 | 0.00006 |
| NNOC 500 K | 0.01 | 0.01200 | 0.016 | 0.0080 | 0.81 | 0.75 | 0.00014 |
| NNOC 500 K | 0.25 | 0.00430 | 0.00088 | 0.0100 | 0.50 | 11.28 | 0.00008 |

Principal observations from this survey:

- Potential energy is reproduced accurately across both systems and both friction settings.
- Kinetic energy error in the hydrogen-containing NBH system substantially exceeds that of hydrogen-free NNOC, consistent with hydrogen dynamics as the limiting factor.
- Thermostat friction materially affects which observables are reliable, and short (1 ps) trajectories exhibit large kinetic energy and VDOS errors relative to 20 ps runs of the same system.
- Structural agreement is uniformly good, with RDF EMD in the 0.004–0.012 Å range.

MSD-derived diffusion coefficients for NBH were not sufficiently converged to interpret, and no independent transport estimator was available at this stage.

### Follow-up: Na₂B₁₀H₁₀, MACE large-0b2, 700 K

Configuration: `model_variant="large-0b2"`, `head="mp_pbe_refit_add"`, `dt_fs=0.5`, `friction=0.01`, `n_steps=2000`, `validation_burn_in_frames=800`, `seed=1212`, CUDA.

| Metric | Value |
|---|---|
| *E*_pot EMD (eV/atom) | 1.09 × 10⁻³ |
| *E*_pot EMD (eV, system) | 0.766 |
| *E*_kin EMD (eV/atom) | 8.79 × 10⁻³ |
| *E*_kin EMD (eV, system) | 6.19 |
| Force EMD (eV/Å) | 0.233 |
| RDF EMD (Å) | 1.64 × 10⁻² |
| ADF EMD (°) | 8.35 × 10⁻² |
| VDOS EMD (THz) | 14.2 |
| *C*_v error (eV/K/atom) | 1.29 × 10⁻⁴ |
| *D* reference, MSD (m²/s) | 9.35 × 10⁻⁹ |
| *D* predicted, MSD (m²/s) | 4.47 × 10⁻⁹ |
| *D* reference, Green–Kubo (m²/s) | 1.27 × 10⁻⁸ |
| *D* predicted, Green–Kubo (m²/s) | 1.01 × 10⁻⁸ |

Findings:

- **Diffusion is not yet converged.** The Green–Kubo values agree between MACE and AIMD, but the GK integral is truncated at the first VACF zero crossing and therefore mostly reflects short-time vibrational dynamics, which MACE reproduces well. The MSD curves, which probe longer times, diverge: the MACE MSD grows faster than the AIMD MSD. With 0.1–0.6 ps of analyzed trajectory, neither estimate represents converged long-range transport, and the diffusion figures in the table should not be interpreted as a validated result.
- **Possible origins of the MSD divergence** under investigation: systematic softening of the foundation-model potential energy surface (tested via the force parity slope on reference snapshots), differences between the Langevin thermostat and the AIMD thermostat, and short-trajectory statistics.
- **Energetic agreement is substantially improved** relative to the initial survey, with per-atom potential and kinetic energy EMD reduced by roughly a factor of five and two orders of magnitude respectively. This reflects both the larger model variant and revisions to kinetic energy extraction and reference alignment in the validation pipeline.

These figures derive from a single production run rather than a systematic sweep, and should be treated as provisional pending replication across friction and trajectory-length conditions. They were also produced before the pipeline fixes listed below.

---

## Known limitations and ongoing work

- **Diffusion reference.** The 20 ps NBH AIMD trajectories start with overheated Na, and the 700 K run loses a hydrogen at 17.67 ps. Replacement 1 fs runs are in progress.
- **Cell size.** The fine-tuning study uses one 96-atom cell with eight Na atoms. Finite-size effects on diffusion have not been tested.
- **Transferability.** The fine-tuned model supports only H, B, and Na, and has been tested on a single composition.
- **Trajectory length.** The initial survey and follow-up analyze as little as 0.1–0.6 ps, which is too short for converged diffusion. The reported `MSD_alpha` exponent (α ≈ 1 for diffusive motion) is used to flag this.
- **Uncertainty estimates.** The fine-tuning study reports ranges over three or four runs. The foundation-model structure and vibration results, the initial survey, and the follow-up come from single trajectories.
- **Pipeline fixes after the benchmarks above.** Stored velocities are now unit-checked (they were previously always rejected in favour of finite-difference velocities); centre-of-mass drift is removed from the MSD; Green–Kubo uses the running-integral plateau instead of the first zero crossing; the VDOS is FT(C(t)) instead of |FT(C(t))|²; *E*_pot distributions are compared as fluctuations; VACF EMD is replaced by RMSE/MAE. Snapshot energy/force errors (`run_snapshot_errors`) are now on by default. The benchmark numbers will be regenerated with the current code.

---

## Repository layout

```
mlip-toolkit/
├── md_sim/
│   ├── config.py              # JSON config loading, type coercion, CLI parsing
│   ├── md_config.py           # Backward-compatible PARAMS shim
│   ├── md_tools.py            # Calculator construction, Langevin dynamics, logging
│   ├── relaxation.py          # Structure relaxation (LBFGS, preconditioned LBFGS)
│   ├── run_simulation.py      # MD driver with seed locking
│   ├── md_plotting.py         # Thermodynamic, structural, and spectral plotting
│   ├── validation.py          # EMD-based validation engine
│   ├── static_validation.py   # 0 K structure / phonon validation
│   ├── health.py              # Broken bonds, per-element temperature, time-step checks
│   ├── diffusion.py           # Diffusion coefficients with statistical errors
│   ├── neb.py                 # Climbing-image NEB
│   ├── finetune.py            # Data preparation, MACE fine-tuning, held-out test
│   ├── trajectory.py          # Shared loading, unwrapping, and bond tools
│   ├── run_all.py             # Config dispatcher (md-run)
│   └── configs/
│       ├── simulation.json    # Default MD parameters
│       ├── relaxation.json    # Default relaxation parameters
│       └── static.json        # Default static-validation parameters
├── examples/
│   ├── nbh_700K.json          # Worked MD configuration
│   ├── nbh_static.json        # Worked static-validation configuration
│   ├── jobs/                  # One template config per job type
│   ├── run_all.py             # Wrapper around md-run
│   └── submit_osc_job.sh      # Example Slurm batch script
├── docs/figures/              # README figures
├── tests/                     # Tests against known results
├── Final_Poster.pdf           # Research poster
└── setup.py
```

---

## Roadmap

- Complete the 1 fs AIMD reference runs and compare Na diffusion for both models.
- Re-run the initial survey and follow-up with the current pipeline.
- Test finite-size effects on Na diffusion with larger cells.
- Extend benchmarking to additional sodium-conductor compositions.

---

## Citation and references

1. Batatia, I., Kovács, D. P., Simm, G. N. C., Ortner, C., & Csányi, G. (2022). MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields. *Advances in Neural Information Processing Systems*.

2. Fu, X., et al. (2023). Forces are not Enough: Benchmark and Critical Evaluation for Machine Learning Force Fields with Molecular Simulations. *Transactions on Machine Learning Research*. [arXiv:2210.07237](https://arxiv.org/abs/2210.07237)
3. Harvey, S. C., Tan, R. K.-Z., & Cheatham, T. E. (1998). The flying ice cube: Velocity rescaling in molecular dynamics leads to violation of energy equipartition. *Journal of Computational Chemistry*, 19, 726–740.
4. Braun, E., Moosavi, S. M., & Smit, B. (2018). Anomalous Effects of Velocity Rescaling Algorithms: The Flying Ice Cube Effect Revisited. *Journal of Chemical Theory and Computation*, 14, 5262–5272. [arXiv:1805.02295](https://arxiv.org/abs/1805.02295)
5. Maginn, E. J., et al. (2019). Best Practices for Computing Transport Properties 1. Self-Diffusivity and Viscosity from Equilibrium Molecular Dynamics. *Living Journal of Computational Molecular Science*, 1(1), 6324. [doi:10.33011/livecoms.1.1.6324](https://doi.org/10.33011/livecoms.1.1.6324)
6. He, X., Zhu, Y., Epstein, A., & Mo, Y. (2018). Statistical variances of diffusional properties from ab initio molecular dynamics simulations. *npj Computational Materials*, 4, 18. [doi:10.1038/s41524-018-0074-y](https://doi.org/10.1038/s41524-018-0074-y)
7. Henkelman, G., & Jónsson, H. (2000). Improved tangent estimate in the nudged elastic band method for finding minimum energy paths and saddle points. *Journal of Chemical Physics*, 113, 9978–9985.
8. Henkelman, G., Uberuaga, B. P., & Jónsson, H. (2000). A climbing image nudged elastic band method for finding saddle points and minimum energy paths. *Journal of Chemical Physics*, 113, 9901–9904.
9. Smidstrup, S., et al. (2014). Improved initial guess for minimum energy path calculations. *Journal of Chemical Physics*, 140, 214106.

The research poster describing this work — *Is There a Better, More Affordable Alternative to AIMD? Validating Foundational MLIPs on Solid-State Sodium Ionic Conductors* — is included at [`Final_Poster.pdf`](Final_Poster.pdf).

---

## Acknowledgments

Developed at The Ohio State University, Department of Materials Science and Engineering, with computational resources provided by the Ohio Supercomputer Center. Research advised by Chaitanya Kolluru.

## Contact

Nate Arehart — [arehart.29@osu.edu](mailto:arehart.29@osu.edu) — [github.com/arehartn](https://github.com/arehartn)
