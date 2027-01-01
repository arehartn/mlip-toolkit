"""Trajectory health checks: does a run hold together, and is it at the temperature it claims?

Checks
------
- Bond stability. A bond in ``bond_pairs`` counts as broken when it deviates from its
  equilibrium length by more than 0.5 Å (Fu et al., TMLR 2023, arXiv:2210.07237, Eq. 5).
  Fu et al. stop at the first crossing. Soft cage bonds can cross for a few tens of fs and
  return, so here the deviation must also last: most frames of a 200 fs window. Brief
  crossings are counted separately. Set ``bond_min_duration_fs`` to 0 for the original rule.
- Temperature per element from equipartition. A global thermostat can report the right
  overall temperature while individual species are far from it (Harvey et al.,
  J. Comput. Chem. 19, 726 (1998); Braun et al., J. Chem. Theory Comput. 14, 5262 (2018)).
- Time step. Steps per period of the fastest vibration in the run. At least 10 is the
  usual rule of thumb.

``run_timestep_test`` integrates the same start at several time steps without a thermostat
(NVE), where the total energy must be conserved.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read

from md_sim import md_tools
from md_sim.config import add_config_cli, load_config, normalize_config
from md_sim.trajectory import (
    AMU_A2_FS2_TO_EV, KB_EV_K, bond_length_series, central_velocities, find_bonds,
    load_trajectory, remove_com, unwrap,
)

BOND_TOL_A = 0.5
BOND_MIN_DURATION_FS = 200.0
MIN_STEPS_PER_PERIOD = 10


def bond_deviations(traj, pairs, mult=1.2, n_equil=200, reference=None):
    """(labels, |length - equilibrium length| of every bond in every frame).

    Bonds are defined on ``reference`` (a relaxed structure with the same atom order), or on the
    first frame. The equilibrium length of an element pair is the median over all its bonds in
    the first ``n_equil`` frames.
    """
    reference = traj.atoms if reference is None else reference
    if reference.get_chemical_symbols() != traj.atoms.get_chemical_symbols():
        raise ValueError("The bond reference structure has different atoms or a different order.")
    i, j, _ = find_bonds(reference, pairs, mult)
    if not len(i):
        raise ValueError(f"No bonds found for {pairs}. Check bond_pairs and bond_cutoff_mult.")
    r = bond_length_series(traj, i, j)
    sym = traj.symbols
    kind = np.array(["-".join(sorted((sym[a], sym[b]))) for a, b in zip(i, j)])
    for name in np.unique(kind):
        r[:, kind == name] -= np.median(r[:n_equil, kind == name])
    return [f"{sym[a]}{a}-{sym[b]}{b}" for a, b in zip(i, j)], np.abs(r)


def check_bonds(traj, pairs, tol=BOND_TOL_A, mult=1.2, n_equil=200, reference=None,
                min_duration_fs=BOND_MIN_DURATION_FS):
    """Find the first lasting bond break, and count brief stretches beyond ``tol`` Å."""
    labels, dev = bond_deviations(traj, pairs, mult, n_equil, reference)
    over = dev > tol
    window = min(len(over), max(1, int(round(min_duration_fs / traj.dt_fs))))
    c = np.concatenate([np.zeros((1, over.shape[1]), dtype=np.int32), np.cumsum(over, axis=0, dtype=np.int32)])
    lasting = over[:len(over) - window + 1] & (2 * (c[window:] - c[:-window]) > window)
    starts = np.where(lasting.any(axis=1))[0]
    out = {"Bonds_n": len(labels), "Bond_max_deviation_A": float(dev.max()), "Bonds_stable": not len(starts),
           "Bond_frames_over_tolerance": int(over.any(axis=1).sum())}
    if len(starts):
        f = int(starts[0])
        out.update({"Bond_break_frame": f, "Bond_break_ps": float(f * traj.dt_fs / 1000.0),
                    "Bond_break_atoms": labels[int(np.where(lasting[f])[0][0])]})
    return out


def element_temperatures(traj, max_frames=None):
    """{element: kinetic temperature per frame (K)} with centre-of-mass motion removed.

    Velocities are central differences of the stored positions. They underestimate the speed of
    a vibration of frequency f by sin(x)/x, x = 2πf·Δt, so light atoms read low when frames are
    far apart; slow ions are essentially unaffected.
    """
    m = traj.masses
    u = remove_com(unwrap(traj.positions[:max_frames], traj.atoms.cell.array), m)
    v2 = (central_velocities(u, traj.dt_fs) ** 2).sum(axis=2)
    out = {}
    for el in dict.fromkeys(traj.symbols):
        s = traj.symbols == el
        dof = 3.0 * (1.0 - m[s] / m.sum()).sum()  # removing the COM costs each atom 3·m/M
        out[el] = AMU_A2_FS2_TO_EV / KB_EV_K * (m[s] * v2[:, s]).sum(axis=1) / dof
    return out


def fastest_mode_thz(traj, rel_height=0.05):
    """Highest-frequency peak of the vibrational spectrum (THz)."""
    from scipy.signal import find_peaks

    u = remove_com(unwrap(traj.positions, traj.atoms.cell.array), traj.masses)
    v = central_velocities(u, traj.dt_fs)
    n = len(v)
    power = (np.abs(np.fft.rfft(v * np.hanning(n)[:, None, None], axis=0)) ** 2).sum(axis=(1, 2))
    f = np.fft.rfftfreq(n, traj.dt_fs * 1e-3)
    width = max(1, int(round(0.5 / f[1])))
    power = np.convolve(power, np.ones(width) / width, "same")
    peaks, _ = find_peaks(np.r_[0.0, power, 0.0], height=rel_height * power.max())
    return float(f[peaks[-1] - 1]) if len(peaks) else float("nan")


def check_trajectory(traj, temp_k=None, md_dt_fs=None, bond_pairs=None, bond_tol=BOND_TOL_A,
                     bond_cutoff_mult=1.2, temp_tol_frac=0.1, bond_reference=None,
                     bond_min_duration_fs=BOND_MIN_DURATION_FS):
    """All checks for one trajectory. Returns (scalars, warnings, per-element temperature series)."""
    res, warn = {"Length_ps": traj.length_ps}, []
    if bond_pairs:
        res.update(check_bonds(traj, bond_pairs, bond_tol, bond_cutoff_mult, reference=bond_reference,
                               min_duration_fs=bond_min_duration_fs))
        if not res["Bonds_stable"]:
            warn.append(f"{res['Bond_break_atoms']} broke at {res['Bond_break_ps']:.2f} ps "
                        f"(more than {bond_tol} Å from its equilibrium length). Use only the run before that.")
        elif res["Bond_frames_over_tolerance"]:
            print(f"  Note: bonds briefly stretched more than {bond_tol} Å in {res['Bond_frames_over_tolerance']} frames and recovered.")
    temps = element_temperatures(traj) if len(traj.positions) > 2 else {}
    for el, t in temps.items():
        q = [x.mean() for x in np.array_split(t, 4)]
        res[f"T_{el}_K"], res[f"T_{el}_first_quarter_K"], res[f"T_{el}_last_quarter_K"] = t.mean(), q[0], q[-1]
        # Statistical error from the block averages, so a short run is not flagged for noise
        err = np.std([x.mean() for x in np.array_split(t, 8)], ddof=1) / np.sqrt(8)
        if temp_k and t.mean() - temp_k > max(temp_tol_frac * temp_k, 2 * err):
            warn.append(f"{el} averages {t.mean():.0f} K, above the set {temp_k:.0f} K "
                        f"(first quarter {q[0]:.0f} K). Equilibrate longer or use a local thermostat.")
    if md_dt_fs and len(traj.positions) >= 200:
        f = fastest_mode_thz(traj)
        res["Fastest_mode_THz"] = f
        res["Steps_per_fastest_period"] = 1000.0 / (f * md_dt_fs) if f > 0 else float("nan")
        if res["Steps_per_fastest_period"] < MIN_STEPS_PER_PERIOD:
            warn.append(f"Only {res['Steps_per_fastest_period']:.1f} steps per period of the fastest mode ({f:.0f} THz). "
                        f"Use a time step of {1000.0 / (f * MIN_STEPS_PER_PERIOD):.1f} fs or less.")
    return res, warn, temps


def suggest_time_step_warning(atoms, dt_fs):
    """Message if ``dt_fs`` is risky for a structure containing hydrogen, else None."""
    if "H" in atoms.get_chemical_symbols() and dt_fs > 1.0:
        return (f"time step {dt_fs} fs with hydrogen present. X-H stretches have periods of about 9-14 fs, "
                "so unconstrained hydrogen normally needs 1 fs or less.")
    return None


def run(config=None, config_path=None, config_overrides=None):
    """Job "health": check one or more trajectories."""
    cfg = normalize_config({**(load_config(config_path) if config_path else {}), **(config or {}), **(config_overrides or {})})
    paths = cfg.get("trajectories") or {"run": cfg["trajectory_file"]}
    rows = []
    bond_ref = read(cfg["bond_reference_structure"]) if cfg.get("bond_reference_structure") else None
    for label, path in paths.items():
        traj = load_trajectory(path, cfg["dt_fs"], cfg.get("log_interval", 1), cfg.get("burn_in_frames", 0))
        res, warn, _ = check_trajectory(traj, cfg.get("temp_kelvin"), cfg["dt_fs"], cfg.get("bond_pairs"),
                                        cfg.get("bond_tolerance_A", BOND_TOL_A), cfg.get("bond_cutoff_mult", 1.2),
                                        bond_reference=bond_ref,
                                        bond_min_duration_fs=cfg.get("bond_min_duration_fs", BOND_MIN_DURATION_FS))
        print(f"\n{label}: {'no problems found' if not warn else ''}")
        for w in warn:
            print(f"  Warning: {w}")
        rows.append({"label": label, **res, "warnings": " | ".join(warn)})
    df = pd.DataFrame(rows)
    out = Path(cfg.get("health_output_csv", "health.csv"))
    df.to_csv(out, index=False)
    print(f"\nSaved {out}")
    return df


def nve_energy(atoms, dt_fs, length_fs):
    """Total energy (eV) against time (fs) for an NVE run from the given positions and velocities."""
    from ase import units
    from ase.md.verlet import VelocityVerlet

    e = []
    dyn = VelocityVerlet(atoms, dt_fs * units.fs)
    dyn.attach(lambda: e.append(atoms.get_total_energy()), interval=1)
    dyn.run(int(round(length_fs / dt_fs)))
    return np.arange(len(e)) * dt_fs, np.array(e)


def run_timestep_test(config=None, config_path=None, config_overrides=None):
    """Job "timestep": NVE energy conservation at several time steps from one start."""
    from md_sim.run_simulation import lock_random_seeds

    cfg = normalize_config({**(load_config(config_path) if config_path else {}), **(config or {}), **(config_overrides or {})})
    lock_random_seeds(cfg.get("seed", 1212))
    start = md_tools.setup_atoms_and_calculator(cfg["input_structure"], cfg["model_type"], cfg["model_variant"],
                                                cfg["device"], cfg.get("head"))
    calc = start.calc
    dt_eq = cfg.get("equilibration_dt_fs", 0.5)
    md_tools.initialize_velocities(start, cfg["temp_kelvin"])
    md_tools.setup_dynamics(start, cfg["temp_kelvin"], dt_eq, cfg.get("friction", 0.01), fixcm=True).run(
        int(round(cfg.get("equilibration_ps", 1.0) * 1000 / dt_eq)))
    rows, raw = [], {}
    for dt in cfg.get("time_steps_fs", [0.5, 1.0, 2.0]):
        a = start.copy()
        a.set_velocities(start.get_velocities())
        a.calc = calc
        t, e = nve_energy(a, dt, cfg.get("length_ps", 2.0) * 1000)
        per_atom = 1000 * (e - e[0]) / len(a)
        rows.append({"dt_fs": dt, "drift_meV_atom_ps": np.polyfit(t / 1000, per_atom, 1)[0],
                     "max_change_meV_atom": np.abs(per_atom).max()})
        raw[f"t_fs_dt{dt:g}"], raw[f"dE_meV_atom_dt{dt:g}"] = t, per_atom
        print(f"  {dt} fs: drift {rows[-1]['drift_meV_atom_ps']:+.3f} meV/atom/ps, "
              f"largest change {rows[-1]['max_change_meV_atom']:.3f} meV/atom")
    df = pd.DataFrame(rows)
    out = Path(cfg.get("timestep_output_csv", "timestep.csv"))
    df.to_csv(out, index=False)
    pd.DataFrame({k: pd.Series(v) for k, v in raw.items()}).to_csv(str(out).replace(".csv", "_RAW_DATA.csv"), index=False)
    print(f"Saved {out}")
    return df


def main():
    p = argparse.ArgumentParser(description="Check trajectories for broken bonds, hot species and long time steps.")
    add_config_cli(p)
    run(config_path=p.parse_args().config)


if __name__ == "__main__":
    main()
