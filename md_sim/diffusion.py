"""Self-diffusion from one or more independent runs, with statistical errors.

D comes from the Einstein relation, MSD = 6·D·t, fitted over a window that excludes the
ballistic/caged start and the poorly sampled end. Independent runs give the mean and standard
error (Maginn et al., Living J. Comput. Mol. Sci. 1, 6324 (2019)). For a single run the relative
standard deviation is estimated from the number of effective ion hops (He, Zhu, Epstein & Mo,
npj Comput. Mater. 4, 18 (2018), Eqs. 8-9):

    N_eff = max(total MSD) / a²,   RSD = 3.43 / sqrt(N_eff) + 0.04

with a the distance between neighbouring ion sites. Finite-size effects are not corrected.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from md_sim.config import add_config_cli, load_config, normalize_config
from md_sim.health import check_bonds
from md_sim.trajectory import load_trajectory, remove_com, unwrap


def msd_fft(x):
    """MSD averaged over all time origins and atoms, O(n log n). x: (frames, atoms, 3)."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean(axis=0)
    n = len(x)
    f = np.fft.rfft(x, 2 * n, axis=0)
    s2 = np.fft.irfft(np.abs(f) ** 2, axis=0)[:n].sum(axis=2) / (n - np.arange(n))[:, None]
    sq = np.concatenate([(x ** 2).sum(axis=2), np.zeros((1, x.shape[1]))])
    q = 2 * sq[:-1].sum(axis=0)
    s1 = np.empty((n, x.shape[1]))
    for lag in range(n):
        q = q - sq[lag - 1] - sq[n - lag]
        s1[lag] = q / (n - lag)
    msd = (s1 - 2 * s2).mean(axis=1)
    msd[0] = 0.0
    return np.clip(msd, 0.0, None)


def fit_diffusion(t_ps, msd, window_ps):
    """(D in m²/s, log-log slope α) from a linear fit inside window_ps."""
    lo, hi = window_ps
    w = (t_ps >= lo - 1e-9) & (t_ps <= hi + 1e-9) & (t_ps > 0)
    if w.sum() < 3:
        raise ValueError(f"MSD fit window {window_ps} ps holds fewer than 3 points.")
    d = np.polyfit(t_ps[w], msd[w], 1)[0] / 6.0 * 1e-8  # Å²/ps → m²/s
    pos = w & (msd > 0)
    alpha = np.polyfit(np.log(t_ps[pos]), np.log(msd[pos]), 1)[0] if pos.sum() > 2 else np.nan
    return d, alpha


def hop_statistics(msd, n_ions, hop_A, max_lag_frac=0.7):
    """(N_eff, relative standard deviation of D) after He et al. 2018.

    Lags beyond max_lag_frac of the run are left out because few time origins sample them.
    """
    n_eff = n_ions * msd[:max(2, int(max_lag_frac * len(msd)))].max() / hop_A ** 2
    return n_eff, 3.43 / np.sqrt(n_eff) + 0.04 if n_eff > 0 else np.inf


def analyze(traj, element, window_ps, hop_A=3.0):
    s = traj.symbols == element
    if not s.any():
        raise ValueError(f"No {element} atoms in the trajectory.")
    if window_ps[1] > 0.7 * traj.length_ps:
        raise ValueError(f"Fit window ends at {window_ps[1]} ps but the usable run is only {traj.length_ps:.1f} ps. "
                         "Keep it below 70% of the run.")
    x = remove_com(unwrap(traj.positions, traj.atoms.cell.array), traj.masses)[:, s]
    msd = msd_fft(x)
    t = np.arange(len(msd)) * traj.dt_fs / 1000.0
    d, alpha = fit_diffusion(t, msd, window_ps)
    n_eff, rsd = hop_statistics(msd, int(s.sum()), hop_A)
    return {"D_m2_s": d, "alpha": alpha, "N_eff_hops": n_eff, "RSD_single_run": rsd, "used_ps": traj.length_ps}, t, msd


def run(config=None, config_path=None, config_overrides=None):
    """Job "diffusion": compare D between groups of independent runs."""
    cfg = normalize_config({**(load_config(config_path) if config_path else {}), **(config or {}), **(config_overrides or {})})
    el, window = cfg["diffusion_element"], cfg.get("msd_fit_ps", [1.0, 5.0])
    runs, groups, curves = [], [], {}
    for label, g in cfg["groups"].items():
        g = g if isinstance(g, dict) else {"trajectories": g}
        ds, warned = [], 0
        for k, path in enumerate(g["trajectories"]):
            dt, log = g.get("dt_fs", cfg.get("dt_fs")), g.get("log_interval", cfg.get("log_interval", 1))
            traj = load_trajectory(path, dt, log, g.get("burn_in_frames", cfg.get("burn_in_frames", 0)))
            if cfg.get("bond_pairs"):
                b = check_bonds(traj, cfg["bond_pairs"], cfg.get("bond_tolerance_A", 0.5))
                if not b["Bonds_stable"]:
                    cut = max(0, b["Bond_break_frame"] - int(round(cfg.get("cut_before_break_ps", 0.2) * 1000 / traj.dt_fs)))
                    print(f"  {label} run {k}: {b['Bond_break_atoms']} breaks at {b['Bond_break_ps']:.2f} ps; using only the run before it.")
                    traj.positions = traj.positions[:cut]
                    warned += 1
            try:
                r, t, msd = analyze(traj, el, window, cfg.get("hop_distance_A", 3.0))
            except ValueError as e:
                print(f"  {label} run {k}: skipped ({e})")
                continue
            ds.append(r["D_m2_s"])
            runs.append({"group": label, "run": k, "file": str(path), **r})
            curves[f"{label}_{k}_t_ps"], curves[f"{label}_{k}_MSD_A2"] = t, msd
        if not ds:
            continue
        ds = np.array(ds)
        sem = ds.std(ddof=1) / np.sqrt(len(ds)) if len(ds) > 1 else np.nan
        groups.append({"group": label, "n_runs": len(ds), "D_mean_m2_s": ds.mean(), "D_sem_m2_s": sem,
                       "D_min_m2_s": ds.min(), "D_max_m2_s": ds.max(), "runs_with_broken_bonds": warned})
        err = f"± {sem:.2e} (standard error, {len(ds)} runs)" if len(ds) > 1 else f"± {100 * runs[-1]['RSD_single_run']:.0f}% (single run, He et al. 2018)"
        print(f"{label}: D_{el} = {ds.mean():.2e} {err} m²/s")
    if not groups:
        raise ValueError("No usable trajectories for diffusion.")
    out = Path(cfg.get("diffusion_output_csv", "diffusion.csv"))
    pd.DataFrame(groups).to_csv(out, index=False)
    pd.DataFrame(runs).to_csv(str(out).replace(".csv", "_RUNS.csv"), index=False)
    pd.DataFrame({k: pd.Series(v) for k, v in curves.items()}).to_csv(str(out).replace(".csv", "_RAW_DATA.csv"), index=False)
    print(f"Saved {out}")
    return pd.DataFrame(groups)


def main():
    p = argparse.ArgumentParser(description="Diffusion coefficients with statistical errors from independent runs.")
    add_config_cli(p)
    run(config_path=p.parse_args().config)


if __name__ == "__main__":
    main()
