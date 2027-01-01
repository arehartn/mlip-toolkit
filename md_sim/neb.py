"""Minimum-energy path and barrier with the climbing-image nudged elastic band method.

Improved tangents (Henkelman & Jónsson, J. Chem. Phys. 113, 9978 (2000)), a climbing image
(Henkelman, Uberuaga & Jónsson, J. Chem. Phys. 113, 9901 (2000)) and an IDPP starting path
(Smidstrup et al., J. Chem. Phys. 140, 214106 (2014)), all from ASE.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read, write
from ase.mep import NEB
from ase.optimize import FIRE

from md_sim import md_tools
from md_sim.config import add_config_cli, load_config, normalize_config


def _check_endpoints(a, b):
    if a.get_chemical_symbols() != b.get_chemical_symbols():
        raise ValueError("The endpoints must have the same atoms in the same order.")
    if not np.allclose(a.cell.array, b.cell.array, atol=1e-4):
        raise ValueError("The endpoints must have the same cell.")


def run_neb(initial, final, calc, n_images=7, fmax=0.05, spring=0.1, climb=True,
            relax_endpoints=True, endpoint_fmax=0.02, max_steps=1000, interpolation="idpp", logfile="-"):
    """Returns (images, converged). ``n_images`` counts the moving images, not the endpoints."""
    _check_endpoints(initial, final)
    ends = [initial.copy(), final.copy()]
    ok = True
    for a in ends:
        a.calc = calc
        if relax_endpoints:
            ok &= bool(FIRE(a, logfile=None).run(fmax=endpoint_fmax, steps=max_steps))
    images = [ends[0]] + [ends[0].copy() for _ in range(n_images)] + [ends[1]]
    for a in images[1:-1]:
        a.calc = calc
    neb = NEB(images, k=spring, climb=False, method="improvedtangent", allow_shared_calculator=True)
    neb.interpolate(method=interpolation, mic=True)
    # Settle the band first: a climbing image on a poor path can run off
    FIRE(neb, logfile=logfile).run(fmax=max(4 * fmax, 0.2), steps=max_steps)
    neb.climb = climb
    ok &= bool(FIRE(neb, logfile=logfile).run(fmax=fmax, steps=max_steps))
    return images, ok


def run(config=None, config_path=None, config_overrides=None):
    """Job "neb"."""
    cfg = normalize_config({**(load_config(config_path) if config_path else {}), **(config or {}), **(config_overrides or {})})
    initial, final = read(cfg["initial_structure"]), read(cfg["final_structure"])
    calc = md_tools.make_calculator(cfg["model_type"], cfg["model_variant"], cfg["device"], cfg.get("head"))
    images, ok = run_neb(initial, final, calc, cfg.get("n_images", 7), cfg.get("fmax", 0.05), cfg.get("spring", 0.1),
                         cfg.get("climb", True), cfg.get("relax_endpoints", True), cfg.get("endpoint_fmax", 0.02),
                         cfg.get("max_steps", 1000), cfg.get("interpolation", "idpp"))
    e = np.array([a.get_potential_energy() for a in images])
    prefix = cfg.get("output_prefix", "neb")
    write(f"{prefix}_path.traj", images)
    pd.DataFrame({"image": range(len(e)), "E_rel_eV": e - e[0]}).to_csv(f"{prefix}_path.csv", index=False)
    res = {"Barrier_forward_eV": e.max() - e[0], "Barrier_reverse_eV": e.max() - e[-1],
           "Reaction_energy_eV": e[-1] - e[0], "Saddle_image": int(e.argmax()), "Converged": ok}
    out = Path(cfg.get("neb_output_csv", f"{prefix}.csv"))
    pd.DataFrame([res]).to_csv(out, index=False)
    for k, v in res.items():
        print(f"{k:22s}: {v}")
    if not ok:
        print("Warning: not converged; do not quote this barrier. Raise max_steps.")
    if res["Saddle_image"] in (0, len(e) - 1):
        print("Warning: the highest point is an endpoint, so there is no barrier along this path.")
    print(f"Saved {out}")
    return res


def main():
    p = argparse.ArgumentParser(description="Climbing-image NEB with an MLIP.")
    add_config_cli(p)
    run(config_path=p.parse_args().config)


if __name__ == "__main__":
    main()
