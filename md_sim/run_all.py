"""Run every *.json in the current directory. The "job" field picks the routine.

  "md"          molecular dynamics (add "seeds" for independent repeats)
  "relaxation"  structure relaxation
  "validation"  trajectory validation, optionally with health and static checks, plus plots
  "static"      static (0 K) validation on its own
  "health"      broken bonds, per-element temperature and time-step checks
  "timestep"    NVE energy conservation at several time steps
  "diffusion"   diffusion coefficients with errors from independent runs
  "neb"         climbing-image NEB barrier
  "finetune"    fine-tune a MACE foundation model and test it on held-out frames
"""

import importlib
import json
import sys
from pathlib import Path

JOBS = {
    "md": ("md_sim.run_simulation", "run"),
    "relaxation": ("md_sim.relaxation", "run"),
    "static": ("md_sim.static_validation", "run"),
    "health": ("md_sim.health", "run"),
    "timestep": ("md_sim.health", "run_timestep_test"),
    "diffusion": ("md_sim.diffusion", "run"),
    "neb": ("md_sim.neb", "run"),
    "finetune": ("md_sim.finetune", "run"),
}


def _run_validation(path):
    from md_sim import md_plotting, validation
    from md_sim.config import load_config

    cfg = load_config(path)
    validation.run(config=cfg)
    if cfg.get("make_plots", False) and cfg.get("trajectory_file"):
        md_plotting.generate_plots(cfg)


def main() -> None:
    configs = sorted(Path.cwd().glob("*.json"))
    if not configs:
        sys.exit("No *.json files found. cd into your job folder first.")

    # Check every config before running anything, so a bad file doesn't stop the batch halfway.
    jobs = []
    for path in configs:
        with path.open(encoding="utf-8") as f:
            raw = json.load(f)
        job = raw.get("job") if isinstance(raw, dict) else None
        if job != "validation" and job not in JOBS:
            sys.exit(f'{path.name}: set "job" to one of: validation, {", ".join(JOBS)}')
        jobs.append((path, job))

    for path, job in jobs:
        print(f"\n--- {path.name} ({job}) ---")
        if job == "validation":
            _run_validation(path)
        else:
            module, func = JOBS[job]
            getattr(importlib.import_module(module), func)(config_path=path)

    print(f"\nFinished {len(configs)} job(s).")


if __name__ == "__main__":
    main()
