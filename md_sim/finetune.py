"""Fine-tune a MACE foundation model on AIMD data and test it on held-out frames.

- Everything after a lasting bond break is dropped, and so are single frames with a bond
  stretched past the same limit (criterion in md_sim.health).
- Train, validation and test frames are separate blocks in time with a gap in between.
  Neighbouring MD frames are nearly identical, so a random split would leak test data.
- Training is MACE's "naive" protocol: continue from the foundation weights on the new data
  (https://mace-docs.readthedocs.io/en/latest/guide/finetuning.html). It suits a model for one
  system. The result covers only the elements in the training data and can forget everything
  else; MACE recommends multihead replay when a more general model is needed.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import iread, read, write

from md_sim import md_tools
from md_sim.config import add_config_cli, load_config, normalize_config
from md_sim.health import bond_deviations, check_bonds
from md_sim.trajectory import Trajectory


def _read_outcar(path):
    """Fixed-cell VASP MD straight from the OUTCAR text. Much faster than ASE for long runs."""
    first = read(str(path), index=0, format="vasp-out")
    n, pos, frc, en = len(first), [], [], []
    with open(path, errors="replace") as f:
        for line in f:
            if "TOTAL-FORCE" in line:
                next(f)
                block = [next(f, "").split() for _ in range(n)]
                if len(block[-1]) != 6:
                    break  # file cut off mid-step
                block = np.array(block, dtype=float)
                pos.append(block[:, :3])
                frc.append(block[:, 3:].astype(np.float32))
            elif "free  energy   TOTEN" in line:
                en.append(float(line.split()[-2]))
    k = min(len(pos), len(en))
    first.calc = None
    return first, np.array(pos[:k]), np.array(frc[:k]), np.array(en[:k])


def _read_labelled(path):
    """Positions, forces and force-consistent energies of every frame, as compact arrays."""
    if Path(path).name.startswith("OUTCAR"):
        return _read_outcar(path)
    first, pos, frc, en = None, [], [], []
    for a in iread(str(path), index=":"):
        first = first if first is not None else a.copy()
        if not np.allclose(a.cell.array, first.cell.array, atol=1e-4):
            raise ValueError(f"{path}: the cell changes; only constant-cell runs are supported.")
        try:  # VASP forces are derivatives of the free energy, not of E(sigma->0)
            e = a.get_potential_energy(force_consistent=True)
        except Exception:
            e = a.get_potential_energy()
        pos.append(a.positions.astype(np.float64))
        frc.append(a.get_forces().astype(np.float32))
        en.append(e)
    if first is None:
        raise ValueError(f"No frames in {path}")
    return first, np.array(pos), np.array(frc), np.array(en)


def split_blocks(start, stop, gap, fractions=(0.70, 0.05, 0.25)):
    """Three [start, stop) blocks in time order, ``gap`` frames apart."""
    if abs(sum(fractions) - 1) > 1e-6:
        raise ValueError("split_fractions must add up to 1.")
    usable = stop - start - 2 * gap
    if usable < 30:
        raise ValueError("Too few usable frames for a train/validation/test split.")
    n1, n2 = int(fractions[0] * usable), max(1, int(fractions[1] * usable))
    a = (start, start + n1)
    b = (a[1] + gap, a[1] + gap + n2)
    return a, b, (b[1] + gap, stop)


def _pick(block, n, good):
    """Evenly spaced usable frames from one block."""
    ok = np.arange(*block)[good[block[0]:block[1]]]
    return ok[np.unique(np.linspace(0, len(ok) - 1, min(n, len(ok))).astype(int))]


def build_dataset(cfg, out_dir):
    """Write train.xyz, valid.xyz and one test_<name>.xyz per source. Returns {name: test path}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = (cfg.get("n_train", 1000), cfg.get("n_valid", 60), cfg.get("n_test", 100))
    merged, tests, rows = {"train": [], "valid": []}, {}, []
    for name, src in cfg["training_data"].items():
        src = src if isinstance(src, dict) else {"file": src}
        atoms, pos, frc, en = _read_labelled(src["file"])
        dt = src.get("dt_fs", cfg.get("dt_fs"))
        stop, good = len(pos), np.ones(len(pos), dtype=bool)
        if cfg.get("bond_pairs"):
            tol = cfg.get("bond_tolerance_A", 0.5)
            traj = Trajectory(pos, atoms, dt)
            b = check_bonds(traj, cfg["bond_pairs"], tol)
            good = ~(bond_deviations(traj, cfg["bond_pairs"])[1] > tol).any(axis=1)
            if not b["Bonds_stable"]:
                stop = max(0, b["Bond_break_frame"] - int(round(1000 * cfg.get("cut_before_break_ps", 0.2) / dt)))
                print(f"  {name}: {b['Bond_break_atoms']} breaks at {b['Bond_break_ps']:.2f} ps; using frames before {stop}.")
        gap = int(round(1000 * cfg.get("split_gap_ps", 0.2) / dt))
        blocks = split_blocks(src.get("burn_in_frames", cfg.get("burn_in_frames", 0)), stop, gap,
                              cfg.get("split_fractions", (0.70, 0.05, 0.25)))
        for part, block, n in zip(("train", "valid", "test"), blocks, counts):
            idx, frames = _pick(block, n, good), []
            for i in idx:
                a = atoms.copy()
                a.positions = pos[i]
                a.info.update(REF_energy=float(en[i]), source=str(name), frame=int(i))
                a.arrays["REF_forces"] = frc[i].astype(float)
                frames.append(a)
            if part == "test":
                tests[name] = out_dir / f"test_{name}.xyz"
                write(tests[name], frames, format="extxyz")
            else:
                merged[part] += frames
            rows.append({"source": name, "part": part, "frames": len(idx), "first": idx[0], "last": idx[-1]})
            print(f"  {name} {part}: {len(idx)} frames ({idx[0]}-{idx[-1]})")
    for part, frames in merged.items():
        write(out_dir / f"{part}.xyz", frames, format="extxyz")
    pd.DataFrame(rows).to_csv(out_dir / "split.csv", index=False)
    return tests


def training_command(cfg, out_dir):
    epochs = int(cfg.get("epochs", 60))
    swa = int(cfg.get("start_swa", round(0.75 * epochs)))
    name = cfg.get("name", "finetuned")
    args = ["mace_run_train", f"--name={name}", f"--seed={cfg.get('seed', 1212)}", f"--device={cfg['device']}",
            "--default_dtype=float64", f"--foundation_model={cfg['foundation_model']}", "--multiheads_finetuning=False",
            f"--E0s={cfg.get('E0s', 'foundation')}", f"--train_file={out_dir}/train.xyz", f"--valid_file={out_dir}/valid.xyz",
            "--energy_key=REF_energy", "--forces_key=REF_forces", "--loss=weighted",
            f"--energy_weight={cfg.get('energy_weight', 1)}", f"--forces_weight={cfg.get('forces_weight', 100)}",
            f"--batch_size={cfg.get('batch_size', 4)}", f"--valid_batch_size={cfg.get('valid_batch_size', 8)}",
            f"--max_num_epochs={epochs}", f"--lr={cfg.get('learning_rate', 2e-4)}",
            "--swa", f"--start_swa={swa}", f"--swa_lr={cfg.get('swa_learning_rate', 2e-5)}",
            f"--swa_energy_weight={cfg.get('swa_energy_weight', 100)}", f"--swa_forces_weight={cfg.get('swa_forces_weight', 100)}",
            "--ema", "--ema_decay=0.995", "--amsgrad", "--clip_grad=10", "--scheduler_patience=5", "--eval_interval=1",
            "--error_table=PerAtomRMSE", "--restart_latest"]
    return args + list(cfg.get("extra_training_args", []))


def evaluate(calc, frames):
    """Energy and force errors on labelled frames (REF_energy / REF_forces)."""
    n = len(frames[0])
    sym = np.array(frames[0].get_chemical_symbols())
    fr = np.array([a.arrays["REF_forces"] for a in frames])
    er = np.array([a.info["REF_energy"] for a in frames]) / n
    e, f = [], []
    for a in frames:
        a = a.copy()
        a.calc = calc
        e.append(a.get_potential_energy() / n)
        f.append(a.get_forces())
    f, de = np.array(f), np.array(e) - er
    res = {"n_frames": len(frames), "E_offset_meV_atom": 1e3 * de.mean(),
           "E_MAE_offset_removed_meV_atom": 1e3 * np.abs(de - de.mean()).mean(),
           "F_RMSE_meV_A": 1e3 * np.sqrt(((f - fr) ** 2).mean()), "F_MAE_meV_A": 1e3 * np.abs(f - fr).mean(),
           "F_parity_slope": (f * fr).sum() / (fr ** 2).sum()}
    for el in dict.fromkeys(sym):
        res[f"F_RMSE_{el}_meV_A"] = 1e3 * np.sqrt(((f - fr)[:, sym == el] ** 2).mean())
    return res


def find_model(name):
    for p in (Path(f"{name}_stagetwo.model"), Path(f"{name}.model")):
        if p.is_file():
            return p
    raise FileNotFoundError(f"No trained model named {name}_stagetwo.model or {name}.model in {Path.cwd()}.")


def run(config=None, config_path=None, config_overrides=None):
    """Job "finetune": build data, train, then compare before/after on the held-out frames."""
    cfg = normalize_config({**(load_config(config_path) if config_path else {}), **(config or {}), **(config_overrides or {})})
    out_dir = Path(cfg.get("data_dir", "finetune_data"))
    # Reuse an existing split, so a restarted job keeps training on exactly the same frames
    if (out_dir / "split.csv").is_file():
        print(f"Using the existing data in {out_dir}/ (delete it to rebuild).")
        tests = {n: out_dir / f"test_{n}.xyz" for n in cfg["training_data"]}
    else:
        tests = build_dataset(cfg, out_dir)
    cmd = training_command(cfg, out_dir)
    print("\n" + shlex.join(cmd))
    if not cfg.get("run_training", True):
        print("run_training is false: data written, training not started.")
        return None
    subprocess.run(cmd, check=True)

    model = find_model(cfg.get("name", "finetuned"))
    rows = []
    for label, variant in (("foundation", cfg["foundation_model"]), ("fine-tuned", str(model))):
        calc = md_tools.make_calculator("mace", variant, cfg["device"])
        for name, path in tests.items():
            rows.append({"model": label, "test_set": name, **evaluate(calc, read(path, ":"))})
    df = pd.DataFrame(rows)
    out = Path(cfg.get("finetune_output_csv", "finetune_test_errors.csv"))
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"Saved {out}. Model: {model}")
    return df


def main():
    p = argparse.ArgumentParser(description="Fine-tune a MACE foundation model on AIMD trajectories.")
    add_config_cli(p)
    run(config_path=p.parse_args().config)


if __name__ == "__main__":
    main()
