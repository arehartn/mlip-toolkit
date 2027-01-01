"""Shared trajectory helpers: memory-light loading, unwrapping, velocities, bonds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase.io import iread
from ase.neighborlist import natural_cutoffs, neighbor_list

AMU_A2_FS2_TO_EV = 103.642696  # 1 amu·(Å/fs)² in eV
KB_EV_K = 8.617333262e-5


@dataclass
class Trajectory:
    """Positions of every frame (constant cell and atom order)."""

    positions: np.ndarray  # (frames, atoms, 3), Å
    atoms: object          # first frame
    dt_fs: float           # time between stored frames

    @property
    def symbols(self):
        return np.array(self.atoms.get_chemical_symbols())

    @property
    def masses(self):
        return self.atoms.get_masses()

    @property
    def length_ps(self):
        return (len(self.positions) - 1) * self.dt_fs / 1000.0


def load_trajectory(path, dt_fs, log_interval=1, burn_in=0):
    """Read positions frame by frame, so large files never sit in memory as Atoms objects."""
    first, pos = None, []
    for atoms in iread(str(path), index=f"{int(burn_in)}:"):
        if first is None:
            first = atoms.copy()
        elif len(atoms) != len(first):
            raise ValueError(f"{path}: the number of atoms changes during the trajectory.")
        elif not np.allclose(atoms.cell.array, first.cell.array, atol=1e-4):
            raise ValueError(f"{path}: the cell changes; only constant-cell runs are supported.")
        pos.append(atoms.positions.astype(np.float32))
    if first is None:
        raise ValueError(f"{path}: no frames after a burn-in of {burn_in}.")
    return Trajectory(np.array(pos), first, float(dt_fs) * int(log_interval))


def unwrap(positions, cell):
    """Remove periodic jumps. Works for any cell shape (row-vector convention: r = s·h)."""
    pos = np.asarray(positions, dtype=float)
    cell = np.asarray(cell, dtype=float)
    step = np.diff(pos, axis=0) @ np.linalg.inv(cell)
    step -= np.round(step)
    return np.concatenate([pos[:1], pos[:1] + np.cumsum(step @ cell, axis=0)])


def remove_com(positions, masses):
    com = np.average(positions, axis=1, weights=masses)
    return positions - com[:, None, :]


def central_velocities(unwrapped, dt_fs):
    """Central-difference velocities (Å/fs) for frames 1..n-2."""
    return (unwrapped[2:] - unwrapped[:-2]) / (2.0 * dt_fs)


def find_bonds(atoms, pairs, mult=1.2):
    """Bonds (i, j, cell shift) between the element ``pairs``, from covalent radii × mult."""
    wanted = {tuple(sorted(p)) for p in pairs}
    i, j, shift = neighbor_list("ijS", atoms, natural_cutoffs(atoms, mult=mult))
    sym = np.array(atoms.get_chemical_symbols())
    keep = (i < j) & np.array([tuple(sorted((a, b))) in wanted for a, b in zip(sym[i], sym[j])], dtype=bool)
    return i[keep], j[keep], shift[keep]


def bond_length_series(traj, i, j, chunk=1000):
    """Minimum-image length of each bond in every frame, (frames, bonds)."""
    from ase.geometry import find_mic

    out = np.empty((len(traj.positions), len(i)), dtype=np.float32)
    for s in range(0, len(out), chunk):
        d = traj.positions[s:s + chunk, j].astype(float) - traj.positions[s:s + chunk, i]
        _, r = find_mic(d.reshape(-1, 3), traj.atoms.cell, pbc=traj.atoms.pbc)
        out[s:s + chunk] = r.reshape(len(d), -1)
    return out
