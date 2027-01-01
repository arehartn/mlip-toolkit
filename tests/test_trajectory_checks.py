"""Checks against cases with a known answer."""
import numpy as np
import pytest
from ase import Atoms

from md_sim.diffusion import analyze, hop_statistics, msd_fft
from md_sim.health import check_bonds, check_trajectory, element_temperatures, fastest_mode_thz
from md_sim.trajectory import AMU_A2_FS2_TO_EV, KB_EV_K, Trajectory, unwrap

TRICLINIC = np.array([[8.0, 0, 0], [3.0, 7.0, 0], [1.0, 2.0, 9.0]])


def wrap(x, cell):
    s = x @ np.linalg.inv(cell)
    return (s - np.floor(s)) @ cell


@pytest.mark.parametrize("cell", [np.diag([8.0, 9.0, 10.0]), TRICLINIC])
def test_unwrap_recovers_true_path(cell):
    rng = np.random.default_rng(0)
    path = np.cumsum(rng.normal(0, 0.3, (400, 5, 3)), axis=0)
    got = unwrap(wrap(path, cell), cell)
    assert np.allclose(got - got[0], path - path[0], atol=1e-8)


def test_msd_fft_matches_direct_sum():
    x = np.cumsum(np.random.default_rng(1).normal(size=(60, 4, 3)), axis=0)
    direct = [0.0] + [((x[k:] - x[:-k]) ** 2).sum(2).mean() for k in range(1, 60)]
    assert np.allclose(msd_fft(x), direct)


def test_diffusion_of_random_walk():
    d_true, dt_ps = 0.5, 0.01  # Å²/ps
    steps = np.random.default_rng(2).normal(0, np.sqrt(2 * d_true * dt_ps), (6000, 300, 3))
    atoms = Atoms("Na300", positions=np.zeros((300, 3)), cell=[500] * 3, pbc=True)
    res, _, _ = analyze(Trajectory(np.cumsum(steps, axis=0), atoms, 10.0), "Na", [1.0, 5.0])
    assert res["D_m2_s"] == pytest.approx(d_true * 1e-8, rel=0.05)
    assert res["alpha"] == pytest.approx(1.0, abs=0.05)


def test_hop_statistics_match_he_2018_example():
    # He et al. 2018: a = 3 Å and a maximum total MSD of 1800 Å² give N_eff = 200 and RSD of about 28%
    n_eff, rsd = hop_statistics(np.linspace(0, 180, 100), 10, 3.0, max_lag_frac=1.0)
    assert n_eff == pytest.approx(200)
    assert rsd == pytest.approx(0.28, abs=0.005)


def gas(t_na, t_h, n=400, frames=40, dt=1.0):
    rng = np.random.default_rng(3)
    atoms = Atoms(f"Na{n}H{n}", positions=rng.uniform(0, 100, (2 * n, 3)), cell=[100] * 3, pbc=True)
    t = np.array([t_na] * n + [t_h] * n)
    v = rng.normal(size=(2 * n, 3)) * np.sqrt(KB_EV_K * t / (atoms.get_masses() * AMU_A2_FS2_TO_EV))[:, None]
    pos = atoms.positions + np.arange(frames)[:, None, None] * dt * v
    return Trajectory(wrap(pos, atoms.cell.array), atoms, dt)


def test_element_temperatures_find_a_hot_species():
    temps = element_temperatures(gas(1100, 600))
    assert temps["Na"].mean() == pytest.approx(1100, rel=0.08)
    assert temps["H"].mean() == pytest.approx(600, rel=0.08)
    _, warnings, _ = check_trajectory(gas(1100, 600), temp_k=700)
    assert len(warnings) == 1 and warnings[0].startswith("Na")
    assert not check_trajectory(gas(700, 700), temp_k=700)[1]


def oscillator(thz, dt, frames=4000, amp=0.1):
    """B-H pairs stretching at a known frequency."""
    atoms = Atoms("BHBH", positions=[[2, 2, 2], [3.2, 2, 2], [7, 7, 7], [8.2, 7, 7]], cell=[12] * 3, pbc=True)
    pos = np.repeat(atoms.positions[None], frames, axis=0)
    pos[:, [1, 3], 0] += amp * np.sin(2 * np.pi * thz * np.arange(frames) * dt * 1e-3)[:, None]
    return Trajectory(pos, atoms, dt)


def test_fastest_mode_and_time_step_flag():
    assert fastest_mode_thz(oscillator(78.0, 1.0)) == pytest.approx(78.0, abs=0.5)
    ok, warn_1fs, _ = check_trajectory(oscillator(78.0, 1.0), md_dt_fs=1.0)
    _, warn_2fs, _ = check_trajectory(oscillator(78.0, 2.0), md_dt_fs=2.0)
    assert ok["Steps_per_fastest_period"] == pytest.approx(12.8, abs=0.1)
    assert not warn_1fs and "steps per period" in warn_2fs[0]


def test_bond_break_is_found_at_the_right_frame():
    traj = oscillator(78.0, 1.0)
    assert check_bonds(traj, [["B", "H"]])["Bonds_stable"]
    traj.positions[2500:, 3, 0] += 0.9
    res = check_bonds(traj, [["B", "H"]])
    assert not res["Bonds_stable"]
    assert res["Bond_break_frame"] == pytest.approx(2500, abs=8) and res["Bond_break_atoms"] == "B2-H3"


def test_a_brief_stretch_is_not_a_break():
    traj = oscillator(78.0, 1.0)
    traj.positions[2500:2530, 3, 0] += 0.9
    res = check_bonds(traj, [["B", "H"]])
    assert res["Bonds_stable"] and 20 <= res["Bond_frames_over_tolerance"] <= 30
    assert not check_bonds(traj, [["B", "H"]], min_duration_fs=0)["Bonds_stable"]  # Fu et al. rule
