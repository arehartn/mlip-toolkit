"""Jobs run end to end with EMT and compared with known results."""
import json

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.build import add_adsorbate, bulk, fcc100
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.io import read, write

from md_sim import finetune, run_all
from md_sim.health import nve_energy
from md_sim.neb import run_neb

COMMON = {"model_type": "emt", "model_variant": "none", "device": "cpu"}


def submit(**cfg):
    with open("job.json", "w") as f:
        json.dump({**COMMON, **cfg}, f)
    run_all.main()


def test_static_checks_run_from_a_validation_json(emt):
    # Start from a strained cell; EMT copper relaxes to a = 3.59 Å, Fm-3m, without imaginary modes
    write("POSCAR", bulk("Cu", cubic=True, a=3.65))
    write("REF.vasp", bulk("Cu", cubic=True, a=3.59))
    submit(job="validation", run_static=True, validation_output_csv="v.csv",
           static={"input_structure": "POSCAR", "reference_structure": "REF.vasp", "fmax": 0.001, "run_phonon_dos": True,
                   "phonon_supercell": [2, 2, 2], "phonon_kpts": [6, 6, 6]})
    r = pd.read_csv("v.csv").iloc[0]
    assert r["Static_Converged_variable"]
    assert r["Static_a_A_mlip"] == pytest.approx(3.59, abs=0.01)
    assert abs(r["Static_Volume_err_pct"]) < 1
    assert "Fm-3m" in r["Static_SpaceGroup_variable_symprec0.01"]
    assert r["Static_Phonon_n_imaginary_Gamma"] == 0
    raw = pd.read_csv("static_validation_RAW_DATA.csv")
    top = raw.loc[raw["Phonon_DOS_MLIP"] > 0.05 * raw["Phonon_DOS_MLIP"].max(), "Phonon_Freq_THz"].max()
    assert 6 < top < 9.5  # copper's spectrum ends near 7.5 THz


def test_validation_needs_something_to_do(emt):
    with pytest.raises(ValueError):
        submit(job="validation", validation_output_csv="v.csv")


def test_neb_reproduces_the_ase_tutorial_barrier(emt):
    # Au hopping between hollow sites on Al(100): 0.37 eV with EMT in the ASE NEB tutorial
    slab = fcc100("Al", size=(2, 2, 3))
    add_adsorbate(slab, "Au", 1.7, "hollow")
    slab.center(axis=2, vacuum=4.0)
    slab.set_constraint(FixAtoms(mask=[a.tag > 1 for a in slab]))
    final = slab.copy()
    final[-1].x += final.get_cell()[0, 0] / 2
    images, converged = run_neb(slab, final, EMT(), n_images=3, logfile=None)
    e = np.array([a.get_potential_energy() for a in images])
    assert converged
    assert e.max() - e[0] == pytest.approx(0.37, abs=0.01)
    assert e[-1] == pytest.approx(e[0], abs=0.005)


def test_nve_error_shrinks_with_the_square_of_the_time_step():
    atoms = bulk("Cu", cubic=True) * (2, 2, 2)
    atoms.rattle(0.08, seed=1)
    spread = []
    for dt in (4.0, 8.0):
        a = atoms.copy()
        a.calc = EMT()
        _, e = nve_energy(a, dt, 400)
        spread.append(np.ptp(e[len(e) // 4:]))
    assert spread[1] / spread[0] == pytest.approx(4, rel=0.35)


def test_split_blocks_never_touch():
    a, b, c = finetune.split_blocks(100, 9000, 100)
    assert b[0] - a[1] == 100 and c[0] - b[1] == 100
    assert a[0] == 100 and c[1] == 9000


def test_finetune_data_drops_broken_frames_and_evaluates(emt):
    from ase.calculators.singlepoint import SinglePointCalculator

    frames, rng = [], np.random.default_rng(0)
    for k in range(600):
        a = Atoms("BH", positions=[[2, 2, 2], [3.2 + (1.0 if k >= 500 else 0) + rng.normal(0, 0.01), 2, 2]], cell=[10] * 3, pbc=True)
        a.calc = SinglePointCalculator(a, energy=float(k), forces=np.full((2, 3), 0.1 * k))
        frames.append(a)
    write("ref.traj", frames)
    submit(job="finetune", foundation_model="medium-0b2", training_data={"T700": "ref.traj"}, dt_fs=2.0,
           bond_pairs=[["B", "H"]], split_gap_ps=0.02, n_train=50, n_valid=5, n_test=20, run_training=False)
    train, test = read("finetune_data/train.xyz", ":"), read("finetune_data/test_T700.xyz", ":")
    assert len(train) == 50 and len(test) == 20
    last_train, first_test, last_test = train[-1].info["frame"], test[0].info["frame"], test[-1].info["frame"]
    assert last_train + 10 < first_test and last_test < 500
    assert train[3].info["REF_energy"] == train[3].info["frame"]  # labels stay with their frame


def test_evaluate_is_zero_for_a_perfect_model():
    frames = []
    for s in range(3):
        a = bulk("Cu", cubic=True)
        a.rattle(0.05, seed=s)
        a.calc = EMT()
        b = a.copy()
        b.info["REF_energy"], b.arrays["REF_forces"] = a.get_potential_energy(), a.get_forces()
        frames.append(b)
    res = finetune.evaluate(EMT(), frames)
    assert res["F_RMSE_meV_A"] < 1e-6 and res["F_parity_slope"] == pytest.approx(1)


def test_md_repeats_then_validation_and_diffusion(emt):
    atoms = bulk("Cu", cubic=True) * (2, 2, 2)
    write("POSCAR", atoms)
    md = dict(input_structure="POSCAR", temp_kelvin=300, dt_fs=2.0, friction=0.01, n_steps=400, log_interval=1,
              fix_com=True, stationary=True)
    submit(job="md", seeds=[1, 2], summary_csv="s.csv", atoms_csv="a.csv", trajectory_file="t.traj", **md)
    x, y = read("t_seed1.traj", "-1"), read("t_seed2.traj", "-1")
    assert not np.allclose(x.positions, y.positions)

    submit(job="validation", reference_traj_file="t_seed1.traj", trajectory_file="t_seed2.traj",
           reference_summary_csv="s_seed1.csv", summary_csv="s_seed2.csv", temp_kelvin=300, dt_fs=2.0,
           validation_output_csv="v.csv", run_adf=False, run_health_checks=True, run_static=True,
           static={"input_structure": "POSCAR"})
    r = pd.read_csv("v.csv").iloc[0]
    assert r["Health_Pred_T_Cu_K"] == pytest.approx(300, rel=0.5)
    assert r["EMD_RDF_Angstrom"] < 0.05 and r["Static_Converged_variable"]

    submit(job="diffusion", diffusion_element="Cu", msd_fit_ps=[0.1, 0.4], dt_fs=2.0,
           groups={"Cu": ["t_seed1.traj", "t_seed2.traj"]})
    d = pd.read_csv("diffusion.csv").iloc[0]
    assert d["n_runs"] == 2 and abs(d["D_mean_m2_s"]) < 2e-9  # a crystal does not diffuse
