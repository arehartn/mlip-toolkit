import csv
from contextlib import contextmanager
import numpy as np
from ase import units
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import (
    MaxwellBoltzmannDistribution,
    Stationary,
    ZeroRotation,
)

try:
    from ase.constraints import FixCom
except ImportError:
    try:
        from ase.constraints.fixcom import FixCom
    except ImportError:
        FixCom = None


# Inside md_tools.py

def setup_atoms_and_calculator(structure_path, model_type="mace", model_variant="large", device="cpu", head=None):
    atoms = read(structure_path)
    atoms.calc = make_calculator(model_type, model_variant, device, head)
    return atoms


@contextmanager
def _load_models_on(device):
    """Let a MACE model that was saved on a GPU load on a CPU-only machine.

    The TorchScript parts inside the file are loaded without a map_location by e3nn.
    """
    import torch

    if device != "cpu" or torch.cuda.is_available():
        yield
        return
    original = torch.jit.load
    torch.jit.load = lambda f, map_location=None, **kw: original(f, map_location="cpu", **kw)
    try:
        yield
    finally:
        torch.jit.load = original


def make_calculator(model_type="mace", model_variant="large", device="cpu", head=None):
    """Build the MLIP calculator without attaching it to a structure."""
    if model_type.lower() == "mace":
        print(f"Initializing MACE ({model_variant}) calculator...")
        
        # --- THE UPGRADE: Check if using a custom fine-tuned model ---
        if str(model_variant).endswith(".model"):
            from mace.calculators import MACECalculator
            kwargs = {"head": head} if head else {}
            with _load_models_on(device):
                calc = MACECalculator(
                    model_paths=str(model_variant),
                    device=device,
                    default_dtype='float64',
                    **kwargs,
                )
        else:
            # Fallback: Load the built-in MACE sizes (large, medium-0b, etc.)
            from mace.calculators import mace_mp
            calc = mace_mp(model=model_variant, device=device, default_dtype='float64', head=head)
        
    elif model_type.lower() == "chgnet":
        # LAZY IMPORT
        from chgnet.model.dynamics import CHGNetCalculator
        from chgnet.model.model import CHGNet
        print(f"Initializing CHGNet ({model_variant}) calculator...")
        
        # Load the default newest CHGNet, or a specific built-in version (like "0.2.0")
        if model_variant in ["default", "", None]:
            chgnet_model = CHGNet.load()
        else:
            chgnet_model = CHGNet.load(model_name=model_variant)
            
        # Stress is needed for variable-cell relaxation (static validation)
        calc = CHGNetCalculator(model=chgnet_model, use_device=device, compute_stress=True)
        
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return calc

def initialize_velocities(atoms, temperature_K, stationary=True, zero_rotation=False):
    """Initialize velocities from a Maxwell-Boltzmann distribution.

    stationary    : zero net linear momentum at t=0 (default True).
    zero_rotation : zero net angular momentum at t=0. Recommended for
                    isolated molecules/clusters; usually leave False
                    for periodic crystals.
    """
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K)
    if stationary:
        Stationary(atoms)
    if zero_rotation:
        ZeroRotation(atoms)

def setup_dynamics(atoms, temperature_K, dt_fs, friction, fixcm=True):
    """Langevin NVT. Pass fixcm=False when a FixCom constraint is attached
    (ASE's fixcm=True does not sample NVT exactly and is deprecated)."""
    dyn = Langevin(atoms,
                   timestep=dt_fs * units.fs,
                   temperature_K=temperature_K,
                   friction=friction,
                   fixcm=fixcm)
    return dyn

def apply_fix_com(atoms):
    """Attach an ASE FixCom constraint so the center of mass stays
    fixed throughout the dynamics (subtracts COM motion every step)."""
    constraints = list(atoms.constraints) if atoms.constraints else []
    if not any(isinstance(c, FixCom) for c in constraints):
        constraints.append(FixCom())
        atoms.set_constraint(constraints)
    return atoms
    
class MDLogger:
    def __init__(self, atoms, dynamics, params):
        self.atoms = atoms
        self.dyn = dynamics
        self.params = params
        self.summary_path = params["summary_csv"]
        self.atoms_path = params["atoms_csv"]
        self.traj_path = str(params["trajectory_file"])
        
        # NEW: Initialize ASE's native binary trajectory writer
        self.traj_writer = Trajectory(self.traj_path, 'w', self.atoms)
        
        self._init_csv_files()

    def _init_csv_files(self):
        with self.summary_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "time_ps", "energy_pot_eV", "energy_kin_eV", "energy_tot_eV", "temperature_K"])

        with self.atoms_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "step", "atom_index", "x", "y", "z",
                "vx", "vy", "vz", "fx", "fy", "fz"
            ])

    def __call__(self):
        step = self.dyn.nsteps
        time_ps = step * self.params["dt_fs"] / 1000.0
        
        forces = self.atoms.get_forces()
        positions = self.atoms.get_positions()
        velocities = self.atoms.get_velocities()
        
        epot = self.atoms.get_potential_energy()
        ekin = self.atoms.get_kinetic_energy()
        etot = epot + ekin
        temp = self.atoms.get_temperature()

        print(f"Step: {step:6d}  Time: {time_ps:8.3f} ps  "
              f"E_tot: {etot:12.6f} eV  Temp: {temp:8.2f} K")

        with self.summary_path.open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([step, time_ps, epot, ekin, etot, temp])

        with self.atoms_path.open("a", newline="") as f:
            writer = csv.writer(f)
            rows = []
            for i, ((x, y, z), (vx, vy, vz), (fx, fy, fz)) in enumerate(zip(positions, velocities, forces)):
                rows.append([step, i, x, y, z, vx, vy, vz, fx, fy, fz])
            writer.writerows(rows)

        # Attach velocities so they get saved in the traj
        self.atoms.set_array('velocities', velocities)
        
        # NEW: Write to binary .traj cleanly (Replaces the clunky write append)
        self.traj_writer.write()
