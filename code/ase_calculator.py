"""Energies and forces computed in this process.

load_calculator(SPEC) builds the ASE calculator a SPEC names: kim:MODEL (ASE KIM), eam:FILE (ASE EAM),
FILE.py:CLASS (an ASE calculator class in FILE, constructed without arguments; FILE's directory goes on
sys.path and FILE is imported once per process, so its calculators can share state such as a model loaded
once) or FILE.json, a settings file {"calculator": "module.Class", ...} whose other keys are the keyword
arguments of that ASE calculator class: Quantum ESPRESSO (ase.calculators.espresso.Espresso: command,
pseudopotentials, input_data, kpts) and LAMMPS (ase.calculators.lammpslib.LAMMPSlib: lmpcmds, atom_types) this
way, with absolute paths inside (examples/*.json). A calculator that works through files (Espresso and the
other FileIOCalculators) gets its own fresh directory unless the settings name one, so several of them never
share files. The analysis scripts use load_calculator too. Backend evaluates structures with such a calculator for the walkers
(vasp_interface): one calculator kept for the run, or, with several workers, a thread pool in which every
evaluation makes its own calculator (ASE calculators are not thread-safe). Only the standard library is
imported here: ASE and the calculator's module load when a calculator is made.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import numerics

LEGACY_ENERGY_SHIFT = -1750.0   # version 1.x shifted every EAM energy to a VASP-like scale


def load_calculator(spec):
    kind, _, arg = spec.partition(':')
    if kind == 'kim':
        from ase.calculators.kim import KIM
        return KIM(arg)
    if kind == 'eam':
        from ase.calculators.eam import EAM
        return EAM(potential=arg)
    if kind == 'gaop':
        from gaop_executor import GAOP
        return GAOP(arg)
    import importlib
    if spec.endswith('.json'):
        import json
        import tempfile
        from ase.calculators.calculator import FileIOCalculator
        with open(spec) as f:
            settings = json.load(f)
        module, _, name = settings.pop('calculator').rpartition('.')
        cls = getattr(importlib.import_module(module), name)
        if issubclass(cls, FileIOCalculator) and 'directory' not in settings:
            settings['directory'] = tempfile.mkdtemp(prefix='tad_' + name.lower() + '_')
        return cls(**settings)
    directory = os.path.dirname(os.path.abspath(kind))
    if directory not in sys.path:
        sys.path.insert(0, directory)
    return getattr(importlib.import_module(os.path.splitext(os.path.basename(kind))[0]), arg)()


def _poscar_round_trip(atoms):
    """The structure as version 1.x's executors saw it: written as a POSCAR by pymatgen, read by ASE."""
    import io
    from ase.io import read
    from pymatgen.core import Structure
    from pymatgen.io.vasp import Poscar
    structure = Structure(lattice=atoms.cell[:], species=atoms.get_chemical_symbols(), coords=atoms.get_positions(),
                          coords_are_cartesian=True)
    return read(io.StringIO(str(Poscar(structure, selective_dynamics=None, true_names=True))), format='vasp')


class Backend:
    """Energies and forces of structures from the calculator SPEC names, in this process.

    workers > 1 evaluates a batch in that many threads, each evaluation with a fresh calculator (EAM
    numbers do not depend on it; ASE's KIM calculator keeps a neighbour list between structures, so one
    calculator and fresh ones differ in the last bits). `legacy` names the version 1.x executor whose quirks --legacy
    raw-energies restores: 'file' (a potential file, evaluated one structure at a time: every energy
    shifted by LEGACY_ENERGY_SHIFT), 'outcar' (the same, read back from the OUTCAR text the executor
    wrote, as the secondary runners did: 8 decimals of the energy, 6 of the forces), 'parallel'
    (--parallel-eam: the shift, forces beyond 100 eV/Å clipped to ±10 and, without common snapshots
    (TS2), Gaussian noise of 1e-6 eV/Å on every force, drawn in submission order) or None (a KIM model
    one at a time: as the potential gives them). Every
    version 1.x executor also passed the structure through a POSCAR file (pymatgen wrote it, ASE read it
    back), which wraps the coordinates into the cell: under the legacy numerics the same round trip is
    made in memory, so the forces agree to the last bit."""

    def __init__(self, spec, workers=1, legacy=None):
        self.spec, self.workers, self.legacy = spec, max(1, workers), legacy
        self.calculator = load_calculator(spec) if self.workers == 1 else None
        load_calculator(spec) if self.calculator is None else None   # fail now if the spec is wrong

    def _evaluate(self, atoms):
        atoms = _poscar_round_trip(atoms) if not numerics.enabled('raw-energies') else atoms.copy()
        atoms.calc = self.calculator or load_calculator(self.spec)
        return float(atoms.get_potential_energy()), np.asarray(atoms.get_forces(), float)

    def evaluate(self, structures):
        """[(energy, forces), ...] of a list of ASE Atoms, in order."""
        if self.workers > 1 and len(structures) > 1:
            with ThreadPoolExecutor(self.workers) as pool:
                results = list(pool.map(self._evaluate, structures))
        else:
            results = [self._evaluate(a) for a in structures]
        if numerics.enabled('raw-energies') or self.legacy is None:
            return results
        legacy = []
        for energy, forces in results:
            if self.legacy == 'parallel':
                if np.any(np.abs(forces) > 100.0):
                    forces = np.clip(forces, -10.0, 10.0)
                if not numerics.enabled('common-snapshots'):
                    forces = forces + np.random.normal(0, 1e-6, forces.shape)
            energy += LEGACY_ENERGY_SHIFT
            if self.legacy == 'outcar':
                energy = float(f"{energy:.8f}")
                forces = np.array([float(f"{v:.6f}") for v in forces.ravel()]).reshape(forces.shape)
            legacy.append((energy, forces))
        return legacy
