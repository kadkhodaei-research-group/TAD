"""VASPInterface: the force/energy backend as the walkers see it.

Energies and forces of a position come either from an in-process Backend (ase_calculator: EAM and KIM
potentials, any ASE calculator, GAOP2 through LAMMPS; nothing touches the disk) or, for VASP, from a run
directory that vasp_manager.VASPManager prepares and an executor runs. For GP1 it queues thermal
snapshots and evaluates them as one batch. It also builds the moving/frozen atom bookkeeping
(atomic_structure) that the GP kernels need.
"""
from typing import List, Dict, Optional, Tuple
import os
import logging
import numpy as np
from ase import Atoms
import numerics
from atomic_structure import AtomicStructure
from pymatgen.io.vasp import Poscar

logger = logging.getLogger(__name__)

# A VASP thermal batch fails when fewer than this fraction of its snapshots succeeded AND fewer than
# MIN_SUCCESSFUL_SNAPSHOTS succeeded (the VASP executors drop failed snapshots before this check).
MIN_SUCCESS_FRACTION = 0.9
MIN_SUCCESSFUL_SNAPSHOTS = 10


class VASPInterface:
    """What the walkers call: energy and forces of a position, snapshot queueing and harvesting."""

    def __init__(self, poscar_file: str, activation_radius: float = np.inf, moving_indices: Optional[List[int]] = None,
                 vasp_manager=None, backend=None):
        """activation_radius: frozen atoms within it become active (inf: all); moving_indices: atoms
        allowed to move (default [0]), the others are frozen; exactly one of backend (ase_calculator.Backend)
        and vasp_manager (VASPManager)."""
        if (backend is None) == (vasp_manager is None):
            raise ValueError("give either a Backend or a VASPManager")
        self.backend, self.vasp_manager = backend, vasp_manager
        if not os.path.exists(poscar_file):
            raise FileNotFoundError(f"POSCAR file {poscar_file} not found")
        structure = Poscar.from_file(poscar_file, check_for_potcar=False).structure
        self.n_atoms = len(structure)
        self.moving_indices = moving_indices if moving_indices is not None else [0]
        self.template = Atoms(symbols=[site.specie.symbol for site in structure], positions=structure.cart_coords,
                              cell=structure.lattice.matrix, pbc=True)

        # Species as 0-based indices into the sorted atomic numbers
        all_coords = structure.cart_coords
        numbers = np.array([site.specie.number for site in structure])
        types = np.unique(numbers, return_inverse=True)[1].astype(np.int64)
        self.atomic_structure = AtomicStructure(
            moving_atoms=all_coords[self.moving_indices],
            frozen_atoms=np.delete(all_coords, self.moving_indices, axis=0),
            moving_types=types[self.moving_indices],
            frozen_types=np.delete(types, self.moving_indices),
            activation_radius=activation_radius,
            moving_indices=self.moving_indices
        )
        self.pending: List[np.ndarray] = []   # snapshots queued for the next batch
        self._last = None   # (position, energy, forces) of the last single evaluation (P3)
        self.calls = 0   # calculator calls so far: single evaluations (P3's cache hits excluded) and every snapshot of a batch

    def get_atomic_info(self) -> Dict:
        """Get current atomic structure information for GP kernel."""
        return self.atomic_structure.get_structure_info()

    def _atoms(self, position: np.ndarray) -> Atoms:
        atoms = self.template.copy()
        atoms.set_positions(np.asarray(position, float).reshape(-1, 3))
        return atoms

    def _evaluate(self, position: np.ndarray, is_thermal: bool) -> Tuple[float, np.ndarray]:
        """(energy, flat forces) of one position; the last one is reused when asked again (P3,
        docs/NUMERICAL_NOTES.pdf: one calculation gives both; legacy ran it twice)."""
        if self._last is not None and numerics.enabled('reuse-calculation') and np.array_equal(self._last[0], position):
            return self._last[1], self._last[2]
        self.calls += 1
        if self.backend is not None:
            energy, forces = self.backend.evaluate([self._atoms(position)])[0]
        else:
            run_dir = self.vasp_manager.setup_and_run_vasp(positions=position, run_type='thermal' if is_thermal else 'main')
            run = self.vasp_manager.wait_for_completion(run_dir)
            if hasattr(run, 'energy'):
                energy, forces = run.energy, run.forces
            elif numerics.enabled('no-fabricated-data'):   # S7: a result without an energy stops the run
                raise RuntimeError(f"no energy in the calculator output of {run_dir}")
            else:                                          # legacy went on with a constant energy and no forces
                logger.error(f"no energy in the calculator output of {run_dir}: using -123.456789 eV (legacy)")
                energy, forces = -123.456789, np.zeros(len(position))
        self._last = (np.array(position, copy=True), energy, np.asarray(forces, float).ravel())
        return self._last[1], self._last[2]

    def scaler_y_value(self, position: np.ndarray, is_thermal: bool = False) -> float:
        """Energy at a position."""
        self.atomic_structure.update_active_atoms(position.reshape(-1, 3))
        return self._evaluate(position, is_thermal)[0]

    def first_derivative(self, position: np.ndarray, is_thermal: bool = False) -> np.ndarray:
        """Forces (F = -dE/dx, as the calculators return them; not gradients) at a position."""
        return self._evaluate(position, is_thermal)[1]

    def enqueue_snapshot(self, position: np.ndarray) -> None:
        """Queue a thermal snapshot for the next batch."""
        if self.backend is not None:
            self.pending.append(np.array(position, copy=True))
        else:
            self.vasp_manager.setup_and_run_vasp(positions=position, run_type='thermal')

    def harvest_pending_snapshots(self) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate the queued batch; return the raw energies and the full-system forces, shape
        (N_snap, 3*N_atoms), of the successful snapshots (a VASP batch may lose some)."""
        if self.backend is not None:
            results = self.backend.evaluate([self._atoms(p) for p in self.pending])
            self.pending, self.calls = [], self.calls + len(results)
            return np.array([e for e, _ in results]), np.array([f.ravel() for _, f in results]).reshape(len(results), -1)
        self.vasp_manager.submit_pending_thermal_batch()
        runs = self.vasp_manager.wait_for_current_thermal_batch()
        self.calls += len(runs)
        if not runs:
            return np.array([]), np.array([[]])
        energies, forces = [], []
        for r in runs:
            if getattr(r, 'has_error', False):
                continue
            energies.append(r.energy)
            forces.append(np.asarray(r.forces, float).reshape(-1))
        if len(energies) < len(runs) * MIN_SUCCESS_FRACTION and len(energies) < MIN_SUCCESSFUL_SNAPSHOTS:
            raise RuntimeError(f"Too many failed calculations: only {len(energies)} out of {len(runs)} succeeded")
        return np.asarray(energies), np.vstack(forces)
