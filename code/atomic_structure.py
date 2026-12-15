"""Bookkeeping of moving and frozen atoms for the atomic GP kernels.

AtomicStructure keeps the coordinates and species of the atoms the dimer may
move and of the frozen environment, the pair-type table the kernels need, and
the inter-atomic distance checks used as stopping criteria. It is built by
vasp_interface.VASPInterface; get_structure_info() is what the GP models
receive as ``atomic_info``. calculate_atomic_distance_measure() is the
inverse-distance metric used by the GP code.
"""
import logging
from typing import Dict, List, Tuple, Optional
import numpy.typing as npt
import numpy as np

import numerics

logger = logging.getLogger(__name__)

class AtomicStructure:
    """Moving atoms, frozen atoms (split into active/inactive by activation_radius) and pair types."""
    def __init__(
            self,
            moving_atoms: npt.NDArray[np.float64],  # Shape: (N_mov, 3)
            frozen_atoms: npt.NDArray[np.float64],  # Shape: (N_fro, 3)
            moving_types: npt.NDArray[np.int64],    # Shape: (N_mov,), 0-based
            frozen_types: npt.NDArray[np.int64],    # Shape: (N_fro,)
            activation_radius: float = np.inf,
            moving_indices: Optional[List[int]] = None
        ):
        """Frozen atoms within activation_radius of a moving atom become active (part of the kernel)."""
        self.moving_atoms = moving_atoms
        self.all_frozen_atoms = frozen_atoms
        self.moving_types = moving_types
        self.all_frozen_types = frozen_types
        self.activation_radius = activation_radius
        self.moving_indices = moving_indices if moving_indices is not None else list(range(len(moving_atoms)))

        self.active_frozen_atoms = np.empty((0, 3))
        self.active_frozen_types = np.empty(0, dtype=np.int64)
        self.inactive_frozen_atoms = frozen_atoms.copy()
        self.inactive_frozen_types = frozen_types.copy()

        self.n_atomtypes = max(max(moving_types), max(frozen_types, default=0)) + 1
        self.setup_pair_types()
        self.update_active_atoms(moving_atoms)

    def _add_pair_type(self, type_i, type_j) -> None:
        """Give the (symmetric) pair type_i-type_j the next index if it has none yet."""
        if self.pair_types[type_i, type_j] == -1:
            self.pair_types[type_i, type_j] = self.pair_types[type_j, type_i] = self.n_pair_types
            self.n_pair_types += 1

    def setup_pair_types(self) -> None:
        """Initialize the pair type matrix with the moving-moving pairs."""
        self.pair_types = np.full((self.n_atomtypes, self.n_atomtypes), -1, dtype=np.int64)
        self.n_pair_types = 0
        for i, type_i in enumerate(self.moving_types):
            for type_j in self.moving_types[i + 1:]:
                self._add_pair_type(type_i, type_j)

    def update_active_atoms(self, positions: npt.NDArray[np.float64]) -> int:
        """Activate inactive frozen atoms within activation_radius of positions (N_mov, 3);
        returns the number newly activated."""
        if not (self.activation_radius < np.inf and len(self.inactive_frozen_atoms) > 0):
            return 0
        to_activate = []
        for pos in positions:
            distances = np.linalg.norm(self.inactive_frozen_atoms - pos, axis=1)
            to_activate.extend(np.where(distances <= self.activation_radius)[0])
        to_activate = list(set(to_activate))  # Remove duplicates
        if not to_activate:
            return 0

        new_active_atoms = self.inactive_frozen_atoms[to_activate]
        new_active_types = self.inactive_frozen_types[to_activate]
        self.active_frozen_atoms = np.vstack((self.active_frozen_atoms, new_active_atoms)) \
            if len(self.active_frozen_atoms) > 0 else new_active_atoms
        self.active_frozen_types = np.concatenate((self.active_frozen_types, new_active_types)) \
            if len(self.active_frozen_types) > 0 else new_active_types
        self.inactive_frozen_atoms = np.delete(self.inactive_frozen_atoms, to_activate, axis=0)
        self.inactive_frozen_types = np.delete(self.inactive_frozen_types, to_activate)
        self._update_pair_types(new_active_types)
        return len(to_activate)

    def _update_pair_types(self, new_atom_types: npt.NDArray[np.int64]) -> None:
        """Add the moving-frozen pair types of newly active atoms."""
        for moving_type in self.moving_types:
            for frozen_type in new_atom_types:
                self._add_pair_type(moving_type, frozen_type)

    def get_structure_info(self) -> Dict:
        """The ``atomic_info`` dictionary the GP kernels use."""
        return {
            'conf_fro': self.active_frozen_atoms,
            'atomtype_mov': self.moving_types,
            'atomtype_fro': self.active_frozen_types,
            'pairtype': self.pair_types,
            'n_pt': self.n_pair_types,
            'moving_indices': self.moving_indices
        }

    def check_interatomic_distances(self, x_new: npt.NDArray[np.float64],
                                   observed_positions: npt.NDArray[np.float64],
                                   ratio_at_limit: float = 2.0/3.0) -> bool:
        """True (reject x_new) if, for every observed configuration, some inter-atomic
        distance ratio new/observed lies outside (ratio_at_limit, 1/ratio_at_limit)."""
        moving_only = observed_positions.shape[1] == len(self.moving_indices) * 3
        if moving_only and numerics.enabled('distance-check'):
            # A1 (docs/NUMERICAL_NOTES.pdf): when every atom moves, a full 3N array has
            # the moving-only length too; it is moving-only only if frozen atoms exist.
            n_total = len(self.moving_indices) + len(self.all_frozen_atoms)
            moving_only = observed_positions.shape[1] != 3 * n_total
        if moving_only:
            logger.warning("Warning: Distance checking with moving-atom-only positions")
            return False  # Skip check

        for obs_pos in observed_positions:
            distances_new = self.calculate_all_interatomic_distances(x_new)
            distances_obs = self.calculate_all_interatomic_distances(obs_pos)
            with np.errstate(divide='ignore', invalid='ignore'):
                ratios = distances_new / distances_obs
                if np.all((ratios > ratio_at_limit) & (ratios < 1.0/ratio_at_limit)):
                    return False  # Found acceptable configuration
        return True

    def calculate_all_interatomic_distances(self, positions: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Moving-moving and moving-active-frozen distances for flattened full-system positions."""
        mov = positions.reshape(-1, 3)[self.moving_indices]
        distances = [np.linalg.norm(mov[i] - mov[j]) for i in range(len(mov)) for j in range(i + 1, len(mov))]
        distances += [np.linalg.norm(p - f) for p in mov for f in self.active_frozen_atoms]
        return np.array(distances)

    def update_activated_atoms_wrapper(self, x_next: npt.NDArray[np.float64],
                                     verbose: bool = False) -> int:
        """update_active_atoms() for flattened full-system positions, with optional printout."""
        n_activated = self.update_active_atoms(x_next.reshape(-1, 3)[self.moving_indices])
        if n_activated > 0 and verbose:
            pass
        return n_activated


def calculate_interatomic_distances(
        positions: npt.NDArray[np.float64],
        conf_info: Dict
    ) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Distances, inverse distances (0 for coincident atoms) and pair types of the
    moving-moving (i < j) and moving-frozen pairs whose pair type is active."""
    conf_fro = conf_info['conf_fro']
    atomtype_mov = conf_info['atomtype_mov']
    atomtype_fro = conf_info['atomtype_fro']
    pairtype = conf_info['pairtype']
    N_mov = len(atomtype_mov)
    positions = positions.reshape(-1, 3)

    pairs = [(positions[i], atomtype_mov[i], positions[j], atomtype_mov[j])
             for i in range(N_mov - 1) for j in range(i + 1, N_mov)]
    pairs += [(positions[i], atomtype_mov[i], conf_fro[j], atomtype_fro[j])
              for i in range(N_mov) for j in range(len(atomtype_fro))]

    distances, inv_distances, pair_types = [], [], []
    for pos_i, type_i, pos_j, type_j in pairs:
        pt = pairtype[type_i, type_j]
        if pt >= 0:  # Only store active pair types
            dist = np.linalg.norm(pos_i - pos_j)
            distances.append(dist)
            inv_distances.append(1.0 / dist if dist > 1e-10 else 0.0)
            pair_types.append(pt)
    return np.array(distances), np.array(inv_distances), np.array(pair_types)

def calculate_atomic_distance_measure(
        pos1: npt.NDArray[np.float64],
        pos2: npt.NDArray[np.float64],
        conf_info: Dict,
        lengthscales: npt.NDArray[np.float64]
    ) -> float:
    """dist(C,C') = sqrt(SUM_ij{[(1/r_ij-1/r_ij')/l_ij]^2}), l_ij the lengthscale of the pair type."""
    _, inv1, types1 = calculate_interatomic_distances(pos1, conf_info)
    _, inv2, types2 = calculate_interatomic_distances(pos2, conf_info)
    if not np.array_equal(types1, types2):
        raise ValueError("Configurations have different atomic structure!")
    return np.sqrt(np.sum(((inv1 - inv2) / lengthscales[types1]) ** 2))
