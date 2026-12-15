"""The 2-D toy potentials (potentials_toy_models.py) behind the force-backend interface the toy walkers call."""

import numpy as np

import numerics
from potentials_toy_models import pes_models


class ToyModelInterface:
    """A toy potential as the walkers' force backend: scaler_y_value(x) is the energy, first_derivative(x) the force."""

    def __init__(self, potential_name: str, initial_position: np.ndarray):
        self.potential_name = potential_name
        self.pes = pes_models(potential_name)
        if len(initial_position) != 2:
            raise ValueError(f"Toy models expect 2D positions, got {len(initial_position)}D")
        energies = {'Muller-Brown': self.pes.mb_pot, 'Leps': self.pes.leps_pot, 'Leps-HO': self.pes.leps_ho_pot,
                    'Karplus': self.pes.karplus_pot, 'Wolfe-Quapp': self.pes.wq_pot,
                    'three_hole_pot': self.pes.three_hole_pot, 'V1': self.pes.V1, 'V2': self.pes.V2, 'V3': self.pes.V3,
                    'V4': self.pes.V4, 'V5': self.pes.V5, 'V6': self.pes.V6, 'V7': self.pes.V7, 'V8': self.pes.V8}
        gradients = {'Muller-Brown': self.pes.mb_pot_grad, 'Karplus': self.pes.karplus_pot_grad,
                     'three_hole_pot': self.pes.three_hole_pot_grad, 'V5': self.pes.dV5, 'V6': self.pes.dV6,
                     'V8': self.pes.dV8}
        if potential_name not in energies:
            raise ValueError(f"Unknown potential: {potential_name}")
        self.energy_func = energies[potential_name]
        # potentials without an analytic gradient: central differences
        self.grad_func = gradients.get(potential_name, self._finite_diff_grad)

    def scaler_y_value(self, position: np.ndarray) -> float:
        """The energy at position."""
        return self.energy_func(position)

    def first_derivative(self, position: np.ndarray) -> np.ndarray:
        """The force (minus the gradient) at position."""
        return -self.grad_func(position)

    def _finite_diff_grad(self, position: np.ndarray, h: float = 1e-6) -> np.ndarray:
        grad = np.zeros_like(position)
        for i in range(len(position)):
            pos_plus, pos_minus = position.copy(), position.copy()
            pos_plus[i] += h
            pos_minus[i] -= h
            grad[i] = (self.energy_func(pos_plus) - self.energy_func(pos_minus)) / (2 * h)
        return grad


def toy_atomic_info(domain, n_anchors: int = 4) -> dict:
    """atomic_info for the GP models of the 2-D toy walkers (T3, docs/NUMERICAL_NOTES.pdf).
    The toy point is one moving 'atom' at (x, y, 0); fixed anchor atoms around and above the
    domain make the atomic descriptor (inverse distances to the frozen atoms) identify a
    position, as the neighbours do in a crystal.  Without frozen atoms every position looks
    the same to the GP."""
    (x0, x1), (y0, y1) = domain
    size = max(x1 - x0, y1 - y0)
    angles = 2 * np.pi * np.arange(n_anchors) / n_anchors
    anchors = np.column_stack([(x0 + x1) / 2 + size * np.cos(angles), (y0 + y1) / 2 + size * np.sin(angles),
                               np.full(n_anchors, 0.5 * size)])
    return {'conf_fro': anchors, 'atomtype_mov': np.zeros(1, dtype=int), 'atomtype_fro': np.zeros(n_anchors, dtype=int),
            'pairtype': np.zeros((1, 1), dtype=int), 'n_pt': 1, 'moving_indices': [0]}


def gp_atomic_info(domain) -> dict:
    """The toy GPs' atomic_info: toy_atomic_info (T3), or version 1.x's, without frozen atoms, with --legacy."""
    if numerics.enabled('toy-descriptor'):
        return toy_atomic_info(domain)
    return {'n_atoms': 1, 'atom_types': ['X'], 'n_pt': 1, 'pairtype': ['X-X'], 'atomtype_mov': ['X'],
            'atomtype_fro': [], 'conf_fro': np.array([]), 'moving_indices': [0]}


def saddle_index_confirmed(force, x, h: float, step: int, rejected: list) -> bool:
    """T7 (docs/NUMERICAL_NOTES.pdf): an end point that passed a toy walker's tests on the accurate force and on the
    curvature along the dimer is a first-order saddle only if the Hessian there, from central differences of the
    accurate force (step h, 4 calls), has exactly one negative eigenvalue; the curvature along the dimer is negative
    at a maximum too. A rejected end point is appended to rejected (step, position, hessian_eigenvalues), and not
    evaluated again while it is the last one there. Always True without T7."""
    if not numerics.enabled('toy-saddle-index'):
        return True
    if rejected and np.array_equal(rejected[-1]['position'], x):
        return False
    H = np.array([(force(x - h * e) - force(x + h * e)) / (2 * h) for e in np.eye(2)])
    eigenvalues = np.linalg.eigvalsh(0.5 * (H + H.T))
    if int(np.sum(eigenvalues < 0)) == 1:
        return True
    rejected.append({'step': step, 'position': np.array(x, dtype=float), 'hessian_eigenvalues': eigenvalues})
    return False


def saddle_note(rejected: list, n_before: int) -> str:
    """The console note on an end point that saddle_index_confirmed() rejected since rejected had n_before entries."""
    if len(rejected) == n_before:
        return ''
    e = rejected[-1]['hessian_eigenvalues']
    return f"not a first-order saddle (Hessian eigenvalues {e[0]:.3f}, {e[1]:.3f}), the search goes on"
