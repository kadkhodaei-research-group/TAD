"""The dimer saddle-point optimiser (rotation + translation steps).

A dimer is two images a small distance ``dimer_sep`` apart along a unit
direction. Rotating it finds the lowest-curvature direction; translating it
with the force component along that direction inverted climbs towards a saddle
point. Dimer.run() performs one rotation phase and one translation step using
whatever force function it is given: the real forces (pure dimer) or a GP
surrogate (TAD, GP2 dimer). The algorithms follow the atomic GP-dimer reference
implementation of Koistinen, Asgeirsson, Vehtari and Jonsson, J. Chem. Theory
Comput. 16, 499 (2020).
"""
from __future__ import annotations

import logging
import numpy as np
import numpy.typing as npt
from typing import Callable, Optional

import numerics

logger = logging.getLogger(__name__)


def _lbfgs_step(F, deltaR_mem, deltaF_mem):
    """L-BFGS two-loop recursion of the reference code: the step r (taken as -r)
    for the force F (1, D) given the stored position and force differences."""
    m = deltaR_mem.shape[0]
    q = -F[0, :]
    a_mem = np.zeros((m, 1))
    for k in range(m):
        s = deltaR_mem[m - 1 - k, :]
        y = -deltaF_mem[m - 1 - k, :]
        rho = 1 / (np.dot(y, s) + 1e-10)
        a = rho * np.dot(s, q)
        a_mem[m - 1 - k, 0] = a
        q = q - a * y
    if m > 0:
        s = deltaR_mem[m - 1, :]
        y = -deltaF_mem[m - 1, :]
        scaling = np.dot(s, y) / (np.dot(y, y) + 1e-10)
    else:
        scaling = 0.01
    r = scaling * q
    for k in range(1, m + 1):
        s = deltaR_mem[k - 1, :]
        y = -deltaF_mem[k - 1, :]
        rho = 1 / (np.dot(y, s) + 1e-10)
        b = rho * np.dot(y, r)
        r = r + s * (a_mem[k - 1, 0] - b)
    return r


class Dimer:
    """The dimer method of the reference dimer.py behind the walker interface."""

    def __init__(
            self,
            x: npt.NDArray[np.float64],
            force_func: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
            dimer_sep: float = 0.01,
            rotation_method: str = 'lbfgsext',
            translation: str = 'lbfgs',
            opt_type: str = 'double_damped_BFGS',  # For compatibility
            max_dimer_rotations: int = 10,
            T_anglerot: float = 0.01,
            T_anglerot_init: float = 0.0873,
            num_iter_initrot: Optional[int] = None,
            param_trans: Optional[npt.NDArray[np.float64]] = None,
            dimer_stopping_criteria: float = 0.01,
            **kwargs
        ) -> None:
        """
        Args:
            x: Initial position
            force_func: Function returning forces at given position
            dimer_sep: Dimer separation distance
            rotation_method: 'lbfgsext' is implemented; any other name ('mn', 'cg',
                'lbfgs', ...) does one simple rotation step of 0.1 along the
                rotational force
            translation: 'lbfgs' is implemented; any other name ('newton', 'cg',
                'qmvv', ...) takes one simple step of length 0.1 along the
                translational force
            max_dimer_rotations: Maximum rotation iterations per translation
            T_anglerot: Rotation angle convergence threshold
            param_trans: [[convex-region step length, maximum step length]]
            dimer_stopping_criteria: Max-force convergence threshold
            opt_type, T_anglerot_init, num_iter_initrot: stored, not used by Dimer
                (the walkers do the initial rotations)
        """
        self.x = x.copy()
        self.force_func = force_func
        self.dimer_sep = dimer_sep
        self.rotation_method = rotation_method.lower()
        self.translation_method = translation.lower()
        self.opt_type = opt_type
        self.max_dimer_rotations = max_dimer_rotations
        self.T_anglerot = T_anglerot
        self.T_anglerot_init = T_anglerot_init
        self.dimer_stopping_criteria = dimer_stopping_criteria
        self.param_trans = np.array([[0.1, 0.1]]) if param_trans is None else param_trans
        self.D = x.size  # Dimension
        self.num_iter_initrot = self.D if num_iter_initrot is None else num_iter_initrot
        self.orient = None
        self.initial_rotations_done = False

        # Rotation / translation memories as in the reference (also checkpointed)
        self.rotinfo = {
            'F_rot_old': np.zeros((1, self.D)),
            'F_modrot_old': np.zeros((1, self.D)),
            'orient_rot_oldplane': np.zeros((1, self.D)),
            'cgiter_rot': 0,
            'num_cgiter_rot': self.D,
            'deltaR_mem': self._empty(),
            'deltaF_mem': self._empty(),
            'num_lbfgsiter_rot': self.D,
            'G1': self._empty()
        }

        def potential_wrapper(R):
            """(dummy energy, gradient), the reference potential-function interface."""
            forces = self.force_func(R.ravel())
            return np.array([[-1.0]]), -forces.reshape(1, -1)

        self.transinfo = {
            'potential': potential_wrapper,
            'F_trans_old': np.zeros((1, self.D)),
            'F_modtrans_old': np.zeros((1, self.D)),
            'V_old': np.zeros((1, self.D)),
            'zeroV': 1,
            'cgiter_trans': 0,
            'num_cgiter_trans': self.D,
            'deltaR_mem': self._empty(),
            'deltaF_mem': self._empty(),
            'num_lbfgsiter_trans': self.D
        }
        self.E_R_acc = np.ndarray(shape=(0,))
        self.maxF_R_acc = np.ndarray(shape=(0,))

    def _empty(self) -> npt.NDArray[np.float64]:
        """An empty (0, D) memory array."""
        return np.ndarray(shape=(0, self.D))

    def initialize_direction(self) -> npt.NDArray[np.float64]:
        """Initialize dimer orientation using a random direction."""
        if self.orient is None:
            orient = np.random.normal(size=(1, self.D))
            self.orient = orient / np.linalg.norm(orient)
        return self.orient

    def set_initial_direction(self, direction: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Set the initial dimer direction explicitly."""
        direction = direction.reshape(1, -1)
        if not np.isclose(np.linalg.norm(direction), 1.0):
            direction = direction / np.linalg.norm(direction)
        self.orient = direction
        return direction

    def force_rot(self, G01: npt.NDArray[np.float64], orient: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Rotational force from the gradients G01 at the centre and image 1."""
        F1 = -G01[1, :][np.newaxis]
        F2 = -2 * G01[0, :][np.newaxis] + G01[1, :][np.newaxis]
        F1_rot = F1 - np.dot(F1[0, :], orient[0, :]) * orient
        F2_rot = F2 - np.dot(F2[0, :], orient[0, :]) * orient
        return (F1_rot - F2_rot) / self.dimer_sep

    def rotate_dimer(self, R, orient, G01, F_rot, potential, T_anglerot):
        """One rotation along F_rot: a trial rotation by dtheta, then the optimal
        angle from the fitted rotational force. Returns (orient_new, Curv, rotated)."""
        F_0 = np.sqrt(np.sum(np.square(F_rot)))
        C_0 = np.dot(-G01[0, :] + G01[1, :], orient[0, :]) / self.dimer_sep
        dtheta = 0.5 * np.arctan(0.5 * F_0 / (np.abs(C_0) + 1e-10))
        if dtheta < T_anglerot:
            return orient.copy(), C_0, False

        orient_rot = F_rot / F_0
        orient_dtheta = np.cos(dtheta) * orient + np.sin(dtheta) * orient_rot
        orient_rot_dtheta = -np.sin(dtheta) * orient + np.cos(dtheta) * orient_rot
        _, G1_dtheta = potential(R + self.dimer_sep * orient_dtheta)
        F_rot_dtheta = self.force_rot(np.vstack((G01[0, :], G1_dtheta[0, :])), orient_dtheta)
        F_dtheta = np.dot(F_rot_dtheta[0, :], orient_rot_dtheta[0, :])

        a1 = (F_dtheta - F_0 * np.cos(2 * dtheta)) / (2 * np.sin(2 * dtheta))
        b1 = -0.5 * F_0
        angle_rot = 0.5 * np.arctan(b1 / (a1 + 1e-10))
        if angle_rot < 0:
            angle_rot = np.pi / 2 + angle_rot
        orient_new = np.cos(angle_rot) * orient + np.sin(angle_rot) * orient_rot
        orient_new = orient_new / np.sqrt(np.sum(np.square(orient_new)))
        Curv = C_0 + a1 * (np.cos(2 * angle_rot) - 1) + b1 * np.sin(2 * angle_rot)
        return orient_new, Curv, True

    def rot_iter_lbfgsext(self, R, orient, G01, potential, T_anglerot):
        """L-BFGS rotation with extrapolation. Returns (orient_new, Curv, rotated)."""
        deltaR_mem = self.rotinfo['deltaR_mem']
        deltaF_mem = self.rotinfo['deltaF_mem']
        m = deltaR_mem.shape[0]
        F_rot = self.force_rot(G01, orient)
        if m > 0:
            deltaF_mem = np.vstack((deltaF_mem, F_rot - self.rotinfo['F_rot_old']))

        r = _lbfgs_step(F_rot, deltaR_mem, deltaF_mem)
        orient_rot = r[np.newaxis] - np.dot(orient[0, :], r) * orient
        orient_rot = orient_rot / (np.sqrt(np.sum(np.square(orient_rot))) + 1e-10)
        F_rot_oriented = np.dot(F_rot[0, :], orient_rot[0, :]) * orient_rot

        orient_new, Curv, rotated = self.rotate_dimer(
            R, orient, G01, F_rot_oriented, potential, T_anglerot)
        if not rotated:
            F_rot, deltaR_mem, deltaF_mem = np.zeros((1, self.D)), self._empty(), self._empty()
        else:
            deltaR_mem = np.vstack((deltaR_mem, orient_new - orient))
            if m >= self.rotinfo['num_lbfgsiter_rot']:
                deltaR_mem = np.delete(deltaR_mem, 0, 0)
                deltaF_mem = np.delete(deltaF_mem, 0, 0)
        self.rotinfo['F_rot_old'] = F_rot.copy()
        self.rotinfo['deltaR_mem'] = deltaR_mem.copy()
        self.rotinfo['deltaF_mem'] = deltaF_mem.copy()
        return orient_new, Curv, rotated

    def _reset_trans_memory(self):
        self.transinfo['F_trans_old'] = np.zeros((1, self.D))
        self.transinfo['deltaR_mem'] = self._empty()
        self.transinfo['deltaF_mem'] = self._empty()

    def trans_iter_lbfgs(self, R, orient, F_R, Curv, param_trans):
        """L-BFGS translation. Returns (R_new, step)."""
        steplength_convex, max_steplength = param_trans[0, 0], param_trans[0, 1]
        if Curv < 0:
            # Negative curvature: invert the force component along the dimer
            deltaR_mem = self.transinfo['deltaR_mem']
            deltaF_mem = self.transinfo['deltaF_mem']
            m = deltaR_mem.shape[0]
            F_trans = F_R - 2 * np.dot(F_R[0, :], orient[0, :]) * orient
            if m > 0:
                deltaF_mem = np.vstack((deltaF_mem, F_trans - self.transinfo['F_trans_old']))

            r = _lbfgs_step(F_trans, deltaR_mem, deltaF_mem)
            steplength = np.sqrt(np.sum(np.square(r)))
            if steplength > max_steplength:
                r = max_steplength / steplength * r
                self._reset_trans_memory()
            else:
                deltaR_mem = np.vstack((deltaR_mem, -r[np.newaxis]))
                if m >= self.transinfo['num_lbfgsiter_trans']:
                    deltaR_mem = np.delete(deltaR_mem, 0, 0)
                    deltaF_mem = np.delete(deltaF_mem, 0, 0)
                self.transinfo['F_trans_old'] = F_trans.copy()
                self.transinfo['deltaR_mem'] = deltaR_mem.copy()
                self.transinfo['deltaF_mem'] = deltaF_mem.copy()
            step = -r[np.newaxis]
        else:
            # Positive curvature: climb uphill along the dimer direction
            orient_search = orient[0, :]
            if numerics.enabled('convex-step'):
                # X1 (docs/NUMERICAL_NOTES.pdf): uphill is against the force
                # component along the dimer, -sign(F.o) o; legacy always took +o.
                if np.dot(F_R[0, :], orient_search) > 0:
                    orient_search = -orient_search
            step = steplength_convex * orient_search[np.newaxis]
            self._reset_trans_memory()
        return R + step, step

    def _image1_gradient(self, R):
        """Gradient at image 1, R + dimer_sep * orient."""
        return -self.force_func((R + self.dimer_sep * self.orient).ravel()).reshape(1, -1)

    def run(self) -> npt.NDArray[np.float64]:
        """Execute one complete dimer step (rotation + translation).

        Moves self.x to the new position AND returns the step vector; a caller
        that adds the returned step to self.x applies it twice (NUMERICAL_NOTES S1).
        """
        self.initialize_direction()
        R = self.x.reshape(1, -1)
        Fl = self.force_func(self.x)
        G_R = -Fl.reshape(1, -1)  # Convert forces to gradients

        self.E_R_acc = np.hstack((self.E_R_acc, -1.0))  # Dummy energy
        maxF_R = np.max(np.abs(Fl))
        self.maxF_R_acc = np.hstack((self.maxF_R_acc, maxF_R))
        if maxF_R < self.dimer_stopping_criteria:
            logger.info(f"Converged with max force: {maxF_R:.6f}")
            return np.zeros_like(self.x)

        # Rotation phase
        G1 = self._image1_gradient(R)
        Curv = None
        for _ in range(self.max_dimer_rotations):
            orient_old = self.orient.copy()
            G01 = np.vstack((G_R, G1))
            if self.rotation_method == 'lbfgsext':
                orient_new, Curv, rotated = self.rot_iter_lbfgsext(
                    R, self.orient, G01, self.transinfo['potential'], self.T_anglerot)
            else:
                # Simple rotation: one step of 0.1 along the rotational force
                F_rot = self.force_rot(G01, self.orient)
                if np.linalg.norm(F_rot) < 0.1:
                    orient_new = self.orient.copy()
                else:
                    orient_new = self.orient + 0.1 * F_rot / np.linalg.norm(F_rot)
                    orient_new = orient_new / np.linalg.norm(orient_new)
                Curv = np.dot((-G_R[0, :] + G1[0, :]), orient_new[0, :]) / self.dimer_sep
                rotated = False
            self.orient = orient_new

            angle_change = np.arccos(np.clip(np.dot(orient_old[0, :], orient_new[0, :]), -1, 1))
            if not rotated or angle_change < self.T_anglerot:
                break
            G1 = self._image1_gradient(R)

        # Reset rotation memory after rotation phase (following reference)
        self.rotinfo['deltaR_mem'] = self._empty()
        self.rotinfo['deltaF_mem'] = self._empty()
        if Curv is None:
            Curv = np.dot((-G_R[0, :] + G1[0, :]), self.orient[0, :]) / self.dimer_sep
        self.Curv = Curv

        # Translation phase
        F_R = -G_R
        if self.translation_method == 'lbfgs':
            R_new, step = self.trans_iter_lbfgs(R, self.orient, F_R, Curv, self.param_trans)
        else:
            # Simple translation: a step of 0.1 along the translational force
            if Curv < 0:
                # Negative curvature: invert component along dimer
                F_trans = F_R - 2 * np.dot(F_R[0, :], self.orient[0, :]) * self.orient
            elif numerics.enabled('convex-step') and np.dot(F_R[0, :], self.orient[0, :]) > 0:
                # X1 (docs/NUMERICAL_NOTES.pdf): uphill along the dimer is -sign(F.o) o
                F_trans = -self.orient
            else:
                # Positive curvature: move uphill along the dimer direction
                F_trans = self.orient
            norm = np.linalg.norm(F_trans)
            step = 0.1 * F_trans / norm if norm > 1e-10 else np.zeros_like(F_trans)
            R_new = R + step

        self.x = R_new.ravel()
        # Force at the new position: unused, but evaluated so the number of force
        # evaluations per step stays what it was.
        self.transinfo['potential'](R_new)
        return step.ravel()

    def continue_run(self, next_x: npt.NDArray[np.float64]) -> bool:
        """Check if dimer should continue based on force convergence."""
        force = self.force_func(next_x)
        return np.linalg.norm(force) >= self.dimer_stopping_criteria
