"""Methods shared by the dimer walkers.

DimerWalkerMixin: GP-assisted dimer walkers. FullSystemWalkerMixin: the walkers
that move every atom without a GP (WalkerPureDimer, WalkerMinimizer).

`WalkerDualGPImproved` (walker_tad.py) uses DimerWalkerMixin; WalkerGP2NEB reuses
`_extract_hyperparameters`. They live here once so a fix is made in one place.
The mixin expects the host class to provide the
attributes the methods use (self.R, self.orient, self.dimer, self.gp2, self.gp1,
self.moving_indices, ...). The numerical corrections S5, I1 and R1
(docs/NUMERICAL_NOTES.pdf) act here; --legacy restores the version 1.x results.
"""
from __future__ import annotations

import logging
from typing import Dict

import numpy as np
import numpy.typing as npt

from dimer import Dimer
import numerics
from output_manager import archive

logger = logging.getLogger(__name__)


class DimerWalkerMixin:
    """Dimer set-up, GP-surface force function, initial rotations/translation and
    stopping checks shared by the GP dimer walkers."""

    @property
    def _correction_active(self):
        """Active numerical corrections: the walker's own set if it has one
        (WalkerDualGPImproved), else the process-wide set from numerics.py."""
        own = getattr(self, 'numerical_fixes', None)
        return numerics.active() if own is None else own

    def _init_dimer(self):
        """Initialize dimer with current position and orientation."""
        self.dimer = Dimer(
            x=self.initial_position,
            force_func=self._force_func_accurate,  # Start with accurate forces
            dimer_sep=self.dimer_sep,
            rotation_method=self.rotation,
            translation=self.translation,
            opt_type="pure_dimer",
            max_dimer_rotations=self.max_dimer_rotations,
            T_anglerot=self.T_anglerot,
            T_anglerot_init=self.T_anglerot_init,
            num_iter_initrot=self.num_init_rotations,
            param_trans=np.array([[self.step_size, self.max_step_size]]),
            dimer_stopping_criteria=self.dimer_stopping_criteria
        )
        self.R = self.initial_position.copy()  # Current dimer center
        self.orient = None  # Will be set during initialization

        # For tracking converged positions
        self.R_latest_conv = None
        self.orient_latest_conv = None
        self.orient_initial = None  # R3: orientation after the initial rotations

    def set_initial_orientation(self, orient: npt.NDArray[np.float64]):
        """Set the initial dimer orientation (normalized, stored as a (1, D) row)."""
        self.orient = (orient / np.linalg.norm(orient)).reshape(1, -1)
        if getattr(self, 'dimer', None) is not None:
            self.dimer.orient = self.orient.copy()

    def _force_func_gp(self, position: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """GP2 forces on all atoms (zero on frozen atoms) at one position (1D) or
        at each row of a 2D array."""
        if self.gp2 is None or not self.gp2_trained:
            return np.zeros_like(position)
        if position.ndim > 1:
            return np.array([self._force_func_gp(pos) for pos in position])

        pos_moving = position.reshape(-1, 3)[self.moving_indices].flatten()
        _, pred_forces_moving, _, _ = self.gp2.predict(pos_moving.reshape(1, -1))
        full_forces = np.zeros_like(position)
        for i, idx in enumerate(self.moving_indices):
            full_forces[3*idx:3*(idx+1)] = pred_forces_moving[0, 3*i:3*(i+1)]
        return full_forces

    def _calculate_rotation_force(self, G_R: npt.NDArray, G1: npt.NDArray, orient: npt.NDArray) -> npt.NDArray:
        """Rotation force for the dimer from the forces at the centre and image 1."""
        orient = orient.ravel()
        # Forces perpendicular to the dimer orientation
        F1_perp = G1 - np.dot(G1, orient) * orient
        F_R_perp = G_R - np.dot(G_R, orient) * orient
        # Dimer.force_rot uses 2 * (F1_perp - F_R_perp) / dimer_sep; without that
        # factor the callers' angle estimate is about 2/dimer_sep too small
        # (R1 in docs/NUMERICAL_NOTES.pdf; --legacy rotation-angle-scale).
        if 'rotation-angle-scale' in self._correction_active:
            return 2.0 * (F1_perp - F_R_perp) / self.dimer_sep
        return F1_perp - F_R_perp

    def _rotation_angle(self, G_R, G1):
        """Estimated angle 0.5 atan(|F_rot| / 2|C|) between the dimer and the
        lowest-curvature mode, from the forces at the centre and image 1."""
        orient = self.orient.ravel()
        F_0 = np.linalg.norm(self._calculate_rotation_force(G_R, G1, orient))
        C_0 = np.dot(-G_R + G1, orient) / self.dimer_sep
        return 0.5 * np.arctan(0.5 * F_0 / np.abs(C_0)) if C_0 != 0 else 0

    def _rotation_centre_force(self):
        """Centre force of the rotation tests. Historically G_all[-2]; after the
        first rotation that row is the previous image 1, not the centre (S5)."""
        if 'rotation-centre' in self._correction_active:
            return self._centre_force()
        return self.G_all[-2]

    def _centre_force(self):
        """Force of the most recent accurate observation at the dimer centre self.R."""
        matches = np.where(np.all(np.isclose(self.R_all, self.R.ravel()), axis=1))[0]
        return self.G_all[matches[-1]] if len(matches) else self.G_all[-2]

    def _observe_image1(self):
        """Accurate evaluation at image 1, R + dimer_sep * orient, kept as an observation."""
        R1 = self.R + self.dimer_sep * self.orient.ravel()
        E1, G1 = self._evaluate_position(R1)
        self._add_observation(R1, E1, G1)

    # WalkerGP2Dimer sets this to True: when the start point is evaluated inside
    # _perform_initial_rotations it then also appends the moving-atom max force.
    RECORD_MOVING_FORCE_AT_ROTATION_START = False

    def _perform_initial_rotations(self):
        """Perform initial rotations following atomic GP-dimer algorithm."""
        if self.num_init_rotations <= 0:
            return

        # Evaluate initial position if not done
        if len(self.R_all) == 0:
            E_R, G_R = self._evaluate_position(self.R)
            self._add_observation(self.R, E_R, G_R)
            self.E_R_acc.append(E_R)
            self.maxF_R_acc.append(np.max(np.abs(G_R)))
            if self.RECORD_MOVING_FORCE_AT_ROTATION_START:
                G_R_moving = G_R.reshape(-1, 3)[self.moving_indices]
                self.maxF_R_acc.append(np.max(np.abs(G_R_moving)))

        # Initial orientation along the force on the atom with the largest force
        if self.orient is None or self.dimer.orient is None:
            G_R = self.G_all[-1]
            forces_3d = G_R.reshape(-1, 3)
            force_mags = np.linalg.norm(forces_3d, axis=1)
            if 'start-orientation' in self._correction_active:
                # O1 (docs/NUMERICAL_NOTES.pdf): the largest force among the moving atoms;
                # along a frozen atom image 1 coincides with the centre in the GP inputs
                max_force_atom = self.moving_indices[int(np.argmax(force_mags[self.moving_indices]))]
            else:
                max_force_atom = np.argmax(force_mags)

            initial_orient = np.zeros(len(G_R))
            initial_orient[3*max_force_atom:3*max_force_atom+3] = forces_3d[max_force_atom]
            initial_orient = initial_orient / np.linalg.norm(initial_orient)
            self.orient = initial_orient.reshape(1, -1)
            self.dimer.orient = self.orient.copy()

        self._observe_image1()
        if self.initrot_nogp:
            self._perform_rotations_without_gp()
        else:
            self._perform_rotations_with_gp()
        self.obs_initrot = self.obs_total

    def _perform_initial_translation(self):
        """Perform initial translation step without GP."""
        # Force at image 1 (the G_* arrays hold forces, -dE/dx, despite the name)
        if len(self.R_all) < 2:
            self._observe_image1()

        # Forces (not gradients) at image 1 and, historically, G_all[-2] as the
        # centre force; that row is the centre only if no rotation round has added
        # a new image 1 since (same mechanism as S5).
        fixed = 'inittrans-sign' in self._correction_active
        G_R = self._centre_force() if fixed else self.G_all[-2]
        G1 = self.G_all[-1]

        # Minus the curvature along orient (only |Curv| is used below)
        Curv = np.dot(-G_R + G1, self.orient.ravel()) / self.dimer_sep

        # Translation force. Written for gradients; with forces this is MINUS the
        # dimer modified force F - 2(F.o)o, so the step moves away from the saddle
        # (I1 in docs/NUMERICAL_NOTES.pdf; the correction inittrans-sign uses +F_mod built
        # from the true centre force).
        F_trans = -G_R + 2 * np.dot(G_R, self.orient.ravel()) * self.orient.ravel()
        if fixed:
            F_trans = -F_trans

        # Take test step
        if Curv != 0:
            self.R = self.R + 0.5 * F_trans / np.abs(Curv)
        else:
            self.R = self.R + self.step_size * F_trans / np.linalg.norm(F_trans)

        E_R, G_R = self._evaluate_position(self.R)
        self._add_observation(self.R, E_R, G_R)
        self.E_R_acc.append(E_R)
        self.maxF_R_acc.append(np.max(np.abs(G_R)))

    def _perform_rotations_with_gp(self):
        """Perform initial rotations with GP acceleration."""
        for bigiter_initrot in range(self.num_init_rotations + 1):
            # Check convergence on accurate surface
            if len(self.G_all) >= 2:
                if self._rotation_angle(self._rotation_centre_force(), self.G_all[-1]) < self.T_anglerot_init:
                    break
            if bigiter_initrot == self.num_init_rotations:
                break
            self._train_gp2()

            # Rotate on the GP surface
            self.dimer.force_func = self._force_func_gp
            T_anglerot_init_gp = min(0.01, self.T_anglerot_init / 10.0)
            for inner_iter in range(self.max_inner_iterations):
                R1 = self.R + self.dimer_sep * self.orient.ravel()
                if self._rotation_angle(self._force_func_gp(self.R), self._force_func_gp(R1)) < T_anglerot_init_gp:
                    break

                # One Dimer.run() on the GP surface; only the new orientation is kept
                # (its translation step is discarded: dimer.x is reset every pass)
                self.dimer.x = self.R.copy()
                self.dimer.orient = self.orient.copy()
                self.dimer.run()
                self.orient = self.dimer.orient.copy()
            self.dimer.force_func = self._force_func_accurate

            # Evaluate the new orientation on the accurate surface
            R1 = self.R + self.dimer_sep * self.orient.ravel()
            if 'rotation-repeat' in self._correction_active and np.any(np.all(np.isclose(self.R_all, R1), axis=1)):
                # R2 (docs/NUMERICAL_NOTES.pdf): GP2 fits that image exactly and still returned
                # this orientation; evaluating it again adds nothing but a duplicate GP2 row
                break
            self._observe_image1()

    def _perform_rotations_without_gp(self):
        """Perform initial rotations without GP (directly on accurate surface)."""
        for iter_rot in range(self.num_init_rotations):
            if self._rotation_angle(self._rotation_centre_force(), self.G_all[-1]) < self.T_anglerot_init:
                break

            self.dimer.x = self.R.copy()
            self.dimer.orient = self.orient.copy()
            self.dimer.run()
            self.orient = self.dimer.orient.copy()
            self._observe_image1()

    def _check_displacement(self, R_new: npt.NDArray[np.float64]) -> bool:
        """True (reject) if R_new is further than disp_max from every observed point."""
        if len(self.R_all) == 0:
            return False
        return np.min(np.sqrt(np.sum((R_new - self.R_all)**2, axis=1))) > self.disp_max

    def _check_interatomic_distances(self, R_new: npt.NDArray[np.float64]) -> bool:
        """True (reject) if inter-atomic distances changed too much."""
        if self.atomic_structure is None:
            return False
        return self.atomic_structure.check_interatomic_distances(
            R_new, self.R_all, self.ratio_at_limit
        )

    def _extract_hyperparameters(self) -> Dict:
        """Extract current GP hyperparameters."""
        params = {}
        model = getattr(self.gp2, 'model', None)
        base_kernel = getattr(getattr(model, 'covar_module', None), 'data_covar_module', None)
        if hasattr(base_kernel, 'magnitude'):
            params['magnitude'] = float(base_kernel.magnitude.detach().cpu().numpy())
        if hasattr(base_kernel, 'lengthscale'):
            params['lengthscales'] = base_kernel.lengthscale.detach().cpu().numpy().tolist()
        return params


class FullSystemWalkerMixin:
    """Force wrapper, accurate evaluation and summary shared by WalkerPureDimer and
    WalkerMinimizer (the walkers that move every atom and use no GP)."""

    prefix = ''   # of the walker's archive members: 'initial_minimum/', ... in calculate_self_diffusion.py

    def _archive(self):
        """The run archive, the walker's members under self.prefix."""
        return archive().view(self.prefix) if self.prefix else archive()

    def _force_func(self, position: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Forces (not gradients) on all atoms from the accurate PES (VASP/EAM)."""
        forces = self.local_pes.first_derivative(position)
        self.vasp_eval_count += 1
        return forces

    def _evaluate_position(self, position: npt.NDArray[np.float64]) -> tuple:
        """(energy relative to the first evaluation, forces, RMS force) at a position."""
        energy = self.local_pes.scaler_y_value(position)
        if not self.reference_set:
            self.energy_reference = energy
            self.reference_set = True
        energy_ref = energy - self.energy_reference
        forces = self.local_pes.first_derivative(position)
        force_mag = np.sqrt(np.mean(forces**2))
        return energy_ref, forces, force_mag

    def summary(self) -> dict:
        """The walk in numbers for the verdict (run.json): the RMS and largest force components at the end (eV/Å),
        the largest displacement of an atom from the start and the length of the path walked (Å)."""
        R = np.array([t[0] for t in self.trajectory])
        G = self.trajectory[-1][2]
        return dict(final_rms_force=float(np.sqrt(np.mean(G ** 2))), final_max_force=float(np.abs(G).max()),
                    max_atom_displacement=float(np.linalg.norm((R[-1] - R[0]).reshape(-1, 3), axis=1).max()),
                    path_length=float(np.linalg.norm(np.diff(R, axis=0), axis=1).sum()))
