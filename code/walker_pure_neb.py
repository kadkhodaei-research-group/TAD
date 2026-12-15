"""WalkerPureNEB: the nudged elastic band on the calculator's forces (no GP), used by run_pure_neb.py; also
neb_tangent, the tangent rule shared with walker_gp2_neb.py.

Everything the walker accumulates goes to the run archive (output_manager) at every checkpoint and at the end:
save() writes it, restore() reads it for --continuation. Members:
  band.json      'table': one row per step (TABLE)
  band/R, band/E, band/F   every image's positions, energies (relative to the first evaluation of the run) and
                 forces at every step: (steps, images, 3N), (steps, images), (steps, images, 3N)
  band/F_neb     the NEB forces on the intermediate images at every step, (steps, images - 2, 3N)
  band/F_CI      the norm of the climbing image's NEB force at every step (0 while it is off)
  state.json, state/   what --continuation restores: the scalars (STATE) and the arrays R (the path to evaluate
                 next), V_old and F_R_old (the velocities and NEB forces of the last translation)
"""

from __future__ import annotations

import logging
import os
import shutil
import numpy as np
import numpy.typing as npt
from typing import Any, Tuple
import numerics
from output_manager import archive

logger = logging.getLogger(__name__)

# Columns of the per-step rows (band.json 'table' and the console): the mean and highest energy of the intermediate
# images, the largest and smallest norm of their NEB forces, the climbing image's (nan while it is off) and its
# 1-based index (-1 while it is off), the calculator evaluations so far
TABLE = ('step', 'E_mean', 'E_max', 'maxF', 'minF', 'normFCI', 'CI_img', 'obs_total')
# Scalars of the walker's state that --continuation restores (state.json); the arrays go to state/
STATE = ('steps', 'converged', 'energy_reference', 'reference_set', 'vasp_eval_count', 'CI_on', 'i_CI', 'zeroV')
BAND = ('R', 'E', 'F', 'F_neb', 'F_CI')   # the band/ arrays, one record per step


def neb_tangent(dE_minus: float, dE_plus: float,
                dR_minus: npt.NDArray, dR_plus: npt.NDArray) -> npt.NDArray:
    """Unnormalised NEB tangent at image i (also used by walker_gp2_neb.py).

    dE_minus = E_i - E_{i-1}, dE_plus = E_{i+1} - E_i, dR_minus = R_i - R_{i-1},
    dR_plus = R_{i+1} - R_i.
    """
    if numerics.enabled('neb-tangent'):
        # N1 (docs/NUMERICAL_NOTES.pdf): improved tangent of Henkelman & Jonsson,
        # J. Chem. Phys. 113, 9978 (2000), eqs. 8-11: the higher neighbour on a
        # monotonic stretch, the energy-weighted blend at an extremum.
        if dE_plus > 0 and dE_minus > 0:
            return dR_plus
        if dE_plus < 0 and dE_minus < 0:
            return dR_minus
        dE_max = max(abs(dE_plus), abs(dE_minus))
        dE_min = min(abs(dE_plus), abs(dE_minus))
        if dE_plus + dE_minus > 0:  # E_{i+1} > E_{i-1}
            return dR_plus * dE_max + dR_minus * dE_min
        return dR_plus * dE_min + dR_minus * dE_max
    # Legacy rule (version 1.x)
    if dE_plus > 0 and dE_minus > 0:
        # Energy rises through i: the neighbour with the larger change
        return dR_plus if dE_plus > dE_minus else dR_minus
    elif dE_plus < 0 and dE_minus < 0:
        # Energy falls through i: the neighbour with the larger change
        return dR_plus if dE_plus < dE_minus else dR_minus
    else:
        # Extremum at i: one neighbour, not the energy-weighted blend
        if abs(dE_plus) > abs(dE_minus):
            return dR_plus
        elif abs(dE_plus) < abs(dE_minus):
            return dR_minus
        else:
            return dR_plus + dR_minus


class WalkerPureNEB:
    """The NEB on the calculator's forces for the whole system: every image is evaluated at every step."""

    def __init__(
        self,
        initial_path: npt.NDArray[np.float64],  # Shape: (N_images, N_atoms*3)
        local_pes: Any,  # the calculator interface (run_pure_neb.PureNEBInterface)
        max_neb_steps: int = 100,
        k_parallel: float = 1.0,
        k_perpendicular: float = 1.0,
        neb_convergence_threshold: float = 0.1,
        ci_convergence_threshold: float = 0.1,
        ci_activation_threshold: float = 0.0,  # 0 means no climbing image
        translation_method: str = "qmvv",
        step_size: float = 0.01,
        checkpoint_interval: int = 1,
        keep_only_latest_path: bool = False,
    ) -> None:
        """initial_path: the images' positions, end points included; k_parallel, k_perpendicular: the spring
        constants (eV/Å²); the NEB force (eV/Å) below which the images (neb_convergence_threshold) and the
        climbing image (ci_convergence_threshold) are converged and below which the climbing image is turned on
        (ci_activation_threshold, 0: never); translation_method: 'qmvv' (quick-min velocity Verlet), 'lbfgs' (a
        steepest-descent step) or 'fire', with step_size; a checkpoint every checkpoint_interval steps;
        keep_only_latest_path: remove the previous steps' calculation directories."""
        self.local_pes = local_pes
        self.max_neb_steps = max_neb_steps
        self.checkpoint_interval = checkpoint_interval
        self.step_size = step_size
        self.keep_only_latest_path = keep_only_latest_path

        # NEB parameters
        self.k_par = k_parallel
        self.k_perp = k_perpendicular
        self.T_MEP = neb_convergence_threshold
        self.T_CI = ci_convergence_threshold
        self.T_CIon = ci_activation_threshold
        self.translation_method = translation_method

        self.n_images, self.n_dof = initial_path.shape
        self.n_atoms = self.n_dof // 3
        self._batch = getattr(local_pes, 'backend', None) is not None   # a Backend evaluates a step's images together

        self.R = initial_path.copy()  # Current path positions
        self.E_R = np.zeros((self.n_images, 1))  # Energies
        self.G_R = np.zeros((self.n_images, self.n_dof))  # Gradients (not forces!)
        self.energy_reference = None   # the first energy of the run
        self.reference_set = False
        self.CI_on = 0  # climbing image: 0 = off, 1 = on
        self.i_CI = -1  # its index among the intermediate images
        self.V_old = np.zeros((self.n_images-2, self.n_dof))  # Velocities
        self.F_R_old = np.zeros((self.n_images-2, self.n_dof))  # Previous forces
        self.zeroV = 1  # Use zero velocity initially
        self.steps = 0
        self.converged = False
        self.vasp_eval_count = 0
        self.table = []   # one row per step (TABLE)
        self.band = []    # one record per step: the arrays of BAND

    def _evaluate(self, images) -> None:
        """Energies and gradients of the images (indices) from the calculator, into E_R and G_R: together by a
        Backend, else one by one in the calculation directories of this step. The first energy of the run is the
        reference. S7 (docs/NUMERICAL_NOTES.pdf): an image without a result stops the run; legacy kept its
        previous values."""
        if self._batch:
            results = self.local_pes.evaluate_images([(i, self.R[i]) for i in images])
            self.vasp_eval_count += len(results)
        else:
            results = {}
            for i in images:
                energy = self.local_pes.scaler_y_value(self.R[i], is_thermal=False, path_id=self.steps, image_id=i)
                forces = self.local_pes.first_derivative(self.R[i], is_thermal=False, path_id=self.steps, image_id=i)
                results[i] = (energy, forces)
                self.vasp_eval_count += 1
        for i in images:
            if i not in results:
                if numerics.enabled('no-fabricated-data'):
                    raise RuntimeError(f"no result for NEB image {i}")
                logger.warning(f"no result for NEB image {i}: its previous energy and forces are kept")
                continue
            energy, forces = results[i]
            if not self.reference_set:
                self.energy_reference = energy
                self.reference_set = True
            self.E_R[i, 0] = energy - self.energy_reference
            self.G_R[i, :] = -forces  # gradient = -force

    def _force_sNEB(self, R: npt.NDArray, E_R: npt.NDArray, G_R: npt.NDArray,
                    CI_on: int = 0) -> Tuple[npt.NDArray, float, int]:
        """Calculate stabilized NEB forces on intermediate images.

        Based on utils.force_sNEB from reference implementation.

        Returns:
            F_R: NEB forces on intermediate images (N_im-2 x D)
            normFCI: Norm of force on climbing image (0 if CI off)
            i_CI: Index of climbing image (-1 if CI off)
        """
        N_im = self.n_images
        D = self.n_dof

        # Tangent vectors
        tau = np.zeros((N_im, D))

        # Calculate tangents for all images
        for i in range(1, N_im-1):
            # Energy differences
            dE_plus = E_R[i+1, 0] - E_R[i, 0]
            dE_minus = E_R[i, 0] - E_R[i-1, 0]

            # Position differences
            dR_plus = R[i+1, :] - R[i, :]
            dR_minus = R[i, :] - R[i-1, :]

            # Improved tangent estimate (Henkelman & Jónsson 2000; see neb_tangent)
            tau[i, :] = neb_tangent(dE_minus, dE_plus, dR_minus, dR_plus)

            # Normalize
            tau_norm = np.linalg.norm(tau[i, :])
            if tau_norm > 0:
                tau[i, :] /= tau_norm

        # Find highest energy image for CI
        i_CI = np.argmax(E_R[1:-1, 0]) + 1 if CI_on > 0 else -1

        # Calculate NEB forces
        F_R = np.zeros((N_im-2, D))
        normFCI = 0.0

        for i in range(1, N_im-1):
            # Get negative gradient (force)
            F_i = -G_R[i, :]

            # Parallel component
            F_par = np.dot(F_i, tau[i, :])

            if CI_on > 0 and i == i_CI:
                # Climbing image: reverse parallel component
                F_R[i-1, :] = F_i - 2.0 * F_par * tau[i, :]
                normFCI = np.linalg.norm(F_R[i-1, :])
            else:
                # Regular image: remove parallel component, add spring forces
                F_perp = F_i - F_par * tau[i, :]

                # Spring forces (parallel component only)
                k_plus = self.k_par
                k_minus = self.k_par

                # Add perpendicular spring constant contribution
                if self.k_perp > 0:
                    # Calculate perpendicular distances
                    dR_plus_perp = (R[i+1, :] - R[i, :]) - np.dot(R[i+1, :] - R[i, :], tau[i, :]) * tau[i, :]
                    dR_minus_perp = (R[i, :] - R[i-1, :]) - np.dot(R[i, :] - R[i-1, :], tau[i, :]) * tau[i, :]

                    # Add perpendicular spring forces
                    F_perp += self.k_perp * (dR_plus_perp - dR_minus_perp)

                # Distance to neighbors
                d_plus = np.linalg.norm(R[i+1, :] - R[i, :])
                d_minus = np.linalg.norm(R[i, :] - R[i-1, :])

                # Parallel spring force
                F_spring_par = k_plus * d_plus - k_minus * d_minus

                # Total NEB force
                F_R[i-1, :] = F_perp + F_spring_par * tau[i, :]

        return F_R, normFCI, i_CI - 1  # Convert to 0-based index for intermediate images

    def _step_translation(self, R: npt.NDArray, F_R: npt.NDArray) -> npt.NDArray:
        """Move images according to NEB forces using specified method.

        This follows the reference implementation more closely.
        """
        N_im = self.n_images
        R_new = R.copy()

        if self.translation_method == "qmvv":
            # Quick-Min Velocity Verlet (following reference implementation)
            dt = self.step_size

            # Update all intermediate images
            for i in range(1, N_im-1):
                idx = i - 1
                F = F_R[idx, :]
                V = self.V_old[idx, :]

                # Velocity update (half step if zero velocity)
                if self.zeroV is not None and np.any(self.zeroV):
                    V_new = 0.5 * dt * F
                else:
                    # Full velocity verlet update
                    V_new = V + dt * F

                # Quick-Min projection: project velocity along force direction only if positive
                Vdot = np.dot(V_new, F)
                if Vdot > 0:
                    # Project velocity along force direction
                    V_new = (Vdot / np.dot(F, F)) * F
                else:
                    # Reset velocity if moving against force
                    V_new = np.zeros_like(V_new)

                # Update position
                R_new[i, :] = R[i, :] + dt * V_new

                # Store velocity for next step
                self.V_old[idx, :] = V_new

        elif self.translation_method == "lbfgs":
            # L-BFGS style update (simplified - just steepest descent for now)
            for i in range(1, N_im-1):
                idx = i - 1
                F = F_R[idx, :]

                # Simple steepest descent step
                dr = self.step_size * F

                # No step limiting for standard methods
                R_new[i, :] = R[i, :] + dr

        elif self.translation_method == "fire":
            # FIRE algorithm
            dt = self.step_size
            alpha_start = 0.1

            for i in range(1, N_im-1):
                idx = i - 1
                F = F_R[idx, :]
                V = self.V_old[idx, :]

                # Check if velocity is along force direction
                power = np.dot(V, F)

                if power > 0:
                    # Mix velocities
                    V = (1.0 - alpha_start) * V + alpha_start * np.linalg.norm(V) * F / np.linalg.norm(F)
                else:
                    # Reset velocity
                    V = np.zeros_like(V)

                # Velocity update
                V_new = V + dt * F

                # Position update
                R_new[i, :] = R[i, :] + dt * V_new

                # Store velocity
                self.V_old[idx, :] = V_new

        else:
            raise ValueError(f"Unknown translation method: {self.translation_method}")

        self.F_R_old = F_R.copy()
        self.zeroV = 0

        return R_new

    def run(self) -> Tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """The NEB search until convergence or max_neb_steps; returns (path, energies, gradients): the path to
        evaluate next (the last band, when converged) and the energies and gradients of the last band."""
        if self.steps == 0:   # the end points, once
            self._evaluate([0, self.n_images - 1])
        print(f"{'step':>4} {'E_max':>9} {'F_max':>8} {'F_CI':>8} {'CI':>3} {'evals':>6}")

        while self.steps < self.max_neb_steps and not self.converged:
            self.steps += 1
            if self.keep_only_latest_path and self.steps > 1:
                self._remove_old_paths()
            # Every image again, the end points included
            self._evaluate(range(self.n_images))

            # Calculate NEB forces
            F_R, normFCI, i_CI = self._force_sNEB(self.R, self.E_R, self.G_R, self.CI_on)
            normF_R = np.sqrt(np.sum(F_R**2, axis=1))

            # Turn on climbing image if threshold reached
            if self.CI_on == 0 and self.T_CIon > 0 and np.max(normF_R) < self.T_CIon:
                self.CI_on = 1
                F_R, normFCI, i_CI = self._force_sNEB(self.R, self.E_R, self.G_R, self.CI_on)
                normF_R = np.sqrt(np.sum(F_R**2, axis=1))
                self.zeroV = 1  # Reset velocities
            if self.CI_on:
                self.i_CI = i_CI  # the climbing image is the highest image of this step

            self.band.append(dict(R=self.R.copy(), E=self.E_R[:, 0].copy(), F=-self.G_R, F_neb=F_R, F_CI=normFCI))
            self.table.append(dict(
                step=self.steps, E_mean=np.mean(self.E_R[1:-1, 0]), E_max=np.max(self.E_R[1:-1, 0]),
                maxF=np.max(normF_R), minF=np.min(normF_R), normFCI=normFCI if self.CI_on else np.nan,
                CI_img=i_CI + 2 if self.CI_on else -1, obs_total=self.vasp_eval_count))
            self._print_row()

            # Check convergence
            if (self.T_CIon <= 0 or self.CI_on > 0) and np.max(normF_R) < self.T_MEP:
                if self.CI_on == 0 or normFCI < self.T_CI:
                    self.converged = True

            # Move images if not converged
            if not self.converged:
                self.R = self._step_translation(self.R, F_R)

            if self.steps % self.checkpoint_interval == 0:
                self.save()

        self.save()
        return self.R, self.E_R, self.G_R

    def _print_row(self) -> None:
        """One console line per step: the last table row."""
        r = self.table[-1]
        ci = f"{r['normFCI']:8.4f} {r['CI_img']:3d}" if r['CI_img'] > 0 else f"{'---':>8} {'---':>3}"
        print(f"{r['step']:4d} {r['E_max']:9.4f} {r['maxF']:8.4f} {ci} {r['obs_total']:6d}", flush=True)

    def _remove_old_paths(self) -> None:
        """--keep-only-latest-path: the calculation directories of the previous steps' images go before the next
        step writes its own (VASP runs fill the disk; a Backend writes none)."""
        if self.local_pes.vasp_manager is None:
            return
        neb_runs = os.path.join(self.local_pes.vasp_manager.base_dir, 'neb_runs')
        for name in os.listdir(neb_runs) if os.path.isdir(neb_runs) else ():
            if name.startswith('path_'):
                shutil.rmtree(os.path.join(neb_runs, name), ignore_errors=True)

    def save(self) -> None:
        """Write the run archive: the band at every step (band) and the state --continuation restores (state)."""
        a = archive()
        a['band'] = {'table': self.table}
        a.group('band', **{k: np.array([b[k] for b in self.band]) for k in BAND})
        a['state'] = {k: getattr(self, k) for k in STATE}
        a.group('state', R=self.R, V_old=self.V_old, F_R_old=self.F_R_old)
        a.save()

    def restore(self) -> None:
        """--continuation: the walker's state from the archive's last checkpoint. C1 (docs/NUMERICAL_NOTES.pdf):
        with --legacy continuation-resume the velocities are not restored, so the images restart from zero
        velocity, as in version 1.x."""
        a = archive()
        for k in STATE:
            setattr(self, k, a['state'][k])
        self.table = a['band']['table']
        self.band = [dict(zip(BAND, values)) for values in zip(*(a[f'band/{k}'] for k in BAND))]
        self.R = a['state/R']
        if self.band:
            self.E_R, self.G_R = self.band[-1]['E'].reshape(-1, 1).copy(), -self.band[-1]['F']
        if numerics.enabled('continuation-resume'):
            self.V_old, self.F_R_old = a['state/V_old'], a['state/F_R_old']
        else:
            self.zeroV = 1
