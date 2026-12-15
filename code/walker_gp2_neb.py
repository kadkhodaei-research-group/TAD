"""WalkerGP2NEB: the nudged elastic band relaxed on the GP2 surrogate (atomic GP-sNEB), used by run_gp2_neb.py.

Every outer iteration trains GP2 on the observations so far, relaxes the band on the GP2 surface and evaluates the
relaxed intermediate images with the calculator. Everything the walker accumulates goes to the run archive
(output_manager) at every checkpoint and at the end: save() writes it, restore() reads it for --continuation.
Members:
  band.json      'table': one row per accurate evaluation of the band (TABLE); 'obs_at': the steps on the GP2
                 surface made before each
  band/R, band/E, band/F   every image's positions, energies (relative to the first evaluation of the run) and
                 forces at every accurate evaluation (the start band, then the end of every relaxation):
                 (evaluations, images, 3N), (evaluations, images), (evaluations, images, 3N)
  band/F_neb, band/F_CI    the NEB forces on the intermediate images there, (evaluations, images - 2, 3N), and the
                 norm of the climbing image's (0 while it is off)
  band/E_gp, band/F_norm_gp, band/F_CI_gp   at every step on the GP2 surface: the images' GP2 energies, the norms
                 of their NEB forces and the climbing image's: (steps, images), (steps, images - 2), (steps,)
  hessian/R, hessian/E, hessian/F   the virtual Hessian points around the end points (--num-bigiter-hess) and
                 their evaluations, when used
  gp2.json, gp2/states     every GP2 training (hyperparameters, loss history, errors) and the model's parameters
                 after each, one row per training (gp_base.pack_states)
  state.json, state/       what --continuation restores: the scalars (STATE) and the arrays R_latest_equal and
                 R_latest_climb (the last bands converged on GP2, without and with the climbing image)
The observations GP2 is trained on are the Hessian points, the end points and the intermediate images of every
band evaluated, in that order (restore() rebuilds them from hessian/ and band/).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from typing import Optional, Any, Tuple, List

from gp2_model import GP2
from gp_base import pack_states, unpack_state
from output_manager import archive
from walker_pure_neb import neb_tangent

# Columns of the per-evaluation rows (band.json 'table' and the console): the outer iteration, the mean and highest
# energy of the intermediate images, the largest and smallest norm of their NEB forces, the climbing image's (nan
# while it is off) and its 1-based index (-1 while it is off), the steps of the relaxation on GP2 before the
# evaluation, the calculator evaluations so far and how the relaxation ended
TABLE = ('step', 'E_mean', 'E_max', 'maxF', 'minF', 'normFCI', 'CI_img', 'inner_iters', 'obs_total', 'exit')
# Scalars of the walker's state that --continuation restores (state.json); the arrays go to state/
STATE = ('bigiter', 'converged', 'energy_reference', 'reference_set', 'obs_total', 'CI_on', 'i_CI_latest')
BAND = ('R', 'E', 'F', 'F_neb', 'F_CI')   # the band/ arrays, one record per accurate evaluation
GP_STEP = ('E', 'F_norm', 'F_CI')          # the band/*_gp arrays, one record per step on the GP2 surface


class WalkerGP2NEB:
    """GP2-accelerated NEB method following atomic GP-sNEB algorithm."""

    def __init__(
        self,
        initial_path: npt.NDArray[np.float64],  # Shape: (N_images, N_atoms*3)
        local_pes: Any,  # the calculator interface (run_pure_neb.PureNEBInterface with the atomic information)
        max_neb_steps: int = 100,
        # Stopping criteria
        disp_max: float = 0.5,
        ratio_at_limit: float = 2.0/3.0,
        # NEB parameters
        k_parallel: float = 1.0,
        k_perpendicular: float = 1.0,
        neb_convergence_threshold: float = 0.1,
        ci_convergence_threshold: float = 0.1,
        ci_activation_threshold: float = 0.0,  # 0 means no climbing image
        translation_method: str = "qmvv",
        step_size: float = 0.01,
        # GP convergence
        divisor_T_MEP_gp: float = 10.0,
        max_inner_iterations: int = 1000,
        # Options
        num_bigiter_init: int = 1,
        num_bigiter_hess: int = 0,
        eps_hess: float = 0.001,
        # Other parameters
        checkpoint_interval: int = 1,
        model_type: str = "MultitaskGPModel_rbf_atomic",
    ) -> None:
        """initial_path: the images' positions, end points included; max_neb_steps: outer iterations at most;
        disp_max: a relaxation on GP2 stops when an image moves further than this fraction of the initial path
        length from the nearest observation; ratio_at_limit: or when an inter-atomic distance ratio to every
        observation leaves [r, 1/r]; k_parallel, k_perpendicular: the spring constants (eV/Å²); the NEB force
        (eV/Å) below which the images (neb_convergence_threshold) and the climbing image (ci_convergence_threshold)
        are converged, and below which the climbing image is turned on during a relaxation (ci_activation_threshold,
        0: never); translation_method: 'qmvv' (quick-min velocity Verlet), 'lbfgs' (a steepest-descent step) or
        'fire', with step_size; a relaxation on GP2 is converged below (smallest accurate NEB force so far) /
        divisor_T_MEP_gp and stops after max_inner_iterations; the first num_bigiter_init relaxations start from
        the initial path, the first num_bigiter_hess train on virtual Hessian points eps_hess (Å) around the end
        points too; a checkpoint every checkpoint_interval outer iterations; model_type: the GP2 model."""
        self.initial_path = initial_path.copy()
        self.local_pes = local_pes
        self.max_neb_steps = max_neb_steps
        self.checkpoint_interval = checkpoint_interval
        self.model_type = model_type

        # Store translation method
        self.translation_method = translation_method

        # Stopping criteria
        self.disp_max = disp_max
        self.ratio_at_limit = ratio_at_limit
        self.divisor_T_MEP_gp = divisor_T_MEP_gp
        self.max_inner_iterations = max_inner_iterations

        # NEB parameters
        self.k_par = k_parallel
        self.k_perp = k_perpendicular
        self.T_MEP = neb_convergence_threshold
        self.T_CI = ci_convergence_threshold
        self.T_CIon_gp = ci_activation_threshold
        self.step_size = step_size

        # Options
        self.num_bigiter_init = num_bigiter_init
        self.num_bigiter_hess = num_bigiter_hess
        self.eps_hess = eps_hess

        # System info
        self.n_images = len(initial_path)
        self.n_atoms = initial_path.shape[1] // 3
        self.n_dof = initial_path.shape[1]

        # The moving atoms and the frozen ones within the activation radius (atomic_structure keeps them)
        self.atomic_info = self.local_pes.get_atomic_info()
        for key in ('n_pt', 'pairtype', 'atomtype_mov', 'atomtype_fro', 'conf_fro', 'moving_indices'):
            if key not in self.atomic_info:
                raise ValueError(f"Missing required atomic info key: {key}")
        if not isinstance(self.atomic_info['moving_indices'], list):
            self.atomic_info['moving_indices'] = list(self.atomic_info['moving_indices'])
        self.moving_indices = self.atomic_info['moving_indices']
        self.n_moving = len(self.moving_indices)
        self.n_moving_dof = self.n_moving * 3
        self.atomic_structure = self.local_pes.atomic_structure

        # Energy reference (set on first calculation)
        self.energy_reference = None
        self.reference_set = False

        self.gp2 = None
        self.gp2_trained = False
        self._prior_gp2 = ([], [])   # the trainings and model states of the run continued (restore)

        # Track evaluations
        self.obs_total = 0  # Total observations
        self.obs_at = []  # Observation points (inner iterations)

        # Calculate initial path length
        self.scale = 0.0
        for i in range(self.n_images-1):
            self.scale += np.sqrt(np.sum(np.square(initial_path[i+1,:] - initial_path[i,:])))

        # State tracking
        self.bigiter = 0  # Outer iteration counter
        self.converged = False

        # Initialize path
        self.R = initial_path.copy()  # Current path positions
        self.E_R = np.zeros((self.n_images, 1))  # Energies
        self.G_R = np.zeros((self.n_images, self.n_dof))  # Gradients (not forces!)

        # Latest paths
        self.R_latest_equal = np.ndarray(shape=(0, self.n_dof))  # Latest evenly spaced path
        self.R_latest_climb = None  # Latest climbing image path
        self.i_CI_latest = 0  # Latest climbing image index

        # Climbing image
        self.CI_on = 0  # 0 = off, 1 = on

        # Translation state
        self.V_old = np.zeros((self.n_images-2, self.n_dof))  # Velocities
        self.F_R_old = np.zeros((self.n_images-2, self.n_dof))  # Previous forces
        self.zeroV = 1  # Use zero velocity initially

        # Data storage
        self.R_all = np.empty((0, self.n_dof))  # All observed positions
        self.E_all = np.empty((0, 1))  # All energies
        self.G_all = np.empty((0, self.n_dof))  # All gradients

        # Virtual Hessian data
        self.R_h = np.ndarray(shape=(0, self.n_dof))
        self.E_h = np.ndarray(shape=(0, 1))
        self.G_h = np.ndarray(shape=(0, self.n_dof))

        self.band = []       # one record per accurate evaluation of the band: the arrays of BAND
        self.gp_steps = []   # one record per step on the GP2 surface: the arrays of GP_STEP
        self.table = []      # one row per accurate evaluation (TABLE)

    def _evaluate_image(self, position: npt.NDArray[np.float64], image_id: Optional[int] = None) -> Tuple[float, npt.NDArray[np.float64]]:
        """Evaluate energy and gradient at a position.

        Args:
            position: Atomic positions
            image_id: Optional image ID for NEB directory structure

        Returns:
            (energy, gradient)  # Note: gradient = -forces
        """
        # Prepare kwargs for NEB-specific parameters
        kwargs = {}
        if image_id is not None:
            kwargs['path_id'] = self.bigiter
            kwargs['image_id'] = image_id

        # Get energy
        energy = self.local_pes.scaler_y_value(position, is_thermal=False, **kwargs)

        # Set reference on first calculation
        if not self.reference_set:
            self.energy_reference = energy
            self.reference_set = True

        # Apply reference
        energy_ref = energy - self.energy_reference

        # Get forces and convert to gradients
        forces = self.local_pes.first_derivative(position, is_thermal=False, **kwargs)
        gradients = -forces  # gradient = -force

        self.obs_total += 1

        return energy_ref, gradients

    def _evaluate_images(self, positions: npt.NDArray[np.float64], image_ids: Optional[List[int]] = None) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Evaluate multiple images at once.

        Args:
            positions: Array of positions (N_eval x n_dof)
            image_ids: Optional list of image IDs

        Returns:
            (energies, gradients)  # Shape: (N_eval, 1) and (N_eval, n_dof)
        """
        n_eval = len(positions)
        energies = np.zeros((n_eval, 1))
        gradients = np.zeros((n_eval, self.n_dof))

        for i in range(n_eval):
            image_id = image_ids[i] if image_ids is not None else None
            energies[i, 0], gradients[i, :] = self._evaluate_image(positions[i], image_id)

        return energies, gradients

    def _force_sNEB(self, R: npt.NDArray, E_R: npt.NDArray, G_R: npt.NDArray,
                    CI_on: int = 0) -> Tuple[npt.NDArray, float, int]:
        """Calculate stabilized NEB forces on intermediate images.

        Returns:
            F_R: NEB forces on intermediate images (N_im-2 x D)
            normFCI: Norm of force on climbing image (0 if CI off)
            i_CI: Index of climbing image among intermediate images (-1 if CI off)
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
        i_CI = np.argmax(E_R[1:-1, 0]) if CI_on > 0 else -1

        # Calculate NEB forces
        F_R = np.zeros((N_im-2, D))
        normFCI = 0.0

        for i in range(1, N_im-1):
            # Get negative gradient (force)
            F_i = -G_R[i, :]

            # Parallel component
            F_par = np.dot(F_i, tau[i, :])

            if CI_on > 0 and i == i_CI + 1:  # i_CI is 0-based for intermediate images
                # Climbing image: reverse parallel component
                F_R[i-1, :] = F_i - 2.0 * F_par * tau[i, :]
                normFCI = np.linalg.norm(F_R[i-1, :])
            else:
                # Regular image: remove parallel component, add spring forces
                F_perp = F_i - F_par * tau[i, :]

                # Spring forces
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

        return F_R, normFCI, i_CI

    def _step_translation(self, R: npt.NDArray, F_R: npt.NDArray) -> npt.NDArray:
        """Move images according to NEB forces using specified method."""
        N_im = self.n_images
        R_new = R.copy()

        if self.translation_method == "qmvv":
            # Quick-Min Velocity Verlet
            dt = self.step_size

            # Update all intermediate images
            for i in range(1, N_im-1):
                idx = i - 1
                F = F_R[idx, :]
                V = self.V_old[idx, :]

                # Velocity update
                if self.zeroV:
                    V_new = 0.5 * dt * F
                else:
                    V_new = V + dt * F

                # Quick-Min projection
                Vdot = np.dot(V_new, F)
                if Vdot > 0:
                    V_new = (Vdot / np.dot(F, F)) * F
                else:
                    V_new = np.zeros_like(V_new)

                # Update position
                R_new[i, :] = R[i, :] + dt * V_new

                # Store velocity
                self.V_old[idx, :] = V_new

        elif self.translation_method == "lbfgs":
            # Simple steepest descent for now
            for i in range(1, N_im-1):
                idx = i - 1
                F = F_R[idx, :]
                R_new[i, :] = R[i, :] + self.step_size * F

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

    def _limit_step(self, R_new: npt.NDArray, R: npt.NDArray) -> npt.NDArray:
        """Limit step size if needed."""
        N_im = self.n_images

        # Calculate step lengths
        steplength = np.sqrt(np.sum((R_new[1:(N_im-1),:] - R[1:(N_im-1),:])**2, 1))

        # Calculate atom-wise step lengths
        steplength_atomwise = np.zeros((N_im-2, self.n_atoms))
        for i in range(1, N_im-1):
            for j in range(self.n_atoms):
                atom_disp = R_new[i, 3*j:3*(j+1)] - R[i, 3*j:3*(j+1)]
                steplength_atomwise[i-1, j] = np.linalg.norm(atom_disp)

        # Calculate limits
        steplength_atomwise_limit = 0.5 * (1.0 - self.ratio_at_limit) * self._mindist_interatomic(R[1:(N_im-1),:])

        # Check if limiting needed
        if any(steplength > 0.99 * self.disp_max * self.scale) or np.any(steplength_atomwise > 0.99 * steplength_atomwise_limit):
            step_coeff = np.min((np.ones(N_im-2), 0.99 * self.disp_max * self.scale / steplength), 0)
            step_coeff = np.min((step_coeff, 0.99 * np.min(steplength_atomwise_limit / (steplength_atomwise + 1e-10), 1)), 0)

            R_new[1:(N_im-1),:] = R[1:(N_im-1),:] + step_coeff[:,None] * (R_new[1:(N_im-1),:] - R[1:(N_im-1),:])
            self.zeroV = 1

        return R_new

    def _mindist_interatomic(self, positions: npt.NDArray) -> npt.NDArray:
        """Calculate minimum inter-atomic distances for each image."""
        n_images = len(positions)
        min_dists = np.zeros((n_images, self.n_atoms))

        for i in range(n_images):
            pos_3d = positions[i].reshape(-1, 3)
            for j in range(self.n_atoms):
                dists = []
                for k in range(self.n_atoms):
                    if j != k:
                        dist = np.linalg.norm(pos_3d[j] - pos_3d[k])
                        dists.append(dist)
                min_dists[i, j] = min(dists) if dists else 1.0

        return min_dists

    def _check_interatomic_distances(self, R_new: npt.NDArray[np.float64]) -> Tuple[bool, Optional[int]]:
        """Check if inter-atomic distances changed too much.

        Args:
            R_new: Positions of intermediate images only (shape: (n_images-2, n_dof))

        Returns:
            (should_stop, problematic_image_index)
        """
        if len(self.R_all) == 0:
            return False, None

        # Check each intermediate image
        for i in range(len(R_new)):
            if self.atomic_structure.check_interatomic_distances(
                R_new[i], self.R_all, self.ratio_at_limit
            ):
                return True, i + 1  # Convert to 1-based image index

        return False, None

    def _check_displacement(self, R_new: npt.NDArray[np.float64]) -> Tuple[bool, Optional[int]]:
        """Check if displacement from nearest observed point is too large.

        Args:
            R_new: Positions of intermediate images only (shape: (n_images-2, n_dof))

        Returns:
            (should_stop, problematic_image_index)
        """
        if len(self.R_all) == 0:
            return False, None

        disp_nearest = np.zeros((len(R_new), 1))
        for i in range(len(R_new)):
            disp_nearest[i, 0] = np.sqrt(np.min(np.sum(np.square(R_new[i,:] - self.R_all), 1)))

        if np.max(disp_nearest) > self.disp_max * self.scale:
            problematic_idx = np.argmax(disp_nearest) + 1  # Convert to 1-based image index
            return True, problematic_idx

        return False, None

    def _get_hessian_points(self, R_init: npt.NDArray, eps: float) -> npt.NDArray:
        """Generate virtual Hessian points around minima.

        Following the demo script approach for better GP training.
        """
        min1 = R_init[0, :]
        min2 = R_init[-1, :]
        D = self.n_dof

        R_h = np.zeros((2*D, D))

        # Points around minimum 1 - perturb each coordinate
        for d in range(D):
            R_h[d, :] = min1.copy()
            R_h[d, d] += eps

        # Points around minimum 2 - perturb each coordinate
        for d in range(D):
            R_h[D+d, :] = min2.copy()
            R_h[D+d, d] += eps

        return R_h

    def _train_gp2(self) -> None:
        """Train GP2 (the first time: create it) on the moving-atom positions, energies and forces of the
        observations so far."""
        if len(self.R_all) < 2:
            return
        n = len(self.R_all)
        positions_moving = self.R_all.reshape(n, -1, 3)[:, self.moving_indices].reshape(n, -1)
        forces_moving = (-self.G_all).reshape(n, -1, 3)[:, self.moving_indices].reshape(n, -1)
        energies = self.E_all.flatten()

        if self.gp2 is None:
            self.gp2 = GP2(training_data=[positions_moving, energies, forces_moving], atomic_info=self.atomic_info)
            self.gp2.model_type = self.model_type
        else:
            self.gp2.atomic_info = self.atomic_info
            self.gp2.training_data = [positions_moving, energies, forces_moving]
        self.gp2.train(training_data=self.gp2.training_data, thermal_noise=None, model_name="GP2")
        self.gp2_trained = True

    def _gp_evaluate_path(self, R: npt.NDArray) -> Tuple[npt.NDArray, npt.NDArray]:
        """Evaluate entire path using GP model.

        Returns:
            (energies, gradients)  # Shape: (N_images, 1) and (N_images, n_dof)
        """
        if not self.gp2_trained:
            return np.zeros((self.n_images, 1)), np.zeros((self.n_images, self.n_dof))

        E_gp = np.zeros((self.n_images, 1))
        G_gp = np.zeros((self.n_images, self.n_dof))

        for i in range(self.n_images):
            # Extract moving positions
            pos_3d = R[i].reshape(-1, 3)
            pos_moving = pos_3d[self.moving_indices].flatten()

            # Get GP predictions
            pred_e, pred_f, _, _ = self.gp2.predict(pos_moving.reshape(1, -1))

            # Store energy
            E_gp[i, 0] = float(pred_e[0])

            # Reconstruct full gradients (gradient = -force)
            for j, idx in enumerate(self.moving_indices):
                G_gp[i, 3*idx:3*(idx+1)] = -pred_f[0, 3*j:3*(j+1)]

        return E_gp, G_gp

    def _relaxation_phase(self) -> None:
        """One outer iteration: train GP2, relax the band on its surface (from the last band converged there, the
        first num_bigiter_init times from the initial path) until the NEB forces fall below the GP2 threshold, the
        band leaves the observed region (disp_max, ratio_at_limit) or max_inner_iterations, then evaluate the
        intermediate images."""
        # Train GP with all data
        self._train_gp2()

        # Calculate convergence threshold for GP surface
        if self.divisor_T_MEP_gp > 0 and self.table:
            T_MEP_gp = max(
                min(r['minF'] for r in self.table) / self.divisor_T_MEP_gp,
                min(self.T_MEP / 10.0, self.T_CI / 10.0)
            )
        else:
            T_MEP_gp = min(self.T_MEP, self.T_CI) / 10.0

        # Set initial path for relaxation
        if self.bigiter > self.num_bigiter_init and self.R_latest_equal.shape[0] > 0:
            self.R = self.R_latest_equal.copy()
        else:
            self.R = self.initial_path.copy()

        # Reset climbing image and velocities
        self.CI_on = 0
        self.V_old = np.zeros((self.n_images-2, self.n_dof))
        self.F_R_old = np.zeros((self.n_images-2, self.n_dof))
        self.zeroV = 1

        # Inner iteration loop
        for inner_iter in range(self.max_inner_iterations + 1):
            # Get GP predictions
            E_R_gp, G_R_gp = self._gp_evaluate_path(self.R)
            F_R_gp, normFCI_gp, i_CI_gp = self._force_sNEB(self.R, E_R_gp, G_R_gp, self.CI_on)
            normF_R_gp = np.sqrt(np.sum(np.square(F_R_gp), 1))

            # Turn on climbing image if threshold reached
            if self.CI_on <= 0 and self.T_CIon_gp > 0 and np.max(normF_R_gp) < self.T_CIon_gp:
                self.R_latest_equal = self.R.copy()
                self.CI_on = 1
                i_CI_test = np.argmax(E_R_gp[1:-1, 0])

                # Check if CI unchanged from previous phase
                if self.bigiter > self.num_bigiter_init and i_CI_test == self.i_CI_latest and self.R_latest_climb is not None:
                    # Test if CI position is still the same
                    E_R_test, _ = self._gp_evaluate_path(self.R_latest_climb)
                    i_CI_test2 = np.argmax(E_R_test[1:-1, 0])
                    if i_CI_test2 == self.i_CI_latest:
                        self.R = self.R_latest_climb.copy()
                        E_R_gp, G_R_gp = self._gp_evaluate_path(self.R)

                # Recalculate forces with CI
                F_R_gp, normFCI_gp, i_CI_gp = self._force_sNEB(self.R, E_R_gp, G_R_gp, self.CI_on)
                normF_R_gp = np.sqrt(np.sum(np.square(F_R_gp), 1))
                self.zeroV = 1

            self.gp_steps.append(dict(E=E_R_gp[:, 0].copy(), F_norm=normF_R_gp, F_CI=normFCI_gp))

            # Check convergence on GP surface
            if (self.T_CIon_gp <= 0 or self.CI_on > 0) and np.max(normF_R_gp) < T_MEP_gp and inner_iter > 0:
                if self.CI_on > 0:
                    self.R_latest_climb = self.R.copy()
                    self.i_CI_latest = i_CI_gp
                else:
                    self.R_latest_equal = self.R.copy()
                exit_reason = 'converged on GP2'
                break

            # Check if max iterations reached
            if inner_iter == self.max_inner_iterations:
                exit_reason = 'max inner iterations'
                break

            # Move images
            R_new = self._step_translation(self.R, F_R_gp)

            # Update active atoms if needed
            n_activated_total = 0
            for i in range(1, self.n_images-1):
                n_activated_total += self.atomic_structure.update_activated_atoms_wrapper(R_new[i])
            if n_activated_total > 0:
                # Retrain GP with new atomic structure
                self.atomic_info.update(self.atomic_structure.get_structure_info())
                self._train_gp2()
                self.zeroV = 1

            # Limit step if needed
            R_new = self._limit_step(R_new, self.R)

            # Check stopping criteria (only after first iteration)
            if inner_iter > 0:
                stop, problem_img = self._check_interatomic_distances(R_new[1:-1])
                if stop:
                    exit_reason = f'inter-atomic distances of image {problem_img}'
                    break
                stop, problem_img = self._check_displacement(R_new[1:-1])
                if stop:
                    exit_reason = f'displacement of image {problem_img}'
                    break

            # Accept step
            self.R = R_new.copy()
            self.F_R_old = F_R_gp.copy()

        self._observe_band(inner_iter, exit_reason)

    def _observe_band(self, inner_iters: int = 0, exit_reason: str = '') -> None:
        """Evaluate the intermediate images of the band with the calculator, add them to the observations and
        record the band: its NEB forces, the table row and the console line."""
        self.obs_at.append(len(self.gp_steps))
        E_inter, G_inter = self._evaluate_images(self.R[1:-1], list(range(1, self.n_images-1)))
        self.R_all = np.vstack((self.R_all, self.R[1:-1]))
        self.E_all = np.vstack((self.E_all, E_inter))
        self.G_all = np.vstack((self.G_all, G_inter))
        self.E_R[1:-1] = E_inter
        self.G_R[1:-1] = G_inter

        F_R_acc, normFCI_acc, i_CI_acc = self._force_sNEB(self.R, self.E_R, self.G_R, self.CI_on)
        normF_R_acc = np.sqrt(np.sum(np.square(F_R_acc), 1))
        self.band.append(dict(R=self.R.copy(), E=self.E_R[:, 0].copy(), F=-self.G_R, F_neb=F_R_acc, F_CI=normFCI_acc))
        self.table.append(dict(
            step=self.bigiter, E_mean=np.mean(self.E_R[1:-1]), E_max=np.max(self.E_R[1:-1]),
            maxF=np.max(normF_R_acc), minF=np.min(normF_R_acc), normFCI=normFCI_acc if self.CI_on else np.nan,
            CI_img=i_CI_acc + 2 if self.CI_on else -1, inner_iters=inner_iters, obs_total=self.obs_total,
            exit=exit_reason))
        self._print_row()

    def _print_row(self) -> None:
        """One console line per accurate evaluation of the band: the last table row."""
        r = self.table[-1]
        ci = f"{r['normFCI']:8.4f} {r['CI_img']:3d}" if r['CI_img'] > 0 else f"{'---':>8} {'---':>3}"
        print(f"{r['step']:4d} {r['E_max']:9.4f} {r['maxF']:8.4f} {ci} {r['inner_iters']:6d} {r['obs_total']:6d}  "
              f"{r['exit']}", flush=True)

    def run(self) -> Tuple[npt.NDArray, npt.NDArray, npt.NDArray, int]:
        """The search: the end points, the Hessian points and the start band evaluated, then outer iterations
        (_relaxation_phase) until the accurate NEB forces are below the thresholds or max_neb_steps. A restored
        walker (--continuation) resumes at its outer iteration, 0 included.

        Returns:
            (final_positions, final_energies, final_gradients, climbing_image_index)
        """
        start, restored = self.bigiter, self.obs_total > 0

        if not restored:
            # Evaluate endpoints
            E_min1, G_min1 = self._evaluate_image(self.R[0], image_id=0)
            self.E_R[0, 0] = E_min1
            self.G_R[0, :] = G_min1

            E_min2, G_min2 = self._evaluate_image(self.R[-1], image_id=self.n_images-1)
            self.E_R[-1, 0] = E_min2
            self.G_R[-1, :] = G_min2

            # Add endpoints to observations
            self.R_all = np.vstack((self.R[0].reshape(1, -1), self.R[-1].reshape(1, -1)))
            self.E_all = np.vstack(([[E_min1]], [[E_min2]]))
            self.G_all = np.vstack((G_min1.reshape(1, -1), G_min2.reshape(1, -1)))

        # Activate frozen atoms near endpoints if needed
        n_activated = 0
        n_activated += self.atomic_structure.update_activated_atoms_wrapper(self.R[0])
        n_activated += self.atomic_structure.update_activated_atoms_wrapper(self.R[-1])
        if n_activated > 0:
            self.atomic_info.update(self.atomic_structure.get_structure_info())

        # Define virtual Hessian points if used
        if self.num_bigiter_hess > 0 and not restored:
            self.R_h = self._get_hessian_points(self.initial_path, self.eps_hess)
            self.E_h, self.G_h = self._evaluate_images(self.R_h)

            # Check for additional frozen atom activation from Hessian points
            n_activated_hess = 0
            for i in range(len(self.R_h)):
                n_activated_hess += self.atomic_structure.update_activated_atoms_wrapper(self.R_h[i])
            if n_activated_hess > 0:
                self.atomic_info.update(self.atomic_structure.get_structure_info())

            # Add Hessian points to beginning of observations
            self.R_all = np.vstack((self.R_h, self.R_all))
            self.E_all = np.vstack((self.E_h, self.E_all))
            self.G_all = np.vstack((self.G_h, self.G_all))

        print(f"{'step':>4} {'E_max':>9} {'F_max':>8} {'F_CI':>8} {'CI':>3} {'inner':>6} {'evals':>6}  exit")

        # Main outer iteration loop
        for self.bigiter in range(start, self.max_neb_steps + 1):
            if self.bigiter == 0 and not restored:
                self._observe_band()   # the start band

            # Check convergence
            if self.bigiter > 0:
                if self.table[-1]['maxF'] < self.T_MEP and self.band[-1]['F_CI'] < self.T_CI:
                    self.converged = True
                    break

            # Check if max iterations reached
            if self.bigiter == self.max_neb_steps:
                break

            if self.bigiter % self.checkpoint_interval == 0:
                self.save()

            # Remove virtual Hessian observations if needed
            if self.num_bigiter_hess > 0 and self.bigiter == self.num_bigiter_hess:
                n_hess = 2 * self.n_dof
                self.R_all = self.R_all[n_hess:]
                self.E_all = self.E_all[n_hess:]
                self.G_all = self.G_all[n_hess:]

            self._relaxation_phase()

        self.save()
        i_CI = self.i_CI_latest if self.CI_on else -1
        return self.R, self.E_R, self.G_R, i_CI

    def trainings(self) -> tuple:
        """Every GP2 training of the run, the continued run's included: (records, model states)."""
        trainings, states = self._prior_gp2
        if self.gp2 is not None:
            trainings, states = trainings + self.gp2.trainings, states + self.gp2.states
        return trainings, states

    def save(self) -> None:
        """Write the run archive: the band at every accurate evaluation and every step on GP2 (band), the Hessian
        points (hessian), the GP2 trainings (gp2) and the state --continuation restores (state)."""
        a = archive()
        a['band'] = {'table': self.table, 'obs_at': self.obs_at}
        a.group('band', **{k: np.array([b[k] for b in self.band]) for k in BAND})
        a.group('band', **{f'{k}_gp': np.array([s[k] for s in self.gp_steps]) for k in GP_STEP})
        if len(self.R_h):
            a.group('hessian', R=self.R_h, E=self.E_h.ravel(), F=-self.G_h)
        trainings, states = self.trainings()
        if states:   # the model's parameters after each training, one row per training (gp_base.unpack_state)
            rows, layout = pack_states(states)
            a['gp2'] = {'trainings': trainings, 'layout': layout}
            a['gp2/states'] = rows
        a['state'] = {k: getattr(self, k) for k in STATE}
        a.group('state', R_latest_equal=self.R_latest_equal,
                **({'R_latest_climb': self.R_latest_climb} if self.R_latest_climb is not None else {}))
        a.save()

    def restore(self) -> None:
        """--continuation: the walker's state from the archive's last checkpoint, the observations rebuilt from
        the Hessian points and the bands."""
        a = archive()
        for k in STATE:
            setattr(self, k, a['state'][k])
        self.table, self.obs_at = a['band']['table'], a['band']['obs_at']
        self.band = [dict(zip(BAND, values)) for values in zip(*(a[f'band/{k}'] for k in BAND))]
        self.gp_steps = [dict(zip(GP_STEP, values)) for values in zip(*(a[f'band/{k}_gp'] for k in GP_STEP))]
        last = self.band[-1]
        self.R, self.E_R, self.G_R = last['R'].copy(), last['E'].reshape(-1, 1).copy(), -last['F']
        self.R_latest_equal = a['state/R_latest_equal']
        self.R_latest_climb = a['state/R_latest_climb'] if 'state/R_latest_climb' in a else None
        if 'hessian/R' in a:
            self.R_h, self.E_h, self.G_h = a['hessian/R'], a['hessian/E'].reshape(-1, 1), -a['hessian/F']
        # the observations: the Hessian points (until the iteration num_bigiter_hess drops them), the end points,
        # then the intermediate images of every band
        hessian = len(self.R_h) > 0 and self.bigiter <= self.num_bigiter_hess
        parts = {k: ([a[f'hessian/{k}']] if hessian else []) + [self.band[0][k][[0, -1]]] + [b[k][1:-1] for b in self.band]
                 for k in ('R', 'E', 'F')}
        self.R_all = np.vstack(parts['R'])
        self.E_all = np.concatenate(parts['E']).reshape(-1, 1)
        self.G_all = -np.vstack(parts['F'])
        if 'gp2' in a:
            self._prior_gp2 = (a['gp2']['trainings'], [unpack_state(row, a['gp2']['layout']) for row in a['gp2/states']])
