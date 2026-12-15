"""GP1: the finite-temperature (thermal-sampling) surrogate.

To evaluate a configuration at temperature T, GP1 draws thermal snapshots
around it along the phonon modes read from FORCE_CONSTANTS (harmonic
displacements), sends every snapshot to the force/energy backend, fits a GP to
the results and returns the GP prediction at the noise-weighted average
position. Every cloud (snapshot positions, energies and forces) is kept in
`clouds`, which the walker writes to the run archive. At 0 K there is no cloud:
the configuration itself is the one sample, and no GP is fitted.
"""
from typing import Optional, List, Tuple, Dict, Any
import numpy.typing as npt
import numpy as np
import time
import torch
from constants import KB_HARTREE_PER_K
from gp_base import GPSurrogateModel
from thermal_sampling_utils import box_muller_transform

_kB_HARTREE = 3.1668114e-6  # Hartree ⋅ K⁻¹, the legacy rounded k_B (K1)


class GP1(GPSurrogateModel):
    """GP surrogate of the local PES at temperature T, trained on thermal snapshots.

    thermalized_x_e_f holds the last [full position, energy, moving-atom force].
    """

    def __init__(
            self,
            current_location: npt.NDArray[np.float64],
            temperature: float,
            mass: float,
            local_pes: Any,
            atomic_info: Optional[Dict] = None,
            noise_model: str = "fixed",
            student_t_df: float = 2.0,
            use_adaptive_df: bool = False,
            adaptive_df_start_iter: int = 15,
            adaptive_df_end_iter: int = 25,
            adaptive_df_target: float = 1.0,
            use_gpu: bool = False,
        ) -> None:
        """mass: one value (amu) for all atoms, or one per atom, or one per DOF."""
        super().__init__(atomic_info=atomic_info, use_gpu=use_gpu)

        self.energy_reference = None  # Will be set by Walker when first energy is calculated

        self.current_location = current_location.reshape(-1)
        self.temperature = temperature
        self.mass = mass
        self.local_pes = local_pes
        self.clouds = []   # one record per evaluation: context, step, positions, energies, forces, seconds

        self.thermalized_current_location: Optional[npt.NDArray] = None
        self.thermalized_x_e_f: Optional[List] = None
        self.jump_symmetry = None  # CS1: (R, permutation) of the jump symmetry, set by the walker

        self.noise_model = noise_model
        self.student_t_df = student_t_df
        self.use_adaptive_df = use_adaptive_df
        self.adaptive_df_start_iter = adaptive_df_start_iter
        self.adaptive_df_end_iter = adaptive_df_end_iter
        self.adaptive_df_target = adaptive_df_target
        self.minimum_noise = None  # Will be set if using custom noise models

        # Per-atom and per-DOF masses (all atoms of the cell) in atomic units
        mass_arr = np.asarray(mass, dtype=float).ravel()
        n_atoms = self.current_location.size // 3
        if mass_arr.size == 1:
            mass_arr = np.full(n_atoms, mass_arr[0])
        elif mass_arr.size == 3 * n_atoms:
            mass_arr = mass_arr.reshape(n_atoms, 3)[:, 0]
        elif mass_arr.size != n_atoms:
            raise ValueError(f"Mass array size {mass_arr.size} doesn't match number of atoms {n_atoms}")
        self.masses_au_atom = mass_arr * 1822.888486
        self.masses_au_dof = np.repeat(self.masses_au_atom, 3)  # length 3N

    def _k_B_au(self):
        """k_B in Hartree/K (K1 in docs/NUMERICAL_NOTES.pdf: CODATA; legacy a rounded literal)."""
        return KB_HARTREE_PER_K if self._correction('exact-constants') else _kB_HARTREE

    def _pin_frozen_atoms(self, snapshots, moving_only) -> None:
        """Reset every frozen atom in each snapshot to its current position (in place)."""
        if moving_only:
            original_pos_3d = self.current_location.reshape(-1, 3)
            moving_indices = self.atomic_info['moving_indices']
            frozen = [a for a in range(len(original_pos_3d)) if a not in moving_indices]
            for snapshot in snapshots:
                snapshot.reshape(-1, 3)[frozen] = original_pos_3d[frozen]

    def _evaluate_snapshots(self, snapshots):
        """Evaluate all snapshots with the backend (at most 3 attempts in total for failed ones);
        returns (energies array, list of full force vectors) in snapshot order."""
        max_retries = 3
        retry_count = 0
        results = {}  # snapshot index -> (energy, force)
        remaining_snapshots = list(enumerate(snapshots))

        while remaining_snapshots and retry_count < max_retries:
            for _, snapshot in remaining_snapshots:
                self.local_pes.enqueue_snapshot(snapshot)  # Full system positions
            energies, forces = self.local_pes.harvest_pending_snapshots()
            # The backend returns the leading successes; the rest is retried
            if len(energies) < len(remaining_snapshots):
                retry_count += 1
            for i in range(len(energies)):
                results[remaining_snapshots[i][0]] = (energies[i], forces[i])
            remaining_snapshots = remaining_snapshots[len(energies):]

        if len(results) != len(snapshots):
            raise RuntimeError(f"{len(snapshots) - len(results)} of {len(snapshots)} snapshots failed to evaluate "
                               f"after {max_retries} attempts")

        ordered = [results[i] for i in range(len(snapshots))]
        return np.array([e for e, _ in ordered]), [f for _, f in ordered]

    def _moving_atom_views(self, snapshots, forces):
        """Moving-atom slices of the full snapshots and forces: (snapshots_moving, forces)."""
        moving_indices = self.atomic_info["moving_indices"]
        forces = np.array([f.reshape(-1, 3)[moving_indices].flatten() for f in forces])
        snapshots_moving = np.array([s.reshape(-1, 3)[moving_indices].flatten() for s in snapshots])
        return snapshots_moving, forces

    def _reference_establishment_result(self, energies, forces):
        """Raw snapshot average used to establish the energy reference (no GP prediction)."""
        return [self.current_location, np.mean(energies), np.mean(forces, axis=0)]

    def _predict_thermalized_location(self, snapshots, snapshots_moving):
        """Average the snapshots with the trained GP1 and predict energy/forces there;
        returns (thermalized_full_position, energy, moving_atom_forces)."""
        thermalized_y_g = self.predict(snapshots_moving)
        self.thermalized_current_location = self.averaged_thermalized_snapshot(snapshots, thermalized_y_g)
        thermalized_pos_3d = self.thermalized_current_location.reshape(-1, 3)
        thermalized_moving = thermalized_pos_3d[self.atomic_info["moving_indices"]].flatten()
        if self._correction('thermal-average-energy'):
            # TA2: the energy is the thermal average (as TA1), the force stays GP1 at the centre,
            # which is the smoother search direction
            energy = np.mean(thermalized_y_g[0])
            _, force, _, _ = self.predict(thermalized_moving.reshape(1, -1))
        elif self._correction('thermal-average'):
            # TA1 (opt-in, docs/NUMERICAL_NOTES.pdf): the GP1 mean over the snapshot cloud, the
            # thermal average; at the centre GP1 tends to the 0 K value as it improves
            energy, force = np.mean(thermalized_y_g[0]), np.mean(thermalized_y_g[1], axis=0)
        else:
            energy, force, _, _ = self.predict(thermalized_moving.reshape(1, -1))

        # The energy stays referenced (energy_reference is NOT added back): the walker
        # works with referenced energies throughout.
        if hasattr(energy, 'flatten'):
            energy = energy.flatten()[0]
        if hasattr(force, 'flatten'):
            force = force.flatten()
        return self.thermalized_current_location, energy, force

    def get_thermalized_current_location(self, num_snapshots: int, thermal_noise: Optional[Tuple[float, float]] = None,
                                eigenvalues_tr: Optional[npt.NDArray] = None,
                                eigenvectors_tr: Optional[npt.NDArray] = None,
                                context: str = 'unspecified', dimer_step: Optional[int] = None, moving_only=True) -> List[npt.NDArray[np.float64]]:
        """Generate and process thermalized snapshots around current location."""
        original_location = self.current_location.copy()
        self.last_snapshot_data = None
        started = time.time()
        snapshots, energies, forces = self.evaluate_cloud(num_snapshots, eigenvalues_tr, eigenvectors_tr, moving_only)
        if self.temperature > 0:
            self.clouds.append({'context': context, 'step': dimer_step, 'seconds': round(time.time() - started, 2),
                                'positions': snapshots.copy(), 'energies': energies.copy(), 'forces': forces})
        snapshots_moving, forces = self._moving_atom_views(snapshots, forces)

        energies_for_training = energies.copy()
        if self.energy_reference is not None:
            energies_for_training = energies_for_training - self.energy_reference
        # (referenced energies, moving-atom forces): the walker's plain snapshot
        # average when GP1 training fails (S7 in docs/NUMERICAL_NOTES.pdf)
        self.last_snapshot_data = (energies_for_training, forces)

        if context == 'reference_establishment':  # raw snapshot average, no GP
            return self._reference_establishment_result(energies, forces)
        if self.temperature == 0:  # the bare surface: the configuration itself is the one sample
            self.thermalized_current_location = original_location
            self.thermalized_x_e_f = [original_location, float(energies_for_training[0]), forces[0]]
            return self.thermalized_x_e_f

        common = self._correction('common-snapshots')
        with torch.random.fork_rng(enabled=common):
            if common:
                torch.manual_seed(0)  # TS2: the same random GP1 start at every position
            self.train(
                training_data=[snapshots_moving, energies_for_training, forces],
                thermal_noise=thermal_noise,
                model_name="GP1",
                minimum_noise=self.minimum_noise
            )

        # [full position, energy, moving-atom force]
        self.thermalized_x_e_f = list(self._predict_thermalized_location(snapshots, snapshots_moving))
        self.current_location = original_location
        return self.thermalized_x_e_f

    def evaluate_cloud(self, num_snapshots, eigenvalues_tr, eigenvectors_tr, moving_only=True, after=0):
        """num_snapshots thermal snapshots around current_location (frozen atoms pinned), each evaluated with the
        backend: (positions, energies, forces), all full-system arrays. after: the snapshots continue the common
        stream past the draws of a cloud of that many (the end clouds of the barrier, walker_tad)."""
        if getattr(self.local_pes, 'vasp_manager', None) is not None:   # VASP: one run directory per batch
            self.local_pes.vasp_manager.start_new_thermal_batch(reference_positions=self.current_location)
        snapshots = self.generate_thermal_snapshot(num_snapshots, eigenvalues_tr, eigenvectors_tr, after)
        self._pin_frozen_atoms(snapshots, moving_only)
        energies, forces = self._evaluate_snapshots(snapshots)
        return snapshots, energies, np.array(forces)

    def averaged_thermalized_snapshot(
        self,
        snapshots: npt.NDArray[np.float64],
        thermalized_y_g: Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]
    ) -> npt.NDArray[np.float64]:
        """Snapshot average weighted by the inverse GP energy variance (floored at 1e-8);
        thermalized_y_g is the (energies, forces, energy variances, force variances)
        prediction at the snapshots."""
        weights = 1.0 / np.maximum(thermalized_y_g[2].flatten(), 1e-8)
        if len(weights) != len(snapshots):
            raise ValueError(f"Weights length {len(weights)} doesn't match snapshots length {len(snapshots)}")
        return np.average(snapshots, axis=0, weights=weights)

    def generate_thermal_snapshot(self, num_snapshots, eigenvalues_tr, eigenvectors_tr, after=0):
        """Thermal snapshots (num_snapshots, 3N) in Å around current_location; at 0 K the one
        snapshot is current_location itself.

        eigenvectors_tr: mass-weighted (dynamical-matrix) phonon eigenvectors, one
        orthonormal column per mode; eigenvalues_tr: frequencies in a.u. time^-1.
        Amplitudes are classical (Maxwell-Boltzmann, as run_stdep.py samples; TS3 in
        docs/NUMERICAL_NOTES.pdf), or quantum (Bose-Einstein occupation with zero-point
        motion) under --legacy classical-snapshots.
        Each mode draws two standard normals; version 1.x gave the second to a velocity,
        and it is still drawn, so a seeded run displaces as it always did.
        after: skip the random numbers of the draws of a cloud of that many snapshots first, so
        that these snapshots continue the common stream (TS2) past them: the end clouds of the
        barrier (walker_tad) add them to the walk's cloud, with their own mirror pairs and images.
        """
        if self.temperature == 0:
            return self.current_location.reshape(1, -1).copy()
        k_B = self._k_B_au()  # Hartree/K; hbar = 1 (atomic units)
        n_atoms = self.current_location.size // 3
        n_dof = self.current_location.size
        bohr_to_A = 0.529177210903
        sqrt_inv_masses = np.repeat(1.0 / np.sqrt(self.masses_au_atom), 3)   # (3N,)
        thermal_snapshot = np.zeros((num_snapshots, n_dof))
        displacements = []  # (3, n_atoms) per snapshot, Å
        mirror = self._correction('antithetic-snapshots')
        common = self._correction('common-snapshots')
        classical = self._correction('classical-snapshots')
        if common:
            # TS2 (docs/NUMERICAL_NOTES.pdf): replay the first call's random numbers, so
            # every position of the run is averaged over the same thermal displacements
            outer_rng = np.random.get_state()
            np.random.set_state(self.__dict__.setdefault('_snapshot_rng', outer_rng))

        symmetric = self.jump_symmetry if self._correction('symmetric-cloud') else None
        if symmetric and num_snapshots % 2:
            raise ValueError("symmetric-cloud needs an even --num-snapshots (a multiple of 4 keeps the mirror pairs)")
        n_draw = num_snapshots // 2 if symmetric else num_snapshots
        for _ in range((after // 2 if symmetric else after) * len(eigenvalues_tr)):
            box_muller_transform()
        for i in range(n_draw):
            disp_bohr = np.zeros(n_dof)
            for s, omega_val in enumerate(eigenvalues_tr):
                xi1, _ = box_muller_transform()
                if classical:
                    # TS3: classical amplitude (TDEP: A = sqrt(kBT/m) / omega), Bohr*sqrt(m_e);
                    # times 1/sqrt(m) below it becomes Bohr
                    A_prime_s = (1.0 / omega_val) * np.sqrt(k_B * self.temperature)
                else:
                    z = omega_val / (k_B * self.temperature)
                    n_s = 0.0 if z > 50 else 1.0 / (np.exp(z) - 1.0)
                    # Mass-independent part of the quantum amplitude, Bohr*sqrt(m_e)
                    A_prime_s = np.sqrt((2 * n_s + 1) / (2 * omega_val))
                disp_bohr += sqrt_inv_masses * (A_prime_s * xi1 * eigenvectors_tr[:, s])
            disp = self._remove_com(disp_bohr.reshape(n_atoms, 3), self.masses_au_atom) * bohr_to_A
            if mirror and i % 2:
                # TS1 (docs/NUMERICAL_NOTES.pdf): the mirror image -u of the previous
                # snapshot, so the first-order sampling noise cancels in each pair
                disp = -displacements[-1].T
            thermal_snapshot[i] = self.current_location + disp.reshape(-1)
            displacements.append(disp.T.copy())

        if common:
            np.random.set_state(outer_rng)
        if symmetric:
            # CS1 (docs/NUMERICAL_NOTES.pdf): the second half is the image of the first under
            # the jump symmetry, R on every displacement and the atom labels permuted, so
            # E(P x) = E(x) and the end of the jump has the energy of the start
            R, perm = np.asarray(symmetric[0], float), np.asarray(symmetric[1], int)
            for i in range(n_draw):
                ui = np.zeros_like(displacements[i])
                ui[:, perm] = R @ displacements[i]
                thermal_snapshot[n_draw + i] = self.current_location + ui.T.reshape(-1)
        return thermal_snapshot

    @staticmethod
    def _remove_com(u: np.ndarray, masses: np.ndarray) -> np.ndarray:
        """u (N, 3) in Bohr without its centre-of-mass displacement; masses (N,) in a.u."""
        return u - (u * masses[:, None]).sum(axis=0) / masses.sum()
