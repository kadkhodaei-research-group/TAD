"""WalkerDualGPToy: TAD (GP1 thermal sampling + GP2 acceleration) on a 2-D toy potential (run_dual_gp_toy.py).

The accurate energy and force at a position are the plain means over a cloud of thermal
snapshots (Gaussian displacements of variance k_B T / m per coordinate; TS2: one cloud, reused
everywhere); GP1 is trained on them as in TAD but never read. Each outer step trains GP2 on every
observation and relaxes the dimer on it; the end point is then evaluated on the cloud, with image
1 for the curvature. The walk, the observations, every cloud, the trainings and model states of
GP1 and GP2 go to the run archive (output_manager) at every outer step and at the end."""

from __future__ import annotations

import logging
import numpy as np
import numerics
from dimer import Dimer
from gp2_model import GP2
from gp1_model import GP1
from gp_base import pack_states
from output_manager import archive
from toy_model_interface import gp_atomic_info, saddle_index_confirmed, saddle_note
from thermal_sampling_utils import box_muller_transform

logger = logging.getLogger(__name__)

_kB_EV = 8.617333262e-5  # eV / K
_AU_TO_EV = 27.211396641308  # Hartree to eV
_AU_TO_ANG = 0.529177210903  # Bohr to Angstrom
_KB_AU = 3.1668114e-6  # Hartree / K

COLUMNS = "step         x         y      energy     |force|       E_GP2     |F_GP2|  curvature evals  GP1  GP2"


class WalkerDualGPToy:
    """Dual GP walker for 2D toy model potentials: GP1 thermal sampling around the current position for the
    accurate (thermal) values, GP2 for the relaxations in between."""

    def __init__(self, initial_position: np.ndarray, local_pes, equilibrium_position: np.ndarray = None,
                 temperature: float = 300.0, mass: float = 1.0, num_snapshots: int = 10, max_dimer_steps: int = 100,
                 rotation: str = "lbfgsext", translation: str = "lbfgs", dimer_sep: float = 0.01,
                 T_anglerot: float = 0.01, T_anglerot_init: float = 0.0873, max_dimer_rotations: int = 10,
                 num_init_rotations: int = 5, dimer_stopping_criteria: float = 0.01, step_size: float = 0.02, max_step_size: float = 0.05,
                 divisor_T_dimer_gp: float = 10.0, max_inner_iterations: int = 50, disp_max: float = 0.2,
                 use_gpu: bool = False) -> None:
        """local_pes: a ToyModelInterface. equilibrium_position: where the Hessian of the thermal-noise estimate is
        taken (default: the start). mass: of the thermal displacements, variance k_B T / mass per coordinate.
        max_dimer_steps: outer steps; max_inner_iterations: dimer steps per relaxation on GP2; step_size: the step
        along the dimer where the curvature is positive, max_step_size the longest step (and the cap of an outer
        step, T4)."""
        if len(initial_position) != 2:
            raise ValueError(f"Toy models expect 2D positions, got {len(initial_position)}D")
        self.initial_position = initial_position.copy()
        self.equilibrium_position = (initial_position if equilibrium_position is None else equilibrium_position).copy()
        self.local_pes = local_pes
        self.temperature = temperature
        self.mass = mass
        self.num_snapshots = num_snapshots
        self.max_dimer_steps = max_dimer_steps
        self.max_step_size = max_step_size
        self.dimer_sep = dimer_sep
        self.rotation = rotation
        self.translation = translation
        self.dimer_stopping_criteria = dimer_stopping_criteria
        self.T_anglerot = T_anglerot
        self.T_anglerot_init = T_anglerot_init
        self.max_dimer_rotations = max_dimer_rotations
        self.num_init_rotations = num_init_rotations
        self.divisor_T_dimer_gp = divisor_T_dimer_gp
        self.max_inner_iterations = max_inner_iterations
        self.disp_max = disp_max
        self.use_gpu = use_gpu
        self.param_trans = np.array([[step_size, max_step_size]])
        self.eval_count = 0   # direct (0 K) evaluations of the potential
        self.gp1_eval_count = 0   # thermal (cloud) evaluations
        self.gp2_eval_count = 0   # GP2 predictions
        self.thermal_eval_count = 0   # snapshots evaluated
        self.atomic_info = gp_atomic_info(self.local_pes.pes.domain)
        self.gp1, self.gp1_initialized = None, False
        self.gp2, self.gp2_initialized = None, False
        self.training_positions, self.training_energies, self.training_forces = [], [], []   # the observations
        self.energy_reference = None   # the cloud mean at the start
        self.table_history = []   # one row per outer step (COLUMNS)
        self.trajectory = []   # (position, energy, forces) at the start and at every end point
        self.gp2_forces = []   # GP2's force at each of them (NaN where GP2 had none)
        self.rejected_end_points = []   # T7: end points that were not first-order saddles
        self.clouds = []   # every thermal cloud: context, step, centre, positions, energies, forces
        self.step = 0
        self.dimer = None
        self.min_force_achieved = float('inf')
        self._calculate_thermal_noise()
        # legacy convergence (accurate-convergence off): a force minimum near a known V8 saddle ends the search
        self.at_saddle_count = 0
        self.min_force_at_saddle = float('inf')
        self.saddle_position = None
        self.force_history = []

    def _calculate_thermal_noise(self) -> None:
        """GP1's fixed noise (force, energy) as TRGP1 estimates it: from the Hessian at the equilibrium position,
        its modes' quantum heat capacity and the mean square displacement of num_snapshots random-phase snapshots
        (thermal_noise, thermal_info)."""
        hessian = self._calculate_hessian(self.equilibrium_position)
        eigenvalues, eigenvectors = np.linalg.eigh(hessian)
        frequencies = np.sqrt(np.abs(eigenvalues))
        Cv_dimensionless = self._calculate_heat_capacity(frequencies)
        displacements = []
        for _ in range(self.num_snapshots):
            displacement = np.zeros(2)
            for omega, evec in zip(frequencies, eigenvectors.T):
                if omega > 1e-6:  # Skip zero modes
                    x = omega / (_KB_AU * self.temperature)
                    if x < 50:
                        n_thermal = 1 / (np.exp(x) - 1)  # Bose-Einstein
                        amplitude = np.sqrt(2 * n_thermal + 1) / np.sqrt(omega)
                    else:
                        amplitude = 0.0
                    phase = np.random.uniform(0, 2 * np.pi)
                    displacement += amplitude * np.cos(phase) * evec
            displacements.append(displacement)
        displacements = np.array(displacements)
        average_u_squared = np.mean(np.linalg.norm(displacements, axis=1) ** 2)
        average_u_squared_ang = average_u_squared * _AU_TO_ANG ** 2
        kB_T = _kB_EV * self.temperature  # eV
        sigma_E = kB_T * np.sqrt(Cv_dimensionless)   # energy fluctuations
        if average_u_squared_ang > 1e-10:
            sigma_F = sigma_E / np.sqrt(average_u_squared_ang)
        else:
            # every mode frozen: the classical harmonic <u^2> = kT / (m omega^2) at the mean frequency
            avg_freq = np.mean([f for f in frequencies if f > 1e-6])
            if avg_freq > 0:
                k_eff = avg_freq ** 2 * _AU_TO_EV / (_AU_TO_ANG ** 2)
                sigma_F = np.sqrt(k_eff * kB_T)
            else:
                sigma_F = 0.0
            if numerics.enabled('toy-noise-floor'):
                # T2 (docs/NUMERICAL_NOTES.pdf): every mode is frozen, so the quantum Cv
                # and sigma_E are 0 (and GP1 cannot train); use the classical limit
                # Cv = number of modes, like the force noise above.
                sigma_E = kB_T * np.sqrt(float(np.sum(frequencies > 1e-6)))
        self.thermal_noise = (sigma_F, sigma_E)
        self.thermal_info = {'frequencies': frequencies, 'Cv_dimensionless': Cv_dimensionless,
                             'average_u_squared': average_u_squared_ang, 'eigenvalues': eigenvalues,
                             'eigenvectors': eigenvectors, 'hessian': hessian * _AU_TO_EV / (_AU_TO_ANG ** 2)}

    def _calculate_hessian(self, position: np.ndarray) -> np.ndarray:
        """The Hessian at position from central differences of the force (1e-5), symmetrised, in atomic units."""
        h = 1e-5
        hessian = np.zeros((2, 2))
        for i in range(2):
            pos_plus, pos_minus = position.copy(), position.copy()
            pos_plus[i] += h
            pos_minus[i] -= h
            f_plus = self.local_pes.first_derivative(pos_plus)
            f_minus = self.local_pes.first_derivative(pos_minus)
            for j in range(2):
                hessian[i, j] = -(f_plus[j] - f_minus[j]) / (2 * h)
        hessian = 0.5 * (hessian + hessian.T)
        return hessian * (_AU_TO_ANG ** 2) / _AU_TO_EV

    def _calculate_heat_capacity(self, frequencies: np.ndarray) -> float:
        """The modes' quantum heat capacity in units of k_B."""
        Cv_total = 0.0
        for omega in frequencies:
            if omega > 1e-6:  # Skip zero modes
                x = omega / (_KB_AU * self.temperature)
                if x < 1e-6:  # High temperature limit
                    Cv_mode = 1.0
                elif x < 50:
                    exp_x = np.exp(x)
                    Cv_mode = (x ** 2) * exp_x / ((exp_x - 1) ** 2)
                else:  # Low temperature limit
                    Cv_mode = 0.0
                Cv_total += Cv_mode
        return Cv_total

    def _init_dimer(self) -> None:
        """The dimer on the thermal surface. Version 1.x drew a random start orientation here that Dimer never
        took (its constructor has no such argument): the draw stays, so that the random sequence is the one of the
        goldens; the orientation is set along the start force in _initial_rotations."""
        np.random.rand()
        self.dimer = Dimer(x=self.initial_position.copy(), force_func=self._force_func, dimer_sep=self.dimer_sep,
                           rotation_method=self.rotation, translation=self.translation,
                           max_dimer_rotations=self.max_dimer_rotations, T_anglerot=self.T_anglerot,
                           T_anglerot_init=self.T_anglerot_init, num_iter_initrot=self.num_init_rotations,
                           param_trans=self.param_trans,
                           dimer_stopping_criteria=0.0 if numerics.enabled('saddle-convergence') else self.dimer_stopping_criteria)

    def _thermal(self) -> bool:
        """Whether the accurate values are cloud means: from the start with T5, else once GP1 has been trained."""
        return self.gp1_initialized or numerics.enabled('toy-thermal-start')

    def _cloud(self, position: np.ndarray, context: str) -> tuple:
        """The thermal cloud around position: its snapshots, their energies and forces (recorded for the archive)."""
        snapshots = np.array(self._generate_thermal_snapshots_2d(position))
        energies = np.array([self.local_pes.scaler_y_value(s) for s in snapshots])
        forces = np.array([self.local_pes.first_derivative(s) for s in snapshots])
        self.thermal_eval_count += len(snapshots)
        self.clouds.append({'context': context, 'step': self.step, 'centre': np.array(position, dtype=float),
                            'positions': snapshots, 'energies': energies, 'forces': forces})
        return snapshots, energies, forces

    def _force_func(self, position: np.ndarray) -> np.ndarray:
        """The dimer's force: the cloud mean (T5: from the start), else the potential's."""
        position = position.ravel()
        if self._thermal():
            _, _, forces = self._cloud(position, 'force')
            self.gp1_eval_count += 1
            return np.mean(forces, axis=0)
        self.eval_count += 1
        return self.local_pes.first_derivative(position)

    def _generate_thermal_snapshots_2d(self, position: np.ndarray) -> list:
        """num_snapshots Gaussian displacements of width sqrt(k_B T / m) per coordinate around position (TS1: in
        mirror pairs; TS2: the same cloud everywhere, drawn at the first call)."""
        snapshots = []
        thermal_scale = np.sqrt(_kB_EV * self.temperature / self.mass)
        if numerics.enabled('common-snapshots') and getattr(self, '_displacements', None) is not None:
            return [position + d for d in self._displacements]  # TS2: the same cloud everywhere
        for i in range(self.num_snapshots):
            dx, dy = box_muller_transform(0.0, thermal_scale)
            displacement = np.array([dx, dy])
            if i % 2 and numerics.enabled('antithetic-snapshots'):
                displacement = position - snapshots[-1]  # TS1: mirror of the previous snapshot
            snapshots.append(position + displacement)
        if numerics.enabled('common-snapshots'):
            self._displacements = [s - position for s in snapshots]
        return snapshots

    def _force_func_gp2(self, position: np.ndarray) -> np.ndarray:
        """The dimer's force on GP2."""
        return self._gp2_evaluate(position.ravel())[1]

    def _gp2_evaluate(self, position: np.ndarray) -> tuple:
        """(energy, forces) of GP2 at the 2-D position (GP2 works in 3-D, z = 0)."""
        if not self.gp2_initialized:
            raise RuntimeError("GP2 not initialized")
        energy, forces, _, _ = self.gp2.predict(np.array([[position[0], position[1], 0.0]]))
        self.gp2_eval_count += 1
        return float(energy[0]), forces[0, :2]

    def _add_observation(self, position: np.ndarray, energy: float, forces: np.ndarray) -> None:
        self.training_positions.append(position.copy())
        self.training_energies.append(energy)
        self.training_forces.append(forces.copy())

    def _training_data(self) -> list:
        """The observations as GP1 and GP2 take them: 3-D positions and forces, z = 0."""
        n = len(self.training_positions)
        return [np.column_stack([np.array(self.training_positions), np.zeros(n)]), np.array(self.training_energies),
                np.column_stack([np.array(self.training_forces), np.zeros(n)])]

    def _train_gp1(self) -> None:
        """Train GP1 (fixed noise, thermal_noise) on every observation."""
        if not self.training_positions:
            return
        training_data = self._training_data()
        try:
            if self.gp1 is None:
                self.gp1 = GP1(current_location=np.array([*self.equilibrium_position, 0.0]), temperature=self.temperature,
                               mass=self.mass, local_pes=self.local_pes, atomic_info=self.atomic_info,
                               noise_model="fixed", use_gpu=self.use_gpu)
                self.gp1.model_type = "MultitaskGPModel_rbf_atomic"
                self.gp1.energy_reference = self.energy_reference
            self.gp1.train(training_data=training_data, thermal_noise=self.thermal_noise, model_name="GP1")
            self.gp1_initialized = True
        except Exception as e:
            logger.exception(f"GP1 training failed: {e}")

    def _train_gp2(self) -> None:
        """Train GP2 on every observation (at least 3)."""
        n_points = len(self.training_positions)
        if n_points == 0:
            return
        if n_points < 3:
            self.gp2_initialized = False
            return
        training_data = self._training_data()
        try:
            if self.gp2 is None:
                self.gp2 = GP2(training_data=training_data, atomic_info=self.atomic_info, use_gpu=self.use_gpu)
                self.gp2.model_type = "MultitaskGPModel_rbf_atomic"
                # L1's floor (0.3, for crystal descriptors) is ~10x the length scale this GP2 learns on V8 after its first
                # trainings (0.014-0.09): held at it, GP2 was too smooth for the V8 runs to converge (docs/NUMERICAL_NOTES.pdf, L1)
                self.gp2.numerical_fixes = numerics.active() - {'length-scale-floor'}
                self.gp2.energy_reference = self.energy_reference
            else:
                self.gp2.training_data = training_data
            self.gp2.train(training_data=self.gp2.training_data, thermal_noise=None, model_name="GP2")
            self.gp2_initialized = True
        except Exception as e:
            logger.exception(f"GP2 training failed: {e}")

    def _evaluate_position(self, position: np.ndarray) -> tuple:
        """(position, energy from the reference, forces): the cloud means around position (T5: from the start,
        else once GP1 is trained), or the potential's values at it."""
        if self._thermal():
            positions, energies, forces = self._cloud(position, 'evaluation')
            position = np.mean(positions, axis=0)
            energy = np.mean(energies)
            force = np.mean(forces, axis=0)
            self.gp1_eval_count += 1
        else:
            energy = self.local_pes.scaler_y_value(position)
            force = self.local_pes.first_derivative(position)
            self.eval_count += 1
        if self.energy_reference is not None:
            energy = energy - self.energy_reference
        return position, energy, force

    def _row(self, step: int, position: np.ndarray, energy: float, forces: np.ndarray, curvature: float,
             gp2=None) -> None:
        """Append the step's table row; gp2: GP2's (energy, forces) at the position, if it has them."""
        self.gp2_forces.append(np.full(2, np.nan) if gp2 is None else gp2[1])
        self.table_history.append({
            'Step': step, 'Position_X': position[0], 'Position_Y': position[1], 'Energy': energy,
            'Force_Mag': np.linalg.norm(forces), 'Curvature': curvature, 'Evaluations': self.eval_count,
            'GP1_Evaluations': self.gp1_eval_count, 'GP2_Evaluations': self.gp2_eval_count,
            'GP2_Energy': None if gp2 is None else gp2[0],
            'GP2_Force_Mag': None if gp2 is None else np.linalg.norm(gp2[1])})

    def _print_row(self, note: str = '') -> None:
        r = self.table_history[-1]
        cell = lambda v, w, p: ('---' if v is None or v != v else f"{v:.{p}f}").rjust(w)
        print(f"{r['Step']:4d} {r['Position_X']:9.4f} {r['Position_Y']:9.4f} {r['Energy']:11.6f} {r['Force_Mag']:11.6f} "
              f"{cell(r['GP2_Energy'], 11, 6)} {cell(r['GP2_Force_Mag'], 11, 6)} {cell(r['Curvature'], 10, 3)} "
              f"{r['Evaluations']:5d} {r['GP1_Evaluations']:4d} {r['GP2_Evaluations']:4d}  {note}".rstrip(), flush=True)

    def _initial_rotations(self) -> None:
        """The start orientation (along the start force, random at a stationary point) and the two observations
        the first GP2 training needs besides the start: the start and image 1, each evaluated (the start again)."""
        init_forces = self.training_forces[0]
        if np.linalg.norm(init_forces) > 1e-10:
            orient_1d = init_forces / np.linalg.norm(init_forces)
        else:
            orient_1d = np.random.randn(2)
            orient_1d = orient_1d / np.linalg.norm(orient_1d)
        self.dimer.orient = orient_1d.reshape(1, -1)
        x0 = self.dimer.x
        x1 = x0 + self.dimer_sep * self.dimer.orient[0]
        x0, e0, f0 = self._evaluate_position(x0)
        x1, e1, f1 = self._evaluate_position(x1)
        self.dimer.x = x0
        self._add_observation(x0, e0, f0)
        self._add_observation(x1, e1, f1)

    def _curvature(self, F0, F1) -> float:
        """Curvature along the dimer from the forces at the centre (F0) and image 1 (F1):
        (F0 - F1).o / sep (P1, docs/NUMERICAL_NOTES.pdf); legacy reported twice that."""
        tau = self.dimer.orient[0]
        if not numerics.enabled('gp2-dimer-curvature'):
            return -2 * np.dot(F1 - F0, tau) / self.dimer_sep
        return np.dot(F0 - F1, tau) / self.dimer_sep

    def _relaxation_phase(self) -> tuple:
        """One outer step: GP1 and GP2 trained on every observation, the dimer relaxed on GP2 (at most
        max_inner_iterations steps; before GP2 exists the position is only evaluated again), the outer step capped
        (T4: at max_step_size; legacy: at 0.1 |F|, at most 0.2), the end point evaluated on the cloud with image 1
        for the curvature. Returns (R, E_R, G_R, maxF_R, curvature, maxF_gp_final)."""
        current_pos = self.dimer.x.copy()
        current_force = self._force_func(current_pos)
        current_force_mag = np.linalg.norm(current_force)
        current_curv = self._curvature(current_force, self._force_func(current_pos + self.dimer_sep * self.dimer.orient[0]))
        # legacy: under CV1 the accurate force decides, and these GP-force shortcuts freeze a walker next to the saddle
        shortcuts = not numerics.enabled('accurate-convergence')
        if shortcuts and current_curv < 0 and current_force_mag < self.dimer_stopping_criteria * 1.5:
            R_avg, E_R, G_R = self._evaluate_position(current_pos)   # already at a saddle: no relaxation
            return R_avg, E_R, G_R, current_force_mag, current_curv, current_force_mag
        self._train_gp1()
        self._train_gp2()
        if not self.gp2_initialized:   # too few observations yet: the position evaluated again
            R_final, E_R, G_R = self._evaluate_position(self.dimer.x.copy())
            maxF_R = np.linalg.norm(G_R)
            self.min_force_achieved = min(self.min_force_achieved, maxF_R)
            self._add_observation(R_final, E_R, G_R)
            self.dimer.force_func = self._force_func
            F0 = self._force_func(R_final)
            F1 = self._force_func(R_final + self.dimer_sep * self.dimer.orient[0])
            return R_final, E_R, G_R, maxF_R, self._curvature(F0, F1), None
        if self.min_force_achieved < float('inf'):
            gp_convergence_threshold = max(self.dimer_stopping_criteria, self.min_force_achieved / self.divisor_T_dimer_gp)
        else:
            gp_convergence_threshold = self.dimer_stopping_criteria
        if numerics.enabled('translation-memory-reset'):
            # DM1 (docs/NUMERICAL_NOTES.pdf): the L-BFGS steps and force differences stored by the last relaxation
            # belong to another GP2 surface
            self.dimer._reset_trans_memory()
        maxF_gp_final = None
        curv = None
        max_inner = min(10, self.max_inner_iterations) if self.min_force_achieved < 0.1 else self.max_inner_iterations
        for inner_iter in range(max_inner):
            R = self.dimer.x.copy()
            self.dimer.force_func = self._force_func_gp2
            F0 = self._force_func_gp2(self.dimer.x)
            F1 = self._force_func_gp2(self.dimer.x + self.dimer_sep * self.dimer.orient[0])
            curv = self._curvature(F0, F1)
            self.dimer.param_trans = self.param_trans
            current_force_mag = np.linalg.norm(F0)
            if shortcuts and curv < 0 and current_force_mag < self.dimer_stopping_criteria * 2:
                R_new = R   # legacy: at a saddle with a low force, no step
            else:
                self.dimer.run()
                R_after_step = self.dimer.x.copy()
                if curv < 0:   # legacy's steps away from a saddle: frozen after a stay there, else scaled down
                    step_size = np.linalg.norm(R_after_step - R)
                    if self.at_saddle_count > 0:
                        R_new = R + 0.01 * (R_after_step - R)
                        self.dimer.x = R_new
                    elif step_size > 0.01 and current_force_mag < 0.1:
                        scale = min(0.1, self.dimer_stopping_criteria / current_force_mag)
                        R_new = R + scale * (R_after_step - R)
                        self.dimer.x = R_new
                    else:
                        R_new = R_after_step
                else:
                    R_new = R_after_step
            E_gp, G_gp = self._gp2_evaluate(R_new)
            maxF_gp = np.linalg.norm(G_gp)
            if shortcuts and curv < 0 and maxF_gp < self.dimer_stopping_criteria * 2:
                maxF_gp_final = maxF_gp
                break
            if numerics.enabled('saddle-convergence') and curv >= 0:
                continue  # CV2: a small GP2 force at the start minimum is not a saddle
            if maxF_gp < gp_convergence_threshold:
                break   # converged on GP2 (maxF_gp_final stays None unless the force is below the criterion)
            if maxF_gp < self.dimer_stopping_criteria:
                maxF_gp_final = maxF_gp
                break
        # the outer step capped
        R_final = self.dimer.x.copy()
        R_start = self.trajectory[-1][0] if self.trajectory else self.initial_position
        displacement = R_final - R_start
        step_size = np.linalg.norm(displacement)
        current_force_mag = np.linalg.norm(self.trajectory[-1][2]) if self.trajectory else 2.0
        max_allowed_step = min(0.2, 0.1 * current_force_mag)  # Scale with force magnitude
        if numerics.enabled('toy-step-cap'):
            max_allowed_step = self.max_step_size  # T4: 0.1 |F| is 0 at a relaxed start
        if step_size > max_allowed_step:
            scale = max_allowed_step / step_size
            R_final = R_start + scale * displacement
            self.dimer.x = R_final
        R_avg, E_R, G_R = self._evaluate_position(R_final)
        force_mag_before = np.linalg.norm(self.local_pes.first_derivative(R_final))
        if curv is not None and curv < 0 and force_mag_before < 0.05:
            # near a saddle the end point is not moved to the cloud's mean position: evaluated again where it is
            _, E_R, G_R = self._evaluate_position(R_final)
        else:
            R_final = R_avg
        maxF_R = np.linalg.norm(G_R)
        self.min_force_achieved = min(self.min_force_achieved, maxF_R)
        self._add_observation(R_final, E_R, G_R)
        self.dimer.force_func = self._force_func
        F0 = self._force_func(R_final)
        F1 = self._force_func(R_final + self.dimer_sep * self.dimer.orient[0])
        return R_final, E_R, G_R, maxF_R, self._curvature(F0, F1), maxF_gp_final

    def run_dimer(self) -> dict:
        """The search; returns the verdict recorded in run.json (the archive holds the walk)."""
        self._init_dimer()
        self.min_force_achieved = float('inf')
        _, energies, _ = self._cloud(self.initial_position, 'reference')   # the reference: the cloud mean at the start
        self.energy_reference = np.mean(energies)
        pos_avg, E_init, G_init = self._evaluate_position(self.initial_position)
        self.initial_position = pos_avg  # the start: the cloud's mean position
        self._add_observation(self.initial_position, E_init, G_init)
        self.trajectory.append((self.initial_position.copy(), E_init, G_init.copy()))
        self._initial_rotations()
        self._row(0, self.initial_position, E_init, G_init, 0.0)
        self._print_row()
        converged = False
        curvature = None
        for step in range(1, self.max_dimer_steps + 1):
            self.step = step
            last_pos, last_e, last_f = self.trajectory[-1]
            if np.linalg.norm(last_f) < self.dimer_stopping_criteria:   # a small force at the last end point:
                F0 = self._force_func(last_pos)                           # its curvature decides before any relaxation
                F1 = self._force_func(last_pos + self.dimer_sep * self.dimer.orient[0])
                curvature = self._curvature(F0, F1)  # the final curvature if it converges here
                rejected = len(self.rejected_end_points)
                # Negative curvature confirms saddle; T7: a first-order one
                if curvature < 0 and saddle_index_confirmed(self._force_func, last_pos, self.dimer_sep, step - 1,
                                                            self.rejected_end_points):
                    converged = True
                    print(f"      converged at the end point of step {step - 1} (curvature {curvature:.3f})", flush=True)
                    break
                note = saddle_note(self.rejected_end_points, rejected)
                if note:
                    print(f"      end point of step {step - 1}: {note}", flush=True)
            try:
                R, E_R, G_R, maxF_R, curvature, maxF_gp_final = self._relaxation_phase()
            except Exception as e:
                logger.exception(f"Relaxation phase failed: {e}")
                break
            self.trajectory.append((R.copy(), E_R, G_R.copy()))
            self.dimer.x = R.copy()
            try:
                gp2 = self._gp2_evaluate(R)
            except Exception:
                gp2 = None
            self._row(step, R, E_R, G_R, curvature, gp2)
            # version 1.x drew a cloud here for its per-step figure (gone): the draw stays, so that the random
            # sequence of a run without TS2 is the one of the goldens (with TS2 the cloud is fixed, nothing is drawn)
            self._generate_thermal_snapshots_2d(R)
            self.force_history.append(maxF_R)
            note = ''
            if numerics.enabled('accurate-convergence'):
                # CV1/CV2 (docs/NUMERICAL_NOTES.pdf): the accurate (thermal) force and the curvature
                # of the end point decide; no GP-force test and no shortcut near saddle positions
                # known in advance (below, legacy). T7: a first-order saddle
                rejected = len(self.rejected_end_points)
                if maxF_R < self.dimer_stopping_criteria and (
                        curvature < 0 or not numerics.enabled('saddle-convergence')) and saddle_index_confirmed(
                        self._force_func, R, self.dimer_sep, step, self.rejected_end_points):
                    converged = True
                note = saddle_note(self.rejected_end_points, rejected)
            else:
                converged = self._legacy_converged(R, maxF_R, curvature, maxF_gp_final)
            self._print_row('converged' if converged else note)
            self.save()
            if converged:
                break
        self.save()
        R, energy, forces = self.trajectory[-1]
        return dict(converged=converged, steps=len(self.trajectory) - 1, evaluations=self.eval_count,
                    thermal_evaluations=self.thermal_eval_count, gp1_evaluations=self.gp1_eval_count,
                    gp2_evaluations=self.gp2_eval_count, final_position=R.tolist(), final_energy=float(energy),
                    final_force=float(np.linalg.norm(forces)), final_curvature=curvature,
                    energy_reference=self.energy_reference)

    def _legacy_converged(self, R, maxF_R, curvature, maxF_gp_final) -> bool:
        """Version 1.x's end of the search: a force minimum passed within 0.15 of a saddle of V8 (whatever the
        potential), the GP2 force of a converged relaxation or the accurate force below the criterion, or negative
        curvature with an accurate force below 0.1."""
        near_saddle = any(np.linalg.norm(R - np.array(saddle)) < 0.15 for saddle in
                          [(0, 0), (1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (-1, -1), (1, -1), (-1, 1)])
        if near_saddle and len(self.force_history) >= 2 and maxF_R < 1.0:
            if self.min_force_at_saddle > maxF_R:
                self.min_force_at_saddle = maxF_R
                self.saddle_position = R.copy()
                self.at_saddle_count = 0
            elif maxF_R > self.min_force_at_saddle * 1.2:  # Forces increased by 20%
                self.at_saddle_count += 1
                if self.at_saddle_count >= 2:
                    return True
        if maxF_gp_final is not None and maxF_gp_final < self.dimer_stopping_criteria:
            return True
        return maxF_R < self.dimer_stopping_criteria or (curvature < 0 and maxF_R < 0.1)

    def save(self) -> None:
        """Write the run archive: the walk (the table, the start and every end point with GP2's forces there), the
        observations, every thermal cloud and the trainings and model states of GP1 and GP2."""
        a = archive()
        a['walk'] = {'table': self.table_history, 'rejected': self.rejected_end_points}
        R, E, G = (np.array(v) for v in zip(*self.trajectory))
        a.group('walk', R=R, E=E, G=G, G_gp2=np.array(self.gp2_forces))
        a.group('obs', positions=np.array(self.training_positions), energies=np.array(self.training_energies),
                forces=np.array(self.training_forces))
        a['cloud'] = [{k: c[k] for k in ('context', 'step', 'centre')} for c in self.clouds]
        a.group('cloud', **{k: np.array([c[k] for c in self.clouds]) for k in ('positions', 'energies', 'forces')})
        for name, gp in (('gp1', self.gp1), ('gp2', self.gp2)):
            if gp is not None and gp.states:   # the model's parameters after each training, one row per training
                rows, layout = pack_states(gp.states)
                a[name] = {'trainings': gp.trainings, 'layout': layout}
                a[f'{name}/states'] = rows
        a.save()
