"""WalkerGP2DimerToy: the GP2-accelerated dimer method on a 2-D toy potential (run_gp2_dimer_toy.py).

Each outer step trains GP2 on every observation so far and relaxes the dimer on it; the end
point is then evaluated on the potential (one more observation) together with image 1, for the
curvature. The walk, the observations, GP2's trainings and model states go to the run archive
(output_manager) at every outer step and at the end."""

from __future__ import annotations

import logging
import numpy as np
import numerics
from dimer import Dimer
from gp2_model import GP2
from gp_base import pack_states, train_multitask_gp_toy_model
from output_manager import archive
from toy_model_interface import gp_atomic_info, saddle_index_confirmed, saddle_note

logger = logging.getLogger(__name__)

COLUMNS = "step         x         y      energy     |force|       E_GP2     |F_GP2|  curvature inner evals  GP2"


def _convergence_force(forces: np.ndarray) -> float:
    """The force that the convergence tests compare with their thresholds: its norm (T6, docs/NUMERICAL_NOTES.pdf),
    as in the pure-dimer and dual-GP toys; legacy: its largest component."""
    return np.linalg.norm(forces) if numerics.enabled('toy-force-norm') else np.max(np.abs(forces))


class WalkerGP2DimerToy:
    """GP2-accelerated dimer method for 2D toy model potentials."""

    def __init__(self, initial_position: np.ndarray, local_pes, max_dimer_steps: int = 100, rotation: str = "lbfgsext",
                 translation: str = "lbfgs", dimer_sep: float = 0.01, T_anglerot: float = 0.01,
                 T_anglerot_init: float = 0.0873, T_anglerot_gp: float = 0.01, max_dimer_rotations: int = 10,
                 num_init_rotations: int = 5, num_iter_rot_gp: int = 10, dimer_stopping_criteria: float = 0.01,
                 step_size: float = 0.02, max_step_size: float = 0.05, divisor_T_dimer_gp: float = 10.0,
                 max_inner_iterations: int = 50, disp_max: float = 0.2,
                 model_type: str = "MultitaskGPModel_rbf_atomic", use_gpu: bool = False) -> None:
        """local_pes: a ToyModelInterface. max_dimer_steps: outer steps (relaxations on GP2), max_inner_iterations:
        dimer steps per relaxation, disp_max: a relaxation ends this far from the nearest observation; 0.1 x
        step_size is the step along the dimer where the curvature is positive, max_step_size the longest step on
        GP2; T_anglerot_gp, num_iter_rot_gp: the rotations on GP2; model_type: 'MultitaskGPModel_rbf_atomic' or
        'MultitaskGPModel' (gp_base.train_multitask_gp_toy_model)."""
        if len(initial_position) != 2:
            raise ValueError(f"Toy models expect 2D positions, got {len(initial_position)}D")
        self.initial_position = initial_position.copy()
        self.local_pes = local_pes
        self.max_dimer_steps = max_dimer_steps
        self.max_step_size = max_step_size
        self.dimer_sep = dimer_sep
        self.dimer_stopping_criteria = dimer_stopping_criteria
        self.T_anglerot_init = T_anglerot_init
        self.T_anglerot_gp = T_anglerot_gp
        self.num_init_rotations = num_init_rotations
        self.num_iter_rot_gp = num_iter_rot_gp
        self.divisor_T_dimer_gp = divisor_T_dimer_gp
        self.max_inner_iterations = max_inner_iterations
        self.disp_max = disp_max
        self.model_type = model_type
        self.use_gpu = use_gpu
        self.eval_count = 0   # evaluations of the potential
        self.gp2_eval_count = 0   # GP2 predictions
        self.gp2 = None
        self.gp2_initialized = False
        self.training_positions, self.training_energies, self.training_forces = [], [], []   # the observations
        self.dimer = Dimer(x=initial_position, force_func=self._force_func_true, dimer_sep=dimer_sep,
                           rotation_method=rotation, translation=translation, opt_type="gp2_dimer",
                           max_dimer_rotations=max_dimer_rotations, T_anglerot=T_anglerot,
                           T_anglerot_init=T_anglerot_init, num_iter_initrot=num_init_rotations,
                           param_trans=np.array([[step_size * 0.1, max_step_size]]),
                           dimer_stopping_criteria=dimer_stopping_criteria)
        self.bigiter = 0   # outer steps
        self.converged = False
        self.trajectory = []   # (position, energy, forces) at the start and at every end point
        self.gp2_forces = []   # GP2's force at each of them (NaN before GP2 exists)
        self.rejected_end_points = []   # T7: end points that were not first-order saddles
        self.energy_reference = None   # the start's energy
        self.table_history = []   # one row per outer step (COLUMNS)
        self.E_R_acc, self.maxF_R_acc = [], []   # accurate energy and force at the end points
        self.E_R_gp, self.maxF_R_gp = [], []   # GP2 energy and force at every inner step
        self.obs_at = []   # inner steps of each relaxation

    def _force_func_true(self, position: np.ndarray) -> np.ndarray:
        self.eval_count += 1
        return self.local_pes.first_derivative(position.ravel())

    def _force_func_gp(self, position: np.ndarray) -> np.ndarray:
        """The dimer's force on GP2."""
        self.gp2_eval_count += 1
        return self._gp_evaluate(position.ravel())[1]

    def _gp_evaluate(self, position: np.ndarray) -> tuple:
        """(energy, forces) of GP2 at the 2-D position (GP2 works in 3-D, z = 0)."""
        if not self.gp2_initialized:
            raise RuntimeError("GP2 not initialized")
        energy, forces, _, _ = self.gp2.predict(np.array([[position[0], position[1], 0.0]]))
        return energy.item(), forces[0, :2]

    def _add_observation(self, position: np.ndarray, energy: float, forces: np.ndarray) -> None:
        self.training_positions.append(position.copy())
        self.training_energies.append(energy)
        self.training_forces.append(forces.copy())

    def _train_gp2(self) -> None:
        """Train GP2 on every observation (3-D positions and forces, z = 0)."""
        n_points = len(self.training_positions)
        if n_points == 0:
            return
        training_data = [np.column_stack([np.array(self.training_positions), np.zeros(n_points)]),
                         np.array(self.training_energies),
                         np.column_stack([np.array(self.training_forces), np.zeros(n_points)])]
        try:
            if self.gp2 is None:
                self.gp2 = GP2(training_data=training_data, atomic_info=gp_atomic_info(self.local_pes.pes.domain),
                               use_gpu=self.use_gpu)
                self.gp2.model_type = self.model_type
                # L1's floor (0.3, for crystal descriptors) is ~10x the length scale this GP2 learns on V8 after its first
                # trainings (0.014-0.09): held at it, GP2 was too smooth for the V8 runs to converge (docs/NUMERICAL_NOTES.pdf, L1)
                self.gp2.numerical_fixes = numerics.active() - {'length-scale-floor'}
                self.gp2.energy_reference = self.energy_reference
            else:
                self.gp2.training_data = training_data
            if self.model_type == 'MultitaskGPModel':
                train_multitask_gp_toy_model(self.gp2, training_data=self.gp2.training_data, thermal_noise=None,
                                             model_name="GP2")
            else:
                self.gp2.train(training_data=self.gp2.training_data, thermal_noise=None, model_name="GP2")
            self.gp2_initialized = True
        except Exception as e:
            logger.exception(f"GP2 training failed: {e}")

    def _evaluate_position(self, position: np.ndarray) -> tuple:
        """(energy from the reference, forces) of the potential at position; the first call sets the reference."""
        energy = self.local_pes.scaler_y_value(position)
        if self.energy_reference is None:
            self.energy_reference = energy
            if self.gp2 is not None:
                self.gp2.energy_reference = self.energy_reference
        forces = self.local_pes.first_derivative(position)
        self.eval_count += 1
        return energy - self.energy_reference, forces

    def _relaxation_phase(self) -> tuple:
        """One outer step: GP2 trained on every observation, the dimer relaxed on it (at most max_inner_iterations
        steps, each at most max_step_size long, scaled down near the domain's edges and clipped to it; an oscillation,
        a stay at an edge or a step further than disp_max from every observation ends it), the end point evaluated
        on the potential with image 1 for the curvature. Returns (R, E_R, G_R, maxF_R, curvature, maxF_gp_final)."""
        self._train_gp2()
        if self.divisor_T_dimer_gp > 0 and len(self.maxF_R_acc) > 0:
            T_dimer_gp = max(min(self.maxF_R_acc) / self.divisor_T_dimer_gp, self.dimer_stopping_criteria / 10.0)
        else:
            T_dimer_gp = self.dimer_stopping_criteria / 10.0
        T_dimer_gp = max(T_dimer_gp, 0.01)
        R = self.dimer.x.copy()
        orient = self.dimer.orient.copy() if self.dimer.orient is not None else None
        # CV2 (docs/NUMERICAL_NOTES.pdf), as in walker_tad.py: forget the curvature of the last end point, and let
        # the walker alone decide convergence (the Dimer would not even rotate where the GP2 force is small, e.g.
        # at the start minimum)
        saddle_convergence = numerics.enabled('saddle-convergence')
        if saddle_convergence:
            self.dimer.__dict__.pop('Curv', None)
        self.dimer.force_func = self._force_func_gp
        self.dimer.dimer_stopping_criteria = 0.0 if saddle_convergence else T_dimer_gp
        self.dimer.T_anglerot = self.T_anglerot_gp
        self.dimer.max_dimer_rotations = self.num_iter_rot_gp
        if numerics.enabled('translation-memory-reset'):
            # DM1 (docs/NUMERICAL_NOTES.pdf): the L-BFGS steps and force differences stored by the last relaxation
            # belong to another GP2 surface
            self.dimer._reset_trans_memory()
        domain = self.local_pes.pes.domain
        converged = False
        inner_iter = 0
        position_history = []   # the last five positions, for the oscillation test
        for inner_iter in range(self.max_inner_iterations):
            E_gp, G_gp = self._gp_evaluate(R)
            maxF_gp = _convergence_force(G_gp)
            self.E_R_gp.append(E_gp)
            self.maxF_R_gp.append(maxF_gp)
            # CV2: not before the dimer has measured negative curvature here; a small GP2 force at the start
            # minimum is not a saddle
            if maxF_gp < T_dimer_gp and (getattr(self.dimer, 'Curv', 0.0) < 0 or not saddle_convergence):
                converged = True
                break
            self.dimer.x = R.copy()
            if orient is not None:
                self.dimer.orient = orient.copy()
            try:
                self.dimer.run()
                R_new = self.dimer.x.copy()
                step_size = np.linalg.norm(R_new - R)
                if step_size > self.max_step_size:
                    R_new = R + (R_new - R) / step_size * self.max_step_size
            except Exception as e:
                logger.exception(f"Dimer step failed on GP: {e}")
                break
            # within 0.1 of an edge the step is scaled by the distance to it (at least a tenth), then clipped inside
            margin = 0.1
            if any(R_new[i] < domain[i][0] + margin or R_new[i] > domain[i][1] - margin for i in range(2)):
                min_dist = min(min(R_new[i] - domain[i][0], domain[i][1] - R_new[i]) for i in range(2))
                if min_dist < margin:
                    R_new = R + (R_new - R) * max(0.1, min_dist / margin)
            clipped = False
            for i in range(2):
                if R_new[i] < domain[i][0]:
                    R_new[i] = domain[i][0] + 0.01
                    clipped = True
                elif R_new[i] > domain[i][1]:
                    R_new[i] = domain[i][1] - 0.01
                    clipped = True
            position_history.append(R_new.copy())
            if len(position_history) > 5:
                position_history.pop(0)
                dist1 = np.linalg.norm(position_history[-1] - position_history[-3])
                dist2 = np.linalg.norm(position_history[-2] - position_history[-4])
                if dist1 < 0.05 and dist2 < 0.05:   # oscillating between two positions
                    break
                if clipped and inner_iter > 5:
                    at_edge = sum(1 for pos in position_history[-4:]
                                  if any(abs(pos[i] - domain[i][j]) < 0.02 for i in range(2) for j in range(2)))
                    if at_edge >= 3:   # stuck at an edge
                        break
            if self.training_positions and min(
                    np.linalg.norm(R_new - obs) for obs in self.training_positions) > self.disp_max:
                break
            R = R_new.copy()
            orient = self.dimer.orient.copy() if hasattr(self.dimer, 'orient') else None
            self.gp2_eval_count += 1
        self.obs_at.append(inner_iter)
        maxF_gp_final = self.maxF_R_gp[-1] if converged and len(self.maxF_R_gp) > 0 else None
        E_R, G_R = self._evaluate_position(R)
        maxF_R = _convergence_force(G_R)
        self._add_observation(R, E_R, G_R)
        self.E_R_acc.append(E_R)
        self.maxF_R_acc.append(maxF_R)
        self.dimer.x = R.copy()
        if orient is not None:
            self.dimer.orient = orient.copy()
        self.dimer.force_func = self._force_func_true
        self.dimer.dimer_stopping_criteria = self.dimer_stopping_criteria
        self.trajectory.append((R.copy(), E_R, G_R.copy()))
        if orient is None:
            return R, E_R, G_R, maxF_R, np.nan, maxF_gp_final
        E1, G1 = self._evaluate_position(R + self.dimer_sep * orient.ravel())   # image 1
        if numerics.enabled('gp2-dimer-curvature'):
            # P1 (docs/NUMERICAL_NOTES.pdf): G_R and G1 are forces here, so
            # C = (F_R - F_1).o / sep, taken before the flip below overwrites image 1
            # with the centre; legacy treated them as gradients (wrong sign), doubled
            # the result and read it after the flip (0 whenever the dimer flipped).
            curvature = np.dot(G_R - G1, orient.ravel()) / self.dimer_sep
        if E1 < E_R:   # the dimer points from low to high energy
            orient = -orient
            self.dimer.orient = orient
            E1, G1 = E_R, G_R   # legacy: image 1 takes the centre's values (no further evaluation)
        if not numerics.enabled('gp2-dimer-curvature'):
            F_R = -G_R  # Convert gradient to force
            F1 = -G1
            curvature = 2.0 * (np.dot(F_R - F1, orient.ravel())) / self.dimer_sep
        self.dimer.Curv = curvature
        return R, E_R, G_R, maxF_R, curvature, maxF_gp_final

    def _perform_initial_rotations(self) -> None:
        """The start orientation (along the force, random at a stationary point) and up to num_init_rotations
        rotations on the potential, each one with image 1 observed."""
        init_forces = self.training_forces[0]
        if np.linalg.norm(init_forces) > 1e-10:
            orient_1d = init_forces / np.linalg.norm(init_forces)
        else:
            orient_1d = np.random.randn(2)
            orient_1d = orient_1d / np.linalg.norm(orient_1d)
        self.dimer.orient = orient_1d.reshape(1, -1)
        R1 = self.initial_position + self.dimer_sep * self.dimer.orient.ravel()
        E1, G1 = self._evaluate_position(R1)
        self._add_observation(R1, E1, G1)
        self.dimer.x = self.initial_position.copy()
        for i in range(self.num_init_rotations):
            R = self.dimer.x.copy()
            orient = self.dimer.orient.copy()
            E1, G1 = self._evaluate_position(R + self.dimer_sep * orient.ravel())
            idx = len(self.training_positions) - 2   # the centre's forces (version 1.x: the previous observation's)
            G_R = self.training_forces[idx] if idx >= 0 else self.training_forces[0]
            F_R = -G_R  # Convert gradient to force
            F1 = -G1
            F_rot = F1 - np.dot(F1, orient.ravel()) * orient.ravel()
            F_rot = F_rot - (F_R - np.dot(F_R, orient.ravel()) * orient.ravel())
            F_rot = F_rot / self.dimer_sep
            rotation_mag = np.linalg.norm(F_rot)
            if rotation_mag < self.T_anglerot_init:
                break
            dtheta = 0.1 * rotation_mag / (1.0 + rotation_mag)  # Adaptive step
            rotation_direction = F_rot / rotation_mag
            new_orient = orient.ravel() + dtheta * rotation_direction
            new_orient = new_orient / np.linalg.norm(new_orient)
            self.dimer.orient = new_orient.reshape(1, -1)
            R1_new = R + self.dimer_sep * new_orient
            E1_new, G1_new = self._evaluate_position(R1_new)
            self._add_observation(R1_new, E1_new, G1_new)

    def _row(self, step, R, energy, force_mag, curvature, evaluations, gp2_evaluations, gp2=None) -> None:
        """Append the step's table row; gp2: GP2's (energy, forces) at R, if it exists."""
        self.gp2_forces.append(np.full(2, np.nan) if gp2 is None else gp2[1])
        self.table_history.append({
            'Step': step, 'Position_X': R[0], 'Position_Y': R[1], 'Energy': energy, 'Force_Mag': force_mag,
            'Curvature': curvature, 'Evaluations': evaluations, 'GP2_Evaluations': gp2_evaluations,
            'GP2_Energy': None if gp2 is None else gp2[0],
            'GP2_Force_Mag': None if gp2 is None else np.linalg.norm(gp2[1])})

    def _print_row(self, note: str = '') -> None:
        r = self.table_history[-1]
        cell = lambda v, w, p: ('---' if v is None or v != v else f"{v:.{p}f}").rjust(w)
        inner = self.obs_at[-1] if r['Step'] > 0 else 0
        print(f"{r['Step']:4d} {r['Position_X']:9.4f} {r['Position_Y']:9.4f} {r['Energy']:11.6f} {r['Force_Mag']:11.6f} "
              f"{cell(r['GP2_Energy'], 11, 6)} {cell(r['GP2_Force_Mag'], 11, 6)} {cell(r['Curvature'], 10, 3)} "
              f"{inner:5d} {r['Evaluations']:5d} {r['GP2_Evaluations']:4d}  {note}".rstrip(), flush=True)

    def run_dimer(self) -> dict:
        """The search; returns the verdict recorded in run.json (the archive holds the walk)."""
        init_energy, init_forces = self._evaluate_position(self.initial_position)
        self._add_observation(self.initial_position, init_energy, init_forces)
        self.trajectory.append((self.initial_position.copy(), init_energy, init_forces.copy()))
        self._perform_initial_rotations()
        self._row(0, self.initial_position, init_energy, np.linalg.norm(init_forces), np.nan,
                  len(self.training_positions), 0)
        self._print_row()
        while self.bigiter < self.max_dimer_steps:
            self.bigiter += 1
            evals, gp2_evals = self.eval_count, self.gp2_eval_count
            R, E_R, G_R, maxF_R, curvature, maxF_gp_final = self._relaxation_phase()
            gp2 = None
            if self.gp2_initialized:
                try:
                    gp2 = self._gp_evaluate(R)
                except Exception:
                    pass
            self._row(self.bigiter, R, E_R, maxF_R, curvature, self.eval_count - evals, self.gp2_eval_count - gp2_evals, gp2)
            note = ''
            if numerics.enabled('accurate-convergence'):
                # CV1/CV2 (docs/NUMERICAL_NOTES.pdf): the true force and curvature (image 1) of
                # the end point decide; GP2 is flat far from its data. T7: a first-order saddle
                rejected = len(self.rejected_end_points)
                if maxF_R < self.dimer_stopping_criteria and (
                        curvature < 0 or not numerics.enabled('saddle-convergence')) and saddle_index_confirmed(
                        self._force_func_true, R, self.dimer_sep, self.bigiter, self.rejected_end_points):
                    self.converged = True
                note = saddle_note(self.rejected_end_points, rejected)
            elif (maxF_R if maxF_gp_final is None else maxF_gp_final) < self.dimer_stopping_criteria:
                self.converged = True   # legacy: the GP2 force at a converged relaxation, else the true force
            elif abs(curvature) < 0.1 and maxF_R < 0.5 and self.bigiter > 10:
                self.converged = True   # legacy: near-zero curvature with a small force, after 10 steps
            self._print_row('converged' if self.converged else note)
            self.save()
            if self.converged:
                break
        # the end point evaluated once more (its values are those of the last end point; version 1.x counted it)
        final_energy, final_forces = self._evaluate_position(self.dimer.x.copy())
        self.save()
        return dict(converged=self.converged, steps=self.bigiter, evaluations=self.eval_count,
                    gp2_evaluations=self.gp2_eval_count, final_position=self.dimer.x.tolist(),
                    final_energy=float(final_energy), final_force=float(_convergence_force(final_forces)),
                    final_curvature=getattr(self.dimer, 'Curv', None), energy_reference=self.energy_reference)

    def save(self) -> None:
        """Write the run archive: the walk (the table, the start and every end point with GP2's forces there, the
        inner steps), the observations and GP2's trainings and model states."""
        a = archive()
        a['walk'] = {'table': self.table_history, 'rejected': self.rejected_end_points, 'inner_steps': self.obs_at}
        R, E, G = (np.array(v) for v in zip(*self.trajectory))
        a.group('walk', R=R, E=E, G=G, G_gp2=np.array(self.gp2_forces), E_inner=np.array(self.E_R_gp),
                F_inner=np.array(self.maxF_R_gp))
        a.group('obs', positions=np.array(self.training_positions), energies=np.array(self.training_energies),
                forces=np.array(self.training_forces))
        if self.gp2 is not None and self.gp2.states:   # the model's parameters after each training, one row per training
            rows, layout = pack_states(self.gp2.states)
            a['gp2'] = {'trainings': self.gp2.trainings, 'layout': layout}
            a['gp2/states'] = rows
        a.save()
