"""WalkerPureDimerToy: the pure dimer method on a 2-D toy potential (run_pure_dimer_toy.py).

The walk (positions, energies and forces of the start and of every end point, the per-step
table, the rejected end points) goes to the run archive (output_manager) when the walk ends."""

from __future__ import annotations

import logging
import numpy as np
from dimer import Dimer
import numerics
from output_manager import archive
from toy_model_interface import saddle_index_confirmed, saddle_note

logger = logging.getLogger(__name__)

COLUMNS = "step         x         y      energy     |force|  curvature evals"


class WalkerPureDimerToy:
    """Pure dimer method for 2D toy model potentials."""

    def __init__(self, initial_position: np.ndarray, local_pes, max_dimer_steps: int = 100, rotation: str = "lbfgsext",
                 translation: str = "lbfgs", dimer_sep: float = 0.01, T_anglerot: float = 0.01,
                 T_anglerot_init: float = 0.0873, max_dimer_rotations: int = 10, num_init_rotations: int = 5,
                 dimer_stopping_criteria: float = 0.01, step_size: float = 0.05, max_step_size: float = 0.1) -> None:
        """local_pes: a ToyModelInterface. step_size: the step along the dimer where the curvature is positive,
        max_step_size: the longest step where it is negative (L-BFGS translation)."""
        if len(initial_position) != 2:
            raise ValueError(f"Toy models expect 2D positions, got {len(initial_position)}D")
        self.initial_position = initial_position.copy()
        self.local_pes = local_pes
        self.max_dimer_steps = max_dimer_steps
        self.dimer_stopping_criteria = dimer_stopping_criteria
        self.eval_count = 0   # force calls
        self.dimer = Dimer(x=initial_position, force_func=self._force_func, dimer_sep=dimer_sep,
                           rotation_method=rotation, translation=translation, opt_type="pure_dimer",
                           max_dimer_rotations=max_dimer_rotations, T_anglerot=T_anglerot,
                           T_anglerot_init=T_anglerot_init, num_iter_initrot=num_init_rotations,
                           param_trans=np.array([[step_size, max_step_size]]),
                           dimer_stopping_criteria=0.0 if numerics.enabled('saddle-convergence') else dimer_stopping_criteria)
        self.steps = 0
        self.converged = False
        self.trajectory = []   # (position, energy, forces) at the start and after every step
        self.table_history = []   # one row per step (COLUMNS)
        self.rejected_end_points = []   # T7: end points that were not first-order saddles
        self.energy_reference = None   # the start's energy

    def _force_func(self, position: np.ndarray) -> np.ndarray:
        self.eval_count += 1
        return self.local_pes.first_derivative(position)

    def _evaluate_position(self, position: np.ndarray) -> tuple:
        """(energy from the reference, forces, |forces|) at position; the first call sets the reference."""
        energy = self.local_pes.scaler_y_value(position)
        if self.energy_reference is None:
            self.energy_reference = energy
        forces = self.local_pes.first_derivative(position)
        return energy - self.energy_reference, forces, np.linalg.norm(forces)

    def _print_row(self, note: str = '') -> None:
        r = self.table_history[-1]
        print(f"{r['Step']:4d} {r['Position_X']:9.4f} {r['Position_Y']:9.4f} {r['Energy']:11.6f} {r['Force_Mag']:11.6f} "
              f"{r['Curvature']:10.3f} {r['Evaluations']:5d}  {note}".rstrip(), flush=True)

    def run_dimer(self) -> dict:
        """The search; returns the verdict recorded in run.json (the archive holds the walk)."""
        energy, forces, _ = self._evaluate_position(self.initial_position)
        self.trajectory.append((self.initial_position.copy(), energy, forces))
        while self.steps < self.max_dimer_steps:
            evals = self.eval_count
            if self.dimer.orient is not None and np.any(np.isnan(self.dimer.orient)):
                if len(self.trajectory) <= 1:
                    break
                self.dimer.x = self.trajectory[-2][0].copy()   # back to the last good position
            try:
                self.dimer.run()
            except Exception as e:
                logger.exception(f"Dimer step failed: {e}")
                break
            self.steps += 1
            R = self.dimer.x.copy()
            energy, forces, force_mag = self._evaluate_position(R)
            self.trajectory.append((R, energy, forces))
            curvature = getattr(self.dimer, 'Curv', np.nan)
            self.table_history.append({'Step': self.steps, 'Position_X': R[0], 'Position_Y': R[1], 'Energy': energy,
                                       'Force_Mag': force_mag, 'Curvature': curvature,
                                       'Evaluations': self.eval_count - evals})
            # CV2 (docs/NUMERICAL_NOTES.pdf): a saddle, not the start minimum, ends the search; T7: a first-order one
            rejected = len(self.rejected_end_points)
            self.converged = bool(force_mag < self.dimer_stopping_criteria and (
                curvature < 0 or not numerics.enabled('saddle-convergence')) and saddle_index_confirmed(
                self._force_func, R, self.dimer.dimer_sep, self.steps, self.rejected_end_points))
            self._print_row('converged' if self.converged else saddle_note(self.rejected_end_points, rejected))
            if self.converged:
                break
        self.save()
        R, energy, forces = self.trajectory[-1]
        return dict(converged=self.converged, steps=self.steps, evaluations=self.eval_count,
                    final_position=R.tolist(), final_energy=float(energy), final_force=float(np.linalg.norm(forces)),
                    final_curvature=getattr(self.dimer, 'Curv', None), energy_reference=self.energy_reference)

    def save(self) -> None:
        """Write the run archive: the walk (the table, the start and every end point) and the rejected end points."""
        a = archive()
        a['walk'] = {'table': self.table_history, 'rejected': self.rejected_end_points}
        R, E, G = (np.array(v) for v in zip(*self.trajectory))
        a.group('walk', R=R, E=E, G=G)
        a.save()
