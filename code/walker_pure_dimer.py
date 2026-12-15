"""WalkerPureDimer: the dimer saddle-point search on accurate forces alone, every atom moving.

Used by run_pure_dimer.py and calculate_self_diffusion.py. Everything the walker accumulates goes to the
run archive (output_manager) at every checkpoint and at the end: save() writes it, restore() reads it
for --continuation.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import numpy.typing as npt

import numerics
from dimer import Dimer
from walker_common import FullSystemWalkerMixin

logger = logging.getLogger(__name__)

# Columns of the per-step rows (walk.json 'table' and the console): the energy relative to the start (eV), the RMS
# and the largest force components (eV/Å), the dimer curvature (eV/Å²; none at step 0) and the force evaluations so far
TABLE = ('step', 'E', 'F_rms', 'F_max', 'curvature', 'evaluations')
# The walker's counters, restored by --continuation (state.json); the arrays go to state/ and walk/
STATE = ('steps', 'converged', 'energy_reference', 'reference_set', 'vasp_eval_count')
# Its step sizes and the Dimer's settings, restored with C1 (docs/NUMERICAL_NOTES.pdf) so that a continued run is the
# run it continues; version 1.x (--legacy continuation-resume) continued with the walker's defaults
SETTINGS = ('step_size', 'max_step_size')
DIMER = ('dimer_stopping_criteria', 'rotation_method', 'translation_method', 'dimer_sep', 'T_anglerot',
         'max_dimer_rotations')


class WalkerPureDimer(FullSystemWalkerMixin):
    """The pure dimer method: one Dimer.run() (rotations and a translation on the accurate forces of the whole
    system) per step, until the RMS force falls below dimer_stopping_criteria (CV2: at negative dimer curvature).

    trajectory : (position, energy, forces) at the start and after every step (walk/R, walk/E, walk/G).
    evaluations : (position, forces) of every force evaluation the Dimer asked for (walk/R_eval, walk/G_eval).
    table : one row per step (TABLE).
    """

    def __init__(self, initial_position: npt.NDArray[np.float64], local_pes: Any, max_dimer_steps: int = 100,
                 rotation: str = "lbfgsext", translation: str = "lbfgs", dimer_sep: float = 0.01,
                 T_anglerot: float = 0.01, max_dimer_rotations: int = 10, dimer_stopping_criteria: float = 0.01,
                 step_size: float = 0.1, max_step_size: float = 0.2, checkpoint_interval: int = 1, **kwargs) -> None:
        """initial_position: the Cartesian coordinates of every atom, flattened; local_pes: the force backend
        (vasp_interface.VASPInterface); the rest as the options of run_pure_dimer.py."""
        self.initial_position = initial_position.copy()
        self.local_pes = local_pes
        self.max_dimer_steps = max_dimer_steps
        self.checkpoint_interval = checkpoint_interval
        self.step_size = step_size
        self.max_step_size = max_step_size
        self.dimer_stopping_criteria = dimer_stopping_criteria
        self.n_atoms = len(initial_position) // 3
        self.n_dof = len(initial_position)
        self.vasp_eval_count = 0
        # CV2 (docs/NUMERICAL_NOTES.pdf): the walker alone decides convergence; the Dimer's stop on a small
        # force ended the search at a minimum without rotating
        self.dimer = Dimer(x=initial_position, force_func=self._force_func, dimer_sep=dimer_sep,
                           rotation_method=rotation, translation=translation, opt_type="pure_dimer",
                           max_dimer_rotations=max_dimer_rotations, T_anglerot=T_anglerot,
                           param_trans=np.array([[step_size, max_step_size]]),
                           dimer_stopping_criteria=0.0 if numerics.enabled('saddle-convergence') else dimer_stopping_criteria)
        self.steps = 0
        self.converged = False
        self.trajectory = []
        self.evaluations = []
        self.energy_reference = None
        self.reference_set = False
        self.table = []

    def _force_func(self, position: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The Dimer's force function: the accurate forces, every call recorded in evaluations."""
        forces = super()._force_func(position)
        self.evaluations.append((position.copy(), forces.copy()))
        return forces

    def run(self) -> tuple:
        """Run the search until convergence or max_dimer_steps; returns (position, energy, forces) of the end point."""
        print(f"{'step':>4} {'E':>12} {'F_rms':>10} {'F_max':>10} {'curv':>10} {'evals':>6}")
        if self.steps == 0:
            energy, forces, force_mag = self._evaluate_position(self.initial_position)
            self.trajectory.append((self.initial_position.copy(), energy, forces.copy()))
            self._add_row(force_mag, np.nan)
            if self.dimer.orient is None:   # --initial-orient-method auto: along the force on the atom with the largest
                forces_3d = forces.reshape(-1, 3)
                force_mags = np.linalg.norm(forces_3d, axis=1)
                max_force_atom = np.argmax(force_mags)
                if not force_mags[max_force_atom] and numerics.enabled('saddle-convergence'):
                    # CV2: the Dimer rotates here, and from a zero force its orientation would be NaN
                    raise ValueError("the start has zero force, so the dimer has no direction to start "
                                     "along: give one (run_pure_dimer.py: --initial-orient-method random or manual)")
                initial_orient = np.zeros(len(forces))
                initial_orient[3*max_force_atom:3*max_force_atom+3] = forces_3d[max_force_atom]
                self.dimer.set_initial_direction(initial_orient / np.linalg.norm(initial_orient))

        while self.steps < self.max_dimer_steps and not self.converged:
            self.steps += 1
            current_pos = self.trajectory[-1][0]
            self.dimer.x = current_pos.copy()
            step_vector = self.dimer.run()
            # Dimer.run() has already moved dimer.x by the step, so the historical expression applies it
            # twice (S1, docs/NUMERICAL_NOTES.pdf)
            new_pos = current_pos + step_vector if numerics.enabled('double-step') else self.dimer.x + step_vector
            energy, forces, force_mag = self._evaluate_position(new_pos)
            curv = getattr(self.dimer, 'Curv', np.nan)   # none if the Dimer stopped at once on a small force
            self.trajectory.append((new_pos.copy(), energy, forces.copy()))
            # CV2: with negative curvature, a saddle; a small force alone also holds at a minimum
            if force_mag < self.dimer_stopping_criteria and (curv < 0 or not numerics.enabled('saddle-convergence')):
                self.converged = True
            self._add_row(force_mag, curv)
            # the last step's checkpoint is the final archive, written below
            if self.steps % self.checkpoint_interval == 0 and self.steps < self.max_dimer_steps and not self.converged:
                self.save()
        self.save()
        return self.trajectory[-1]

    def _add_row(self, force_mag: float, curvature: float) -> None:
        """The step's table row, printed as its console line."""
        E, G = self.trajectory[-1][1:]
        row = dict(zip(TABLE, (self.steps, E, force_mag, np.max(np.abs(G)), curvature, self.vasp_eval_count)))
        self.table.append(row)
        curv = f"{curvature:10.4f}" if curvature == curvature else '---'.rjust(10)
        print(f"{self.steps:4d} {E:12.6f} {force_mag:10.6f} {row['F_max']:10.6f} {curv} {self.vasp_eval_count:6d}"
              + ("  converged" if self.converged else ""), flush=True)

    def save(self) -> None:
        """Write the run archive: walk.json (the per-step table), walk/ (the trajectory R, E, G and every force
        evaluation R_eval, G_eval) and state.json + state/ (the counters, the step sizes, the Dimer's position x,
        orientation, settings and rotation / translation memories rot_*, trans_*: what --continuation restores)."""
        a = self._archive()
        a['walk'] = {'table': self.table}
        a.group('walk', R=[t[0] for t in self.trajectory], E=[t[1] for t in self.trajectory],
                G=[t[2] for t in self.trajectory],
                R_eval=np.array([e[0] for e in self.evaluations]).reshape(-1, self.n_dof),
                G_eval=np.array([e[1] for e in self.evaluations]).reshape(-1, self.n_dof))
        state = {k: getattr(self, k) for k in STATE + SETTINGS}
        state['dimer'] = {k: getattr(self.dimer, k) for k in DIMER}
        arrays = {k: v for k, v in (('x', self.dimer.x), ('orient', self.dimer.orient)) if v is not None}
        for name, memory in (('rot', self.dimer.rotinfo), ('trans', self.dimer.transinfo)):
            # the memory's arrays as state/<name>_<key>, marked None among its numbers
            arrays.update({f'{name}_{k}': v for k, v in memory.items() if isinstance(v, np.ndarray)})
            state[name] = {k: None if isinstance(v, np.ndarray) else v for k, v in memory.items() if k != 'potential'}
        a['state'] = state
        a.group('state', **arrays)
        a.save()

    def restore(self) -> None:
        """--continuation: the walker's state from the archive's last checkpoint. C1 (docs/NUMERICAL_NOTES.pdf):
        with the Dimer's settings, the step sizes and the rotation and translation memories, so a continued run
        is the run it continues; with --legacy continuation-resume only the position, orientation and counters."""
        a = self._archive()
        state = a['state']
        for k in STATE:
            setattr(self, k, state[k])
        self.trajectory = list(zip(a['walk/R'], a['walk/E'], a['walk/G']))
        self.evaluations = list(zip(a['walk/R_eval'], a['walk/G_eval']))
        self.table = a['walk']['table']
        self.dimer.x = a['state/x']
        if 'state/orient' in a:
            self.dimer.orient = a['state/orient']
        if numerics.enabled('continuation-resume'):
            for k in SETTINGS:
                setattr(self, k, state[k])
            for k, v in state['dimer'].items():
                setattr(self.dimer, k, v)
            for name, memory in (('rot', self.dimer.rotinfo), ('trans', self.dimer.transinfo)):
                memory.update({k: a[f'state/{name}_{k}'] if v is None else v for k, v in state[name].items()})
            self.dimer.param_trans = np.array([[self.step_size, self.max_step_size]])
