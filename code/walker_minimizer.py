"""WalkerMinimizer: local minimisation on accurate forces, every atom moving (or the atoms of moving_indices).

Used by run_minimizer.py, calculate_self_diffusion.py and run_tad.py's start relaxation. Everything the walker
accumulates goes to the run archive (output_manager) at every checkpoint and at the end: save() writes it, restore()
reads it for --continuation.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import numpy.typing as npt

import numerics
from minimizer import Minimizer
from walker_common import FullSystemWalkerMixin

logger = logging.getLogger(__name__)

# Columns of the per-step rows (walk.json 'table' and the console): the energy relative to the start (eV), the RMS
# and the largest force components (eV/Å), the length of the step (Å; none at step 0) and the force evaluations so far
TABLE = ('step', 'E', 'F_rms', 'F_max', 'step_length', 'evaluations')
# The walker's counters, restored by --continuation (state.json); the arrays go to state/ and walk/
STATE = ('steps', 'converged', 'energy_reference', 'reference_set', 'vasp_eval_count')
# The Minimizer's settings, restored with its position x and memory opt_*
MINIMIZER = ('method', 'step_size', 'max_step_size', 'stopping_criteria', 'line_search')
# Its adaptive-step state (with force_history, an array), restored with C1 (docs/NUMERICAL_NOTES.pdf): without it a
# continued run restarted the step factor at 1
ADAPTIVE = ('best_force_norm', 'steps_since_improvement', 'step_size_factor')


class WalkerMinimizer(FullSystemWalkerMixin):
    """Local minimisation: one Minimizer.run() step on the accurate forces of the whole system per step, until the
    RMS force falls below stopping_criteria.

    trajectory : (position, energy, forces) at the start and after every step (walk/R, walk/E, walk/G).
    evaluations : (position, forces) of every force evaluation the Minimizer asked for (walk/R_eval, walk/G_eval).
    table : one row per step (TABLE).
    """

    console = True   # the step table on the console (run_minimizer.py); run_tad.py's start relaxation prints one line

    def __init__(self, initial_position: npt.NDArray[np.float64], local_pes: Any, max_steps: int = 100,
                 method: str = "lbfgs", step_size: float = 0.1, max_step_size: float = 0.2,
                 stopping_criteria: float = 0.01, line_search: bool = True, force_reset_threshold: float = 0.5,
                 adaptive_step: bool = True, checkpoint_interval: int = 1, moving_indices=None, **kwargs) -> None:
        """initial_position: the Cartesian coordinates of every atom, flattened; local_pes: the force backend
        (vasp_interface.VASPInterface); moving_indices: the atoms free to move (every atom when None): the forces on
        the others are zeroed, so they stay where they are, and the RMS force is over the free atoms; the rest as the
        options of run_minimizer.py."""
        self.initial_position = initial_position.copy()
        self.local_pes = local_pes
        self.max_steps = max_steps
        self.checkpoint_interval = checkpoint_interval
        self.n_atoms = len(initial_position) // 3
        self.n_dof = len(initial_position)
        self.free = (np.ones(self.n_dof, bool) if moving_indices is None
                     else np.isin(np.arange(self.n_atoms), moving_indices).repeat(3))
        self.vasp_eval_count = 0
        self.minimizer = Minimizer(x=initial_position, force_func=self._force_func, method=method, step_size=step_size,
                                   max_step_size=max_step_size, stopping_criteria=stopping_criteria,
                                   line_search=line_search, force_reset_threshold=force_reset_threshold,
                                   adaptive_step=adaptive_step, free=self.free)
        self.steps = 0
        self.converged = False
        self.trajectory = []
        self.evaluations = []
        self.energy_reference = None
        self.reference_set = False
        self.table = []

    def _force_func(self, position: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The Minimizer's force function: the accurate forces, zero on the held atoms, every call recorded in
        evaluations."""
        forces = super()._force_func(position) * self.free
        self.evaluations.append((position.copy(), forces.copy()))
        return forces

    def _evaluate_position(self, position: npt.NDArray[np.float64]) -> tuple:
        """(energy relative to the start, forces, RMS force) at a position: the forces zero on the held atoms, the RMS
        over the free degrees of freedom."""
        energy, forces, _ = super()._evaluate_position(position)
        forces = forces * self.free
        return energy, forces, np.sqrt(np.mean(forces[self.free] ** 2))

    def run(self) -> tuple:
        """Run the minimisation until convergence or max_steps; returns (position, energy, forces) of the end point."""
        if self.console:
            print(f"{'step':>4} {'E':>12} {'F_rms':>10} {'F_max':>10} {'step':>10} {'evals':>6}")
        if self.steps == 0:
            energy, forces, force_mag = self._evaluate_position(self.initial_position)
            self.trajectory.append((self.initial_position.copy(), energy, forces.copy()))
            self._add_row(force_mag, np.nan)

        while self.steps < self.max_steps and not self.converged:
            self.steps += 1
            self.minimizer.x = self.trajectory[-1][0].copy()
            step_vector = self.minimizer.run()
            new_pos = self.minimizer.x.copy()
            energy, forces, force_mag = self._evaluate_position(new_pos)
            self.trajectory.append((new_pos, energy, forces.copy()))
            if force_mag < self.minimizer.stopping_criteria:
                self.converged = True
            self._add_row(force_mag, np.linalg.norm(step_vector))
            # the last step's checkpoint is the final archive, written below
            if self.steps % self.checkpoint_interval == 0 and self.steps < self.max_steps and not self.converged:
                self.save()
        self.save()
        return self.trajectory[-1]

    def _add_row(self, force_mag: float, step_length: float) -> None:
        """The step's table row, printed as its console line."""
        E, G = self.trajectory[-1][1:]
        row = dict(zip(TABLE, (self.steps, E, force_mag, np.max(np.abs(G)), step_length, self.vasp_eval_count)))
        self.table.append(row)
        step = f"{step_length:10.4f}" if step_length == step_length else '---'.rjust(10)
        if self.console:
            print(f"{self.steps:4d} {E:12.6f} {force_mag:10.6f} {row['F_max']:10.6f} {step} {self.vasp_eval_count:6d}"
                  + ("  converged" if self.converged else ""), flush=True)

    def save(self) -> None:
        """Write the run archive: walk.json (the per-step table), walk/ (the trajectory R, E, G and every force
        evaluation R_eval, G_eval) and state.json + state/ (the counters, the Minimizer's position x, settings,
        memory opt_* and adaptive-step state with its force_history: what --continuation restores)."""
        a = self._archive()
        a['walk'] = {'table': self.table}
        a.group('walk', R=[t[0] for t in self.trajectory], E=[t[1] for t in self.trajectory],
                G=[t[2] for t in self.trajectory],
                R_eval=np.array([e[0] for e in self.evaluations]).reshape(-1, self.n_dof),
                G_eval=np.array([e[1] for e in self.evaluations]).reshape(-1, self.n_dof))
        m = self.minimizer
        state = {k: getattr(self, k) for k in STATE}
        state['minimizer'] = {k: getattr(m, k) for k in MINIMIZER}
        state['adaptive'] = {k: getattr(m, k) for k in ADAPTIVE}
        # the memory's arrays as state/opt_<key> (the L-BFGS (s, y) pairs as one (m, 2, D) array), marked None
        # among its numbers
        arrays = {k: np.array(v).reshape(-1, 2, self.n_dof) if k == 'memory' else v
                  for k, v in m.optinfo.items() if isinstance(v, (np.ndarray, list))}
        state['optinfo'] = {k: None if k in arrays else v for k, v in m.optinfo.items()}
        a['state'] = state
        a.group('state', x=m.x, force_history=m.force_history, **{'opt_' + k: v for k, v in arrays.items()})
        a.save()

    def restore(self) -> None:
        """--continuation: the walker's state from the archive's last checkpoint; the adaptive-step state with C1
        (docs/NUMERICAL_NOTES.pdf), not with --legacy continuation-resume."""
        a = self._archive()
        state = a['state']
        for k in STATE:
            setattr(self, k, state[k])
        self.trajectory = list(zip(a['walk/R'], a['walk/E'], a['walk/G']))
        self.evaluations = list(zip(a['walk/R_eval'], a['walk/G_eval']))
        self.table = a['walk']['table']
        m = self.minimizer
        m.x = a['state/x']
        for k, v in state['minimizer'].items():
            setattr(m, k, v)
        m.optinfo = {k: ([(s, y) for s, y in a[f'state/opt_{k}']] if k == 'memory' else a[f'state/opt_{k}'])
                     if v is None else v for k, v in state['optinfo'].items()}
        if numerics.enabled('continuation-resume'):
            m.force_history = a['state/force_history'].tolist()
            for k, v in state['adaptive'].items():
                setattr(m, k, v)
