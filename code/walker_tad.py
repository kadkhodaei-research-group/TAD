"""WalkerDualGPImproved: the Temperature-Aware Dimer (TAD) search loop.

Used by run_tad.py. Also holds the three small convergence helpers
(TrustRegionManager, OscillationDetector, ForceMinimumDetector).

Everything the walker accumulates goes to the run archive (output_manager) at every
checkpoint and at the end: save() writes it, restore() reads it for --continuation.
"""

from __future__ import annotations

import copy
import logging
from collections import deque
import numpy as np
import numerics
import numpy.typing as npt
from typing import Optional, Any, Tuple, Union

from walker_common import DimerWalkerMixin
from gp2_model import GP2
from gp1_model import GP1
from gp_base import pack_states, unpack_state
from trgp1_model import ThermodynamicResidenceGP1
from phonon_unfolding import read_phonopy
from output_manager import archive


logger = logging.getLogger(__name__)

# Fixed numbers of the relaxation phase (not command-line options).
GP_THRESHOLD_DIVISOR = 10.0    # GP2 threshold is at least dimer_stopping_criteria / this
GP_THRESHOLD_ABS_MIN = 0.001   # ... and never below this (eV/A), with adaptive convergence
GP2_FORCE_EXIT_LIMIT = 0.01    # fixed GP2 exit limit (eV/A), independent of --dimer-stopping-criteria,
                               # and checked without the negative-GP2-energy guard
OSCILLATION_RADIUS_FACTOR = 0.5   # trust radius multiplier when an oscillation is detected
OSCILLATION_MIN_INNER_STEPS = 20  # an oscillating relaxation ends after this many inner steps
ACOUSTIC_CUTOFF_THZ = 1e-6        # phonon modes at or below this frequency are discarded
MINIMUM_REFINEMENTS = 5           # V3: further accurate evaluations allowed to confirm the minimum
AU_TIME_S = 2.4188843265857e-17   # atomic unit of time (s)
VINEYARD_UNCONVERGED_NOTE = ("the saddle search did not converge, so the Vineyard end point is the "
                             "last dimer position, not a saddle point")


# Names accepted by --legacy / --fix (kept under this name for older callers).
NUMERICAL_FIXES = {name: f"{cid}: {text}" for name, (cid, text) in numerics.CORRECTIONS.items()}

# Columns of the per-step rows (walk.json 'table' and the console): see _append_table_entry
TABLE = ('step', 'E_GP1', 'E_GP2', 'E_Actual', 'F_GP1', 'F_GP2', 'F_Actual', 'Curvature_dimer', 'convergence_type',
         'trust_region_radius', 'oscillating', 'force_minimum_detected', 'inner_iterations')
# Scalars of the walker's state that --continuation restores (state.json); the arrays go to state/ and walk/
STATE = ('bigiter', 'converged', 'convergence_type', 'energy_reference', 'reference_set', 'obs_total', 'obs_initrot',
         'num_es1', 'num_es2', 'min_force_achieved', 'gp1_training_failures', 'vineyard_evaluations',
         'migration_barrier', 'migration_barrier_error', 'vineyard_frequency')


class TrustRegionManager:
    """Manages trust region for adaptive step sizes."""

    def __init__(self, initial_radius: float = 0.5, min_radius: float = 0.01, max_radius: float = 2.0,
                 dramatic_threshold: float = 0.1, expand_threshold: float = 0.5,
                 dramatic_factor: float = 0.5, expand_factor: float = 1.2):
        self.radius = initial_radius
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.dramatic_threshold = dramatic_threshold
        self.expand_threshold = expand_threshold
        self.dramatic_factor = dramatic_factor
        self.expand_factor = expand_factor
        self.history = []

    def adjust_radius(self, force_vector_before: npt.NDArray[np.float64], force_vector_after: npt.NDArray[np.float64], step_taken: float):
        """Adjust the radius from the change of the GP2 force vector over one step.

        r = |F_before - F_after| / |F_before|  (called reduction_ratio below):
        r < dramatic_threshold -> radius *= expand_factor; r >= expand_threshold ->
        radius *= dramatic_factor; otherwise unchanged; then clipped to
        [min_radius, max_radius]. The parameter names are historical (an
        earlier version shrank where this one grows).
        """
        force_before = np.linalg.norm(force_vector_before)
        force_after = np.linalg.norm(force_vector_after)
        if force_before > 0:
            reduction_ratio = np.linalg.norm(force_vector_before - force_vector_after) / force_before
        else:
            reduction_ratio = 0

        if reduction_ratio < self.dramatic_threshold:    # small change: expand
            self.radius *= self.expand_factor
        elif reduction_ratio < self.expand_threshold:    # moderate change: keep
            pass
        else:                                            # large change: shrink
            self.radius *= self.dramatic_factor
        self.radius = np.clip(self.radius, self.min_radius, self.max_radius)
        self.history.append([self.radius, force_before, force_after, step_taken, reduction_ratio])

    def limit_step(self, proposed_step: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Limit step size to trust region."""
        step_norm = np.linalg.norm(proposed_step)
        if step_norm > self.radius:
            return proposed_step * (self.radius / step_norm)
        return proposed_step


class OscillationDetector:
    """Detects oscillations in position trajectory."""

    def __init__(self, memory: int = 5, threshold: float = 0.02, path_aware: bool = False):
        self.memory = memory
        self.threshold = threshold
        self.path_aware = path_aware  # OD1, see check_oscillation
        self.position_history = []

    def check_oscillation(self, position: npt.NDArray[np.float64]) -> bool:
        """Check if the walker is oscillating."""
        self.position_history.append(position.copy())
        if len(self.position_history) < self.memory:
            return False
        self.position_history = self.position_history[-self.memory:]

        # A cycle: back within threshold of an earlier position.  OD1 (docs/NUMERICAL_NOTES.pdf):
        # only a return after moving away (path walked since > 2 thresholds) is a cycle;
        # slow progress in small steps is not
        h = self.position_history
        for i in range(len(h) - 2):
            dist = np.linalg.norm(h[i] - h[-1])
            travelled = sum(np.linalg.norm(h[k + 1] - h[k]) for k in range(i, len(h) - 1))
            if dist < self.threshold and (not self.path_aware or travelled > 2 * self.threshold):
                return True
        return False


class ForceMinimumDetector:
    """Detects when passing through force minimum (potential saddle point)."""

    def __init__(self, window: int = 5, increase_threshold: float = 1.5):
        self.window = window
        self.increase_threshold = increase_threshold
        self.force_history = []
        self.curvature_history = []

    def update(self, force: float, curvature: Optional[float] = None):
        """Append to the force and curvature histories (last 2*window kept)."""
        self.force_history.append(force)
        self.curvature_history.append(curvature)
        if len(self.force_history) > self.window * 2:
            self.force_history = self.force_history[-self.window*2:]
            self.curvature_history = self.curvature_history[-self.window*2:]

    def detect_minimum_passed(self) -> Tuple[bool, Optional[float]]:
        """(True, min_force) if the force has risen by increase_threshold since an
        earlier minimum with negative curvature, else (False, None)."""
        if len(self.force_history) < self.window:
            return False, None
        min_force = min(self.force_history[:-1])  # excluding the current force
        min_idx = self.force_history[:-1].index(min_force)
        if self.force_history[-1] > min_force * self.increase_threshold:
            min_curvature = self.curvature_history[min_idx]
            if min_curvature is not None and min_curvature < 0:
                return True, min_force
        return False, None


class WalkerDualGPImproved(DimerWalkerMixin):
    """Temperature-Aware Dimer (TAD) saddle-point search with two GP surrogates.

    How a run proceeds (run()):

    1. Energy reference: GP1 thermally samples the starting position and the
       raw average energy becomes the zero of all later energies.
    2. Accurate evaluation of the start: GP1 draws ``num_snapshots`` thermal
       snapshots along the phonon modes of FORCE_CONSTANTS, the backend
       computes each one, and GP1 returns the finite-temperature energy and
       forces. Every such "accurate" evaluation is an observation.
    3. Initial rotations of the dimer (with or without GP2).
    4. Outer loop (``bigiter``, at most ``max_dimer_steps``): retrain GP2 on all
       observations, walk the dimer on the cheap GP2 surface (relaxation phase,
       at most ``max_inner_iterations`` steps, limited by the trust region,
       oscillation and distance checks), then evaluate the end point
       accurately with GP1. Stop when the accurate force there is below
       ``dimer_stopping_criteria`` (or the relaxed-saddle criterion) and an
       accurate evaluation of image 1 shows negative curvature (CV1, CV2; up to
       version 2.0 the GP2 force alone decided).
    5. Checkpoint (the run archive) every ``checkpoint_interval`` outer steps; at the
       end compute the Vineyard attempt frequency from the GP2 Hessians at the GP2
       minimum next to the start and at the saddle (V3) and write the archive.

    At 0 K there is no thermal sampling: every accurate evaluation is one
    calculation at the position itself (no GP1), and TAD is the GP2-accelerated dimer.

    Parameters (units: Å, eV, K, amu; defaults in the signature)
    ----------
    initial_position : flat (3N,) Cartesian coordinates of the start.
    local_pes : vasp_interface.VASPInterface (or anything with the same methods).
    force_constants_file, POSCAR_file : phonopy FORCE_CONSTANTS and the matching
        supercell; their Gamma-point modes define the thermal snapshots.
    temperature : sampling temperature.  mass : per-atom masses (3N vector or scalar).
    num_snapshots : snapshots per accurate evaluation.
    end_snapshots : snapshots of the clouds at the barrier's two end points (the refined minimum, or the
        start when the barrier is measured from it, and the converged saddle): the walk's count plus further
        draws of the common cloud, evaluated at the end only (--end-snapshots). None: the walk's count.
    max_dimer_steps : outer iterations.  max_inner_iterations : GP2-surface steps per outer iteration.
    disp_max : stop the inner walk when it moves further than this from the nearest observation.
    ratio_at_limit : stop the inner walk when, for every observed configuration, some
        inter-atomic distance ratio (new / observed) falls outside [ratio, 1/ratio].
    rotation, translation, dimer_sep, T_anglerot, T_anglerot_init,
    max_dimer_rotations, num_init_rotations : dimer settings (see dimer.Dimer).
    dimer_stopping_criteria : convergence force threshold (eV/Å).
    step_size, max_step_size : translation step parameters of the dimer.
    divisor_T_dimer_gp : with adaptive convergence, the GP2 threshold is
        min(accurate max force so far) / divisor (bounded below).
    gp1_noise_model ('fixed' | 'heteroscedastic' | 'student_t'), gp1_student_t_df,
    gp1_use_adaptive_df, gp1_adaptive_df_* : GP1 likelihood options.
    initrot_nogp, inittrans_nogp : initial rotations / one translation on the
        accurate surface instead of GP2.
    eval_image1 : reuse the GP2 value instead of a GP1 evaluation at the end of
        each relaxation.
    num_bigiter_initloc : for the first N outer steps restart from the initial position.
    use_gpu : run the GP models on CUDA.
    checkpoint_interval : outer steps between checkpoints.
    model_type : 'MultitaskGPModel_rbf_atomic' or 'GPModelWithDerivatives_rbf_atomic'.
    enable_trust_region, trust_region_* : trust-region limits on GP2 steps.
    enable_oscillation_detection, oscillation_memory, oscillation_threshold,
    enable_force_minimum_detection, force_minimum_window,
    force_minimum_increase_threshold, relaxed_saddle_criteria,
    enable_adaptive_convergence : convergence helpers.
    gp1_fallback_to_averaging : on a GP1 Cholesky/NaN failure, record the plain
        snapshot average (legacy: a placeholder observation) instead of raising
        (docs/NUMERICAL_NOTES.pdf, S7).

    Main state
    ----------
    R, orient : current dimer centre (3N) and unit direction (1 x 3N).
    R_all, E_all, G_all, e_thermal_all : every accurate observation (positions,
        energies, forces, GP1 thermal energy).
    E_R_acc, maxF_R_acc : accurate energy and max moving-atom force per outer step.
    E_R_gp, maxF_R_gp : GP2 energy and max force per inner step.
    table_history : rows of the progress table (TABLE).  relaxation_log : per inner step.
    bigiter, converged, convergence_type, obs_total : progress counters.
    gp1, gp2, trgp1, dimer : the GP models and the dimer optimiser.
    thermal_noise : (force, energy) noise per atom used by GP1.
    energy_reference : the energy zero established in step 1.
    modes, migration_barrier, migration_barrier_error, vineyard_frequency : the Vineyard analysis.
    """

    def __init__(
        self,
        initial_position: npt.NDArray[np.float64],
        local_pes: Any,
        force_constants_file: str,
        POSCAR_file: str,
        temperature: float = 300.0,
        mass: Union[float, npt.NDArray[np.float64]] = 1.0,
        num_snapshots: int = 10,
        end_snapshots: Optional[int] = None,
        max_dimer_steps: int = 100,
        disp_max: float = 0.5,
        ratio_at_limit: float = 2.0/3.0,
        rotation: str = "lbfgsext",
        translation: str = "lbfgs",
        dimer_sep: float = 0.01,
        T_anglerot: float = 0.01,
        T_anglerot_init: float = 0.0873,
        max_dimer_rotations: int = 10,
        num_init_rotations: int = 5,
        dimer_stopping_criteria: float = 0.01,
        step_size: float = 0.1,
        max_step_size: float = 0.1,
        divisor_T_dimer_gp: float = 10.0,
        max_inner_iterations: int = 1000,
        gp1_noise_model: str = "fixed",
        gp1_student_t_df: float = 2.0,
        gp1_use_adaptive_df: bool = False,
        gp1_adaptive_df_start_iter: int = 15,
        gp1_adaptive_df_end_iter: int = 25,
        gp1_adaptive_df_target: float = 1.0,
        initrot_nogp: bool = False,
        inittrans_nogp: bool = False,
        eval_image1: bool = False,
        num_bigiter_initloc: float = np.inf,
        use_gpu: bool = False,
        checkpoint_interval: int = 1,
        model_type: str = "MultitaskGPModel_rbf_atomic",
        # Enhanced parameters
        enable_trust_region: bool = True,
        trust_region_initial: float = 0.5,
        trust_region_min: float = 0.01,
        trust_region_max: float = 2.0,
        trust_region_dramatic_threshold: float = 0.1,
        trust_region_expand_threshold: float = 0.5,
        trust_region_dramatic_factor: float = 0.5,
        trust_region_expand_factor: float = 1.2,
        enable_oscillation_detection: bool = True,
        oscillation_memory: int = 5,
        oscillation_threshold: float = 0.02,
        enable_force_minimum_detection: bool = True,
        force_minimum_window: int = 5,
        force_minimum_increase_threshold: float = 1.5,
        relaxed_saddle_criteria: float = 0.1,
        enable_adaptive_convergence: bool = True,
        gp1_fallback_to_averaging: bool = True,
        numerical_fixes=None,
        jump_symmetry=None,
    ) -> None:
        # Active numerical corrections (docs/NUMERICAL_NOTES.pdf). None (default):
        # the process-wide set from numerics.py. An explicit collection controls the
        # corrections the walker and its GP models apply; A1, X1 (Dimer), S7 in the
        # executors and S8/P2 follow the process-wide set, so for exact 1.x results
        # also call numerics.configure(["all"]) (run_tad.py keeps both in step).
        self.jump_symmetry = jump_symmetry  # CS1: {'R', 'perm'} from run_tad, or None
        self.numerical_fixes = (numerics.active() if numerical_fixes is None
                                else frozenset(numerical_fixes))
        unknown = self.numerical_fixes - set(NUMERICAL_FIXES)
        if unknown:
            raise ValueError(f"Unknown numerical fix(es): {sorted(unknown)}; choose from {list(NUMERICAL_FIXES)}")
        self.enable_trust_region = enable_trust_region
        self.trust_region_initial = trust_region_initial
        self.trust_region_min = trust_region_min
        self.trust_region_max = trust_region_max
        self.trust_region_dramatic_threshold = trust_region_dramatic_threshold
        self.trust_region_expand_threshold = trust_region_expand_threshold
        self.trust_region_dramatic_factor = trust_region_dramatic_factor
        self.trust_region_expand_factor = trust_region_expand_factor

        self.enable_oscillation_detection = enable_oscillation_detection
        self.oscillation_memory = oscillation_memory
        self.oscillation_threshold = oscillation_threshold

        self.enable_force_minimum_detection = enable_force_minimum_detection
        self.force_minimum_window = force_minimum_window
        self.force_minimum_increase_threshold = force_minimum_increase_threshold

        self.relaxed_saddle_criteria = relaxed_saddle_criteria
        self.enable_adaptive_convergence = enable_adaptive_convergence

        self.gp1_fallback_to_averaging = gp1_fallback_to_averaging
        self.relaxation_exit_events = []

        self.initial_position = initial_position.copy()
        self.local_pes = local_pes

        self.max_dimer_steps = max_dimer_steps
        self.checkpoint_interval = checkpoint_interval
        self.model_type = model_type
        self.num_snapshots = 1 if temperature == 0 else num_snapshots   # 0 K: the position itself
        self.end_snapshots = self.num_snapshots if end_snapshots is None or temperature == 0 else end_snapshots
        self.mass = mass
        self.temperature = temperature
        self.use_gpu = use_gpu
        self.rotation = rotation
        self.translation = translation
        self.disp_max = disp_max
        self.ratio_at_limit = ratio_at_limit
        self.divisor_T_dimer_gp = divisor_T_dimer_gp
        self.max_inner_iterations = max_inner_iterations
        self.dimer_sep = dimer_sep
        self.T_anglerot = T_anglerot
        self.T_anglerot_init = T_anglerot_init
        self.max_dimer_rotations = max_dimer_rotations
        self.num_init_rotations = num_init_rotations
        self.dimer_stopping_criteria = dimer_stopping_criteria
        self.step_size = step_size
        self.max_step_size = max_step_size
        self.initrot_nogp = initrot_nogp
        self.inittrans_nogp = inittrans_nogp
        self.eval_image1 = eval_image1
        self.num_bigiter_initloc = num_bigiter_initloc

        self._init_atomic_info(initial_position)
        self._init_thermal_noise(initial_position, POSCAR_file, force_constants_file, temperature, self.num_snapshots)

        self.gp1_noise_model = gp1_noise_model
        self.gp1_student_t_df = gp1_student_t_df
        self.gp1_use_adaptive_df = gp1_use_adaptive_df
        self.gp1_adaptive_df_start_iter = gp1_adaptive_df_start_iter
        self.gp1_adaptive_df_end_iter = gp1_adaptive_df_end_iter
        self.gp1_adaptive_df_target = gp1_adaptive_df_target
        self._init_gp1(initial_position, temperature)
        self.energy_reference = None
        self.reference_set = False
        self.gp2 = None
        self.gp2_trained = False
        self._prior = {}   # a continued run's archived clouds and GP trainings (restore)
        self._init_tracking_state()
        self._init_dimer()
        self._init_detectors()

    def _init_atomic_info(self, initial_position) -> None:
        """Take moving/frozen bookkeeping from local_pes (VASPInterface.get_atomic_info)
        and derive the system sizes."""
        self.atomic_info = self.local_pes.get_atomic_info()
        for key in ('n_pt', 'pairtype', 'atomtype_mov', 'atomtype_fro', 'conf_fro', 'moving_indices'):
            if key not in self.atomic_info:
                raise ValueError(f"Missing required atomic info key: {key}")
        if not isinstance(self.atomic_info['moving_indices'], list):
            self.atomic_info['moving_indices'] = list(self.atomic_info['moving_indices'])

        self.moving_indices = self.atomic_info['moving_indices']
        self.n_moving = len(self.moving_indices)
        self.n_moving_dof = self.n_moving * 3
        self.n_atoms = len(initial_position) // 3
        self.n_dof = len(initial_position)
        self.atomic_structure = getattr(self.local_pes, 'atomic_structure', None)

    def _init_thermal_noise(self, initial_position, POSCAR_file, force_constants_file, temperature, num_snapshots) -> None:
        """Read the phonon modes and estimate the per-atom thermal noise (TRGP1)."""
        self.eigenvalues_tr, self.eigenvectors_tr = self._read_force_constants(
            POSCAR_file, force_constants_file
        )
        self.trgp1 = ThermodynamicResidenceGP1(
            current_location=initial_position,
            temperature=temperature,
            mass=self.mass,
            local_pes=self.local_pes,
            atomic_info=self.atomic_info,
        )
        self.trgp1.numerical_fixes = self.numerical_fixes  # N2, K1
        self.thermal_noise = self.trgp1.calculate_thermal_noise(
            eigenvalues_tr=self.eigenvalues_tr,
            eigenvectors_tr=self.eigenvectors_tr,
            num_snapshots=num_snapshots
        )
        # per-atom noise
        self.thermal_noise = (self.thermal_noise[0] / self.n_atoms,
                              self.thermal_noise[1] / self.n_atoms)

    def _init_gp1(self, initial_position, temperature) -> None:
        """Create the GP1 thermal surrogate."""
        self.gp1 = GP1(
            current_location=initial_position,
            temperature=temperature,
            mass=self.mass,
            local_pes=self.local_pes,
            atomic_info=self.atomic_info,
            noise_model=self.gp1_noise_model,
            student_t_df=self.gp1_student_t_df,
            use_adaptive_df=self.gp1_use_adaptive_df,
            adaptive_df_start_iter=self.gp1_adaptive_df_start_iter,
            adaptive_df_end_iter=self.gp1_adaptive_df_end_iter,
            adaptive_df_target=self.gp1_adaptive_df_target,
            use_gpu=self.use_gpu,
        )
        if self.jump_symmetry is not None:
            # CS1: {'R': 3x3, 'perm': atom permutation} from run_tad
            self.gp1.jump_symmetry = (np.asarray(self.jump_symmetry['R'], float), np.asarray(self.jump_symmetry['perm'], int))
        self.gp1.model_type = self.model_type
        self.gp1.numerical_fixes = self.numerical_fixes  # GP-side corrections (S3, H1, D1, D2, K1)
        if self.gp1_noise_model != "fixed" and self.thermal_noise is not None:
            self.gp1.minimum_noise = self.thermal_noise

    def _init_tracking_state(self) -> None:
        """Counters, observation arrays and histories that the run fills in."""
        self.obs_total = 0  # accurate evaluations
        self.obs_initrot = 0  # of which in the initial rotations

        # Best accurate max force so far (reported; not used by the adaptive GP2
        # threshold, which uses min(maxF_R_acc))
        self.min_force_achieved = float('inf')

        self.bigiter = 0  # outer iteration counter
        self.converged = False
        # C1: set by restore() when --continuation resumes after the checkpoint
        self.resumed_from_checkpoint = False
        self._checkpoint_after_step = False

        # every accurate observation: positions, energies, forces, raw GP1 e_thermal
        self.R_all = np.empty((0, self.n_dof))
        self.E_all = np.empty((0, 1))
        self.G_all = np.empty((0, self.n_dof))
        self.e_thermal_all = np.empty((0, 1))
        self._last_snapshot_energies = None  # per-snapshot energies of the last GP1 evaluation
        self._end_snapshot_energies = None  # those of the end point (V3's sampling error; CV2 evaluates image 1 after it)
        self._saddle_cloud = None  # the end point's cloud (positions, energies, forces), which its end cloud extends
        self._end_clouds = []  # --end-snapshots: the barrier's end clouds (context, centre, positions, energies, forces)

        self.E_R_acc = []  # accurate energy at the dimer centre, per outer step
        self.maxF_R_acc = []  # accurate max force at the dimer centre, per outer step
        self.E_R_gp = []  # GP2 energy, per inner step
        self.maxF_R_gp = []  # GP2 max force, per inner step
        self.G_R_gp = deque(maxlen=2)  # last two GP force vectors (trust-region update)

        self.num_es1 = 0  # inner walks stopped by inter-atomic distance
        self.num_es2 = 0  # inner walks stopped by displacement

        self.table_history = []  # progress-table rows (TABLE)
        self.modes = None  # the Vineyard analysis (_calculate_vineyard_frequency)
        self.migration_barrier = self.migration_barrier_error = self.vineyard_frequency = None

    def _init_detectors(self) -> None:
        """Trust region, oscillation and force-minimum detectors plus event logs."""
        if self.enable_trust_region:
            self.trust_region = TrustRegionManager(
                initial_radius=self.trust_region_initial,
                min_radius=self.trust_region_min,
                max_radius=self.trust_region_max,
                dramatic_threshold=self.trust_region_dramatic_threshold,
                expand_threshold=self.trust_region_expand_threshold,
                dramatic_factor=self.trust_region_dramatic_factor,
                expand_factor=self.trust_region_expand_factor
            )
        if self.enable_oscillation_detection:
            self.oscillation_detector = OscillationDetector(
                memory=self.oscillation_memory,
                threshold=self.oscillation_threshold,
                path_aware='oscillation-detection' in self.numerical_fixes
            )
        if self.enable_force_minimum_detection:
            self.force_minimum_detector = ForceMinimumDetector(
                window=self.force_minimum_window,
                increase_threshold=self.force_minimum_increase_threshold
            )
        self.gp1_training_failures = 0
        self.oscillation_events = []
        self.vineyard_evaluations = 0  # V4: accurate evaluations spent on the saddle Hessian
        self.force_minimum_events = []
        self.convergence_type = None
        # One record per inner (GP2-surface) step (walk/steps in the archive)
        self.relaxation_log = []

    def _moving(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Moving-atom part (3*N_moving,) of a full (3N,) position or force vector."""
        return x.reshape(-1, 3)[self.moving_indices].flatten()

    def _full_forces(self, position, forces_moving) -> npt.NDArray[np.float64]:
        """Full force vector shaped like position: forces_moving on the moving atoms, 0 elsewhere."""
        full_forces = np.zeros_like(position)
        for i, idx in enumerate(self.moving_indices):
            full_forces[3*idx:3*(idx+1)] = forces_moving[3*i:3*(i+1)]
        return full_forces

    def _evaluate_position_core(self, position: npt.NDArray[np.float64], is_thermal: bool = False) -> Tuple[float, npt.NDArray[np.float64]]:
        """Accurate evaluation of a position: GP1 thermal sampling around it.

        is_thermal is accepted for interface compatibility and ignored (every
        evaluation is a GP1 thermal one).
        """
        self.gp1.current_location = position.copy()
        self.gp1.set_current_iteration(f"eval_{self.obs_total}")
        # e_thermal is already referenced; f_thermal holds the moving atoms only
        _, e_thermal, f_thermal = self.gp1.get_thermalized_current_location(
            num_snapshots=self.num_snapshots,
            thermal_noise=self.thermal_noise,
            eigenvalues_tr=self.eigenvalues_tr,
            eigenvectors_tr=self.eigenvectors_tr,
            context='evaluation', dimer_step=self.bigiter,
        )
        self._last_e_thermal = e_thermal  # stored in e_thermal_all by _add_observation
        self._last_snapshot_energies = self.gp1.last_snapshot_data[0]
        self.obs_total += 1
        return e_thermal, self._full_forces(position, f_thermal)

    def _evaluate_position(self, position: npt.NDArray[np.float64], is_thermal: bool = False) -> Tuple[float, npt.NDArray[np.float64]]:
        """Accurate evaluation with a fallback when GP1 fails numerically (Cholesky/NaN)."""
        try:
            return self._evaluate_position_core(position, is_thermal)
        except RuntimeError as e:
            if not ("cholesky" in str(e).lower() or "nan" in str(e).lower()):
                raise
            if 'no-placeholder' in self.numerical_fixes:
                # S7 (docs/NUMERICAL_NOTES.pdf): count the failure, then use the plain
                # average of this evaluation's snapshots, or stop
                self.gp1_training_failures += 1
                snapshot_data = getattr(self.gp1, 'last_snapshot_data', None)
                if not self.gp1_fallback_to_averaging or snapshot_data is None:
                    raise
                return self._snapshot_average_observation(position, snapshot_data, e)
            if not self.gp1_fallback_to_averaging:
                raise
            self.gp1_training_failures += 1
            logger.error(f"GP1 evaluation failed: {e}", exc_info=True)
            logger.error("Falling back to a PLACEHOLDER observation (energy 0.0, zero forces); "
                         f"GP1 failures so far: {self.gp1_training_failures}. "
                         "Results of this run should be treated with suspicion.")
            return 0.0, np.zeros_like(position)

    def _snapshot_average_observation(self, position, snapshot_data, error) -> Tuple[float, npt.NDArray[np.float64]]:
        """S7 fallback: mean referenced snapshot energy and mean moving-atom force of
        the evaluation whose GP1 failed (frozen-atom forces zero, as in GP1 results)."""
        energies, forces_moving = snapshot_data
        energy = float(np.mean(energies))
        full_forces = self._full_forces(position, np.mean(forces_moving, axis=0))
        logger.error(f"GP1 evaluation failed: {error}", exc_info=True)
        logger.error(f"Using the plain average of {len(energies)} snapshots instead of the GP1 prediction; "
                     f"GP1 failures so far: {self.gp1_training_failures}.")
        self._last_e_thermal = energy
        self._last_snapshot_energies = energies
        self.obs_total += 1
        return energy, full_forces

    def _last_cloud(self):
        """The thermal cloud of the last accurate evaluation (gp1_model.GP1.clouds; none at 0 K)."""
        return self.gp1.clouds[-1] if self.gp1.clouds else None

    def _start_cloud(self):
        """The thermal cloud of the start's accurate evaluation (_evaluate_initial_position): the run's first
        'evaluation' cloud, after the reference's; a continued run's earlier clouds are the archive's (restore),
        and they come first, as in save()."""
        return next(c for c in self._prior.get('cloud', []) + self.gp1.clouds if c['context'] == 'evaluation')

    # ------------------------------------------------------------------
    # Relaxation phase (one outer iteration): walk the dimer on the GP2 surface
    # ------------------------------------------------------------------
    def _gp_convergence_threshold(self) -> float:
        """Force threshold on the GP2 surface for this outer iteration (adaptive if enabled)."""
        if self.enable_adaptive_convergence and len(self.maxF_R_acc) > 0:
            return max(min(self.maxF_R_acc) / self.divisor_T_dimer_gp,
                       self.dimer_stopping_criteria / GP_THRESHOLD_DIVISOR,
                       GP_THRESHOLD_ABS_MIN)
        return self.dimer_stopping_criteria / GP_THRESHOLD_DIVISOR

    def _set_relaxation_start(self) -> None:
        """Start from the last converged point or the initial position; initialise the
        dimer orientation from the largest force if it is still unset."""
        if self.bigiter > self.num_bigiter_initloc and self.R_latest_conv is not None:
            self.R = self.R_latest_conv.copy()
            self.orient = self.orient_latest_conv.copy()
            return
        self.R = self.initial_position.copy()
        if 'restart-orientation' in self.numerical_fixes and self.orient_initial is not None:
            # R3 (docs/NUMERICAL_NOTES.pdf): the orientation at the end of the previous walk
            # has an arbitrary sign near a saddle, and Dimer steps along +orient while the
            # curvature is positive; every re-walk starts as the first one did
            self.orient = self.orient_initial.copy()
        if 'trust-region-restart' in self.numerical_fixes and self.enable_trust_region:
            # TR1: the radius of the previous walk's end (down to 0.01 Å near the frontier)
            # would throttle this walk at the minimum, where the GP2 force is noise
            self.trust_region.radius = self.trust_region_initial
        if self.orient is None and len(self.G_all) > 0:
            # along the force on the atom with the largest force at the start
            G_R = self.G_all[0]
            forces_3d = G_R.reshape(-1, 3)
            max_force_atom = np.argmax(np.linalg.norm(forces_3d, axis=1))
            orient_1d = np.zeros(len(G_R))
            orient_1d[3*max_force_atom:3*max_force_atom+3] = forces_3d[max_force_atom]
            self.orient = (orient_1d / np.linalg.norm(orient_1d)).reshape(1, -1)

    def _trust_radius(self) -> Optional[float]:
        """Current trust-region radius, or None when the trust region is off."""
        return self.trust_region.radius if self.enable_trust_region else None

    def _log_relaxation_step(self, inner_iter, E_gp, maxF_gp, G_gp, curvature) -> None:
        """Append one inner-iteration record to the relaxation log."""
        self.relaxation_log.append({
            'outer_iteration': self.bigiter,
            'inner_iteration': inner_iter,
            'energy': E_gp,
            'max_force': maxF_gp,
            'forces': G_gp.copy(),
            'position': self.R.copy(),
            'curvature': curvature,
            'trust_region_radius': self._trust_radius(),
        })

    def _inner_convergence_reason(self, inner_iter, maxF_gp, curvature, T_dimer_gp) -> Optional[str]:
        """Exit reason if the dimer has converged on the GP2 surface (standard /
        GP2-force / relaxed-saddle criteria, checked in that order), else None.
        The standard and relaxed criteria do not apply while the GP2 energy is
        negative (below the start) after the first step."""
        if 'saddle-convergence' in self.numerical_fixes and not (curvature is not None and curvature < 0):
            return None  # CV2: no exit before the dimer has found negative curvature here
        below_start = inner_iter > 0 and self.E_R_gp and self.E_R_gp[-1] < 0
        if maxF_gp < T_dimer_gp and not below_start:
            kind, reason = "standard", "standard_convergence"
        elif maxF_gp < GP2_FORCE_EXIT_LIMIT:
            kind, reason = "gp2_force_converged", "gp2_force_limit"
        elif (curvature is not None and curvature < 0 and maxF_gp < self.relaxed_saddle_criteria
                and not below_start):
            kind, reason = "relaxed_saddle", "relaxed_saddle"
        else:
            return None
        self.R_latest_conv = self.R.copy()
        self.orient_latest_conv = self.orient.copy()
        self.convergence_type = kind
        return reason

    def _force_minimum_passed(self, inner_iter, maxF_gp) -> bool:
        """Force-minimum detector check; records the event and returns True if passed
        (the walk goes on)."""
        if not self.enable_force_minimum_detection:
            return False
        passed_minimum, min_force = self.force_minimum_detector.detect_minimum_passed()
        if passed_minimum:
            self.force_minimum_events.append({
                'iteration': self.bigiter,
                'inner_iteration': inner_iter,
                'min_force': min_force,
                'current_force': maxF_gp
            })
        return passed_minimum

    def _apply_trust_region(self, step_vector):
        """Limit the dimer step to the trust-region radius (if enabled)."""
        if self.enable_trust_region:
            step_vector = self.trust_region.limit_step(step_vector)
        return step_vector

    def _oscillation_detected(self, inner_iter, R_new) -> bool:
        """Oscillation check at the proposed position; shrinks the trust region if detected."""
        if not (self.enable_oscillation_detection and self.oscillation_detector.check_oscillation(R_new)):
            return False
        self.oscillation_events.append({
            'iteration': self.bigiter,
            'inner_iteration': inner_iter,
            'position': R_new.copy()
        })
        if self.enable_trust_region:
            self.trust_region.radius *= OSCILLATION_RADIUS_FACTOR
        return True

    def _update_trust_region(self, inner_iter, step_vector) -> None:
        """Adjust the trust-region radius from the last two GP force vectors."""
        if self.enable_trust_region and inner_iter > 0 and len(self.G_R_gp) > 1:
            self.trust_region.adjust_radius(self.G_R_gp[-2], self.G_R_gp[-1], np.linalg.norm(step_vector))

    def _inner_stop_reason(self, inner_iter, R_new, oscillating) -> Optional[str]:
        """Stopping criteria after a step (inter-atomic distances, displacement,
        prolonged oscillation).  Returns the exit reason or None."""
        if inner_iter > 0 and self._check_interatomic_distances(R_new):
            self.num_es1 += 1
            return "interatomic_distance"
        if inner_iter > 0 and self._check_displacement(R_new):
            self.num_es2 += 1
            return "displacement_limit"
        if oscillating and inner_iter > OSCILLATION_MIN_INNER_STEPS:
            return "oscillation_limit"
        return None

    def _finish_relaxation_log(self, exit_reason, iterations_completed, converged) -> None:
        """Record why the inner loop exited."""
        self.relaxation_exit_events.append({'outer_iteration': self.bigiter, 'inner_iterations': iterations_completed,
                                            'reason': exit_reason, 'converged': converged,
                                            'trust_region_radius': self._trust_radius()})

    def _accurate_observation(self, position):
        """Accurate (GP1 thermal) evaluation of position, stored as an observation and
        in the accurate histories (energy, max moving-atom force); returns (E, G)."""
        E_R, G_R = self._evaluate_position(position)
        self._add_observation(position, E_R, G_R)
        self.E_R_acc.append(E_R)
        self.maxF_R_acc.append(np.max(np.abs(G_R.reshape(-1, 3)[self.moving_indices])))
        return E_R, G_R

    def _accurate_final_evaluation(self) -> None:
        """Evaluate the relaxed position accurately (or reuse the GP2 values when
        --eval-image1) and append to the accurate histories."""
        if self.eval_image1:
            self.E_R_acc.append(self.E_R_gp[-1])
            self.maxF_R_acc.append(self.maxF_R_gp[-1])
        else:
            self._accurate_observation(self.R)
            self._end_snapshot_energies = self._last_snapshot_energies
            self._saddle_cloud = self._last_cloud()

    def _append_table_entry(self, oscillating, force_minimum_detected, inner_iter) -> None:
        """Add this outer iteration's row to the progress table (energies relative to
        the GP1 energy at the start)."""
        final_E_gp1 = final_maxF_gp1 = np.nan
        if self.gp1 and self.gp1.model is not None:
            try:
                gp1_pred_e, gp1_pred_f, _, _ = self.gp1.predict(self._moving(self.R).reshape(1, -1))
                final_E_gp1 = float(gp1_pred_e[0])
                final_maxF_gp1 = np.max(np.abs(gp1_pred_f))
            except RuntimeError as e:
                # a GP1 whose training failed (S7 fallback) cannot fill this column
                logger.error(f"GP1 prediction for the progress table failed: {e}")
        final_E_gp2 = self.E_R_gp[-1] if self.E_R_gp else np.nan
        final_maxF_gp2 = self.maxF_R_gp[-1] if self.maxF_R_gp else np.nan
        E_R = self.E_R_acc[-1]
        self.table_history.append({
            'step': self.bigiter,
            'E_GP1': final_E_gp1 - self.initial_energy_for_table if not np.isnan(final_E_gp1) else np.nan,
            'E_GP2': final_E_gp2 - self.initial_energy_for_table if not np.isnan(final_E_gp2) else np.nan,
            'E_Actual': E_R - self.initial_energy_for_table,
            'F_GP1': final_maxF_gp1,
            'F_GP2': final_maxF_gp2,
            'F_Actual': self.maxF_R_acc[-1],
            'Curvature_dimer': self.dimer.Curv if hasattr(self.dimer, 'Curv') else np.nan,
            'convergence_type': self.convergence_type,
            'trust_region_radius': self._trust_radius(),
            'oscillating': oscillating,
            'force_minimum_detected': force_minimum_detected,
            'inner_iterations': inner_iter
        })

    def _relaxation_phase(self):
        """One outer iteration: retrain GP2, walk the dimer on the GP2 surface until a
        convergence or stopping criterion fires, then evaluate the end point accurately."""
        self._train_gp2()
        T_dimer_gp = self._gp_convergence_threshold()
        self._set_relaxation_start()

        self.dimer.x = self.R.copy()
        self.dimer.orient = self.orient.copy()
        self.dimer.force_func = self._force_func_gp
        self.dimer.dimer_stopping_criteria = T_dimer_gp
        if 'saddle-convergence' in self.numerical_fixes:
            # CV2 (docs/NUMERICAL_NOTES.pdf): forget the curvature of another position and
            # GP2 model, and let the walker alone decide convergence (the Dimer would not
            # even rotate where the GP2 force is small, e.g. at the start minimum)
            self.dimer.__dict__.pop('Curv', None)
            self.dimer.dimer_stopping_criteria = 0.0
        if 'translation-memory-reset' in self.numerical_fixes:
            # DM1 (docs/NUMERICAL_NOTES.pdf): the L-BFGS steps and force differences stored by the last
            # relaxation (or by the discarded steps of the initial rotations) belong to another GP2 surface
            self.dimer._reset_trans_memory()
        if self.enable_oscillation_detection and 'oscillation-detection' in self.numerical_fixes:
            # OD1: a restart from the same point is not a cycle of the walker
            self.oscillation_detector.position_history = []

        converged = oscillating = force_minimum_detected = False
        exit_reason = "max_iterations"
        iterations_completed = 0
        for inner_iter in range(self.max_inner_iterations):
            iterations_completed = inner_iter + 1
            E_gp, G_gp = self._gp_evaluate(self.R)
            maxF_gp = np.max(np.abs(G_gp))
            # the dimer has a curvature once it has rotated
            curvature = self.dimer.Curv if hasattr(self.dimer, 'Curv') else None
            self.E_R_gp.append(E_gp)
            self.maxF_R_gp.append(maxF_gp)
            self.G_R_gp.append(G_gp.copy())
            self._log_relaxation_step(inner_iter, E_gp, maxF_gp, G_gp, curvature)
            if self.enable_force_minimum_detection:
                self.force_minimum_detector.update(maxF_gp, curvature)

            reason = self._inner_convergence_reason(inner_iter, maxF_gp, curvature, T_dimer_gp)
            if reason is not None:
                converged = True
                exit_reason = reason
                break
            if self._force_minimum_passed(inner_iter, maxF_gp):
                force_minimum_detected = True

            # dimer step on the GP2 surface
            self.dimer.x = self.R.copy()
            self.dimer.orient = self.orient.copy()
            step_vector = self._apply_trust_region(self.dimer.run())
            # Dimer.run() has already moved dimer.x by the raw step, so the historical
            # expression applies the step twice (S1)
            if 'double-step' in self.numerical_fixes:
                R_new = self.R + step_vector
            else:
                R_new = self.dimer.x + step_vector

            if self._oscillation_detected(inner_iter, R_new):
                oscillating = True
            self.R = R_new.copy()
            self.orient = self.dimer.orient.copy()
            self._update_trust_region(inner_iter, step_vector)

            reason = self._inner_stop_reason(inner_iter, R_new, oscillating)
            if reason is not None:
                exit_reason = reason
                break

        self._finish_relaxation_log(exit_reason, iterations_completed, converged)
        self._accurate_final_evaluation()
        # 'inner_iterations' in the table is the last 0-based inner index (one less
        # than iterations_completed); kept as is for output compatibility
        self._append_table_entry(oscillating, force_minimum_detected, inner_iter)

    def _check_convergence(self) -> Tuple[bool, str]:
        """Outer-loop convergence after a relaxation phase: (converged, kind)."""
        maxF_gp2 = self.maxF_R_gp[-1] if self.maxF_R_gp else np.inf
        if 'accurate-convergence' in self.numerical_fixes:
            # CV1 (docs/NUMERICAL_NOTES.pdf): judge the end point by its accurate (GP1
            # thermal) force, as the GP2-only walker does, not by the GP2 prediction
            maxF_gp2 = self.maxF_R_acc[-1]
        curvature = self.dimer.Curv if hasattr(self.dimer, 'Curv') else None
        latest_gp2_energy = self.E_R_gp[-1] if self.E_R_gp else np.inf

        # If GP2 energy is still negative, force the outer loop to continue (assumes a
        # start minimum below the saddle; with CV2 the curvature test replaces it, and
        # a start above the saddle, e.g. an unrelaxed cell, can then converge)
        if latest_gp2_energy < 0.0 and 'saddle-convergence' not in self.numerical_fixes:
            return False, ""

        # 1. Standard convergence; 2. relaxed saddle convergence (dimer curvature < 0);
        # either one only if the end point is a saddle (CV2, _saddle_confirmed)
        kind = None
        if maxF_gp2 < self.dimer_stopping_criteria:
            kind = "standard"
        elif curvature is not None and curvature < 0 and maxF_gp2 < self.relaxed_saddle_criteria:
            kind = "relaxed_saddle"
        if kind is not None and self._saddle_confirmed():
            return True, kind

        # 3. Force minimum passed at least twice and the GP2 force rising over the last 3 steps
        if (self.enable_force_minimum_detection and len(self.force_minimum_events) >= 2
                and len(self.maxF_R_gp) >= 3
                and self.maxF_R_gp[-3] < self.maxF_R_gp[-2] < self.maxF_R_gp[-1]):
            return True, "force_minimum_passed"
        return False, ""

    def _saddle_confirmed(self) -> bool:
        """CV2 (docs/NUMERICAL_NOTES.pdf): one accurate evaluation of image 1 must give a
        negative curvature along the dimer at the end point.  A small force alone also
        holds at a minimum (the start), and the GP2 curvature is near zero where GP2
        is flat.  Always True without CV2 or with --eval-image1 (no accurate end point)."""
        if 'saddle-convergence' not in self.numerical_fixes or self.eval_image1:
            return True
        orient = self.orient.ravel()
        G_R = self.G_all[-1]  # accurate force at the end point (_accurate_final_evaluation)
        R1 = self.R + self.dimer_sep * orient
        E1, G1 = self._evaluate_position(R1)
        curvature = float(np.dot(G_R - G1, orient)) / self.dimer_sep
        self.table_history[-1]['curvature_accurate'] = curvature
        if curvature >= 0:
            # GP2 learns the curvature; at a saddle the end point stays the last observation
            self._add_observation(R1, E1, G1)
        return curvature < 0

    def _establish_energy_reference(self) -> None:
        """Set the energy zero from a GP1 thermal average at the starting position
        (skipped when a checkpoint already provided it)."""
        if self.reference_set:
            return
        self.gp1.current_location = self.initial_position.copy()
        self.gp1.set_current_iteration("reference_establishment")
        self.gp1.energy_reference = None  # GP1 must not reference this evaluation itself
        _, e_thermal_ref, _ = self.gp1.get_thermalized_current_location(
            num_snapshots=self.num_snapshots,
            thermal_noise=self.thermal_noise,
            eigenvalues_tr=self.eigenvalues_tr,
            eigenvectors_tr=self.eigenvectors_tr,
            context='reference_establishment',
            dimer_step=None,
            moving_only=True
        )
        self.energy_reference = e_thermal_ref
        self.reference_set = True
        self.gp1.energy_reference = self.energy_reference

    def _evaluate_initial_position(self):
        """Accurate (GP1 thermal) evaluation of the starting position; returns (E_R, G_R)."""
        E_R, G_R = self._accurate_observation(self.initial_position)
        self.R = self.initial_position.copy()
        return E_R, G_R

    def _record_initial_table_entry(self) -> None:
        """Row 0 of the progress table: GP1 energy at the start (trained by the initial
        rotations) defines the zero of all table energies; without a GP1 model (0 K, or
        a GP1 whose prediction fails) the accurate energy does."""
        initial_E_gp1 = initial_F_gp1 = np.nan
        self.initial_energy_for_table = self.E_R_acc[-1]
        if self.gp1.model is not None:
            try:
                pred_e_gp1, pred_f_gp1, _, _ = self.gp1.predict(self._moving(self.initial_position).reshape(1, -1))
                initial_E_gp1 = float(pred_e_gp1[0])
                initial_F_gp1 = np.max(np.abs(pred_f_gp1))
                self.initial_energy_for_table = initial_E_gp1
            except RuntimeError as e:
                logger.error(f"GP1 prediction at the initial position failed: {e}")
        self.table_history.append({
            'step': 0,
            'E_GP1': 0.0000 if not np.isnan(initial_E_gp1) else np.nan,  # GP1 defines the reference
            'E_GP2': np.nan,  # no GP2 yet
            'E_Actual': self.E_R_acc[-1] - self.initial_energy_for_table,
            'F_GP1': initial_F_gp1,
            'F_GP2': np.nan,
            'F_Actual': self.maxF_R_acc[-1],
            'Curvature_dimer': np.nan,
        })

    def _finalize_run(self) -> None:
        """Vineyard attempt frequency from the last GP2 model, then the final archive."""
        if self.gp2_trained and len(self.R_all) >= 2:
            self._calculate_vineyard_frequency()
        self.save(final=True)

    def run(self) -> Tuple[npt.NDArray[np.float64], float, npt.NDArray[np.float64]]:
        """Run the full saddle-point search.

        Stages: energy reference -> initial evaluation -> initial rotations ->
        optional no-GP translation -> outer loop of relaxation phases until a
        convergence criterion fires or max_dimer_steps is reached.
        Returns (final_position, final_energy, final_forces).
        """
        first_step = 1
        if self.resumed_from_checkpoint:
            # C1 (docs/NUMERICAL_NOTES.pdf): the start point, energy reference, initial
            # rotations and table row 0 come from the checkpoint; max_dimer_steps more
            # outer iterations follow, numbered on from the last completed one.
            first_step = self.bigiter + 1
            print(f"resuming after outer step {self.bigiter} ({self.obs_total} observations restored)")
        else:
            self._establish_energy_reference()
            E_R, G_R = self._evaluate_initial_position()

            # Check initial convergence (CV2, docs/NUMERICAL_NOTES.pdf: not before the
            # search, whose curvature test tells a saddle from the start minimum)
            if (self.maxF_R_acc[-1] < self.dimer_stopping_criteria
                    and 'saddle-convergence' not in self.numerical_fixes):
                self.converged = True
                print("converged at the initial position")
                self._finalize_run()
                return self.R, E_R, G_R

            self._perform_initial_rotations()
            self.orient_initial = self.orient.copy()
            self._record_initial_table_entry()
            if self.inittrans_nogp:
                self._perform_initial_translation()
        print(f"energy reference {self.energy_reference:.6f} eV; {self.obs_total} evaluations before the walk\n"
              f"{'step':>4} {'E_acc':>9} {'F_acc':>8} {'E_GP2':>9} {'F_GP2':>8} {'curv':>8} {'inner':>5}  exit")

        for self.bigiter in range(first_step, first_step + self.max_dimer_steps):
            if self.bigiter % self.checkpoint_interval == 0:
                self.save()
            self._relaxation_phase()
            converged, convergence_type = self._check_convergence()
            self._print_row(convergence_type)
            if converged:
                self.converged = True
                self.convergence_type = convergence_type
                break
            # Best accurate max force so far (not updated on the converging step)
            self.min_force_achieved = min(self.min_force_achieved, self.maxF_R_acc[-1])

        G_R = self.G_all[-1]  # the end point's forces: V3's minimum refinement adds observations
        self._finalize_run()
        return self.R, self.E_R_acc[-1], G_R

    def calculations(self) -> int:
        """Calculator calls so far: every snapshot of every cloud (at 0 K one per evaluation, plus the reference)
        and the further draws of the end clouds."""
        clouds = self._prior.get('cloud', []) + self.gp1.clouds
        extra = sum(len(c['energies']) - self.num_snapshots for c in self._end_clouds)
        return sum(len(c['energies']) for c in clouds) + extra if clouds else self.obs_total + 1

    def _print_row(self, convergence_type=''):
        """One console line per outer step: the last table row."""
        r = self.table_history[-1]
        cell = lambda v, w, p: f"{v:{w}.{p}f}" if v == v else '---'.rjust(w)
        exit_reason = self.relaxation_exit_events[-1]['reason'] if self.relaxation_exit_events else ''
        print(f"{r['step']:4d} {cell(r['E_Actual'], 9, 4)} {cell(r['F_Actual'], 8, 4)} {cell(r['E_GP2'], 9, 4)} "
              f"{cell(r['F_GP2'], 8, 4)} {cell(r['Curvature_dimer'], 8, 3)} {r['inner_iterations'] + 1:5d}  {exit_reason}"
              + (f"  curvature {r['curvature_accurate']:.3f}" if 'curvature_accurate' in r else '')
              + (f"  converged ({convergence_type})" if convergence_type else ''), flush=True)

    def _detectors(self) -> dict:
        """The trust region's, the oscillation detector's and the force-minimum detector's state."""
        return dict(
            trust_region=({'radius': self.trust_region.radius, 'history': self.trust_region.history}
                          if self.enable_trust_region else None),
            oscillation=({'position_history': [p.tolist() for p in self.oscillation_detector.position_history]}
                         if self.enable_oscillation_detection else None),
            force_minimum=({'force_history': self.force_minimum_detector.force_history,
                            'curvature_history': self.force_minimum_detector.curvature_history}
                           if self.enable_force_minimum_detection else None))

    def save(self, final=False) -> None:
        """Write the run archive: the search so far (walk), the thermal clouds, the GP trainings, the
        Vineyard analysis (modes) and the state --continuation restores (state)."""
        a = archive()
        steps = [e for e in self.relaxation_log]
        a['walk'] = {'table': self.table_history, 'exits': self.relaxation_exit_events,
                     'oscillations': [{k: v for k, v in e.items() if k != 'position'} for e in self.oscillation_events],
                     'force_minima': self.force_minimum_events}
        if self.oscillation_events:
            a['walk/oscillation_R'] = np.array([e['position'] for e in self.oscillation_events])
        nan = lambda v: np.nan if v is None else v
        a.group('walk', R=self.R_all, E=self.E_all.ravel(), G=self.G_all, E_thermal=self.e_thermal_all.ravel(),
                E_outer=np.array(self.E_R_acc), F_outer=np.array(self.maxF_R_acc),
                E_inner=np.array(self.E_R_gp), F_inner=np.array(self.maxF_R_gp),
                steps=np.array([[e['outer_iteration'], e['inner_iteration'], e['energy'], e['max_force'],
                                 nan(e['curvature']), nan(e['trust_region_radius'])] for e in steps]).reshape(-1, 6),
                steps_R=np.array([e['position'] for e in steps]).reshape(-1, self.n_dof),
                steps_G=np.array([e['forces'] for e in steps]).reshape(-1, self.n_dof))
        clouds = self._prior.get('cloud', []) + self.gp1.clouds
        a['cloud'] = [{k: c[k] for k in ('context', 'step', 'seconds')} for c in clouds]
        if clouds:
            a.group('cloud', **{k: np.array([c[k] for c in clouds]) for k in ('positions', 'energies', 'forces')})
        if self._end_clouds:
            a['cloud_end'] = [{k: c[k] for k in ('context', 'centre')} for c in self._end_clouds]
            a.group('cloud_end', **{k: np.array([c[k] for c in self._end_clouds]) for k in ('positions', 'energies', 'forces')})
        for name, gp in (('gp1', self.gp1), ('gp2', self.gp2)):
            trainings, states = self._prior.get(name, ([], []))
            if gp is not None:
                trainings, states = trainings + gp.trainings, states + gp.states
            if states:   # the model's parameters after each training, one row per training (gp_base.unpack_state)
                rows, layout = pack_states(states)
                a[name] = {'trainings': trainings, 'layout': layout}
                a[f'{name}/states'] = rows
        if self.modes is not None:
            arrays = {k: v for k, v in self.modes.items() if isinstance(v, np.ndarray)}
            a['modes'] = {k: v for k, v in self.modes.items() if k not in arrays}
            a.group('modes', **arrays)
        state = {k: getattr(self, k) for k in STATE}
        state.update(initial_energy_for_table=getattr(self, 'initial_energy_for_table', None), **self._detectors())
        if not final:
            # version 1.x continued a run with the detectors as they were when its last outer step began (C1 off)
            self._step_detectors = copy.deepcopy(dict(
                self._detectors(), min_force_achieved=self.min_force_achieved, convergence_type=self.convergence_type,
                gp1_training_failures=self.gp1_training_failures, oscillation_events=self.oscillation_events,
                force_minimum_events=self.force_minimum_events))
        if getattr(self, '_step_detectors', None) is not None:
            state['at_last_step'] = self._step_detectors
        rng = self.gp1.__dict__.get('_snapshot_rng')   # TS2: the displacements every position replays
        arrays = {k: getattr(self, k) for k in ('R', 'orient', 'R_latest_conv', 'orient_latest_conv', 'orient_initial')
                  if getattr(self, k) is not None}
        if rng is not None:
            state['rng'] = {'pos': rng[2], 'has_gauss': rng[3], 'cached_gaussian': rng[4]}
            arrays['rng_keys'] = rng[1]
        a['state'] = state
        a.group('state', **arrays)
        a.save()

    def restore(self) -> None:
        """--continuation: the walker's state from the archive's last checkpoint.
        Historically GP1 does not get the restored reference, so evaluations after a
        restart are stored as absolute energies (C2); with continuation-resume (C1) the
        run goes on after the checkpoint, else it restarts at step 1 with the observations."""
        a = archive()
        state, walk = a['state'], a['walk']
        for k in STATE:
            setattr(self, k, state[k])
        self.R_all, self.G_all = a['walk/R'], a['walk/G']
        self.E_all, self.e_thermal_all = a['walk/E'].reshape(-1, 1), a['walk/E_thermal'].reshape(-1, 1)
        self.E_R_acc, self.maxF_R_acc = a['walk/E_outer'].tolist(), a['walk/F_outer'].tolist()
        self.E_R_gp, self.maxF_R_gp = a['walk/E_inner'].tolist(), a['walk/F_inner'].tolist()
        self.table_history, self.relaxation_exit_events = walk['table'], walk['exits']
        self.force_minimum_events = walk['force_minima']
        for k in ('R', 'orient', 'R_latest_conv', 'orient_latest_conv', 'orient_initial'):
            setattr(self, k, a[f'state/{k}'] if f'state/{k}' in a else None)
        if 'continuation-reference' in self.numerical_fixes:
            self.gp1.energy_reference = self.energy_reference
        resume = 'continuation-resume' in self.numerical_fixes
        detectors = state if resume or 'at_last_step' not in state else state['at_last_step']
        if not resume and 'at_last_step' in state:
            for k in ('min_force_achieved', 'convergence_type', 'gp1_training_failures', 'force_minimum_events'):
                setattr(self, k, detectors[k])
        if detectors['trust_region'] and self.enable_trust_region:
            self.trust_region.radius = detectors['trust_region']['radius']
            self.trust_region.history = detectors['trust_region']['history']
        if detectors['oscillation'] and self.enable_oscillation_detection:
            self.oscillation_detector.position_history = [np.array(p) for p in detectors['oscillation']['position_history']]
            self.oscillation_events = ([dict(e, position=np.array(e['position'])) for e in detectors['oscillation_events']]
                                       if 'oscillation_events' in detectors else
                                       [dict(e, position=a['walk/oscillation_R'][i]) for i, e in enumerate(walk['oscillations'])])
        if detectors['force_minimum'] and self.enable_force_minimum_detection:
            self.force_minimum_detector.force_history = detectors['force_minimum']['force_history']
            self.force_minimum_detector.curvature_history = detectors['force_minimum']['curvature_history']
        if 'rng' in state:
            self.gp1._snapshot_rng = ('MT19937', a['state/rng_keys'], state['rng']['pos'], state['rng']['has_gauss'],
                                      state['rng']['cached_gaussian'])
        self._prior = {name: (a[name]['trainings'], [unpack_state(row, a[name]['layout']) for row in a[f'{name}/states']])
                       for name in ('gp1', 'gp2') if name in a}
        if 'cloud/positions' in a:
            P, E, G = a['cloud/positions'], a['cloud/energies'], a['cloud/forces']
            self._prior['cloud'] = [dict(c, positions=P[i], energies=E[i], forces=G[i]) for i, c in enumerate(a['cloud'])]
        if resume:
            # C1: no GP2 training here; the first resumed outer iteration trains it.
            # Outer iterations completed = step of the last progress-table row: a checkpoint
            # written at the start of iteration k holds k-1 of them, the final one k.
            self.bigiter = self.table_history[-1]['step'] if self.table_history else self.bigiter
            row0_actual = self.table_history[0]['E_Actual'] if self.table_history else 0.0
            self.initial_energy_for_table = self.E_R_acc[0] - row0_actual
            steps, R, G = a['walk/steps'], a['walk/steps_R'], a['walk/steps_G']
            none = lambda v: None if np.isnan(v) else float(v)
            self.relaxation_log = [
                {'outer_iteration': int(o), 'inner_iteration': int(i), 'energy': e, 'max_force': f,
                 'forces': G[k], 'position': R[k], 'curvature': none(c), 'trust_region_radius': none(t)}
                for k, (o, i, e, f, c, t) in enumerate(steps) if o <= self.bigiter]
            self.resumed_from_checkpoint = True
        elif len(self.R_all) > 1:
            self._train_gp2()

    def _compute_gp2_hessian(self, position_moving: npt.NDArray[np.float64], epsilon: float = 1e-4) -> npt.NDArray[np.float64]:
        """Hessian (eV/Å², 3*N_moving square) of the GP2 surface at the moving-atom
        positions.  V3 (docs/NUMERICAL_NOTES.pdf): central differences (1e-3 Å) of the
        GP2 forces, the surface the dimer walks on; legacy: second differences of the
        GP2 energy output, which is fitted to a few energies only (saddle curvatures a
        factor 2-3 too small on bcc Mo)."""
        n = len(position_moving)
        pos = position_moving.flatten()
        if 'vineyard-force-hessian' in self.numerical_fixes:
            steps = np.vstack([pos + sign * 1e-3 * e for e in np.eye(n) for sign in (1, -1)])
            forces = self.gp2.predict(steps)[1]
            H = -(forces[0::2] - forces[1::2]).T / 2e-3
            return 0.5 * (H + H.T)

        def energy(p):
            return float(self.gp2.predict(p.reshape(1, -1))[0][0])

        e0 = energy(pos)
        e_plus = np.zeros(n)
        e_minus = np.zeros(n)
        H = np.zeros((n, n))
        for i in range(n):
            p = pos.copy()
            p[i] += epsilon
            e_plus[i] = energy(p)
            p = pos.copy()
            p[i] -= epsilon
            e_minus[i] = energy(p)
            H[i, i] = (e_plus[i] - 2.0 * e0 + e_minus[i]) / (epsilon ** 2)
        for i in range(n):
            for j in range(i + 1, n):
                p = pos.copy()
                p[i] += epsilon
                p[j] += epsilon
                H[i, j] = H[j, i] = (energy(p) - e_plus[i] - e_plus[j] + e0) / (epsilon ** 2)
        return H

    def _with_moving(self, pos_full: np.ndarray, x_moving: np.ndarray) -> np.ndarray:
        """Copy of a full position with the moving atoms replaced."""
        pos_full = pos_full.copy()
        pos_full.reshape(-1, 3)[self.moving_indices] = x_moving.reshape(-1, 3)
        return pos_full

    def _refine_minimum(self, pos_full: np.ndarray) -> Tuple[float, np.ndarray]:
        """V3: accurate evaluation at GP2's minimum; while the accurate force is above the
        stopping criterion the point is added to GP2, which is retrained, and the Newton
        steps repeated (at most MINIMUM_REFINEMENTS further evaluations). Returns the
        accurate energy and the position of the last evaluated point."""
        e, f = self._evaluate_position(pos_full)
        for _ in range(MINIMUM_REFINEMENTS):
            if np.max(np.abs(self._moving(f))) < self.dimer_stopping_criteria:
                break
            self._add_observation(pos_full, e, f)
            self._train_gp2()
            pos_full = self._with_moving(pos_full, self._gp2_minimum(self._moving(pos_full)))
            e, f = self._evaluate_position(pos_full)
        return e, pos_full

    def _gp2_minimum(self, x: np.ndarray) -> np.ndarray:
        """V3: Newton steps (at most 0.1 Å each) on the GP2 forces from x to the GP2 minimum,
        with the absolute curvatures, so that every step goes downhill."""
        for _ in range(30):
            F = self.gp2.predict(x.reshape(1, -1))[1].ravel()
            if np.max(np.abs(F)) < 1e-4:
                break
            w, v = np.linalg.eigh(self._compute_gp2_hessian(x))
            step = v @ ((v.T @ F) / np.maximum(np.abs(w), 1e-2))
            x = x + step * min(1.0, 0.1 / np.linalg.norm(step))
        return x

    def _vineyard_moving_masses(self) -> np.ndarray:
        """Masses (amu) of the moving atoms, from the mass vector given to the walker."""
        if not isinstance(self.mass, np.ndarray):
            return np.full(self.n_moving, float(self.mass))
        if len(self.mass) == self.n_atoms:
            return self.mass[self.moving_indices]
        if len(self.mass) == self.n_moving:
            return self.mass
        if 'vineyard-masses' in self.numerical_fixes and len(self.mass) == 3 * self.n_atoms:
            # V1 (docs/NUMERICAL_NOTES.pdf): run_tad passes one mass per coordinate
            return self.mass.reshape(-1, 3)[:, 0][self.moving_indices]
        return np.full(self.n_moving, np.mean(self.mass))

    @staticmethod
    def _eigenvalues_to_freq_THz(evals: np.ndarray) -> np.ndarray:
        """Convert dynamical-matrix eigenvalues (eV/(amu*A^2)) to frequencies in THz."""
        # eV/(amu*Å²) -> s^-2
        eV_to_J = 1.602176634e-19
        amu_to_kg = 1.66053906660e-27
        ang_to_m = 1.0e-10
        conv = eV_to_J / (amu_to_kg * ang_to_m**2)  # ~9.6485e27 s^-2
        omega = np.sqrt(np.abs(evals) * conv)
        freq_Hz = omega / (2.0 * np.pi)
        return freq_Hz * 1e-12  # Hz -> THz

    def _accurate_hessian(self, pos_moving: np.ndarray, h: float = 0.02) -> np.ndarray:
        """V4: Hessian of the accurate thermal surface on the moving atoms by central
        differences of the accurate forces (2 x 3N evaluations, not added to the data)."""
        full = self.R.copy()
        H = np.zeros((pos_moving.size, pos_moving.size))
        for k in range(pos_moving.size):
            forces = []
            for sign in (1, -1):
                x = pos_moving.copy()
                x[k] += sign * h
                full.reshape(-1, 3)[self.moving_indices] = x.reshape(-1, 3)
                forces.append(self._moving(self._evaluate_position(full)[1]))
            H[k] = -(forces[0] - forces[1]) / (2 * h)
        self.vineyard_evaluations += 2 * pos_moving.size
        return 0.5 * (H + H.T)

    def _vineyard_normal_modes(self, pos_moving: np.ndarray, inv_sqrt_mass: np.ndarray, at_saddle: bool = False):
        """Hessian at pos_moving (GP2; with V4 the FORCE_CONSTANTS block at the minimum and
        accurate central differences at the saddle), its mass-weighted symmetrised dynamical
        matrix, and that matrix's eigen-decomposition: returns (H, D, eigenvalues, eigenvectors)."""
        if 'vineyard-accurate-hessian' in self.numerical_fixes:
            H = self._accurate_hessian(pos_moving) if at_saddle else self._harmonic_start()[0]
        else:
            H = self._compute_gp2_hessian(pos_moving)
        D = H * np.outer(inv_sqrt_mass, inv_sqrt_mass)  # D_ij = H_ij / sqrt(m_i * m_j)
        D = 0.5 * (D + D.T)
        eigenvalues, eigenvectors = np.linalg.eigh(D)
        return H, D, eigenvalues, eigenvectors

    def _independent_draws(self, n):
        """The independent draw each of N thermal snapshots comes from (gp1_model): under CS1 the
        second half is the jump image of the first, under TS1 snapshots 2k and 2k + 1 are mirror
        images."""
        draws = np.arange(n)
        if self.jump_symmetry is not None and 'symmetric-cloud' in self.numerical_fixes:
            draws = draws % (n // 2)
        return draws // 2 if 'antithetic-snapshots' in self.numerical_fixes else draws

    def _end_cloud(self, context, centre, cloud):
        """The end cloud of the barrier at centre (--end-snapshots): the walk's cloud there, then
        end_snapshots - num_snapshots snapshots that continue the common stream past the walk's draws
        (gp1_model.generate_thermal_snapshot: the same draws at both end points, with their own mirror
        pairs and jump images), evaluated now. Returns the record for the archive (cloud_end): context
        ('minimum', 'start' or 'saddle'), centre, positions, raw energies, forces."""
        self.gp1.current_location = centre.copy()
        extra = self.gp1.evaluate_cloud(self.end_snapshots - self.num_snapshots, self.eigenvalues_tr,
                                        self.eigenvectors_tr, after=self.num_snapshots)
        record = {k: np.concatenate((cloud[k], v)) for k, v in zip(('positions', 'energies', 'forces'), extra)}
        return dict(record, context=context, centre=centre)

    def _barrier_sampling(self, saddle, minimum, context='minimum'):
        """V3: the sampling error of the barrier; saddle, minimum: (snapshot energies, position, cloud) of the
        two end points, context: the lower one's in cloud_end ('start' when the barrier is measured from the
        start). The same displacements are evaluated at both (TS2), so the error is the standard
        error of the paired differences over the independent draws (TS1's mirror image and CS1's jump image
        of a snapshot are not independent of it). With --end-snapshots both clouds are extended first
        (_end_cloud) and the barrier becomes the paired average over every snapshot of the end clouds."""
        snapshots_saddle, snapshots_min = saddle[0], minimum[0]
        draws = self._independent_draws(len(snapshots_saddle))
        if self.end_snapshots > self.num_snapshots:
            self._end_clouds = [self._end_cloud(context, *minimum[1:]), self._end_cloud('saddle', *saddle[1:])]
            snapshots_min, snapshots_saddle = (c['energies'] for c in self._end_clouds)
            more = self._independent_draws(self.end_snapshots - self.num_snapshots)
            draws = np.concatenate((draws, draws.max() + 1 + more))
        d = np.asarray(snapshots_saddle) - np.asarray(snapshots_min)
        if self._end_clouds:
            self.migration_barrier = float(d.mean())
        d = np.array([d[draws == k].mean() for k in np.unique(draws)])
        if len(d) > 1:
            self.migration_barrier_error = float(np.std(d, ddof=1) / np.sqrt(len(d)))

    def _calculate_vineyard_frequency(self):
        """Calculate Vineyard attempt frequency nu* using GP2 normal modes at minimum and saddle."""
        if self.gp2 is None or not self.gp2_trained:
            return

        # first observation = local minimum, current position = saddle
        pos_min_full = self.R_all[0]
        pos_saddle_full = self.R
        pos_min_moving = self._moving(pos_min_full)
        pos_saddle_moving = self._moving(pos_saddle_full)
        e_min = None
        if 'vineyard-force-hessian' in self.numerical_fixes:
            # V3: the minimum of the GP2 surface the saddle lies on, from the start, then
            # confirmed by accurate evaluations (GP2 knows the surface along the walk only)
            pos_min_full = self._with_moving(pos_min_full, self._gp2_minimum(pos_min_moving))
            if self.converged and not self.eval_image1:
                saddle = (self._end_snapshot_energies, pos_saddle_full, self._saddle_cloud)   # (snapshot energies, position, cloud)
                e_min, pos_min_full = self._refine_minimum(pos_min_full)
                minimum = (self._last_snapshot_energies, pos_min_full, self._last_cloud())
            pos_min_moving = self._moving(pos_min_full)

        masses_moving = self._vineyard_moving_masses()
        inv_sqrt_mass = 1.0 / np.sqrt(np.repeat(masses_moving, 3))

        # GP2 Hessians -> dynamical matrices -> normal modes at both end points
        H_min, D_min, eigenvalues_min, eigenvectors_min = self._vineyard_normal_modes(pos_min_moving, inv_sqrt_mass)
        H_saddle, D_saddle, eigenvalues_saddle, eigenvectors_saddle = self._vineyard_normal_modes(pos_saddle_moving, inv_sqrt_mass, at_saddle=True)

        freq_min_THz = self._eigenvalues_to_freq_THz(eigenvalues_min)
        freq_saddle_THz = self._eigenvalues_to_freq_THz(eigenvalues_saddle)

        n_imaginary_min = np.sum(eigenvalues_min < -1e-10)
        n_imaginary_saddle = np.sum(eigenvalues_saddle < -1e-10)

        # Vineyard formula: use real modes above threshold
        freq_threshold = 1e-3  # THz
        valid_min = (eigenvalues_min > 1e-10) & (freq_min_THz > freq_threshold)
        valid_saddle = (eigenvalues_saddle > 1e-10) & (freq_saddle_THz > freq_threshold)

        freq_min_valid = freq_min_THz[valid_min]
        freq_saddle_valid = freq_saddle_THz[valid_saddle]

        n_modes_min = len(freq_min_valid)
        n_modes_saddle = len(freq_saddle_valid)

        # V2 (docs/NUMERICAL_NOTES.pdf): Vineyard needs a minimum (no imaginary mode)
        # with exactly one more real mode than the saddle; otherwise nu* is not a rate.
        mode_check = 'vineyard-mode-check' in self.numerical_fixes
        problem = None
        if mode_check:
            problem = self._vineyard_mode_problem(n_modes_min, n_modes_saddle, n_imaginary_min,
                                                  n_imaginary_saddle)
            if problem is None and 'vineyard-force-hessian' in self.numerical_fixes:
                min_force = np.max(np.abs(self.gp2.predict(pos_min_moving.reshape(1, -1))[1]))
                if min_force > 0.01:  # V3: the Newton steps did not reach a GP2 minimum
                    problem = (f"no minimum of the GP2 surface found next to the start (GP2 force "
                               f"{min_force:.3f} eV/Å); start from a relaxed structure")
        elif n_modes_min == 0 or n_modes_saddle == 0:
            self.vineyard_frequency = None
            return

        if problem is None:
            # nu* = prod(nu_min) / prod(nu_saddle) via log-sum
            nu_star_THz = np.exp(np.sum(np.log(freq_min_valid)) - np.sum(np.log(freq_saddle_valid)))
            nu_star_Hz = nu_star_THz * 1e12
            if e_min is not None:
                # V3: migration barrier on the thermal surface, saddle minus the minimum next
                # to the start (the start is a minimum only if relaxed)
                self.migration_barrier = float(self.E_R_acc[-1] - e_min)
                if e_min > self.E_R_acc[0]:
                    # above the start it is no minimum of the thermal surface (GP2 knows the
                    # surface along the walk only): barrier from the start, nu* is not a rate
                    problem = (f"GP2's minimum lies {e_min - self.E_R_acc[0]:.3f} eV above the start on "
                               f"the thermal surface; the barrier is measured from the start")
                    self.migration_barrier = float(self.E_R_acc[-1] - self.E_R_acc[0])
                    if self.end_snapshots > self.num_snapshots and saddle[0] is not None:
                        # the end clouds then belong to the start (its accurate evaluation's cloud) and the saddle
                        self._barrier_sampling(saddle, (None, self.R_all[0], self._start_cloud()), 'start')
                elif saddle[0] is not None:
                    self._barrier_sampling(saddle, minimum)
        if problem is not None:
            nu_star_THz = nu_star_Hz = None
        if mode_check and not self.converged:
            problem = f"{problem}; {VINEYARD_UNCONVERGED_NOTE}" if problem else VINEYARD_UNCONVERGED_NOTE

        self.vineyard_frequency = nu_star_Hz
        self.modes = {
            'pos_min': pos_min_full, 'hessian_min': H_min, 'dynamical_matrix_min': D_min,
            'eigenvalues_min': eigenvalues_min, 'eigenvectors_min': eigenvectors_min, 'frequencies_min_THz': freq_min_THz,
            'n_imaginary_min': int(n_imaginary_min),
            'pos_saddle': pos_saddle_full, 'hessian_saddle': H_saddle, 'dynamical_matrix_saddle': D_saddle,
            'eigenvalues_saddle': eigenvalues_saddle, 'eigenvectors_saddle': eigenvectors_saddle,
            'frequencies_saddle_THz': freq_saddle_THz, 'n_imaginary_saddle': int(n_imaginary_saddle),
            'vineyard_frequency_THz': nu_star_THz, 'n_modes_min_used': n_modes_min, 'n_modes_saddle_used': n_modes_saddle,
            'masses_amu': masses_moving, 'moving_indices': self.moving_indices, 'freq_threshold_THz': freq_threshold,
            'not_computed': problem if mode_check else None,
        }

    @staticmethod
    def _vineyard_mode_problem(n_modes_min, n_modes_saddle, n_imaginary_min, n_imaginary_saddle):
        """V2: why the GP2 normal modes do not fit the Vineyard formula, or None."""
        if n_imaginary_min > 0:
            return (f"the start point has {n_imaginary_min} imaginary GP2 mode(s), so it is "
                    "not a minimum of the GP2 surface")
        if n_modes_min != n_modes_saddle + 1:
            return (f"{n_modes_min} real modes at the minimum and {n_modes_saddle} at the end point "
                    f"({n_imaginary_saddle} imaginary); Vineyard needs exactly one real mode less "
                    "at a first-order saddle")
        return None

    def _add_observation(self, position: npt.NDArray[np.float64], energy: float, forces: npt.NDArray[np.float64]):
        """Append one accurate observation (and the raw GP1 e_thermal of the last evaluation)."""
        self.R_all = np.vstack((self.R_all, position.reshape(1, -1)))
        self.E_all = np.vstack((self.E_all, [[energy]]))
        self.G_all = np.vstack((self.G_all, forces.reshape(1, -1)))
        e_thermal_val = getattr(self, '_last_e_thermal', 0.0)
        self.e_thermal_all = np.vstack((self.e_thermal_all, [[e_thermal_val]]))

    def _force_func_accurate(self, position: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Accurate (GP1 thermal) forces at one position or at each row of position."""
        if position.ndim == 1:
            return self._evaluate_position(position)[1]
        return np.array([self._evaluate_position(pos)[1] for pos in position])

    def _gp_evaluate(self, position: npt.NDArray[np.float64]) -> Tuple[float, npt.NDArray[np.float64]]:
        """GP2 (energy, full force vector) at position; (0, zeros) before GP2 is trained."""
        if not self.gp2_trained:
            return 0.0, np.zeros_like(position)
        pred_e, pred_f, _, _ = self.gp2.predict(self._moving(position).reshape(1, -1))
        return float(pred_e[0]), self._full_forces(position, pred_f[0])

    def _read_force_constants(self, POSCAR_file, force_constants_file):
        """Gamma-point phonon modes of the supercell from phonopy FORCE_CONSTANTS.

        Returns (omega, eigenvectors): angular frequencies in atomic units of the
        real non-acoustic modes and the matching orthonormal eigenvectors.
        """
        phonon = read_phonopy(
            sposcar=POSCAR_file,
            force_constants=force_constants_file
        )
        phonon.symmetrize_force_constants()
        self._force_constants = np.array(phonon.force_constants)  # (N, N, 3, 3) eV/Å², for G1
        freqs_thz, eigvecs_A = phonon.get_frequencies_with_eigenvectors(q=[0,0,0])

        # Keep only real, non-acoustic modes (imaginary modes have negative
        # phonopy frequencies and are dropped here too)
        mask = freqs_thz > ACOUSTIC_CUTOFF_THZ
        freqs_thz = freqs_thz[mask]
        eigvecs = eigvecs_A[:, mask].real   # dimensionless, orthonormal phonopy eigenvectors

        # Angular frequencies in atomic units (1 / atomic time); callers store them
        # as 'eigenvalues_tr' although they are frequencies, not eigenvalues
        return 2 * np.pi * freqs_thz * 1e12 * AU_TIME_S, eigvecs

    def _harmonic_start(self):
        """G1: (H0, x0), the moving-atom block of the FORCE_CONSTANTS Hessian and the start."""
        if getattr(self, '_harmonic', None) is None:
            m = list(self.moving_indices)
            H0 = self._force_constants[np.ix_(m, m)].transpose(0, 2, 1, 3).reshape(3 * len(m), -1)
            self._harmonic = (0.5 * (H0 + H0.T), self._moving(self.initial_position))
        return self._harmonic

    def _jump_image(self, position, forces):
        """CS2: an observation's image under the jump symmetry: atom perm[i] takes the transformed
        position and force of atom i, in the periodic image next to the start."""
        js = self.jump_symmetry
        R, perm = np.asarray(js['R'], float), np.asarray(js['perm'], int)
        centre, lattice = np.asarray(js['centre'], float), np.asarray(js['lattice'], float)
        x, f = position.reshape(-1, 3), forces.reshape(-1, 3)
        y, g = np.empty_like(x), np.empty_like(f)
        y[perm], g[perm] = centre + (x - centre) @ R.T, f @ R.T
        y += np.round((self.initial_position.reshape(-1, 3) - y) @ np.linalg.inv(lattice)) @ lattice
        return y.ravel(), g.ravel()

    def _train_gp2(self):
        """Train GP2 (created on first use) on all accurate observations (moving atoms)."""
        if len(self.R_all) < 2:
            return
        positions_moving = np.array([self._moving(r) for r in self.R_all])
        forces_moving = np.array([self._moving(g) for g in self.G_all])
        # Bake each e_thermal into the corresponding training energy for GP2.
        # E_all already holds e_thermal, so this doubles every energy (S2).
        if 'gp2-energy' in self.numerical_fixes:
            energies = self.E_all.flatten()
        else:
            energies = self.E_all.flatten() + self.e_thermal_all.flatten()

        if 'symmetric-data' in self.numerical_fixes and self.jump_symmetry is not None:
            # CS2 (docs/NUMERICAL_NOTES.pdf): on the symmetric cloud every observation has an exact image
            images = [self._jump_image(r, g) for r, g in zip(self.R_all, self.G_all)]
            positions_moving = np.vstack([positions_moving] + [self._moving(y) for y, _ in images])
            forces_moving = np.vstack([forces_moving] + [self._moving(g) for _, g in images])
            energies = np.concatenate((energies, energies))

        training_data = [positions_moving, energies, forces_moving]
        if self.gp2 is None:
            self.gp2 = GP2(
                training_data=training_data,
                atomic_info=self.atomic_info,
                use_gpu=self.use_gpu
            )
            self.gp2.model_type = self.model_type
            self.gp2.energy_reference = self.energy_reference
            self.gp2.numerical_fixes = self.numerical_fixes  # GP-side corrections (D1, D2)
            if 'harmonic-prior' in self.numerical_fixes:
                self.gp2.harmonic = self._harmonic_start()  # G1
        else:
            self.gp2.atomic_info = self.atomic_info
            self.gp2.training_data = training_data
            self.gp2.energy_reference = self.energy_reference
        self.gp2.set_current_iteration(f"bigiter_{self.bigiter}")
        self.gp2.train(training_data=self.gp2.training_data, thermal_noise=None, model_name="GP2")
        self.gp2_trained = True
        self.gp2.trainings[-1].update(step=self.bigiter, observations=len(self.R_all))
