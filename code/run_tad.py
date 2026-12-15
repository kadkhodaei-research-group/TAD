#!/usr/bin/env python
"""run_tad.py: command-line entry point of the Temperature-Aware Dimer (TAD) search.

Parses the options, opens the run archive (output_manager; docs/OUTPUTS.pdf) and
the force backend, runs walker_tad.WalkerDualGPImproved and records the verdict.
The console shows the run's header, one line per outer step and the verdict; warnings go to stderr.
"""

import argparse
import logging
import math
import os
import shutil
import sys
import traceback
import numpy as np
from walker_tad import WalkerDualGPImproved
from walker_minimizer import WalkerMinimizer
import numerics
from vasp_manager import VASPManager
from ase_calculator import Backend
from pymatgen.io.vasp import Poscar
from phonopy.file_IO import parse_FORCE_CONSTANTS
from vasp_interface import VASPInterface
from pymatgen.core import Structure
import output_manager
from output_manager import archive, work_dir, input_path
from runner_common import get_mass_vector, find_nearest_neighbors, vacancy_jump, execution_mode, __version__
from constants import DEFAULT_KIM_MODEL, KB_EV_PER_K, SOFT_AMPLITUDE


logger = logging.getLogger(__name__)

VASP_MODES = ('mock', 'mpi', 'slurm', 'stampede3', 'anvil', 'vasp')   # the run directories of vasp_manager
# A converged barrier below this many k_B T makes the verdict warn (check_rare_event): the hop is then no rare event.
# Over the 22 lanes of the 2.5 set with MD of the crystal, ln(TAD / crystal) falls with H_m / k_B T (Spearman -0.976),
# and at 0.6-1.1 k_B T (bcc Hf, cubic ZrO2) TAD's rate is 1.6-3.5 times the crystal's (docs/MATERIALS.pdf,
# "When TAD applies")
RARE_EVENT_KT = 1.5


def energy_model(p: dict) -> str:
    """The calculator spec of an eam, gaop or ase run (ase_calculator.load_calculator). S8 (docs/NUMERICAL_NOTES.pdf):
    the potential file named on the command line wins; version 1.x's parallel executor preferred a KIM model (the
    default Zr one when none was named)."""
    potential = p.get('eam_potential_file')
    if p['execution_mode'] != 'eam':
        return ('gaop:' if p['execution_mode'] == 'gaop' else '') + potential
    if potential and ('prefer-potential-file' in p['numerical_fixes'] or not p.get('parallel_eam')):
        return 'eam:' + potential
    return 'kim:' + (p.get('kim_model') or DEFAULT_KIM_MODEL)


def build_interface(poscar_file: str, system_params: dict) -> VASPInterface:
    """The force/energy backend of --execution-mode: an in-process calculator for eam (--kim-model or
    --eam-potential-file), gaop and ase (--eam-potential-file holds the calculator SPEC), the run
    directories of VASPManager for the VASP modes."""
    mode = system_params['execution_mode']
    moving = system_params.get('moving_indices', [0])
    if mode in VASP_MODES:
        manager = VASPManager(base_dir=work_dir('vasp_runs'), user_poscar_path=os.path.abspath(poscar_file),
                              execution_mode=mode, mpi_command=system_params.get('mpi_command'),
                              vasp_command=system_params.get('vasp_command', 'vasp_gam'),
                              vasp_input_dir=system_params.get('vasp_input_dir'),
                              temperature=system_params.get('temperature'))
        return VASPInterface(poscar_file, activation_radius=10.0, moving_indices=moving, vasp_manager=manager)
    spec, parallel = energy_model(system_params), system_params.get('parallel_eam')
    workers = system_params.get('eam_n_workers') or min(os.cpu_count() or 1, 8) if parallel else 1
    legacy = 'parallel' if parallel else 'file' if spec.startswith('eam:') else None   # the version 1.x executor
    return VASPInterface(poscar_file, activation_radius=10.0, moving_indices=moving,   # Å: frozen atoms within it enter the GP descriptor
                         backend=Backend(spec, workers, legacy))


TRUST_REGION_KEYS = ('enable_trust_region', 'trust_region_initial', 'trust_region_min',
                     'trust_region_max', 'trust_region_dramatic_threshold',
                     'trust_region_expand_threshold', 'trust_region_dramatic_factor',
                     'trust_region_expand_factor')


def _trust_region_kwargs(system_params: dict) -> dict:
    """Trust-region settings for a fresh walker: the parsed values, as on
    --continuation (S6).  With --legacy trust-region-flags none are passed and
    the walker's built-in defaults apply (version 1.x behaviour)."""
    if 'trust-region-flags' not in system_params.get('numerical_fixes', ()):
        return {}
    return {k: system_params[k] for k in TRUST_REGION_KEYS if k in system_params}


# Walker options taken from system_params when present; absent ones keep the
# walker's own defaults.  The trust-region settings come from _trust_region_kwargs
# (none with --legacy trust-region-flags; docs/NUMERICAL_NOTES.pdf, S6).
_WALKER_OPTIONS = (
    'end_snapshots', 'disp_max', 'ratio_at_limit', 'rotation', 'translation', 'dimer_sep', 'T_anglerot',
    'T_anglerot_init', 'max_dimer_rotations', 'num_init_rotations',
    'dimer_stopping_criteria', 'step_size', 'max_step_size',
    'divisor_T_dimer_gp', 'max_inner_iterations', 'gp1_noise_model', 'gp1_student_t_df',
    'gp1_use_adaptive_df', 'gp1_adaptive_df_start_iter', 'gp1_adaptive_df_end_iter',
    'gp1_adaptive_df_target', 'initrot_nogp', 'jump_symmetry',
    'inittrans_nogp', 'eval_image1', 'num_bigiter_initloc', 'use_gpu',
    'checkpoint_interval', 'model_type', 'enable_oscillation_detection',
    'oscillation_memory', 'oscillation_threshold', 'enable_force_minimum_detection',
    'force_minimum_window', 'force_minimum_increase_threshold', 'relaxed_saddle_criteria',
    'enable_adaptive_convergence', 'gp1_fallback_to_averaging',
)


def build_walker(initial_position, local_pes, poscar_file, mass, system_params) -> WalkerDualGPImproved:
    """Create a fresh WalkerDualGPImproved from the parsed parameters."""
    walker = WalkerDualGPImproved(
        initial_position=initial_position,
        local_pes=local_pes,
        force_constants_file=system_params["force_constants_file"],
        POSCAR_file=poscar_file,
        temperature=system_params["temperature"],
        mass=mass,
        num_snapshots=system_params["num_snapshots"],
        max_dimer_steps=system_params["max_dimer_steps"],
        numerical_fixes=system_params.get("numerical_fixes", ()),
        **{k: system_params[k] for k in _WALKER_OPTIONS if k in system_params},
        **_trust_region_kwargs(system_params),
    )
    if system_params.get('initial_orient_method', 'auto') == 'manual':
        manual_orient = system_params.get('manual_orient', None)
        if manual_orient is not None:
            walker.set_initial_orientation(np.array(manual_orient))
    return walker


def restore_walker(initial_position, local_pes, poscar_file, mass, system_params) -> WalkerDualGPImproved:
    """Create a walker for --continuation and load its latest checkpoint."""
    additional_steps = system_params["max_dimer_steps"]
    # C1 (docs/NUMERICAL_NOTES.pdf): the walker resumes after the checkpoint and runs
    # max_dimer_steps more outer iterations. With --legacy continuation-resume its loop
    # restarts at 1 and runs completed + max_dimer_steps iterations.
    resume = 'continuation-resume' in system_params.get('numerical_fixes', ())
    walker = WalkerDualGPImproved(
        initial_position=initial_position,
        local_pes=local_pes,
        force_constants_file=system_params["force_constants_file"],
        POSCAR_file=poscar_file,
        temperature=system_params["temperature"],
        mass=mass,
        num_snapshots=system_params["num_snapshots"],
        max_dimer_steps=additional_steps if resume else 1,  # legacy: updated after loading
        numerical_fixes=system_params.get("numerical_fixes", ()),
        **{k: system_params[k] for k in _WALKER_OPTIONS + TRUST_REGION_KEYS if k in system_params},
    )
    walker.restore()
    if not resume:
        walker.max_dimer_steps = walker.bigiter + additional_steps
    return walker


def search(poscar_file: str, system_params: dict) -> dict:
    """Run the Temperature-Aware Dimer search; returns the verdict recorded in run.json."""
    seed = system_params.get('seed')
    if seed is not None:   # every random number generator the pipeline draws from
        import torch
        np.random.seed(seed)
        torch.manual_seed(seed)
    structure = Poscar.from_file(poscar_file, check_for_potcar=False).structure
    local_pes = build_interface(poscar_file, system_params)
    initial_position = structure.cart_coords.flatten()
    make_walker = restore_walker if system_params.get('continuation') else build_walker
    walker = make_walker(initial_position, local_pes, poscar_file, mass=get_mass_vector(structure),
                         system_params=system_params)
    final_pos, final_energy, final_forces = walker.run()
    archive()['POSCAR_final'] = str(Poscar(Structure(lattice=structure.lattice, species=structure.species,
                                                     coords=final_pos.reshape(-1, 3), coords_are_cartesian=True)))
    modes = walker.modes or {}
    end = {'barrier_end_snapshots': walker.end_snapshots} if walker._end_clouds else {}   # end clouds were drawn
    return dict(converged=walker.converged, convergence_type=walker.convergence_type, outer_steps=walker.bigiter,
                inner_steps=len(walker.E_R_gp), evaluations=walker.obs_total, calculations=walker.calculations(),
                final_energy=float(final_energy), final_max_force=float(np.max(np.abs(final_forces))),
                energy_reference=walker.energy_reference, gp1_training_failures=walker.gp1_training_failures,
                migration_barrier=walker.migration_barrier, migration_barrier_error=walker.migration_barrier_error,
                vineyard_THz=modes.get('vineyard_frequency_THz'), vineyard_not_computed=modes.get('not_computed'), **end)


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter,
                     argparse.RawDescriptionHelpFormatter):
    """Help layout only: show '(default: ...)' after every option and keep the
    line breaks of the example in the epilog."""


_EPILOG = """\
Example (an EAM potential; everything else from the POSCAR and FORCE_CONSTANTS):

  python run_tad.py \\
      --poscar-file ../inputs/POSCAR --force-constants-file ../inputs/FORCE_CONSTANTS \\
      --eam-potential-file ../inputs/Zr.eam.fs --temperature 1300 \\
      --output-dir outputs/Zr_1300K --seed 1

Relative POSCAR and FORCE_CONSTANTS names are looked up in --input-dir
(default: inputs/ under the current directory if it exists, else the POSCAR's
directory); --eam-potential-file is relative to the current directory. The
values derived from the cell are printed at the start as options ("Options
derived from the cell: ..."), to give them explicitly.
The run is written to <output-dir>/<run-name>.zip (docs/OUTPUTS.pdf); the
scripts in analysis/ read such archives.
"""


def build_parser() -> argparse.ArgumentParser:
    """All command-line options of run_tad.py.

    The option groups below only organise the --help text; they do not change
    how anything is parsed.  Every option keeps its historical name and type; the
    defaults that depend on the cell or the energy model are None here and are
    filled in by resolve_defaults.
    """
    parser = argparse.ArgumentParser(
        description='Temperature-Aware Dimer (TAD) saddle-point search: '
                    'GP1 thermal surrogate + GP2 dimer surrogate',
        epilog=_EPILOG,
        formatter_class=_HelpFormatter
    )
    parser.add_argument('--version', action='version',
                        version=f'%(prog)s {__version__}')

    # ------------------------------------------------------------------
    g_in = parser.add_argument_group(
        'Input files',
        'Relative names are searched in --input-dir first, then in the current '
        'directory.')
    g_in.add_argument('--poscar-file', default='POSCAR',
                      help='Starting structure in VASP POSCAR format: a supercell close to '
                           'reduced (any repeat of a conventional or primitive cell) with one '
                           'vacancy and the atoms that do not move on their ideal lattice '
                           'sites (within 0.05 Å, see --jump-symmetry). The jump into the '
                           'vacancy is derived from it.')
    g_in.add_argument('--force-constants-file', default='FORCE_CONSTANTS',
                      help='Phonopy FORCE_CONSTANTS file of the same cell. Its phonon modes are '
                           'used to draw the thermal snapshots for GP1.')

    # ------------------------------------------------------------------
    g_th = parser.add_argument_group(
        'Thermal sampling',
        'How the thermal (finite-temperature) surrogate GP1 is fed.')
    g_th.add_argument('--temperature', type=float, default=None,
                      help='Temperature (K) at which the thermal snapshots are '
                           'drawn and the saddle point is searched. Required '
                           '(with --legacy all: 300 K, as in version 1.x).')
    g_th.add_argument('--num-snapshots', type=int, default=None,
                      help='Number of thermal snapshots evaluated with the force '
                           'backend for every GP1 observation. More snapshots '
                           'mean a smoother thermal average but more force calls. '
                           'Use an even number: the snapshots come in mirror '
                           'pairs (u, -u), the same ones at every position. '
                           'Default: 60 %% of the cell\'s count, 100 if the block of '
                           'the moving atoms in FORCE_CONSTANTS has a mode softer than '
                           'k_B T / (0.25 Å)^2 (an rms amplitude above 0.25 Å), else '
                           '40, the rest going to the end clouds (--end-snapshots); '
                           '10 when CS1 is off or with --legacy all.')
    g_th.add_argument('--end-snapshots', type=int, default=None,
                      help="Snapshots of the clouds at the two end points of the barrier (the "
                           "refined minimum and the converged saddle): the walk's count plus extra "
                           "draws of the same common cloud; the barrier is their paired average. "
                           "Default: with the derived --num-snapshots, 560 for 60 and 224 for 24 "
                           "(the calls the walk saves over 25 evaluations); with --num-snapshots "
                           "given, the walk's count (no end clouds).")
    g_th.add_argument('--gp1-noise-model',
                      choices=['fixed', 'heteroscedastic', 'student_t'],
                      default='fixed',
                      help="How GP1 treats the scatter of the snapshots: "
                           "'fixed' (the thermal noise from TRGP1, not trained), "
                           "'heteroscedastic' (one trainable noise level per task "
                           "with a log-normal prior; not input-dependent despite "
                           "the name) or 'student_t' (a Gaussian likelihood whose "
                           "noise is inflated by max(1, 4/df); not a true "
                           "Student-t likelihood).")
    g_th.add_argument('--gp1-student-t-df', type=float, default=2.0,
                      help="Degrees of freedom df of the 'student_t' noise model; "
                           "the noise is multiplied by max(1, 4/df), so lower "
                           "values mean more noise (more tolerance to outliers).")
    g_th.add_argument('--gp1-use-adaptive-df', action='store_true',
                      help='Let the Student-t degrees of freedom change with '
                           'the iteration number (see the three --gp1-adaptive-df-* '
                           'options). Off unless given.')
    g_th.add_argument('--gp1-adaptive-df-start-iter', type=int, default=15,
                      help='GP1 evaluation count (accurate evaluations so far, '
                           'including the initial-rotation images) at which the '
                           'degrees of freedom start to move towards the target.')
    g_th.add_argument('--gp1-adaptive-df-end-iter', type=int, default=25,
                      help='GP1 evaluation count at which the target degrees of '
                           'freedom are reached.')
    g_th.add_argument('--gp1-adaptive-df-target', type=float, default=1.0,
                      help='Final degrees of freedom of the adaptive schedule.')
    g_th.add_argument('--gp1-fallback-to-averaging', action='store_true', default=True,
                      help='If GP1 training fails numerically, continue with the '
                           'plain average of that evaluation\'s snapshots instead of '
                           'stopping the run (with --legacy no-placeholder: an '
                           'energy-0 / zero-force placeholder). On by default.')
    g_th.add_argument('--no-gp1-fallback-to-averaging', dest='gp1_fallback_to_averaging',
                      action='store_false',
                      default=argparse.SUPPRESS,  # the positive flag sets the default; keeps '(default: True)' out of the help
                      help='Disable the GP1 fallback: a GP1 training failure '
                           'then aborts the run.')

    # ------------------------------------------------------------------
    g_dim = parser.add_argument_group(
        'Dimer',
        'Which atoms move, where the dimer starts, and how it rotates and '
        'translates.')
    g_dim.add_argument('--moving-indices', type=int, nargs='+', default=None,
                       help='0-based indices of the atoms allowed to move. '
                            'Default: the atoms within 1.1 jump lengths of either '
                            'end of the jump into the vacancy (both first shells), '
                            'or the atoms the POSCAR\'s selective dynamics leaves '
                            'free if it freezes any; the jumping atom alone when CS1 '
                            'is off or with --legacy all. The jump comes from the '
                            'POSCAR geometry: an atom of the vacancy\'s species next '
                            'to it that the flags leave free (and that is in '
                            '--moving-indices when given), nearest first, the first '
                            'whose jump symmetry the cell accepts (--jump-symmetry).')
    g_dim.add_argument('--jump-symmetry', default=None, metavar='OP[:cx,cy,cz]',
                       help="CS1 (on unless --legacy names it): 'inversion' or 'mirror' (normal = the direction of "
                            "--orient-atom-direction, which must be the exact lattice direction, e.g. 4:0,0,-1), "
                            "through the midpoint of the jumping atom's ideal site and the vacancy (from the POSCAR "
                            "geometry) or an explicit centre in Å after a colon, e.g. mirror:1.2748,1.2748,2.5497. "
                            "Default: the mirror, else the inversion (with --legacy all --fix symmetric-cloud: the "
                            "inversion), through that midpoint; without a centre the operation is tried for each "
                            "candidate jump in turn (see --moving-indices). When the largest offset of a frozen atom "
                            "from its image is 0.01-0.05 Å, every frozen atom is moved onto its symmetric position (each "
                            "pair half way) and the run starts from POSCAR_symmetrised in the run directory")
    g_dim.add_argument('--include-neighbors',
                       choices=['none', '1nn', '2nn', '1nn+2nn'],
                       default='none',
                       help="Also let the first (1nn), second (2nn) or both "
                            "neighbour shells of the moving atoms move. "
                            "'none' keeps only --moving-indices. The shells come "
                            "from plain distances, without periodic images: "
                            "atoms across the cell boundary are missed.")
    g_dim.add_argument('--nn-cutoff-1', type=float, default=None,
                       help='Distance (Å) up to which an atom counts as a first '
                            'neighbour. Default: detected from the structure.')
    g_dim.add_argument('--nn-cutoff-2', type=float, default=None,
                       help='Distance (Å) up to which an atom counts as a second '
                            'neighbour. Default: detected from the structure.')
    g_dim.add_argument('--initial-orient-method',
                       choices=['auto', 'random', 'manual'],
                       default='auto',
                       help="How the starting direction of the dimer is chosen. "
                            "'auto': when --orient-atom-direction is not given, "
                            "point the jumping atom along its jump into the vacancy, "
                            "from the POSCAR geometry. 'manual': use --orient-atom-direction; "
                            "without it the walker starts along the largest "
                            "force. 'random' (currently no effect): no random "
                            "direction is drawn, it behaves exactly like 'manual'.")
    g_dim.add_argument('--manual-orient', type=float, nargs='+',
                       help='Full starting direction vector, one number per '
                            'coordinate (3 x number of atoms). (currently no '
                            'effect: the vector is never used, only '
                            '--orient-atom-direction sets the direction. Giving '
                            'it does switch off the automatic detection.)')
    g_dim.add_argument('--orient-atom-direction', type=str,
                       help='Starting direction as "<atom index>:<x>,<y>,<z>", '
                            'e.g. "52:-1,-1,-1" (Cartesian, normalised '
                            'internally). Default: the jumping atom (see '
                            '--moving-indices) and the lattice direction from its '
                            'site to the vacancy.')
    g_dim.add_argument('--max-dimer-steps', type=int, default=None,
                       help='Maximum number of outer iterations, i.e. accurate '
                            'force evaluations of the dimer centre. Default: from the jump '
                            'length (docs/NUMERICAL_NOTES.pdf, "Defaults from the cell"), '
                            '100 when CS1 is off or with --legacy all. With '
                            '--continuation: this many more, numbered on from the '
                            'checkpoint (with --legacy continuation-resume the counter '
                            'restarts at 1 and up to (completed + this) iterations run; '
                            'NUMERICAL_NOTES C1).')
    g_dim.add_argument('--rotation', choices=['mn', 'cg', 'lbfgs', 'lbfgsext'],
                       default='lbfgsext',
                       help="Dimer rotation method. Only 'lbfgsext' (L-BFGS with "
                            "extrapolation, the default) is implemented; 'mn', 'cg' "
                            "and 'lbfgs' are accepted but all do one simple "
                            "fixed-step (0.1) rotation per dimer step.")
    g_dim.add_argument('--translation', choices=['newton', 'cg', 'lbfgs', 'qmvv'],
                       default='lbfgs',
                       help="Dimer translation method. Only 'lbfgs' (the default) "
                            "is implemented; 'newton', 'cg' and 'qmvv' are accepted "
                            "but all take one fixed 0.1 Å step along the "
                            "curvature-modified force.")
    g_dim.add_argument('--dimer-sep', type=float, default=0.01,
                       help='Distance (Å) between the dimer centre and its '
                            'second image.')
    g_dim.add_argument('--T-anglerot', type=float, default=0.01,
                       help='Rotation is converged when the next rotation angle '
                            'would be below this value (radians).')
    g_dim.add_argument('--T-anglerot-init', type=float, default=0.0873,
                       help='Same threshold (radians) for the initial rotations '
                            'before the first translation. 0.0873 rad = 5 degrees.')
    g_dim.add_argument('--max-dimer-rotations', type=int, default=10,
                       help='Maximum number of rotations between two translations.')
    g_dim.add_argument('--num-init-rotations', type=int, default=5,
                       help='Maximum number of rotations in the initial phase, '
                            'before the first translation.')
    g_dim.add_argument('--step-size', type=float, default=0.1,
                       help='Step length (Å) used by the L-BFGS translation when the '
                            'dimer curvature is positive; with negative curvature the '
                            'step is limited by --max-step-size.')
    g_dim.add_argument('--max-step-size', type=float, default=None,
                       help='Upper limit (Å) for a single translation step. Default: 0.1, '
                            'at most --disp-max / 1.5 (0.1 when CS1 is off or with '
                            '--legacy all).')
    g_dim.add_argument('--initrot-nogp', action='store_true',
                       help='Do the initial rotations with accurate forces only, '
                            'without the GP2 surrogate. Off unless given.')
    g_dim.add_argument('--inittrans-nogp', action='store_true',
                       help='Add one extra translation step on the accurate '
                            'surface (no GP2) after the initial rotations. '
                            'Off unless given.')
    g_dim.add_argument('--eval-image1', action='store_true',
                       help='Skip the accurate GP1 evaluation at the end of each '
                            'relaxation and record the GP2 energy/max force there '
                            'instead (saves one thermal evaluation per outer step; '
                            'no new observation is added). Off unless given.')
    g_dim.add_argument('--num-bigiter-initloc', type=float, default=np.inf,
                       help='For this many outer iterations each relaxation '
                            'restarts from the initial position; afterwards it '
                            'restarts from the last converged position. '
                            'Default inf: always from the initial position.')

    # ------------------------------------------------------------------
    g_conv = parser.add_argument_group(
        'Convergence',
        'When the search stops, and the safeguards used during the relaxation '
        'on the GP2 surface.')
    g_conv.add_argument('--dimer-stopping-criteria', type=float, default=None,
                        help='Converged when the largest GP2-predicted force '
                             'component at the dimer centre is below this value '
                             '(eV/Å) and the GP2 energy is not negative. The '
                             'accurate (GP1) force is tested only once, at the '
                             'starting position. Default: 0.03 (0.01 when CS1 is off '
                             'or with --legacy all).')
    g_conv.add_argument('--relaxed-saddle-criteria', type=float, default=None,
                        help='Looser GP2 force limit (eV/Å) accepted when the '
                             'dimer curvature is negative (a saddle-like point). '
                             'Default: 0.03 (0.1 when CS1 is off or with --legacy all).')
    g_conv.add_argument('--enable-adaptive-convergence', action='store_true', default=True,
                        help='Tighten the GP-surface convergence threshold as '
                             'the accurate forces get smaller. On by default.')
    g_conv.add_argument('--no-enable-adaptive-convergence', dest='enable_adaptive_convergence',
                        action='store_false',
                        default=argparse.SUPPRESS,  # the positive flag sets the default; keeps '(default: True)' out of the help
                        help='Disable the adaptive convergence threshold.')
    g_conv.add_argument('--divisor-T-dimer-gp', type=float, default=10.0,
                        help='The relaxation on the GP2 surface stops when the '
                             'GP force is below (smallest accurate force so '
                             'far) / this divisor.')
    g_conv.add_argument('--max-inner-iterations', type=int, default=None,
                        help='Maximum number of steps in one relaxation on the '
                             'GP2 surface (between two accurate evaluations). Default: '
                             'from the jump length (docs/NUMERICAL_NOTES.pdf, "Defaults from the cell"), '
                             '1000 when CS1 is off or with --legacy all.')
    g_conv.add_argument('--disp-max', type=float, default=None,
                        help='The GP2 relaxation is stopped early when the dimer '
                             'moves further than this (Å) from the nearest '
                             'point that has accurate forces. Default: 0.15 for a jump '
                             'of 2.4-3.2 Å, in proportion to the jump length outside (0.5 '
                             'when CS1 is off or with --legacy all).')
    g_conv.add_argument('--ratio-at-limit', type=float, default=2.0/3.0,
                        help='Stop the GP2 relaxation when, for every configuration '
                             'observed so far, some inter-atomic distance ratio '
                             '(new / observed) lies outside [r, 1/r].')
    _tr_note = ' (With --legacy trust-region-flags a fresh run ignores this and uses the walker default; --continuation always uses it.)'
    g_conv.add_argument('--enable-trust-region', action='store_true', default=True,
                        help='Limit each GP-surface step to a trust-region radius. After each step '
                             'r = |F_before - F_after| / |F_before| (GP2 forces) is computed: '
                             'r < dramatic-threshold grows the radius by expand-factor, '
                             'r >= expand-threshold shrinks it by dramatic-factor, otherwise it '
                             'stays; detected oscillation halves it.' + _tr_note)
    g_conv.add_argument('--no-enable-trust-region', dest='enable_trust_region',
                        action='store_false',
                        default=argparse.SUPPRESS,  # the positive flag sets the default; keeps '(default: True)' out of the help
                        help='Disable the trust region.' + _tr_note)
    g_conv.add_argument('--trust-region-initial', type=float, default=0.5,
                        help='Starting trust-region radius (Å).' + _tr_note)
    g_conv.add_argument('--trust-region-min', type=float, default=0.01,
                        help='Smallest allowed radius (Å).' + _tr_note)
    g_conv.add_argument('--trust-region-max', type=float, default=2.0,
                        help='Largest allowed radius (Å).' + _tr_note)
    g_conv.add_argument('--trust-region-dramatic-threshold', type=float, default=0.1,
                        help='Below this relative force change r the radius grows.' + _tr_note)
    g_conv.add_argument('--trust-region-expand-threshold', type=float, default=0.5,
                        help='At or above this relative force change r the radius shrinks.' + _tr_note)
    g_conv.add_argument('--trust-region-dramatic-factor', type=float, default=0.5,
                        help='Multiplier applied when the radius shrinks.' + _tr_note)
    g_conv.add_argument('--trust-region-expand-factor', type=float, default=1.2,
                        help='Multiplier applied when the radius grows.' + _tr_note)
    g_conv.add_argument('--enable-oscillation-detection', action='store_true', default=True,
                        help='Watch GP-surface steps for returns to a recent position; '
                             'an oscillation halves the trust radius and, after 20 inner '
                             'steps, ends the relaxation. On by default.')
    g_conv.add_argument('--no-enable-oscillation-detection', dest='enable_oscillation_detection',
                        action='store_false',
                        default=argparse.SUPPRESS,  # the positive flag sets the default; keeps '(default: True)' out of the help
                        help='Disable the oscillation detection.')
    g_conv.add_argument('--oscillation-memory', type=int, default=5,
                        help='Number of recent positions compared when looking '
                             'for an oscillation.')
    g_conv.add_argument('--oscillation-threshold', type=float, default=0.02,
                        help='Two positions closer than this (Å) count as the '
                             'same position for the oscillation check.')
    g_conv.add_argument('--enable-force-minimum-detection', action='store_true', default=False,
                        help='Record (in force_minimum_events) when the GP force has '
                             'passed through a minimum with negative curvature and is '
                             'rising again. The inner relaxation is not stopped, but '
                             'after two or more such events and a GP2 force rising over '
                             'the last three steps the outer search ends with '
                             'convergence_type force_minimum_passed. Off unless given.')
    g_conv.add_argument('--force-minimum-window', type=int, default=5,
                        help='Detection starts after this many GP force values; the '
                             'minimum is searched over the last 2 x window values.')
    g_conv.add_argument('--force-minimum-increase-threshold', type=float, default=1.5,
                        help='A rise to this multiple of the smallest recent '
                             'force counts as a passed minimum.')

    # ------------------------------------------------------------------
    g_gp = parser.add_argument_group(
        'GP models',
        'Gaussian-process surrogate settings shared by GP1 and GP2.')
    g_gp.add_argument('--model-type',
                      choices=['MultitaskGPModel_rbf_atomic',
                               'GPModelWithDerivatives_rbf_atomic'],
                      default='MultitaskGPModel_rbf_atomic',
                      help='Kernel/model used for the surrogates: a multitask '
                           'RBF model on the moving atoms, or an RBF model with '
                           'explicit derivative (force) observations.')
    g_gp.add_argument('--gpu', action='store_true',
                      help='Train and evaluate the GPs with PyTorch CUDA (no Apple '
                           'MPS support). Off unless given.')
    g_gp.add_argument('--no-gpu-fallback', action='store_true',
                      help='With --gpu: abort if no GPU is available instead '
                           'of silently continuing on the CPU.')

    # ------------------------------------------------------------------
    g_exec = parser.add_argument_group(
        'Execution backend',
        'Where the accurate energies and forces come from.')
    g_exec.add_argument('--execution-mode',
                        choices=['mock', 'mpi', 'vasp', 'slurm', 'stampede3', 'anvil', 'eam', 'gaop', 'ase'],
                        default=None,
                        help="Force backend: 'eam' (an EAM or other OpenKIM potential, or a "
                             "potential file, in this process), 'mpi' (VASP with mpirun in "
                             "each run directory), 'vasp' (local VASP executor, "
                             "uses GPUs when found), 'slurm'/'anvil' (VASP submitted "
                             "with sbatch), 'stampede3' (direct execution inside a "
                             "Stampede3 allocation), 'gaop' (LAMMPS GAOP potential, "
                             "needs a LAMMPS executable), 'ase' (any ASE calculator, "
                             "named by --eam-potential-file, in this process) or "
                             "'mock' (random numbers, for testing). Default: from the "
                             "energy model, 'gaop' for a LAMMPS input (an "
                             "--eam-potential-file with a pair_style line), 'ase' for a "
                             "calculator (kim:MODEL, eam:FILE, FILE.py:CLASS or FILE.json), "
                             "'eam' for any other potential file or a --kim-model, else 'mpi' "
                             "(with --legacy all always 'mpi', as in version 1.x).")
    g_exec.add_argument('--mpi-command', default=None,
                        help='Command used to launch VASP in parallel, e.g. '
                             '"mpirun -np 16" (the rank count is read from '
                             '"-np N"). With --execution-mode vasp the whole '
                             'string is used as the launcher and "-np <ranks>" '
                             'is appended, so "mpirun" gives 4 ranks and '
                             '"mpirun -np 8" gives 8 ranks with -np repeated '
                             '(see README). Default: the backend\'s own choice.')
    g_exec.add_argument('--vasp-command', default='vasp_gam',
                        help='Name of the VASP executable.')
    g_exec.add_argument('--vasp-input-dir', default=None,
                        help="Directory with INCAR/KPOINTS/POTCAR for --execution-mode "
                             "vasp only (also INCAR_<T>K, POTCAR_<species>; missing "
                             "files are generated). The other VASP modes copy INCAR, "
                             "KPOINTS, POTCAR and job.sh from the POSCAR's directory.")
    g_exec.add_argument('--eam-potential-file', default=None,
                        help='EAM potential file (e.g. .eam.fs or .eam.alloy) '
                             'for --execution-mode eam (default: use --kim-model), '
                             'the LAMMPS potential file for gaop, or for ase the '
                             'calculator: kim:MODEL, eam:FILE, FILE.py:CLASS (an '
                             'ASE calculator class in FILE, made without arguments) or '
                             'FILE.json ({"calculator": "module.Class", ...its keyword '
                             'arguments}: Quantum ESPRESSO, LAMMPS or any other ASE '
                             'calculator; see examples/).')
    g_exec.add_argument('--parallel-eam', action='store_true', default=None,
                        help='Evaluate the thermal snapshots several at a time, in threads '
                             '(--eam-n-workers). Default: on for --execution-mode eam '
                             '(off when CS1 is off or with --legacy all).')
    g_exec.add_argument('--no-parallel-eam', dest='parallel_eam', action='store_false',
                        default=argparse.SUPPRESS,  # the positive flag sets the default
                        help='Evaluate the thermal snapshots one at a time.')
    g_exec.add_argument('--eam-n-workers', type=int, default=None,
                        help='Threads evaluating the thermal snapshots with --parallel-eam, each '
                             'with its own calculator. Default: number of CPU cores, at most 8.')
    g_exec.add_argument('--kim-model', default=None,
                        help='OpenKIM model used for --execution-mode eam when '
                             'no potential file is given (with both, the file wins; '
                             '--legacy prefer-potential-file makes the model win, as in '
                             f'version 1.x with --parallel-eam; NUMERICAL_NOTES S8). Default: '
                             f'{DEFAULT_KIM_MODEL} (bcc Zr).')

    # ------------------------------------------------------------------
    g_out = parser.add_argument_group(
        'Output',
        'Where results, checkpoints and logs are written.')
    g_out.add_argument('--output-dir', default=None,
                       help='Base directory for all outputs. Default: ./outputs')
    g_out.add_argument('--run-name', default=None,
                       help='Name of the run archive <output-dir>/<run-name>.zip. '
                            'Default: run_<date>_<time>.')
    g_out.add_argument('--input-dir', default=None,
                       help='Directory in which relative input file names are '
                            'looked up. Default: ./inputs if it exists, else the '
                            'POSCAR\'s directory.')
    g_out.add_argument('--checkpoint-interval', type=int, default=1,
                       help='Write a checkpoint every N outer iterations.')
    g_out.add_argument('--continuation', action='store_true',
                       help='Resume from the archive <output-dir>/<run-name>.zip '
                            '(pass the same --run-name as the original run) and run '
                            '--max-dimer-steps more outer steps; the console is '
                            'appended to its log.txt. Off unless given.')

    # ------------------------------------------------------------------
    g_misc = parser.add_argument_group('Misc')
    numerics.add_arguments(g_misc, on=TAD_FIXES)
    g_misc.add_argument('--seed', type=int, default=None,
                        help='Random seed for numpy and torch (default: unseeded, as before). '
                             'Set it to make a run reproducible, e.g. for regression tests.')

    return parser


def resolve_input_file(parser: argparse.ArgumentParser, filename: str) -> str:
    """Locate an input file: absolute path as given, else <input dir>/<filename>,
    else (for backward compatibility) the current directory."""
    if os.path.isabs(filename):
        return filename
    candidate = input_path(filename)
    if os.path.exists(candidate):
        return candidate
    if not os.path.exists(filename):
        parser.error(f"{filename} not found in {input_path()} or in the current directory")
    return filename  # the relative name is kept (historical behaviour)


# Options copied unchanged from argparse into system_params, in this order.
_ARG_PARAMS = (
    'output_dir', 'run_name', 'input_dir', 'temperature', 'num_snapshots', 'moving_indices',
    'max_dimer_steps', 'disp_max', 'ratio_at_limit', 'rotation', 'translation', 'dimer_sep',
    'T_anglerot', 'T_anglerot_init', 'max_dimer_rotations',
    'num_init_rotations', 'dimer_stopping_criteria', 'divisor_T_dimer_gp',
    'max_inner_iterations', 'step_size', 'max_step_size', 'relaxed_saddle_criteria',
    'enable_adaptive_convergence', 'enable_trust_region', 'trust_region_initial',
    'trust_region_min', 'trust_region_max', 'trust_region_dramatic_threshold',
    'trust_region_expand_threshold', 'trust_region_dramatic_factor',
    'trust_region_expand_factor',
    'enable_oscillation_detection', 'oscillation_memory', 'oscillation_threshold',
    'enable_force_minimum_detection', 'force_minimum_window',
    'force_minimum_increase_threshold', 'gp1_fallback_to_averaging',
    'initrot_nogp', 'inittrans_nogp', 'eval_image1',
    'num_bigiter_initloc', 'model_type', 'execution_mode',
    'mpi_command', 'vasp_command', 'vasp_input_dir', 'eam_potential_file', 'continuation',
    'checkpoint_interval', 'kim_model', 'gp1_noise_model', 'gp1_student_t_df',
    'gp1_use_adaptive_df', 'gp1_adaptive_df_start_iter', 'gp1_adaptive_df_end_iter',
    'gp1_adaptive_df_target', 'parallel_eam', 'eam_n_workers',
)


def build_system_params(args, force_constants_file: str) -> dict:
    """Collect every parsed option, defaults resolved, into the dict the walker and writers consume.

    initial_orient_method is not copied here: --initial-orient-method only decides
    whether the POSCAR geometry supplies the start direction (see resolve_jump),
    and encode_orientation sets it to 'manual' when a direction exists.
    (activation_radius is fixed at 10 Å in dual_gp_search_improved.)
    """
    return {
        'force_constants_file': force_constants_file,
        **{k: getattr(args, k) for k in _ARG_PARAMS},
        'use_gpu': args.gpu,
        'no_gpu_fallback': args.no_gpu_fallback,
        'seed': args.seed,
        'numerical_fixes': sorted(numerics.active()),
    }


def jump_symmetry_operation(args, structure, moving_indices, midpoint=None, announce=True) -> tuple:
    """CS1: the operation P that maps the start of the jump onto its end, as {'R': 3x3, 'perm':
    atom permutation, 'centre': Å, 'lattice': cell rows (CS2 maps positions)}: inversion through the midpoint of
    the jumping atom's ideal site and the vacancy, or the mirror plane there with the start direction as normal
    (--jump-symmetry OP[:cx,cy,cz], centre in Å; without one, midpoint, which resolve_jump takes from the POSCAR
    geometry). The supercell lattice must be invariant under R, every atom must map onto an atom of its species (the
    jumping atom onto its own site), the moving set must be closed under P and the frozen atoms must lie on their
    images: within 0.01 Å as they are, up to 0.5 Å moved onto them (each frozen pair half way, exact as R^2 = 1; beyond
    0.05 Å, a relaxed cell, run_tad relaxes the moving atoms of the symmetrised cell before the search: relax_start); the
    ValueError of a refusal says which.

    Returns (P, symmetrised, off): symmetrised is the structure with the frozen atoms moved, for the run to start
    from, or None if none had to move; off the largest offset of a frozen atom from its image (Å). announce=False keeps
    the console lines (resolve_jump tests other jumps)."""
    spec = args.jump_symmetry.split(':')
    lattice = np.array(structure.lattice.matrix, float)
    cart = np.array(structure.cart_coords, float)
    species = np.array([site.specie.symbol for site in structure])
    inv_lattice = np.linalg.inv(lattice)

    def nearest(points, x):
        d = (points - x) @ inv_lattice
        d = (d - np.round(d)) @ lattice
        return int(np.argmin(np.linalg.norm(d, axis=1))), d

    # the jumping atom: the one named in --orient-atom-direction (in a relaxed start the vacancy's
    # shell can sit closer to the vacancy than the jumping atom does)
    moving_atom = int(args.orient_atom_direction.split(':')[0]) if args.orient_atom_direction else list(moving_indices)[0]
    if moving_atom not in moving_indices:
        raise ValueError(f"symmetric-cloud: the jumping atom {moving_atom} (--orient-atom-direction) must be in --moving-indices")
    centre = np.array([float(v) for v in spec[1].split(',')]) if len(spec) > 1 else np.asarray(midpoint, float)
    if spec[0] == 'inversion':
        R = -np.eye(3)
    elif spec[0] == 'mirror':
        n = np.array([float(v) for v in args.orient_atom_direction.split(':')[1].split(',')])
        n /= np.linalg.norm(n)
        R = np.eye(3) - 2 * np.outer(n, n)
    else:
        raise ValueError(f"--jump-symmetry must be 'inversion' or 'mirror', not {spec[0]!r}")
    normal = ", or the mirror normal (--orient-atom-direction) is not the exact lattice direction" if spec[0] == 'mirror' else ""
    cell = lattice @ R.T @ inv_lattice   # the cell vectors after R in the cell's basis: integers when R keeps the lattice
    if np.abs(cell - np.round(cell)).max() > 1e-6:
        raise ValueError(f"symmetric-cloud: the {spec[0]} does not map the supercell lattice onto itself: the supercell breaks "
                         "the crystal's symmetry (choose a supercell whose lattice is invariant under it, e.g. an n x n x n "
                         f"repeat of the conventional cell), or the crystal has no such operation{normal}")

    perm, offset = np.empty(len(cart), int), np.zeros((len(cart), 3))
    for i, image in enumerate(centre + (cart - centre) @ R.T):  # each atom's partner and its offset from the image
        perm[i], d = nearest(cart, image)
        offset[i] = d[perm[i]]
    mismatch = np.linalg.norm(offset, axis=1)
    perm[moving_atom], mismatch[moving_atom] = moving_atom, 0.0  # the jumping atom keeps its own, transformed cloud
    frozen = [i for i in range(len(cart)) if i not in moving_indices]
    off = mismatch[frozen].max(initial=0.0)
    if off > 0.5:
        worst = frozen[int(np.argmax(mismatch[frozen]))]
        raise ValueError(f"symmetric-cloud: frozen atom {worst} sits {off:.3f} Å off its image under the {spec[0]}, a relaxed "
                         "cell: build the start with the jump symmetry imposed, as the studies' references, or "
                         + ("check the centre given to --jump-symmetry" if len(spec) > 1 else "give --jump-symmetry") + normal)
    if len(set(perm.tolist())) != len(perm) or mismatch.max() > 0.5:
        raise ValueError(f"symmetric-cloud: the {spec[0]} does not map the structure onto itself (worst atom "
                         f"{int(mismatch.argmax())}, {mismatch.max():.2f} Å off); check the centre (--jump-symmetry OP:cx,cy,cz){normal}")
    other = np.flatnonzero(species[perm] != species)
    if other.size:
        i = other[0]
        raise ValueError(f"symmetric-cloud: the {spec[0]} maps atom {i} ({species[i]}) onto atom {perm[i]} ({species[perm[i]]}), "
                         "so the end of the jump is not the image of its start (a solute without a symmetric partner; "
                         "--legacy symmetric-cloud runs without the symmetric cloud)")
    outside = sorted(set(perm[list(moving_indices)].tolist()) - set(moving_indices))
    if outside:
        raise ValueError(f"symmetric-cloud: the moving set is not closed under the {spec[0]}: add atoms {outside} (the images "
                         "of the moving atoms), e.g. the vacancy's shell")
    symmetrised = None
    if off > 0.01:  # x[perm[i]] -= offset[i] / 2: the pair meets half way (offset[perm[i]] = -R offset[i])
        frac = structure.frac_coords
        frac[perm[frozen]] -= offset[frozen] @ inv_lattice / 2
        symmetrised = Structure(structure.lattice, structure.species, frac, site_properties=structure.site_properties)
        if announce and off <= 0.05:   # beyond, relax_start announces the symmetrisation with the relaxation
            print(f"Jump symmetry: {np.count_nonzero(mismatch[frozen] > 0.01)} frozen atoms more than 0.01 Å off their images "
                  f"(up to {off:.3f} Å); all frozen atoms moved onto their symmetric positions, and the run starts from "
                  "POSCAR_symmetrised")
    if announce:
        print(f"Jump symmetry ({spec[0]}) through ({centre[0]:.4f}, {centre[1]:.4f}, {centre[2]:.4f}) Å: "
              f"{len(moving_indices)} moving atoms permuted among themselves")
    return {'R': R.tolist(), 'perm': perm.tolist(), 'centre': centre.tolist(), 'lattice': lattice.tolist()}, symmetrised, off


def resolve_moving_atoms(args, structure, moving_indices) -> list:
    """The atoms that may move: moving_indices plus the neighbour shells --include-neighbors asks for."""
    moving_indices = list(moving_indices)
    if args.include_neighbors != 'none':
        neighbors = find_nearest_neighbors(structure, moving_indices, cutoff_1nn=args.nn_cutoff_1,
                                           cutoff_2nn=args.nn_cutoff_2, auto_detect=True)
        for shell, key in (('1nn', 'first_neighbors'), ('2nn', 'second_neighbors')):
            if args.include_neighbors in (shell, '1nn+2nn'):
                moving_indices.extend(neighbors[key])
        moving_indices = sorted(set(moving_indices))
    return moving_indices


# G1, TA1 and CS1, the setting of the study's TAD runs, are on in run_tad.py unless --legacy names them
# (numerics.OPT_IN keeps them opt-in in the other scripts). With them (new: CS1 on and not --legacy all) these options
# default to the study's values (None: from the cell, snapshot_count and jump_defaults), else to those of version 1.x
# (docs/NUMERICAL_NOTES.pdf, "Defaults from the cell").
TAD_FIXES = ('harmonic-prior', 'thermal-average', 'symmetric-cloud')
STUDY_DEFAULTS = {'dimer_stopping_criteria': (0.03, 0.01), 'relaxed_saddle_criteria': (0.03, 0.1), 'num_snapshots': (None, 10),
                  'disp_max': (None, 0.5), 'max_step_size': (None, 0.1), 'max_dimer_steps': (None, 100),
                  'max_inner_iterations': (None, 1000)}
JUMP_KEYS = ('disp_max', 'max_step_size', 'max_dimer_steps', 'max_inner_iterations')   # jump_defaults, in this order


def jump_defaults(args, d) -> None:
    """The step and the loop caps left at None, from the jump length d (Å), each from the one before, given or derived
    (docs/NUMERICAL_NOTES.pdf, "Defaults from the cell", version 2.5): the frontier step 0.15 Å for a jump of 2.4-3.2 Å
    (every studied system), in proportion outside; the translation step 0.1 Å, at most disp_max / 1.5; 3 x (half the
    jump in frontier steps + 10) outer steps and 10 x the jump in translation steps inner iterations (the study's 270
    runs took at most 38 and 60)."""
    if args.disp_max is None:
        args.disp_max = 0.15 * (d / min(max(d, 2.4), 3.2))
    if args.max_step_size is None:
        args.max_step_size = 0.1 * min(1.0, args.disp_max / 0.15)   # min(0.1, disp_max / 1.5), exactly 0.1 at 0.15 Å
    if args.max_dimer_steps is None:
        args.max_dimer_steps = 3 * math.ceil(d / 2 / args.disp_max + 10)
    if args.max_inner_iterations is None:
        args.max_inner_iterations = 10 * math.ceil(d / args.max_step_size)


def snapshot_count(force_constants_file, moving_indices, temperature) -> tuple:
    """Thermal snapshots per evaluation: 100 if the softest eigenvalue of the moving atoms' block of FORCE_CONSTANTS
    (symmetrised, eV/Å²; past the three translations when every atom moves) lies below k_B T / SOFT_AMPLITUDE², a mode
    whose classical rms amplitude exceeds 0.25 Å, else 40; at 0 K one, the position itself.
    Returns (count, that eigenvalue / (k_B T / SOFT_AMPLITUDE²))."""
    if temperature == 0:
        return 1, np.inf
    m, fc = list(moving_indices), parse_FORCE_CONSTANTS(force_constants_file)
    H = fc[np.ix_(m, m)].transpose(0, 2, 1, 3).reshape(3 * len(m), -1)
    ratio = np.linalg.eigvalsh(0.5 * (H + H.T))[3 * (len(m) == len(fc))] * SOFT_AMPLITUDE ** 2 / (KB_EV_PER_K * temperature)
    return (100 if ratio < 1 else 40), ratio


def snapshot_split(count) -> tuple:
    """The walk's snapshots and the end clouds' from the cell's count N0 (snapshot_count; docs/NUMERICAL_NOTES.pdf,
    "End-point clouds"): the walk gets the multiple of 4 nearest to 60 % of N0, and the two end clouds of the barrier that
    count plus the multiple of 4 nearest to 12.5 x the rest, the calls the walk saves over the study's median 25
    evaluations (100 -> 60 and 560, 40 -> 24 and 224; the one snapshot of 0 K stays, no end clouds). The equal-budget
    experiment of 2026-11-07 (10 seeds per arm on the same references with the same seeds, every run converged): bcc Zr
    at 1500 K, 100 snapshots throughout 0.277 +- 0.065 eV over the seeds (per-run error 0.064), 2650 calls, 26
    evaluations; 60 with 560 at the end points 0.285 +- 0.036 (0.029), 2620 calls, 26 evaluations; 40 with 700
    0.290 +- 0.039 (0.028), 2480, 28; bcc Mo at 1800 K, 40 throughout 1.267 +- 0.081 (0.058), 1120 calls, 27
    evaluations; 24 with 184 1.227 +- 0.035 (0.031), 1028, 28 (the rule's 224 for N0 = 40 was not run: it moves the calls of
    25 evaluations, the tested 184 those of 20). Returns (walk, end)."""
    if count == 1:   # 0 K: the position itself
        return 1, 1
    walk = 4 * round(0.6 * count / 4)
    return walk, walk + 4 * round(12.5 * (count - walk) / 4)


def resolve_jump(args, structure, new) -> tuple:
    """The moving atoms, the start direction and (CS1) the jump symmetry: as given, else from the jumps into the vacancy
    (runner_common.vacancy_jump) of the --orient-atom-direction atom or of atoms in --moving-indices: a jump's moving
    atoms (new: both first shells or the atoms the flags free; else the jumping atom) and lattice direction, and (CS1,
    no centre given) the operation given, else (new) the mirror normal to the start direction, then the inversion,
    through its midpoint, for the first jump that jump_symmetry_operation accepts. The jumps are derived too when a
    default from the jump length (JUMP_KEYS) is unset. Sets args.moving_indices, orient_atom_direction and jump_symmetry.

    Returns (the moving atoms with the --include-neighbors shells, P, symmetrised, off, the candidate jumps), P and
    symmetrised None and off 0 without CS1. The candidates come with the chosen one first, each with its 'length' (Å), its
    'moving' atoms (with the shells) and 'symmetry', the operation accepted (tried for every candidate when the centre
    is derived, else None); [] when nothing came from the cell."""
    cs1 = numerics.enabled('symmetric-cloud')
    op, _, centre = (args.jump_symmetry or '').partition(':')
    derive_centre = cs1 and not centre
    ops = [op] if op else ('mirror', 'inversion') if new else ('inversion',)
    auto_orient = args.orient_atom_direction is None and args.manual_orient is None and args.initial_orient_method == 'auto'
    given = args.moving_indices
    if not (given is None or auto_orient or derive_centre):
        if centre and any(getattr(args, key) is None for key in JUMP_KEYS):   # the jump as given: its length from the centre
            hop = int(args.orient_atom_direction.split(':')[0])
            jump_defaults(args, 2 * float(np.linalg.norm(structure.cart_coords[hop] - np.array(centre.split(','), float))))
        moving = resolve_moving_atoms(args, structure, given)
        P, symmetrised, off = jump_symmetry_operation(args, structure, moving) if cs1 else (None, None, 0.0)
        return moving, P, symmetrised, off, []
    hop = int(args.orient_atom_direction.split(':')[0]) if args.orient_atom_direction else None
    candidates = [jump for jump in vacancy_jump(structure.lattice.matrix, structure.cart_coords,
                                                [site.specie.symbol for site in structure], hop,
                                                structure.site_properties.get('selective_dynamics'))
                  if given is None or jump['hop'] in given]
    if not candidates:
        raise ValueError(f"no jump into the vacancy is of an atom in --moving-indices {given}: add the jumping atom")
    chosen, refused = None, {}
    for jump in candidates:
        base = given or (jump['moving'] if new else [jump['hop']])
        moving = resolve_moving_atoms(args, structure, base)
        spec = argparse.Namespace(jump_symmetry=args.jump_symmetry,
                                  orient_atom_direction=args.orient_atom_direction or f"{jump['hop']}:{jump['direction']}")
        jump.update(length=float(np.linalg.norm(jump['vacancy'] - jump['site'])), moving=moving,
                    symmetry=None if derive_centre else 'untested')
        if not derive_centre:   # the operation and centre as given (none without CS1) belong to the first candidate
            if chosen is None:
                P, symmetrised, off = jump_symmetry_operation(spec, structure, moving) if cs1 else (None, None, 0.0)
                jump['symmetry'] = op or (None if cs1 else 'untested')   # tested only with CS1 on
                chosen = jump, base, spec.orient_atom_direction, P, symmetrised, off
            continue
        midpoint = (jump['vacancy'] + jump['site']) / 2
        for operation in ops:
            spec.jump_symmetry = operation
            try:
                P, symmetrised, off = jump_symmetry_operation(spec, structure, moving, midpoint, announce=chosen is None)
            except ValueError as e:
                refused.setdefault((operation, str(e).removeprefix('symmetric-cloud: ')), []).append(jump['hop'])
                continue
            jump['symmetry'] = operation
            if chosen is None:
                args.jump_symmetry = f"{operation}:" + ",".join(map(repr, midpoint.tolist()))
                chosen = jump, base, spec.orient_atom_direction, P, symmetrised, off
            break
    if chosen is None:
        reasons = "\n  ".join(f"{operation}, atom{'s' if len(hops) > 1 else ''} {' '.join(map(str, hops))}: {reason}"
                              for (operation, reason), hops in refused.items())
        raise ValueError(f"symmetric-cloud: the cell accepts no {' or '.join(ops)} through the midpoint of a jump into the "
                         f"vacancy:\n  {reasons}\ngive --jump-symmetry OP:cx,cy,cz, or run without the symmetric cloud: "
                         "--legacy symmetric-cloud (then the jumping atom alone moves, with the version 1.x defaults)")
    jump, args.moving_indices, orient, P, symmetrised, off = chosen
    if auto_orient:
        args.orient_atom_direction = orient
    return jump['moving'], P, symmetrised, off, [jump] + [other for other in candidates if other is not jump]


def jump_classes(candidates, structure) -> list:
    """run.json 'jumps': the candidate jumps of resolve_jump grouped into classes of one species, jump length (within 1 %)
    and accepted operation, the chosen jump's class first: species, length_A, direction (the first candidate's),
    candidates and moving_atoms (counts) and symmetry (the operation, or None)."""
    classes = []
    for jump in candidates:
        species = structure[jump['hop']].specie.symbol
        for c in classes:
            if (c['species'], c['symmetry']) == (species, jump['symmetry']) and abs(c['length_A'] - jump['length']) <= 0.01 * c['length_A']:
                c['candidates'] += 1
                break
        else:
            classes.append({'species': species, 'length_A': jump['length'], 'direction': jump['direction'], 'candidates': 1,
                            'moving_atoms': len(jump['moving']), 'symmetry': jump['symmetry']})
    return classes


def describe_jumps(classes, hop) -> str:
    """The console line of the jump classes: "Jumps into the vacancy: 8 of W, 2.767 Å along <111>, one class (inversion);
    atom 0 jumps"."""
    def along(direction):   # <111> for a lattice direction (integers from vacancy_jump), else the unit vector
        parts = direction.split(',')
        if all(p.lstrip('-').isdigit() for p in parts):
            return '<' + ''.join(sorted((p.lstrip('-') for p in parts), reverse=True)) + '>'
        return '(' + ', '.join(f"{float(p):.3f}" for p in parts) + ')'
    texts = [f"{c['candidates']} of {c['species']}, {c['length_A']:.3f} Å along {along(c['direction'])}" for c in classes]
    symmetries = [c['symmetry'] or 'no symmetry' for c in classes]   # 'untested' when the centre was given
    if len(classes) == 1:
        text = f"{texts[0]}, one class ({symmetries[0]})"
    else:
        text = f"{len(classes)} classes: " + "; ".join(f"{t} ({s})" for t, s in zip(texts, symmetries))
    return f"Jumps into the vacancy: {text}; atom {hop} jumps"


def resolve_defaults(args, structure, force_constants_file) -> tuple:
    """Fill in the options left at None (docs/NUMERICAL_NOTES.pdf, "Defaults from the cell"): the force backend from
    the energy model (with --legacy all mpi, as in version 1.x), STUDY_DEFAULTS, the jump (resolve_jump), the step and
    the loop caps from its length (jump_defaults) and the snapshot count (snapshot_count, split between the walk and the
    barrier's end clouds by snapshot_split); print what came from the
    cell as the options that give it, then the jumps into the vacancy. Returns resolve_jump's (moving atoms, P,
    symmetrised, off) and the jump classes (jump_classes; [] when the jump was given)."""
    new = numerics.enabled('symmetric-cloud') and 'all' not in args.legacy
    if args.execution_mode is None:
        args.execution_mode = 'mpi' if 'all' in args.legacy else execution_mode(
            args.kim_model, args.eam_potential_file, [site.specie.symbol for site in structure])
    args.kim_model = args.kim_model or DEFAULT_KIM_MODEL
    if args.parallel_eam is None:
        args.parallel_eam = new and args.execution_mode == 'eam'
    for key, (study, legacy) in STUDY_DEFAULTS.items():
        if getattr(args, key) is None:
            setattr(args, key, study if new else legacy)
    derivable = ('moving_indices', 'orient_atom_direction', 'jump_symmetry', *JUMP_KEYS, 'num_snapshots', 'end_snapshots')
    unset = [key for key in derivable if getattr(args, key) is None]
    moving, P, symmetrised, off, candidates = resolve_jump(args, structure, new)
    if candidates:
        jump_defaults(args, candidates[0]['length'])
    note = ""
    if args.num_snapshots is None:
        N0, ratio = snapshot_count(force_constants_file, moving, args.temperature)
        args.num_snapshots, end = snapshot_split(N0) if numerics.enabled('common-snapshots') else (N0, N0)   # TS2: end clouds
        if args.end_snapshots is None and end > args.num_snapshots:
            args.end_snapshots = end
        note = (f" (softest moving-atom mode {ratio:.3f} x k_B T / ({SOFT_AMPLITUDE} Å)^2: 100 snapshots below 1, else 40"
                + ("; 60 % of them walk, the rest go to the end clouds)" if end > args.num_snapshots else ")"))
    values = {'moving_indices': " ".join(map(str, args.moving_indices)), **{key: getattr(args, key) for key in derivable[1:]}}
    derived = " ".join(f"--{key.replace('_', '-')} {values[key]}" for key in unset if values[key] is not None)
    if derived:
        print(f"Options derived from the cell: {derived}{note}")
    classes = jump_classes(candidates, structure)
    if classes:
        print(describe_jumps(classes, candidates[0]['hop']))
    return moving, P, symmetrised, off, classes


def relax_start(poscar_file: str, system_params: dict, off: float) -> str:
    """A relaxed cell (docs/NUMERICAL_NOTES.pdf, "Relaxed cells"): its frozen shell, up to `off` Å off the jump images,
    sits on them in poscar_file (the symmetrised cell), and the moving atoms are relaxed there on the accurate backend
    before the search, the other atoms held (WalkerMinimizer with run_minimizer.py's defaults, the RMS force on the
    moving atoms below 0.01 eV/Å, at most 200 steps), the walk under start_relaxation/ in the archive and its summary
    in run.json (start_relaxation); one console line. Returns the relaxed cell's POSCAR in the run directory, the
    start of the search; a continuation takes the archive's POSCAR without relaxing again."""
    relaxed = os.path.join(work_dir(), 'POSCAR_relaxed')
    if system_params['continuation']:
        with open(relaxed, 'w') as f:
            f.write(archive()['POSCAR'])
        return relaxed
    structure = Poscar.from_file(poscar_file, check_for_potcar=False).structure
    moving, local_pes = system_params['moving_indices'], build_interface(poscar_file, system_params)
    walker = WalkerMinimizer(structure.cart_coords.flatten(), local_pes, max_steps=200, method='lbfgs_scipy',
                             step_size=0.05, max_step_size=0.1, stopping_criteria=0.01, moving_indices=moving)
    walker.prefix, walker.console = 'start_relaxation/', False
    position, energy, forces = walker.run()
    archive()['run']['start_relaxation'] = dict(max_frozen_offset_A=float(off), moving_atoms=len(moving), steps=walker.steps,
                                                force_calls=local_pes.calls, energy_drop_eV=float(energy),
                                                final_max_force=float(np.abs(forces).max()))
    print(f"frozen shell symmetrised (up to {off:.2f} Å off its images); {len(moving)} moving atoms relaxed in "
          f"{local_pes.calls} force calls, {energy:+.3f} eV")
    Poscar(Structure(structure.lattice, structure.species, position.reshape(-1, 3), coords_are_cartesian=True,
                     site_properties=structure.site_properties)).write_file(relaxed)
    return relaxed


def encode_orientation(args, structure, system_params: dict) -> None:
    """Turn --orient-atom-direction "i:x,y,z" into a full 3N orientation vector."""
    if not args.orient_atom_direction:
        return
    parts = args.orient_atom_direction.split(':')
    atom_idx = int(parts[0])
    direction = list(map(float, parts[1].split(',')))
    manual_orient = np.zeros(structure.num_sites * 3)
    for k in range(3):
        manual_orient[atom_idx * 3 + k] = direction[k]
    system_params['manual_orient'] = manual_orient.tolist()
    system_params['initial_orient_method'] = 'manual'


def parse_arguments():
    """Parse the command line, set up the output tree and resolve the inputs and the defaults.

    Returns (poscar_file, system_params).
    """
    parser = build_parser()
    args = parser.parse_args()
    if args.temperature is None:
        if 'all' not in args.legacy:
            parser.error("the following arguments are required: --temperature")
        args.temperature = 300.0  # version 1.x
    if args.input_dir is None:
        args.input_dir = 'inputs' if os.path.isdir('inputs') else os.path.dirname(os.path.abspath(args.poscar_file))
    output_manager.start(args.output_dir, args.run_name, args.input_dir, resume=args.continuation)
    if args.continuation:   # the clouds of the run being continued, unless given again (the defaults may have changed since)
        recorded = archive()['run'].get('parameters', {})
        for key in ('num_snapshots', 'end_snapshots'):
            if getattr(args, key) is None and recorded.get(key) is not None:
                setattr(args, key, recorded[key])

    poscar_file = resolve_input_file(parser, args.poscar_file)
    force_constants_file = resolve_input_file(parser, args.force_constants_file)
    args.fix += [name for name in TAD_FIXES if not {'all', name} & set(args.legacy + args.fix)]
    numerics.configure_from_args(args, announce=False)
    if numerics.enabled('symmetric-data') and not numerics.enabled('symmetric-cloud'):
        parser.error("--fix symmetric-data needs --fix symmetric-cloud (the observations' images are exact only on the symmetric cloud)")

    structure = Poscar.from_file(poscar_file, check_for_potcar=False).structure
    moving_indices, jump_symmetry, symmetrised, off, jumps = resolve_defaults(args, structure, force_constants_file)
    system_params = build_system_params(args, force_constants_file)
    system_params['moving_indices'] = moving_indices
    if jump_symmetry is not None:
        system_params['jump_symmetry'] = jump_symmetry
    if args.end_snapshots is not None:   # the end clouds of the barrier: the walk's common cloud, extended
        extra = args.end_snapshots - args.num_snapshots
        if extra < 0 or (extra % 2 and jump_symmetry is not None):
            parser.error(f"--end-snapshots: the walk's {args.num_snapshots} snapshots plus extra draws (an even number "
                         "of them with the symmetric cloud)")
        if not numerics.enabled('common-snapshots'):
            parser.error("--end-snapshots extends the common cloud (TS2): not with --legacy common-snapshots")
        system_params['end_snapshots'] = args.end_snapshots
    if symmetrised is not None:  # the run starts from it, beside the VASP inputs that sit beside the POSCAR
        for name in ('INCAR', 'KPOINTS', 'POTCAR', 'job.sh'):
            source = os.path.join(os.path.dirname(poscar_file), name)
            if os.path.exists(source):
                shutil.copy2(source, os.path.join(work_dir(), name))
        poscar_file = os.path.join(work_dir(), 'POSCAR_symmetrised')
        Poscar(symmetrised).write_file(poscar_file)
        if off > 0.05:   # a relaxed cell: its moving atoms relaxed in the symmetrised one, the start of the search
            poscar_file = relax_start(poscar_file, system_params, off)
    encode_orientation(args, structure, system_params)
    for name, path in (('POSCAR', poscar_file), ('FORCE_CONSTANTS', force_constants_file)):
        with open(path) as f:
            archive()[name] = f.read()
    if jumps:   # the jumps into the vacancy, when derived (run.json)
        archive()['run']['jumps'] = jumps
    return poscar_file, system_params


def check_gpu(system_params: dict) -> None:
    """--gpu without CUDA: fall back to the CPU, or stop with --no-gpu-fallback."""
    import torch
    if system_params.get('use_gpu') and not torch.cuda.is_available():
        if system_params.get('no_gpu_fallback'):
            raise RuntimeError("--gpu: CUDA is not available to torch (--no-gpu-fallback given)")
        print("GPU requested but CUDA is not available: the GP models run on the CPU", file=sys.stderr)


def header(system_params: dict) -> str:
    """The run's one-line description for the console."""
    p = system_params
    model = energy_model(p) if p['execution_mode'] in ('eam', 'gaop', 'ase') else p['execution_mode']
    end = f" ({p['end_snapshots']} at the barrier's end points)" if 'end_snapshots' in p else ""
    return (f"TAD {__version__} -> {archive().path}\nT = {p['temperature']:g} K, {p['num_snapshots']} snapshots per evaluation{end}, "
            f"{len(p['moving_indices'])} moving atoms, up to {p['max_dimer_steps']} outer steps, criteria "
            f"{p['dimer_stopping_criteria']:g}/{p['relaxed_saddle_criteria']:g} eV/Å, disp-max {p['disp_max']:g} Å; "
            f"{model}; {numerics.describe(frozenset(p['numerical_fixes']))}")


def verdict(v: dict) -> str:
    """The console's last line."""
    how = f" ({v['convergence_type']})" if v.get('convergence_type') else ""
    text = (f"{'converged' + how if v['converged'] else 'not converged'} after "
            f"{v['outer_steps']} outer steps, {v['evaluations']} evaluations; final energy {v['final_energy']:.4f} eV, "
            f"max force {v['final_max_force']:.4f} eV/Å")
    if v['migration_barrier'] is not None:
        text += f"; barrier {v['migration_barrier']:.4f}"
        if v['migration_barrier_error'] is not None:
            text += f" ± {v['migration_barrier_error']:.4f}"
        text += " eV" + (f" ({v['barrier_end_snapshots']}-snapshot end clouds)" if v.get('barrier_end_snapshots') else "")
    if v['vineyard_THz'] is not None:
        text += f"; nu* {v['vineyard_THz']:.4f} THz"
    elif v['vineyard_not_computed']:
        text += f"; nu* not computed: {v['vineyard_not_computed']}"
    return text


def check_rare_event(v: dict, temperature: float) -> None:
    """A converged barrier below RARE_EVENT_KT k_B T (T > 0): the hop is no rare event at T, so TAD's transition-state
    rate is unreliable. Warns on stderr and adds the warning to the verdict, run.json's 'warnings' (stderr is not
    archived)."""
    barrier = v['migration_barrier']
    if not v['converged'] or barrier is None or temperature <= 0 or barrier >= RARE_EVENT_KT * KB_EV_PER_K * temperature:
        return
    text = (f"barrier {barrier:.4f} eV = {barrier / (KB_EV_PER_K * temperature):.2f} k_B T at {temperature:g} K, below "
            f"{RARE_EVENT_KT:g} k_B T: the hop is not a rare event at this temperature, so TAD's transition-state rate "
            "(fixed thermal cloud, Vineyard nu*) is unreliable and too fast where measured (1.6-3.5 times the crystal's "
            "MD rate at 0.6-1.1 k_B T); check the rate with molecular dynamics")
    logger.warning(text)
    v.setdefault('warnings', []).append(text)


if __name__ == "__main__":
    poscar_file, system_params = parse_arguments()
    archive()['run'].update(version=__version__, parameters=system_params, poscar_file=poscar_file)
    check_gpu(system_params)
    print(header(system_params))
    try:
        result = search(poscar_file, system_params)
    except Exception:
        output_manager.finish('failed', error=traceback.format_exc())
        raise
    print(verdict(result))
    check_rare_event(result, system_params['temperature'])
    archive()['run'].pop('warnings', None)   # --continuation: the archived verdict's warnings, not this one's
    output_manager.finish('finished', **result)
