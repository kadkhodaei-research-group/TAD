#!/usr/bin/env python
"""run_pure_dimer.py: command-line entry point of the pure dimer saddle-point search (no GP models, every atom moves).

Parses the options, opens the run archive (output_manager; docs/OUTPUTS.pdf) and the force backend, runs
walker_pure_dimer.WalkerPureDimer and records the verdict. The console shows the run's header, one line per
step and the verdict.
"""

import argparse
import os
import traceback

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp import Poscar

import numerics
import output_manager
from ase_calculator import Backend
from constants import DEFAULT_KIM_MODEL
from output_manager import archive, work_dir, input_path
from runner_common import __version__
from vasp_interface import VASPInterface
from vasp_manager import VASPManager
from walker_pure_dimer import WalkerPureDimer

# The walker's options, as parsed
WALKER_OPTIONS = ('rotation', 'translation', 'dimer_sep', 'T_anglerot', 'max_dimer_rotations',
                  'dimer_stopping_criteria', 'step_size', 'max_step_size', 'checkpoint_interval')
# Every option, copied into run.json's parameters
PARAMS = ('output_dir', 'run_name', 'input_dir', 'max_dimer_steps') + WALKER_OPTIONS + (
    'initial_orient_method', 'manual_orient', 'execution_mode', 'mpi_command', 'vasp_command',
    'eam_potential_file', 'kim_model', 'continuation', 'seed')


def build_interface(poscar_file: str, system_params: dict) -> VASPInterface:
    """The force backend of --execution-mode: the EAM potential file or KIM model in this process (eam), else
    the run directories of VASPManager (the VASP modes and mock)."""
    p = system_params
    if p['execution_mode'] == 'eam':
        if p['eam_potential_file']:   # the version 1.x file executor, whose quirks --legacy raw-energies restores
            return VASPInterface(poscar_file, backend=Backend('eam:' + p['eam_potential_file'], legacy='outcar'))
        return VASPInterface(poscar_file, backend=Backend('kim:' + p['kim_model']))
    manager = VASPManager(base_dir=work_dir('vasp_runs'), user_poscar_path=os.path.abspath(poscar_file),
                          execution_mode=p['execution_mode'], mpi_command=p['mpi_command'],
                          vasp_command=p['vasp_command'], skip_thermal=True)
    return VASPInterface(poscar_file, vasp_manager=manager)


def build_walker(initial_position, local_pes, system_params: dict) -> WalkerPureDimer:
    """A fresh walker with the start direction of --initial-orient-method, or (--continuation) one restored from
    the archive's last checkpoint, to run max_dimer_steps more steps. C1 (docs/NUMERICAL_NOTES.pdf): a continuation
    gets the options given, then its checkpoint; with --legacy continuation-resume it got the walker's defaults."""
    p = system_params
    legacy = p['continuation'] and not numerics.enabled('continuation-resume')
    walker = WalkerPureDimer(initial_position, local_pes, max_dimer_steps=p['max_dimer_steps'],
                             **({} if legacy else {k: p[k] for k in WALKER_OPTIONS}))
    if p['continuation']:
        walker.restore()
        walker.max_dimer_steps = walker.steps + p['max_dimer_steps']
    elif p['initial_orient_method'] == 'random':
        walker.dimer.initialize_direction()
    elif p['initial_orient_method'] == 'manual':
        walker.dimer.set_initial_direction(np.array(p['manual_orient']))
    return walker


def search(poscar_file: str, system_params: dict) -> dict:
    """Run the pure dimer search; returns the verdict recorded in run.json."""
    if system_params['seed'] is not None:   # the mock calculator and --initial-orient-method random draw from numpy
        np.random.seed(system_params['seed'])
    structure = Poscar.from_file(poscar_file, check_for_potcar=False).structure
    walker = build_walker(structure.cart_coords.flatten(), build_interface(poscar_file, system_params), system_params)
    final_pos, final_energy, _ = walker.run()
    archive()['POSCAR_final'] = str(Poscar(Structure(structure.lattice, structure.species, final_pos.reshape(-1, 3),
                                                     coords_are_cartesian=True)))
    return dict(converged=walker.converged, steps=walker.steps, evaluations=walker.vasp_eval_count,
                final_energy=float(final_energy), energy_reference=float(walker.energy_reference), **walker.summary())


def build_parser() -> argparse.ArgumentParser:
    """All command-line options of run_pure_dimer.py."""
    parser = argparse.ArgumentParser(
        description='Pure dimer saddle-point search on accurate forces (no GP models; every atom moves)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    parser.add_argument('--poscar-file', default='POSCAR',
                        help='Initial POSCAR structure (a relative name is looked up in --input-dir, '
                             'then in the current directory)')
    parser.add_argument('--max-dimer-steps', type=int, default=100,
                        help='Maximum number of dimer steps (with --continuation: this many more)')
    parser.add_argument('--rotation', choices=['mn', 'cg', 'lbfgs', 'lbfgsext'], default='lbfgsext',
                        help="Dimer rotation method. Only 'lbfgsext' (L-BFGS with extrapolation, the default) is "
                             "implemented; 'mn', 'cg' and 'lbfgs' are accepted but all do one simple fixed-step "
                             "(0.1) rotation per dimer step.")
    parser.add_argument('--translation', choices=['newton', 'cg', 'lbfgs', 'qmvv'], default='lbfgs',
                        help="Dimer translation method. Only 'lbfgs' (the default) is implemented; 'newton', 'cg' "
                             "and 'qmvv' are accepted but all take one fixed 0.1 Å step along the "
                             "curvature-modified force.")
    parser.add_argument('--dimer-sep', type=float, default=0.01, help='Dimer separation distance (Å)')
    parser.add_argument('--T-anglerot', type=float, default=0.01, help='Rotation convergence threshold (radians)')
    parser.add_argument('--max-dimer-rotations', type=int, default=10, help='Maximum rotations per translation')
    parser.add_argument('--dimer-stopping-criteria', type=float, default=0.01,
                        help='RMS force convergence threshold (eV/Å); the dimer curvature must also be negative '
                             '(NUMERICAL_NOTES CV2, off with --legacy saddle-convergence)')
    parser.add_argument('--step-size', type=float, default=0.02, help='Base step size for translations (Å)')
    parser.add_argument('--max-step-size', type=float, default=0.05, help='Maximum allowed step size (Å)')
    parser.add_argument('--initial-orient-method', choices=['auto', 'random', 'manual'], default='auto',
                        help="Initial dimer orientation: 'auto' along the force on the atom with the largest force "
                             "(at a start with zero force use one of the others), 'random', or 'manual' "
                             "(--manual-orient)")
    parser.add_argument('--manual-orient', type=float, nargs='+',
                        help='Initial orientation for --initial-orient-method manual, one number per coordinate '
                             '(3 x number of atoms)')
    parser.add_argument('--execution-mode', choices=['mock', 'mpi', 'slurm', 'stampede3', 'anvil', 'eam'],
                        default='mpi', help='Execution mode')
    parser.add_argument('--mpi-command', default=None, help='Custom MPI command')
    parser.add_argument('--vasp-command', default='vasp_gam', help='VASP executable name')
    parser.add_argument('--eam-potential-file', default=None, help='Path to EAM potential file')
    parser.add_argument('--output-dir', default=None, help='Base directory for all outputs. Default: ./outputs')
    parser.add_argument('--run-name', default=None,
                        help='Name of the run, whose archive is <output-dir>/<run-name>.zip. Default: a timestamp')
    parser.add_argument('--input-dir', default=None,
                        help="Directory in which relative input file names are looked up. Default: ./inputs if it "
                             "exists, else the POSCAR's directory")
    parser.add_argument('--continuation', action='store_true',
                        help='Resume from the last checkpoint in the archive of the same --run-name: give the same '
                             'command as the original run plus --continuation to run --max-dimer-steps more steps; '
                             'the console text is appended to (NUMERICAL_NOTES C1).')
    parser.add_argument('--checkpoint-interval', type=int, default=1, help='Write the archive every N steps')
    parser.add_argument('--kim-model', default=DEFAULT_KIM_MODEL, help='KIM model name for EAM calculations')
    numerics.add_arguments(parser)
    parser.add_argument('--seed', type=int, default=None,
                        help="Random seed for numpy (default: unseeded, as before): set it to make runs with "
                             "--execution-mode mock or --initial-orient-method random reproducible")
    return parser


def resolve_input_file(parser: argparse.ArgumentParser, filename: str) -> str:
    """The POSCAR: an absolute path as given, else <input dir>/<name>, else the name in the current directory."""
    if os.path.isabs(filename):
        return filename
    if os.path.exists(input_path(filename)):
        return input_path(filename)
    if not os.path.exists(filename):
        parser.error(f"{filename} not found in {input_path()} or the current directory")
    return filename


def parse_arguments():
    """Parse the command line, open the run archive and locate the POSCAR. Returns (poscar_file, system_params)."""
    parser = build_parser()
    args = parser.parse_args()
    if (args.initial_orient_method == 'manual') != any(args.manual_orient or ()):
        parser.error("--initial-orient-method manual needs --manual-orient (a non-zero "
                     "vector), and --manual-orient needs --initial-orient-method manual")
    if args.input_dir is None:
        args.input_dir = 'inputs' if os.path.isdir('inputs') else os.path.dirname(os.path.abspath(args.poscar_file))
    output_manager.start(args.output_dir, args.run_name, args.input_dir, resume=args.continuation)
    poscar_file = resolve_input_file(parser, args.poscar_file)
    system_params = {**{k: getattr(args, k) for k in PARAMS},
                     'numerical_fixes': sorted(numerics.configure_from_args(args, announce=False))}
    with open(poscar_file) as f:
        archive()['POSCAR'] = f.read()
    return poscar_file, system_params


def header(system_params: dict) -> str:
    """The run's description for the console: the archive, the settings and (--continuation) the step continued from."""
    p = system_params
    model = (p['eam_potential_file'] or p['kim_model']) if p['execution_mode'] == 'eam' else p['execution_mode']
    text = (f"pure dimer {__version__} -> {archive().path}\nup to {p['max_dimer_steps']} steps, converged below "
            f"{p['dimer_stopping_criteria']:g} eV/Å RMS force, steps {p['step_size']:g}/{p['max_step_size']:g} Å, "
            f"{p['rotation']} rotation, {p['translation']} translation, {p['initial_orient_method']} start; {model}; "
            f"{numerics.describe(frozenset(p['numerical_fixes']))}")
    if p['continuation']:
        text += f"\ncontinuing after step {archive()['state']['steps']}"
    return text


def verdict(v: dict) -> str:
    """The console's last line."""
    return (f"{'converged' if v['converged'] else 'not converged'} after {v['steps']} steps, {v['evaluations']} force "
            f"evaluations; final energy {v['final_energy']:.6f} eV, RMS force {v['final_rms_force']:.6f}, max force "
            f"{v['final_max_force']:.6f} eV/Å; largest atomic displacement {v['max_atom_displacement']:.4f} Å, "
            f"path length {v['path_length']:.4f} Å")


if __name__ == "__main__":
    poscar_file, system_params = parse_arguments()
    archive()['run'].update(version=__version__, parameters=system_params, poscar_file=poscar_file)
    print(header(system_params))
    try:
        result = search(poscar_file, system_params)
    except Exception:
        output_manager.finish('failed', error=traceback.format_exc())
        raise
    print(verdict(result))
    output_manager.finish('finished', **result)
