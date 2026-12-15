#!/usr/bin/env python
"""run_pure_neb.py: command-line entry point of the nudged elastic band on the calculator's forces (no GP).

Parses the options, opens the run archive (output_manager; docs/OUTPUTS.pdf) and the force backend, interpolates
the start band between the two POSCARs, runs walker_pure_neb.WalkerPureNEB and records the verdict. The console
shows the run's header, one line per step and the verdict. Also holds what run_gp2_neb.py shares: the calculator
interface of the images (PureNEBInterface, VASPManagerNEB), the start band (generate_initial_path), the common
options and the start of a run (start_run), the saddle of the last band (record_saddle).
"""

import argparse
import logging
import os
import shutil
import traceback
import numpy as np
from ase import Atoms
from pymatgen.io.vasp import Poscar
from pymatgen.core import Structure
import numerics
import output_manager
from output_manager import archive, work_dir, input_path
from ase_calculator import Backend
from walker_pure_neb import WalkerPureNEB
from vasp_manager import VASPManager, read_structure, get_structure_from_positions, write_structure
from runner_common import __version__
from constants import DEFAULT_KIM_MODEL

logger = logging.getLogger(__name__)


class PureNEBInterface:
    """Energy and forces of a whole image, from a Backend (ase_calculator: a potential in this process) or from
    the calculation directories of VASPManagerNEB (one per image and step, named by path_id and image_id):
    scaler_y_value and first_derivative as the walkers call them, evaluate_images for the images of one step
    together (the Backend's threads with --parallel-eam)."""

    def __init__(self, vasp_manager, poscar_file: str, n_atoms: int, backend=None):
        self.vasp_manager, self.backend, self.n_atoms = vasp_manager, backend, n_atoms
        if backend is not None:
            structure = Poscar.from_file(poscar_file, check_for_potcar=False).structure
            self.template = Atoms(symbols=[site.specie.symbol for site in structure], positions=structure.cart_coords,
                                  cell=structure.lattice.matrix, pbc=True)
        self._last = None   # (position, (energy, forces)) of the last calculation

    def _atoms(self, position: np.ndarray) -> Atoms:
        atoms = self.template.copy()
        atoms.set_positions(np.asarray(position, float).reshape(-1, 3))
        return atoms

    @staticmethod
    def _result(energy: float, forces) -> tuple:
        """(energy, flat forces) of a Backend evaluation."""
        return energy, np.asarray(forces, float).ravel()

    def _calculation(self, position: np.ndarray, path_id=None, image_id=None) -> tuple:
        """(energy, forces) of a position: the last calculation if it was of this very position (P3,
        docs/NUMERICAL_NOTES.pdf: one calculation gives both; legacy ran it again), else a new one: the Backend's,
        or the calculation directory of NEB image image_id of path path_id (the main directory for a plain
        position). S7: a result without an energy stops the run; legacy returned the constant -123.456789."""
        if self._last is not None and numerics.enabled('reuse-calculation') and np.array_equal(self._last[0], position):
            return self._last[1]
        if self.backend is not None:
            result = self._result(*self.backend.evaluate([self._atoms(position)])[0])
        else:
            if image_id is None:
                run_dir = self.vasp_manager.setup_and_run_vasp(positions=position, run_type='main')
            else:
                run_dir = self.vasp_manager.setup_and_run_vasp(positions=position, run_type='neb', path_id=path_id,
                                                               image_id=image_id)
            run = self.vasp_manager.wait_for_completion(run_dir)
            if not hasattr(run, 'energy'):
                if numerics.enabled('no-fabricated-data'):
                    raise RuntimeError(f"no energy in the calculator output of {run_dir}")
                return -123.456789, None
            result = (run.energy, run.flattened_forces)
        self._last = (np.array(position, copy=True), result)
        return result

    def scaler_y_value(self, position: np.ndarray, is_thermal: bool = False, **kwargs) -> float:
        """The energy at a position (kwargs: path_id and image_id of the NEB image it is)."""
        return self._calculation(position, kwargs.get('path_id', 0), kwargs.get('image_id'))[0]

    def first_derivative(self, position: np.ndarray, is_thermal: bool = False, **kwargs) -> np.ndarray:
        """The forces (F = -grad E, not gradients) at a position."""
        return self._calculation(position, kwargs.get('path_id', 0), kwargs.get('image_id'))[1]

    def evaluate_images(self, images: list) -> dict:
        """{image_id: (energy, forces)} of [(image_id, positions), ...] evaluated together by the Backend."""
        results = self.backend.evaluate([self._atoms(positions) for _, positions in images])
        return {i: self._result(energy, forces) for (i, _), (energy, forces) in zip(images, results)}


class VASPManagerNEB(VASPManager):
    """VASPManager (the VASP modes and mock) with a calculation directory per NEB image,
    neb_runs/path_<step>/image_<image>/, in the run's scratch directory."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.run_dirs["neb"] = os.path.join(self.base_dir, "neb_runs")
        os.makedirs(self.run_dirs["neb"], exist_ok=True)

    def setup_neb_run(self, image_positions: np.ndarray, path_id: int, image_id: int) -> str:
        """Write the image's POSCAR into its directory, with INCAR, POTCAR, KPOINTS and job.sh copied from beside
        the user's POSCAR; returns the directory."""
        image_dir = os.path.join(self.run_dirs["neb"], f"path_{path_id:03d}", f"image_{image_id:02d}")
        os.makedirs(image_dir, exist_ok=True)
        template = read_structure(self.user_poscar_path)[0]
        write_structure(os.path.join(image_dir, 'POSCAR'), get_structure_from_positions(image_positions, template))
        for name in ('INCAR', 'POTCAR', 'KPOINTS', 'job.sh'):
            src = os.path.join(os.path.dirname(self.user_poscar_path), name)
            if os.path.exists(src) and not os.path.exists(os.path.join(image_dir, name)):
                shutil.copy2(src, os.path.join(image_dir, name))
        return image_dir

    def setup_and_run_vasp(self, positions: np.ndarray, run_type: str = "main", **kwargs) -> str:
        """An NEB image (run_type 'neb', kwargs path_id and image_id) goes to its own directory; the other run
        types to VASPManager's."""
        if run_type != "neb":
            return super().setup_and_run_vasp(positions, run_type, **kwargs)
        run_dir = self.setup_neb_run(positions, kwargs.get('path_id', 0), kwargs.get('image_id', 0))
        self.executor.submit_job(run_dir, run_type)
        return run_dir


def generate_initial_path(initial_poscar: str, final_poscar: str, n_images: int,
                          interpolation_method: str = 'linear') -> np.ndarray:
    """The start band: n_images images (end points included) interpolated linearly in fractional coordinates
    along the shortest periodic displacement of every atom, as Cartesian positions (n_images, 3N); 'idpp' adds a
    random 0.01 Å displacement to the intermediate images (not an IDPP optimisation). Warns of images with atoms
    closer than 1.5 Å."""
    initial = Poscar.from_file(initial_poscar, check_for_potcar=False).structure
    final = Poscar.from_file(final_poscar, check_for_potcar=False).structure
    if len(initial) != len(final):
        raise ValueError("Initial and final structures must have the same number of atoms")
    if interpolation_method not in ('linear', 'idpp'):
        raise ValueError(f"Unknown interpolation method: {interpolation_method}")
    initial_frac, lattice = initial.frac_coords, initial.lattice
    disp = final.frac_coords - initial_frac
    disp = disp - np.round(disp)   # the shortest periodic displacement
    path = np.zeros((n_images, 3 * len(initial)))
    for img in range(n_images):
        frac = initial_frac + img / (n_images - 1) * disp
        path[img] = lattice.get_cartesian_coords(frac - np.floor(frac)).flatten()
        if interpolation_method == 'idpp' and 0 < img < n_images - 1:
            path[img] += 0.01 * np.random.randn(path.shape[1])
    for img, coords in enumerate(path.reshape(n_images, -1, 3)):
        d = coords[:, None] - coords[None]
        for k, length in enumerate(lattice.abc):   # the nearest periodic image, axis by axis
            dk = d[..., k]
            far = np.abs(dk) > length / 2
            dk[far] -= np.sign(dk[far]) * length
        dist = np.linalg.norm(d, axis=2)[np.triu_indices(len(coords), 1)]
        if dist.size and dist.min() < 1.5:
            logger.warning(f"image {img} of the start band has atoms {dist.min():.3f} Å apart")
    return path


def build_interface(initial_poscar: str, p: dict, parallel: bool = False, workers=None) -> PureNEBInterface:
    """The force backend of the images, behind PureNEBInterface: for --execution-mode eam the potential file or
    KIM model in this process (`parallel`: the images of a step in `workers` threads), else the per-image
    calculation directories of VASPManagerNEB in the run's scratch directory."""
    n_atoms = len(Poscar.from_file(initial_poscar, check_for_potcar=False).structure)
    if p['execution_mode'] != 'eam':
        manager = VASPManagerNEB(base_dir=work_dir('vasp_runs'), user_poscar_path=os.path.abspath(initial_poscar),
                                 execution_mode=p['execution_mode'], mpi_command=p['mpi_command'],
                                 vasp_command=p['vasp_command'], skip_thermal=True)
        return PureNEBInterface(manager, initial_poscar, n_atoms)
    # S8 (docs/NUMERICAL_NOTES.pdf): the potential file named on the command line wins; version 1.x
    # preferred the KIM model with --parallel-eam
    if p['eam_potential_file'] and (not parallel or 'prefer-potential-file' in p['numerical_fixes']):
        spec = 'eam:' + p['eam_potential_file']
    else:
        spec = 'kim:' + p['kim_model']
    workers = workers or min(os.cpu_count() or 1, 8) if parallel else 1
    legacy = 'parallel' if parallel else 'outcar' if spec.startswith('eam:') else None   # the version 1.x executor
    return PureNEBInterface(None, initial_poscar, n_atoms, backend=Backend(spec, workers, legacy))


def record_saddle(band: dict, structure: Structure) -> dict:
    """The highest intermediate image of a band record (walker.band[-1]): its POSCAR into the archive
    (POSCAR_saddle) and the verdict's saddle_image, saddle_energy, forward_barrier and reverse_barrier."""
    E = band['E']
    i = int(np.argmax(E[1:-1]) + 1)
    archive()['POSCAR_saddle'] = str(Poscar(Structure(lattice=structure.lattice, species=structure.species,
                                                      coords=band['R'][i].reshape(-1, 3), coords_are_cartesian=True)))
    return dict(saddle_image=i, saddle_energy=float(E[i]), forward_barrier=float(E[i] - E[0]),
                reverse_barrier=float(E[i] - E[-1]))


# The walker's NEB settings among the options (C1: a continued run takes the ones given)
_WALKER_OPTIONS = ('k_parallel', 'k_perpendicular', 'neb_convergence_threshold', 'ci_convergence_threshold',
                   'ci_activation_threshold', 'translation_method', 'step_size')


def build_walker(initial_path: np.ndarray, local_pes, p: dict) -> WalkerPureNEB:
    """A fresh WalkerPureNEB on the start band from the parsed options."""
    return WalkerPureNEB(initial_path, local_pes, max_neb_steps=p['max_neb_steps'],
                         checkpoint_interval=p['checkpoint_interval'], keep_only_latest_path=p['keep_only_latest_path'],
                         **{k: p[k] for k in _WALKER_OPTIONS})


def restore_walker(local_pes, p: dict) -> WalkerPureNEB:
    """--continuation: the walker at the archive's last checkpoint, to run --max-neb-steps more steps with the
    options given (C1, docs/NUMERICAL_NOTES.pdf; with --legacy continuation-resume the walker's defaults, as
    version 1.x built it)."""
    options = {k: p[k] for k in _WALKER_OPTIONS} if numerics.enabled('continuation-resume') else {}
    walker = WalkerPureNEB(archive()['state/R'], local_pes, checkpoint_interval=p['checkpoint_interval'],
                           keep_only_latest_path=p['keep_only_latest_path'], **options)
    walker.restore()
    walker.max_neb_steps = walker.steps + p['max_neb_steps']
    return walker


def search(initial_poscar: str, final_poscar: str, p: dict) -> dict:
    """Run the NEB; returns the verdict recorded in run.json."""
    if p['seed'] is not None:   # the 'idpp' displacements and the mock calculator draw from numpy
        np.random.seed(p['seed'])
    structure = Poscar.from_file(initial_poscar, check_for_potcar=False).structure
    local_pes = build_interface(initial_poscar, p, parallel=p['parallel_eam'], workers=p['eam_n_workers'])
    if p['continuation']:
        walker = restore_walker(local_pes, p)
    else:
        band = generate_initial_path(initial_poscar, final_poscar, p['n_images'], p['interpolation_method'])
        walker = build_walker(band, local_pes, p)
    walker.run()
    verdict = dict(converged=walker.converged, steps=walker.steps, evaluations=walker.vasp_eval_count,
                   climbing_image=walker.i_CI + 1 if walker.CI_on else None)
    if walker.band:
        verdict.update(final_max_force=walker.table[-1]['maxF'], **record_saddle(walker.band[-1], structure))
    return verdict


def common_options(parser: argparse.ArgumentParser, steps: str) -> None:
    """The options run_pure_neb.py and run_gp2_neb.py share: the two POSCARs, the band, the NEB settings, the
    force backend, the output and --continuation (steps: what --max-neb-steps counts) and the numerics."""
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    parser.add_argument('--initial-poscar', default='POSCAR_initial',
                        help='Initial structure POSCAR (a relative name is looked up in --input-dir, '
                             'then in the current directory)')
    parser.add_argument('--final-poscar', default='POSCAR_final',
                        help='Final structure POSCAR (a relative name is looked up in --input-dir, '
                             'then in the current directory)')
    parser.add_argument('--n-images', type=int, default=7,
                        help='Total number of images (including endpoints)')
    parser.add_argument('--interpolation-method', choices=['linear', 'idpp'], default='linear',
                        help="Method for generating initial path ('idpp' is the linear path with a random "
                             "0.01 Å displacement of the intermediate images, not an IDPP optimisation)")
    parser.add_argument('--max-neb-steps', type=int, default=100, help=f'Maximum number of {steps}')
    parser.add_argument('--k-parallel', type=float, default=1.0, help='Parallel spring constant')
    parser.add_argument('--k-perpendicular', type=float, default=1.0, help='Perpendicular spring constant')
    parser.add_argument('--neb-convergence-threshold', type=float, default=0.1,
                        help='Force convergence threshold (eV/Å)')
    parser.add_argument('--ci-convergence-threshold', type=float, default=0.1,
                        help='Climbing image convergence threshold (eV/Å)')
    parser.add_argument('--translation-method', choices=['qmvv', 'lbfgs', 'fire'], default='qmvv',
                        help="Method for moving images ('lbfgs' is a plain steepest-descent step)")
    parser.add_argument('--step-size', type=float, default=0.01, help='Base step size for translations')
    parser.add_argument('--execution-mode', choices=['mock', 'mpi', 'slurm', 'stampede3', 'anvil', 'eam'],
                        default='mpi', help='Execution mode')
    parser.add_argument('--mpi-command', default=None, help='Custom MPI command')
    parser.add_argument('--vasp-command', default='vasp_gam', help='VASP executable name')
    parser.add_argument('--eam-potential-file', default=None, help='Path to EAM potential file')
    parser.add_argument('--kim-model', default=DEFAULT_KIM_MODEL, help='KIM model name for EAM calculations')
    parser.add_argument('--output-dir', default=None, help='Base directory for all outputs. Default: ./outputs')
    parser.add_argument('--run-name', default=None,
                        help='Name of the run archive <output-dir>/<run-name>.zip. Default: a timestamp')
    parser.add_argument('--input-dir', default=None,
                        help="Directory in which relative input file names are looked up. Default: ./inputs if it "
                             "exists, else the initial POSCAR's directory")
    parser.add_argument('--continuation', action='store_true',
                        help=f'Resume the archive <output-dir>/<run-name>.zip at its last checkpoint (pass the same '
                             f'--run-name and options as the original run) and run --max-neb-steps more {steps}')
    parser.add_argument('--checkpoint-interval', type=int, default=1,
                        help=f'Write the archive every N {steps}')
    numerics.add_arguments(parser)


# Options copied unchanged from argparse into the common system parameters
_COMMON_PARAMS = ('output_dir', 'run_name', 'input_dir', 'n_images', 'interpolation_method', 'max_neb_steps',
                  'k_parallel', 'k_perpendicular', 'neb_convergence_threshold', 'ci_convergence_threshold',
                  'translation_method', 'step_size', 'execution_mode', 'mpi_command', 'vasp_command',
                  'eam_potential_file', 'kim_model', 'continuation', 'checkpoint_interval', 'seed')


def resolve_input_file(parser: argparse.ArgumentParser, filename: str) -> str:
    """Locate a POSCAR: an absolute path as given, else <input dir>/<filename>, else (with a warning) the current
    directory."""
    if os.path.isabs(filename):
        return filename
    candidate = input_path(filename)
    if os.path.exists(candidate):
        return candidate
    if not os.path.exists(filename):
        parser.error(f"File not found in {input_path()} or the current directory: {filename}")
    logger.warning(f"{filename} found in the current directory, not in {input_path()}: consider moving it there")
    return os.path.abspath(filename)


def start_run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple:
    """Set the numerics, open the run archive, locate the two POSCARs (kept in the archive as read) and collect
    the common options. Returns (initial_poscar, final_poscar, system_params)."""
    numerics.configure_from_args(args, announce=False)
    if args.input_dir is None:
        args.input_dir = 'inputs' if os.path.isdir('inputs') else os.path.dirname(os.path.abspath(args.initial_poscar))
    output_manager.start(args.output_dir, args.run_name, args.input_dir, resume=args.continuation)
    initial_poscar = resolve_input_file(parser, args.initial_poscar)
    final_poscar = resolve_input_file(parser, args.final_poscar)
    for name, path in (('POSCAR_initial', initial_poscar), ('POSCAR_final', final_poscar)):
        with open(path) as f:
            archive()[name] = f.read()
    params = {k: getattr(args, k) for k in _COMMON_PARAMS}
    params['numerical_fixes'] = sorted(numerics.active())
    return initial_poscar, final_poscar, params


def parse_arguments(argv=None) -> tuple:
    """Parse the command line (argv: sys.argv[1:]) and start the run. Returns (initial_poscar, final_poscar,
    system_params)."""
    parser = argparse.ArgumentParser(description='Pure NEB Method (No GP Models)',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    common_options(parser, 'NEB steps')
    parser.add_argument('--ci-activation-threshold', type=float, default=0.0,
                        help='Force threshold to activate climbing image (0 = disabled)')
    parser.add_argument('--parallel-eam', action='store_true',
                        help='Evaluate the images of a step in threads (--eam-n-workers), each with its own calculator')
    parser.add_argument('--eam-n-workers', type=int, default=None,
                        help='Threads with --parallel-eam. Default: number of CPU cores, at most 8')
    parser.add_argument('--keep-only-latest-path', action='store_true',
                        help='Keep only the latest NEB path in neb_runs folder, removing all previous paths')
    parser.add_argument('--seed', type=int, default=None,
                        help="Random seed for numpy (default: unseeded, as before): set it to make runs with "
                             "'idpp' or --execution-mode mock reproducible")
    args = parser.parse_args(argv)
    initial_poscar, final_poscar, system_params = start_run(parser, args)
    system_params.update({k: getattr(args, k) for k in ('ci_activation_threshold', 'parallel_eam', 'eam_n_workers',
                                                         'keep_only_latest_path')})
    return initial_poscar, final_poscar, system_params


def header(p: dict) -> str:
    """The run's one-line description for the console."""
    model = (p['eam_potential_file'] or p['kim_model']) if p['execution_mode'] == 'eam' else p['execution_mode']
    climbing = f", climbing image below {p['ci_activation_threshold']:g}" if p['ci_activation_threshold'] > 0 else ""
    return (f"pure NEB {__version__} -> {archive().path}\n{p['n_images']} images, up to {p['max_neb_steps']} steps, "
            f"springs {p['k_parallel']:g}/{p['k_perpendicular']:g} eV/Å², criteria "
            f"{p['neb_convergence_threshold']:g}/{p['ci_convergence_threshold']:g} eV/Å{climbing}, "
            f"{p['translation_method']} step {p['step_size']:g}; {model}; "
            f"{numerics.describe(frozenset(p['numerical_fixes']))}")


def verdict(v: dict) -> str:
    """The console's last line."""
    text = f"{'converged' if v['converged'] else 'not converged'} after {v['steps']} steps, {v['evaluations']} evaluations"
    if 'saddle_image' in v:
        text += (f"; saddle image {v['saddle_image']} at {v['saddle_energy']:.4f} eV, barrier {v['forward_barrier']:.4f} eV "
                 f"forward, {v['reverse_barrier']:.4f} eV reverse; max NEB force {v['final_max_force']:.4f} eV/Å")
    if v['climbing_image'] is not None:
        text += f"; climbing image {v['climbing_image']}"
    return text


if __name__ == "__main__":
    initial_poscar, final_poscar, system_params = parse_arguments()
    archive()['run'].update(version=__version__, parameters=system_params, initial_poscar=initial_poscar,
                            final_poscar=final_poscar)
    print(header(system_params))
    try:
        result = search(initial_poscar, final_poscar, system_params)
    except Exception:
        output_manager.finish('failed', error=traceback.format_exc())
        raise
    print(verdict(result))
    output_manager.finish('finished', **result)
