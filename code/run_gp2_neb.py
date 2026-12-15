#!/usr/bin/env python
"""run_gp2_neb.py: command-line entry point of the nudged elastic band relaxed on the GP2 surrogate.

Parses the options, opens the run archive (output_manager; docs/OUTPUTS.pdf) and the force backend, interpolates
the start band between the two POSCARs, runs walker_gp2_neb.WalkerGP2NEB and records the verdict. The console
shows the run's header, one line per accurate evaluation of the band and the verdict. The calculator interface,
the start band, the common options and the start of the run come from run_pure_neb.py.
"""

import argparse
import traceback
import numpy as np
from pymatgen.io.vasp import Poscar
import numerics
import output_manager
from output_manager import archive
from walker_gp2_neb import WalkerGP2NEB
import run_pure_neb
from run_pure_neb import PureNEBInterface, generate_initial_path, record_saddle, common_options, start_run
from vasp_interface import VASPInterface
from runner_common import __version__


def find_nearest_neighbors_periodic(structure, center_indices, cutoff_1nn=None, cutoff_2nn=None, rcut=8.0):
    """The first and second neighbour shells of the given atoms, periodic images included: {'first_neighbors',
    'second_neighbors' (sorted, the centres excluded), 'details' per centre}. A cutoff not given is detected per
    centre from the first two jumps of more than 30 % in its sorted neighbour distances (within rcut), with 3.5
    and 5.0 Å as fallbacks."""
    all_ngh = structure.get_all_neighbors(rcut if cutoff_1nn is None or cutoff_2nn is None
                                          else max(cutoff_1nn, cutoff_2nn, 1.0))
    details = {}
    union_1nn, union_2nn = set(), set()
    for idx in center_indices:
        neigh = sorted(all_ngh[idx], key=lambda n: n.nn_distance)
        dists = np.array([n.nn_distance for n in neigh])
        c1, c2 = cutoff_1nn, cutoff_2nn
        if c1 is None or c2 is None:
            gaps = np.diff(dists[:20])
            big = np.where(gaps / dists[:19] > 0.30)[0]    # >30 % jump
            if c1 is None and len(big) >= 1:
                c1 = 0.5 * (dists[big[0]] + dists[big[0] + 1])
            if c2 is None and len(big) >= 2:
                c2 = 0.5 * (dists[big[1]] + dists[big[1] + 1])
        c1 = c1 or 3.5       # generic defaults (metals)
        c2 = c2 or 5.0
        n1 = [n.index for n in neigh if n.nn_distance <= c1]
        n2 = [n.index for n in neigh if c1 < n.nn_distance <= c2]
        details[idx] = {'1nn': n1, '2nn': n2, 'cutoffs': (c1, c2)}
        union_1nn.update(n1)
        union_2nn.update(n2)
    union_1nn.difference_update(center_indices)
    union_2nn.difference_update(center_indices, union_1nn)
    return {'first_neighbors': sorted(union_1nn), 'second_neighbors': sorted(union_2nn), 'details': details}


def resolve_moving_atoms(args, structure) -> list:
    """The atoms that may move: --moving-indices (default: all) plus the neighbour shells --include-neighbors
    asks for."""
    moving_indices = list(range(len(structure))) if args.moving_indices is None else list(args.moving_indices)
    if args.include_neighbors != 'none':
        neighbors = find_nearest_neighbors_periodic(structure, moving_indices, cutoff_1nn=args.nn_cutoff_1,
                                                    cutoff_2nn=args.nn_cutoff_2)
        for shell, key in (('1nn', 'first_neighbors'), ('2nn', 'second_neighbors')):
            if args.include_neighbors in (shell, '1nn+2nn'):
                moving_indices.extend(neighbors[key])
        moving_indices = sorted(set(moving_indices))
    return moving_indices


# The walker's settings among the options, by the walker's names
_WALKER_OPTIONS = {'k_parallel': 'k_parallel', 'k_perpendicular': 'k_perpendicular',
                   'neb_convergence_threshold': 'neb_convergence_threshold',
                   'ci_convergence_threshold': 'ci_convergence_threshold',
                   'ci_activation_threshold': 'ci_activation_threshold_gp', 'divisor_T_MEP_gp': 'divisor_T_MEP_gp',
                   'max_inner_iterations': 'max_inner_iterations', 'disp_max': 'disp_max',
                   'ratio_at_limit': 'ratio_at_limit', 'translation_method': 'translation_method',
                   'step_size': 'step_size', 'num_bigiter_init': 'num_bigiter_init',
                   'num_bigiter_hess': 'num_bigiter_hess', 'eps_hess': 'eps_hess',
                   'checkpoint_interval': 'checkpoint_interval', 'model_type': 'model_type'}


def build_walker(initial_path: np.ndarray, local_pes, p: dict) -> WalkerGP2NEB:
    """A fresh WalkerGP2NEB on the start band from the parsed options."""
    return WalkerGP2NEB(initial_path, local_pes, max_neb_steps=p['max_neb_steps'],
                        **{k: p[option] for k, option in _WALKER_OPTIONS.items()})


def restore_walker(local_pes, p: dict) -> WalkerGP2NEB:
    """--continuation: the walker at the archive's last checkpoint, on the run's start band, to run
    --max-neb-steps more outer iterations."""
    walker = build_walker(archive()['band/R'][0], local_pes, p)
    walker.restore()
    walker.max_neb_steps = walker.bigiter + p['max_neb_steps']
    return walker


def build_interface(initial_poscar: str, p: dict) -> PureNEBInterface:
    """The force backend of the images (run_pure_neb.build_interface) with the atomic structure GP2 needs: the
    moving atoms and the frozen ones within --activation-radius, tracked by VASPInterface's."""
    local_pes = run_pure_neb.build_interface(initial_poscar, p)
    interface = VASPInterface(initial_poscar, activation_radius=p['activation_radius'], moving_indices=p['moving_indices'],
                              vasp_manager=local_pes.vasp_manager, backend=local_pes.backend)
    local_pes.atomic_structure, local_pes.get_atomic_info = interface.atomic_structure, interface.get_atomic_info
    return local_pes


def search(initial_poscar: str, final_poscar: str, p: dict) -> dict:
    """Run the GP2 NEB; returns the verdict recorded in run.json."""
    if p['seed'] is not None:   # GP2 training draws from torch, 'idpp' and the mock calculator from numpy
        import torch
        np.random.seed(p['seed'])
        torch.manual_seed(p['seed'])
    structure = Poscar.from_file(initial_poscar, check_for_potcar=False).structure
    local_pes = build_interface(initial_poscar, p)
    if p['continuation']:
        walker = restore_walker(local_pes, p)
    else:
        band = generate_initial_path(initial_poscar, final_poscar, p['n_images'], p['interpolation_method'])
        walker = build_walker(band, local_pes, p)
    walker.run()
    return dict(converged=walker.converged, outer_steps=walker.bigiter, inner_steps=len(walker.gp_steps),
                evaluations=walker.obs_total, trainings=len(walker.trainings()[0]),
                climbing_image=walker.i_CI_latest + 1 if walker.CI_on else None,
                final_max_force=walker.table[-1]['maxF'], **record_saddle(walker.band[-1], structure))


def parse_arguments(argv=None) -> tuple:
    """Parse the command line (argv: sys.argv[1:]) and start the run. Returns (initial_poscar, final_poscar,
    system_params)."""
    parser = argparse.ArgumentParser(description='GP2-Accelerated NEB Method',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    common_options(parser, 'outer iterations')
    parser.add_argument('--activation-radius', type=float, default=10.0,
                        help='Activation radius (Å) for frozen atoms')
    parser.add_argument('--moving-indices', type=int, nargs='+', default=None,
                        help='Atom indices that can move. Default: all')
    parser.add_argument('--include-neighbors', choices=['none', '1nn', '2nn', '1nn+2nn'], default='none',
                        help='Include nearest neighbors in moving atoms')
    parser.add_argument('--nn-cutoff-1', type=float, default=None,
                        help='Cutoff distance for 1st nearest neighbors (Å)')
    parser.add_argument('--nn-cutoff-2', type=float, default=None,
                        help='Cutoff distance for 2nd nearest neighbors (Å)')
    parser.add_argument('--ci-activation-threshold-gp', type=float, default=0.0,
                        help='Force threshold to activate climbing image on GP (0 = disabled)')
    parser.add_argument('--divisor-T-MEP-gp', type=float, default=10.0,
                        help='Divisor for dynamic GP convergence threshold')
    parser.add_argument('--max-inner-iterations', type=int, default=10000,
                        help='Maximum iterations per relaxation phase')
    parser.add_argument('--disp-max', type=float, default=0.5,
                        help='Maximum displacement from nearest observed point (relative to path length)')
    parser.add_argument('--ratio-at-limit', type=float, default=2.0/3.0,
                        help='Limit for inter-atomic distance ratio')
    parser.add_argument('--num-bigiter-init', type=int, default=1,
                        help='Number of iterations starting from initial path')
    parser.add_argument('--num-bigiter-hess', type=int, default=0,
                        help='Number of iterations with virtual Hessian')
    parser.add_argument('--eps-hess', type=float, default=0.001, help='Epsilon for virtual Hessian')
    parser.add_argument('--model-type', choices=['MultitaskGPModel_rbf_atomic', 'GPModelWithDerivatives_rbf_atomic'],
                        default='MultitaskGPModel_rbf_atomic', help='GP model type')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for numpy and torch (default: unseeded, as before): set it to make '
                             'a run reproducible')
    args = parser.parse_args(argv)
    initial_poscar, final_poscar, system_params = start_run(parser, args)
    structure = Poscar.from_file(initial_poscar, check_for_potcar=False).structure
    system_params.update({k: getattr(args, k) for k in ('activation_radius', 'ci_activation_threshold_gp',
                                                         'divisor_T_MEP_gp', 'max_inner_iterations', 'disp_max',
                                                         'ratio_at_limit', 'num_bigiter_init', 'num_bigiter_hess',
                                                         'eps_hess', 'model_type')},
                         moving_indices=resolve_moving_atoms(args, structure))
    return initial_poscar, final_poscar, system_params


def header(p: dict) -> str:
    """The run's one-line description for the console."""
    model = (p['eam_potential_file'] or p['kim_model']) if p['execution_mode'] == 'eam' else p['execution_mode']
    climbing = (f", climbing image below {p['ci_activation_threshold_gp']:g}"
                if p['ci_activation_threshold_gp'] > 0 else "")
    return (f"GP2 NEB {__version__} -> {archive().path}\n{p['n_images']} images, {len(p['moving_indices'])} moving "
            f"atoms, up to {p['max_neb_steps']} outer iterations of at most {p['max_inner_iterations']} steps on GP2, "
            f"springs {p['k_parallel']:g}/{p['k_perpendicular']:g} eV/Å², criteria "
            f"{p['neb_convergence_threshold']:g}/{p['ci_convergence_threshold']:g} eV/Å{climbing}, "
            f"{p['translation_method']} step {p['step_size']:g}, disp-max {p['disp_max']:g}; {model}; "
            f"{numerics.describe(frozenset(p['numerical_fixes']))}")


def verdict(v: dict) -> str:
    """The console's last line."""
    text = (f"{'converged' if v['converged'] else 'not converged'} after {v['outer_steps']} outer iterations "
            f"({v['inner_steps']} steps on GP2), {v['evaluations']} evaluations; saddle image {v['saddle_image']} at "
            f"{v['saddle_energy']:.4f} eV, barrier {v['forward_barrier']:.4f} eV forward, {v['reverse_barrier']:.4f} eV "
            f"reverse; max NEB force {v['final_max_force']:.4f} eV/Å")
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
