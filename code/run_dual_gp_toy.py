#!/usr/bin/env python
"""run_dual_gp_toy.py: TAD (GP1 thermal sampling + GP2 acceleration) on a 2-D toy potential (potentials_toy_models.py).

Parses the options, opens the run archive (output_manager; docs/OUTPUTS.pdf), runs
walker_dual_gp_toy.WalkerDualGPToy and records the verdict. The console shows the run's
header, one line per outer step and the verdict. Exit status 1 when the search has not converged.
"""

import argparse
import logging
import sys
import traceback
import numpy as np
import numerics
import output_manager
from output_manager import archive
from runner_common import __version__
from toy_model_interface import ToyModelInterface
from walker_dual_gp_toy import WalkerDualGPToy, COLUMNS

logger = logging.getLogger(__name__)
POTENTIALS = ['Muller-Brown', 'Leps', 'Leps-HO', 'Karplus', 'Wolfe-Quapp', 'three_hole_pot', 'V1', 'V2', 'V3', 'V4',
              'V5', 'V7', 'V8']
# opt-in corrections (numerics.OPT_IN) that this runner switches on
TOY_FIXES = ('toy-thermal-start', 'translation-memory-reset', 'toy-saddle-index')


def parse_arguments():
    parser = argparse.ArgumentParser(description='Run dual GP dimer method on toy model potentials')
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    parser.add_argument('--potential', type=str, default='Muller-Brown', choices=POTENTIALS, help='Toy potential to use')
    parser.add_argument('--initial-x', type=float, default=-0.5, help='Initial X coordinate')
    parser.add_argument('--initial-y', type=float, default=0.5, help='Initial Y coordinate')
    parser.add_argument('--equilibrium-x', type=float, default=None,
                        help='Equilibrium X coordinate for thermal noise calculation (default: use initial position)')
    parser.add_argument('--equilibrium-y', type=float, default=None,
                        help='Equilibrium Y coordinate for thermal noise calculation (default: use initial position)')
    parser.add_argument('--temperature', type=float, default=300.0, help='Temperature for thermal sampling (K)')
    parser.add_argument('--mass', type=float, default=1.0,
                        help='Mass m of the thermal displacements: variance k_B T / m per coordinate (no unit conversion)')
    parser.add_argument('--num-snapshots', type=int, default=10, help='Number of thermal snapshots for GP1')
    parser.add_argument('--max-steps', type=int, default=100, help='Maximum number of dimer steps')
    parser.add_argument('--rotation-method', type=str, default='lbfgsext', choices=['lbfgsext', 'lbfgs', 'cg', 'mn'],
                        help="Dimer rotation method. Only 'lbfgsext' is implemented; 'mn', 'cg' "
                             "and 'lbfgs' all do one simple fixed-step (0.1) rotation per dimer step")
    parser.add_argument('--translation-method', type=str, default='lbfgs', choices=['lbfgs', 'cg', 'newton', 'qmvv'],
                        help="Dimer translation method. Only 'lbfgs' is implemented; 'newton', 'cg' "
                             "and 'qmvv' all take one fixed 0.1 Å step along the curvature-modified force")
    parser.add_argument('--dimer-sep', type=float, default=0.01, help='Dimer separation distance')
    parser.add_argument('--convergence', type=float, default=0.01, help='Force convergence threshold (eV/Å)')
    parser.add_argument('--step-size', type=float, default=0.02,
                        help='Step along the dimer where the curvature is positive (lbfgs translation)')
    parser.add_argument('--max-step-size', type=float, default=0.05,
                        help='Longest step where the curvature is negative (lbfgs translation); also caps each outer step (T4)')
    parser.add_argument('--max-inner-iterations', type=int, default=50, help='Maximum inner iterations on GP surface')
    parser.add_argument('--divisor-T-dimer-gp', type=float, default=10.0,
                        help='Divisor for dynamic GP convergence threshold')
    parser.add_argument('--gpu', action='store_true', help='Run the GP models on the GPU (CUDA) when torch finds one')
    parser.add_argument('--no-gpu-fallback', action='store_true', help='Fail if GPU is requested but unavailable')
    parser.add_argument('--output-dir', type=str, default=None, help='Base directory for outputs')
    parser.add_argument('--run-name', type=str, default=None, help='Name for this run')
    numerics.add_arguments(parser, on=TOY_FIXES)
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for numpy and torch (default: unseeded, as before): set it to make '
                             'a run reproducible')
    args = parser.parse_args()
    if (args.equilibrium_x is None) != (args.equilibrium_y is None):
        parser.error('give both --equilibrium-x and --equilibrium-y, or neither')
    args.fix += [name for name in TOY_FIXES if not {'all', name} & set(args.legacy + args.fix)]
    numerics.configure_from_args(args, announce=False)
    return args


def check_gpu(args) -> None:
    """--gpu without CUDA: fall back to the CPU, or stop with --no-gpu-fallback."""
    import torch
    if args.gpu and not torch.cuda.is_available():
        if args.no_gpu_fallback:
            raise RuntimeError("--gpu: CUDA is not available to torch (--no-gpu-fallback given)")
        logger.warning("GPU requested but CUDA is not available: the GP models run on the CPU")


def header(args) -> str:
    """The run's description for the console, with the columns of the per-step lines."""
    return (f"dual GP toy {__version__} -> {archive().path}\n{args.potential} from ({args.initial_x:g}, "
            f"{args.initial_y:g}); T = {args.temperature:g} K, {args.num_snapshots} snapshots per evaluation, mass "
            f"{args.mass:g}; up to {args.max_steps} outer steps, convergence {args.convergence:g} eV/Å, dimer "
            f"separation {args.dimer_sep:g}, steps {args.step_size:g}/{args.max_step_size:g}; {numerics.describe()}\n"
            + COLUMNS)


def verdict(v: dict) -> str:
    """The console's last line."""
    curvature = '---' if v['final_curvature'] is None else f"{v['final_curvature']:.3f}"
    return (f"{'converged' if v['converged'] else 'not converged'} after {v['steps']} outer steps, "
            f"{v['gp1_evaluations']} thermal evaluations ({v['thermal_evaluations']} snapshots), {v['evaluations']} "
            f"direct and {v['gp2_evaluations']} on GP2; end ({v['final_position'][0]:.4f}, {v['final_position'][1]:.4f}), "
            f"energy {v['final_energy']:.6f} eV, force {v['final_force']:.6f} eV/Å, curvature {curvature}")


def main():
    args = parse_arguments()
    output_manager.start(args.output_dir, args.run_name or f"dual_gp_toy_{args.potential}")
    if args.seed is not None:   # the start direction and the thermal snapshots draw from numpy, GP training from torch
        import torch
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    check_gpu(args)
    initial_position = np.array([args.initial_x, args.initial_y])
    equilibrium = None if args.equilibrium_x is None else np.array([args.equilibrium_x, args.equilibrium_y])
    local_pes = ToyModelInterface(args.potential, initial_position)
    archive()['run'].update(version=__version__, parameters=vars(args),
                            potential=dict(name=args.potential, **vars(local_pes.pes)))
    print(header(args))
    walker = WalkerDualGPToy(initial_position=initial_position, local_pes=local_pes, equilibrium_position=equilibrium,
                             temperature=args.temperature, mass=args.mass, num_snapshots=args.num_snapshots,
                             max_dimer_steps=args.max_steps, rotation=args.rotation_method,
                             translation=args.translation_method, dimer_sep=args.dimer_sep,
                             dimer_stopping_criteria=args.convergence, step_size=args.step_size,
                             max_step_size=args.max_step_size, max_inner_iterations=args.max_inner_iterations,
                             divisor_T_dimer_gp=args.divisor_T_dimer_gp, use_gpu=args.gpu)
    archive()['run']['thermal'] = dict(noise=walker.thermal_noise, **walker.thermal_info)   # GP1's noise estimate
    try:
        result = walker.run_dimer()
    except Exception:
        output_manager.finish('failed', error=traceback.format_exc())
        raise
    print(verdict(result))
    output_manager.finish('finished', **result)
    return 0 if result['converged'] else 1


if __name__ == "__main__":
    sys.exit(main())
