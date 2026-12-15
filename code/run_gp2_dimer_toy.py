#!/usr/bin/env python
"""run_gp2_dimer_toy.py: the GP2-accelerated dimer method on a 2-D toy potential (potentials_toy_models.py).

Parses the options, opens the run archive (output_manager; docs/OUTPUTS.pdf), runs
walker_gp2_dimer_toy.WalkerGP2DimerToy and records the verdict. The console shows the run's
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
from walker_gp2_dimer_toy import WalkerGP2DimerToy, COLUMNS

logger = logging.getLogger(__name__)
POTENTIALS = ['Muller-Brown', 'Leps', 'Leps-HO', 'Karplus', 'Wolfe-Quapp', 'three_hole_pot', 'V1', 'V2', 'V3', 'V4',
              'V5', 'V7', 'V8']
# opt-in corrections (numerics.OPT_IN) that this runner switches on
TOY_FIXES = ('toy-force-norm', 'translation-memory-reset', 'toy-saddle-index')


def parse_arguments():
    parser = argparse.ArgumentParser(description='Run GP2-accelerated dimer method on toy model potentials')
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    parser.add_argument('--potential', type=str, default='Muller-Brown', choices=POTENTIALS, help='Toy potential to use')
    parser.add_argument('--initial-x', type=float, default=-0.5, help='Initial X coordinate')
    parser.add_argument('--initial-y', type=float, default=0.5, help='Initial Y coordinate')
    parser.add_argument('--max-steps', type=int, default=100, help='Maximum number of dimer steps')
    parser.add_argument('--rotation-method', type=str, default='lbfgsext', choices=['lbfgsext', 'lbfgs', 'cg', 'mn'],
                        help="Dimer rotation method. Only 'lbfgsext' is implemented; 'mn', 'cg' "
                             "and 'lbfgs' all do one simple fixed-step (0.1) rotation per dimer step")
    parser.add_argument('--translation-method', type=str, default='lbfgs', choices=['lbfgs', 'cg', 'newton', 'qmvv'],
                        help="Dimer translation method. Only 'lbfgs' is implemented; 'newton', 'cg' "
                             "and 'qmvv' all take one fixed 0.1 Å step along the curvature-modified force")
    parser.add_argument('--dimer-sep', type=float, default=0.01, help='Dimer separation distance')
    parser.add_argument('--convergence', type=float, default=0.01,
                        help='Force convergence threshold (norm of the force, eV/Å; its largest component with '
                             '--legacy toy-force-norm)')
    parser.add_argument('--step-size', type=float, default=0.05,
                        help='0.1 x this is the step along the dimer where the curvature is positive (lbfgs translation)')
    parser.add_argument('--max-step-size', type=float, default=0.1, help='Longest dimer step on the GP2 surface')
    parser.add_argument('--model-type', type=str, default='MultitaskGPModel_rbf_atomic',
                        choices=['MultitaskGPModel_rbf_atomic', 'MultitaskGPModel'],
                        help="GP model type. Only the default is repaired; with 'MultitaskGPModel' "
                             "(a Cartesian RBF GP) the walker stays at a relaxed start")
    parser.add_argument('--gpu', action='store_true', help='Run GP2 on the GPU (CUDA) when torch finds one')
    parser.add_argument('--no-gpu-fallback', action='store_true', help='Fail if GPU is requested but unavailable')
    parser.add_argument('--output-dir', type=str, default=None, help='Base directory for outputs')
    parser.add_argument('--run-name', type=str, default=None, help='Name for this run')
    numerics.add_arguments(parser, on=TOY_FIXES)
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for numpy and torch (default: unseeded, as before): set it to make '
                             'a run reproducible')
    args = parser.parse_args()
    args.fix += [name for name in TOY_FIXES if not {'all', name} & set(args.legacy + args.fix)]
    numerics.configure_from_args(args, announce=False)
    return args


def check_gpu(args) -> None:
    """--gpu without CUDA: fall back to the CPU, or stop with --no-gpu-fallback."""
    import torch
    if args.gpu and not torch.cuda.is_available():
        if args.no_gpu_fallback:
            raise RuntimeError("--gpu: CUDA is not available to torch (--no-gpu-fallback given)")
        logger.warning("GPU requested but CUDA is not available: GP2 runs on the CPU")


def header(args) -> str:
    """The run's description for the console, with the columns of the per-step lines."""
    return (f"GP2 dimer toy {__version__} -> {archive().path}\n{args.potential} from ({args.initial_x:g}, "
            f"{args.initial_y:g}); up to {args.max_steps} outer steps, convergence {args.convergence:g} eV/Å, dimer "
            f"separation {args.dimer_sep:g}, steps {args.step_size:g}/{args.max_step_size:g}, {args.model_type}; "
            f"{numerics.describe()}\n" + COLUMNS)


def verdict(v: dict) -> str:
    """The console's last line."""
    curvature = '---' if v['final_curvature'] is None else f"{v['final_curvature']:.3f}"
    return (f"{'converged' if v['converged'] else 'not converged'} after {v['steps']} outer steps, {v['evaluations']} "
            f"evaluations and {v['gp2_evaluations']} on GP2; end ({v['final_position'][0]:.4f}, "
            f"{v['final_position'][1]:.4f}), energy {v['final_energy']:.6f} eV, force {v['final_force']:.6f} eV/Å, "
            f"curvature {curvature}")


def main():
    args = parse_arguments()
    output_manager.start(args.output_dir, args.run_name or f"gp2_toy_{args.potential}")
    if args.seed is not None:   # GP2 training draws from torch, a start direction at a stationary point from numpy
        import torch
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    check_gpu(args)
    initial_position = np.array([args.initial_x, args.initial_y])
    local_pes = ToyModelInterface(args.potential, initial_position)
    archive()['run'].update(version=__version__, parameters=vars(args),
                            potential=dict(name=args.potential, **vars(local_pes.pes)))
    print(header(args))
    walker = WalkerGP2DimerToy(initial_position=initial_position, local_pes=local_pes, max_dimer_steps=args.max_steps,
                               rotation=args.rotation_method, translation=args.translation_method,
                               dimer_sep=args.dimer_sep, dimer_stopping_criteria=args.convergence,
                               step_size=args.step_size, max_step_size=args.max_step_size,
                               model_type=args.model_type, use_gpu=args.gpu)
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
