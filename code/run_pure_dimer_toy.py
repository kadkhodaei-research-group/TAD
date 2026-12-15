#!/usr/bin/env python
"""run_pure_dimer_toy.py: the pure dimer method on a 2-D toy potential (potentials_toy_models.py).

Parses the options, opens the run archive (output_manager; docs/OUTPUTS.pdf), runs
walker_pure_dimer_toy.WalkerPureDimerToy and records the verdict. The console shows the run's
header, one line per step and the verdict. Exit status 1 when the search has not converged.
"""

import argparse
import sys
import traceback
import numpy as np
import numerics
import output_manager
from output_manager import archive
from runner_common import __version__
from toy_model_interface import ToyModelInterface
from walker_pure_dimer_toy import WalkerPureDimerToy, COLUMNS

POTENTIALS = ['Muller-Brown', 'Leps', 'Leps-HO', 'Karplus', 'Wolfe-Quapp', 'three_hole_pot', 'V1', 'V2', 'V3', 'V4',
              'V5', 'V7', 'V8']
# opt-in corrections (numerics.OPT_IN) that this runner switches on
TOY_FIXES = ('toy-saddle-index',)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Run pure dimer method on toy model potentials. With the defaults (Muller-Brown from '
                    '(-0.5, 0.5)) the run does not converge: where the curvature is negative, the L-BFGS '
                    'translation starts from a step of 0.01 Å²/eV times the force, longer than --max-step-size '
                    'for the forces of Muller-Brown (tens to hundreds of eV/Å); the step is cut to that length, '
                    'which restarts the L-BFGS memory, and the walk ends alternating between two points '
                    '--max-step-size apart on either side of a saddle. The validated setup is V8 from its minimum: '
                    '--potential V8 --initial-x 0.5 --initial-y 0.5 '
                    '(docs/NUMERICAL_NOTES.pdf, "2-D toy walkers: the setup that works").')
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
    parser.add_argument('--convergence', type=float, default=0.01, help='Force convergence threshold')
    parser.add_argument('--step-size', type=float, default=0.05,
                        help='Step along the dimer where the curvature is positive (lbfgs translation)')
    parser.add_argument('--max-step-size', type=float, default=0.1,
                        help='Longest step where the curvature is negative (lbfgs translation)')
    parser.add_argument('--output-dir', type=str, default=None, help='Base directory for outputs')
    parser.add_argument('--run-name', type=str, default=None, help='Name for this run')
    numerics.add_arguments(parser, on=TOY_FIXES)
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for numpy (default: unseeded, as before): the dimer starts in a '
                             'random direction; set it to make a run reproducible')
    args = parser.parse_args()
    args.fix += [name for name in TOY_FIXES if not {'all', name} & set(args.legacy + args.fix)]
    numerics.configure_from_args(args, announce=False)
    return args


def header(args) -> str:
    """The run's description for the console, with the columns of the per-step lines."""
    return (f"pure dimer toy {__version__} -> {archive().path}\n{args.potential} from ({args.initial_x:g}, "
            f"{args.initial_y:g}); up to {args.max_steps} steps, convergence {args.convergence:g} eV/Å, dimer "
            f"separation {args.dimer_sep:g}, steps {args.step_size:g}/{args.max_step_size:g}; {numerics.describe()}\n"
            + COLUMNS)


def verdict(v: dict) -> str:
    """The console's last line."""
    curvature = '---' if v['final_curvature'] is None else f"{v['final_curvature']:.3f}"
    return (f"{'converged' if v['converged'] else 'not converged'} after {v['steps']} steps, {v['evaluations']} "
            f"evaluations; end ({v['final_position'][0]:.4f}, {v['final_position'][1]:.4f}), energy "
            f"{v['final_energy']:.6f} eV, force {v['final_force']:.6f} eV/Å, curvature {curvature}")


def main():
    args = parse_arguments()
    output_manager.start(args.output_dir, args.run_name or f"toy_{args.potential}")
    if args.seed is not None:
        np.random.seed(args.seed)
    initial_position = np.array([args.initial_x, args.initial_y])
    local_pes = ToyModelInterface(args.potential, initial_position)
    archive()['run'].update(version=__version__, parameters=vars(args),
                            potential=dict(name=args.potential, **vars(local_pes.pes)))
    print(header(args))
    walker = WalkerPureDimerToy(initial_position=initial_position, local_pes=local_pes, max_dimer_steps=args.max_steps,
                                rotation=args.rotation_method, translation=args.translation_method,
                                dimer_sep=args.dimer_sep, dimer_stopping_criteria=args.convergence,
                                step_size=args.step_size, max_step_size=args.max_step_size)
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
