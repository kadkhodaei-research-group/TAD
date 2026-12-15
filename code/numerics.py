"""Numerical corrections: one registry, on by default, switchable back to legacy.

Version 2.0 corrects a list of defects that the original code had (see
docs/NUMERICAL_NOTES.pdf for each one, with the evidence). Every correction is
ON by default, except the few in OPT_IN (validated in isolation but harmful in
the full search, or acting in one runner only; they need --fix, but run_tad.py
switches on its TAD_FIXES, and the three toy runners their TOY_FIXES).
Each command-line script accepts

    --legacy all            the historical behaviour of version 1.x, bit for bit
    --legacy NAME [NAME..]  switch off only the named corrections
    --fix NAME [NAME..]     switch named corrections on (after --legacy, or an OPT_IN one)

Library code asks ``numerics.enabled(NAME)``; the runner configures the active
set once at start-up with ``configure_from_args``. The active set is written to
run_metadata.json (run_tad.py) so a result always says how it was computed.
"""
from __future__ import annotations

import argparse
from typing import Dict, FrozenSet, Iterable, Tuple

# name: (ID in docs/NUMERICAL_NOTES.pdf, one-line description)
CORRECTIONS: Dict[str, Tuple[str, str]] = {
    # --- main pipeline (run_tad.py; several also act in the secondary runners) ---
    'double-step': ('S1', 'apply the dimer translation step once, not twice'),
    'gp2-energy': ('S2', 'train GP2 on E_all instead of E_all + e_thermal_all (which double-counts)'),
    'noise-variance': ('S3', 'square the GP1 thermal noise (a standard deviation) before using it as a variance'),
    'rotation-centre': ('S5', 'use the force at the dimer centre in the initial-rotation convergence test'),
    'trust-region-flags': ('S6', 'pass the --trust-region-* / --enable-trust-region values on fresh runs too'),
    'no-placeholder': ('S7', 'on a GP1 failure use the plain snapshot average (or stop) instead of an energy-0 / zero-force placeholder'),
    'no-fabricated-data': ('S7', 'stop instead of returning random or constant energies/forces when a calculator fails'),
    'prefer-potential-file': ('S8', 'with --eam-potential-file, use the file even where an executor would pick the default KIM model'),
    'continuation-resume': ('C1', 'on --continuation continue the step count, skip the start-up evaluation and rotations, append to std.out'),
    'continuation-reference': ('C2', 'on --continuation give GP1 the restored energy reference'),
    'vineyard-masses': ('V1', 'use each moving atom\'s own mass in the Vineyard prefactor'),
    'vineyard-mode-check': ('V2', 'report a Vineyard frequency only when the minimum has exactly one more real mode than the saddle'),
    'vineyard-force-hessian': ('V3', 'Vineyard Hessians from the GP2 forces (not second differences of the GP2 energy), at the GP2 minimum next to the start'),
    'heteroscedastic-prior': ('H1', 'register the heteroscedastic noise prior on the constrained noise so GP1 trains'),
    'derivative-training': ('D1', 'train the derivative GP model for all epochs, not one Adam step'),
    'derivative-force-sign': ('D2', 'negate the derivative GP outputs so they are forces, not gradients'),
    'inittrans-sign': ('I1', '--inittrans-nogp steps along the dimer modified force from the true centre force'),
    'rotation-angle-scale': ('R1', 'scale the walker rotational force like Dimer.force_rot (2/dimer_sep) in the rotation-angle tests'),
    'restart-orientation': ('R3', 'a walk restarted from the initial position restores the orientation of the initial rotations too; the orientation at the end of a walk has an arbitrary sign near a saddle, and the convex-region step along +orient then walks away from the trail (bcc Mo 200 K, cubic ZrO2 2600 K)'),
    'trust-region-restart': ('TR1', 'a walk restarted from the initial position starts with the initial trust-region radius; the radius at the end of a walk, halved at every step where the GP2 force changed by more than half of itself and clipped at 0.01 A near the frontier, throttled the next walk to 0.01 A steps at the minimum, where the GP2 force is noise, until the oscillation detector ended it (bcc Mo 300 K: 22 outer steps without leaving the start)'),
    'rotation-repeat': ('R2', 'the initial rotations stop when the GP2 rotation returns an orientation whose image 1 is already observed, instead of evaluating that point again (4 duplicate accurate evaluations per run in bcc Zr and ZrO2)'),
    'distance-check': ('A1', 'keep the inter-atomic distance stop active when every atom is moving'),
    'convex-step': ('X1', 'in convex regions step uphill along the dimer (against the force), not always along +orient'),
    'thermal-energy-noise': ('N2', 'GP1 energy noise from the potential-energy scatter of the thermal snapshots (harmonic), not kT*sqrt(Cv)'),
    'exact-constants': ('K1', 'use the CODATA constants of constants.py for k_B, Bohr and the velocity unit in GP1 and TRGP1 (K1, K2)'),
    'raw-energies': ('P2', 'energies and forces as the potential gives them (legacy: the structure passed through a POSCAR file, every EAM energy shifted by -1750 eV to a VASP-like scale, the secondary runners reading 8 decimals of the energy and 6 of the forces back from an OUTCAR, with --parallel-eam forces beyond 100 eV/A clipped to 10 and 1e-6 eV/A noise on forces without common snapshots)'),
    'reuse-calculation': ('P3', 'take energy and forces of one position from one calculator run (GP2-dimer, pure-dimer, NEB walkers)'),
    'antithetic-snapshots': ('TS1', 'draw the thermal snapshots in mirror pairs (u, -u) so the first-order sampling noise cancels'),
    'common-snapshots': ('TS2', 'use the same thermal displacements at every position of a run (a smooth, deterministic thermal surface)'),
    'classical-snapshots': ('TS3', 'GP1 thermal amplitudes from Maxwell-Boltzmann statistics, as run_stdep.py samples (legacy: Bose-Einstein occupation with zero-point motion)'),
    'accurate-convergence': ('CV1', 'the outer loop converges on the accurate (GP1 thermal) force of the end point, not on the GP2 prediction'),
    'saddle-convergence': ('CV2', 'accept an end point only if an accurate evaluation of image 1 gives negative curvature (a saddle, not the start minimum)'),
    'oscillation-detection': ('OD1', 'an oscillation is a return to an earlier position after moving away, within one relaxation; slow progress is not'),
    'thermal-average': ('TA1', 'accurate energy and force = GP1 mean over the thermal snapshots (the thermal average), not GP1 at their centre'),
    'symmetric-cloud': ('CS1', 'the thermal snapshots are D and P D, the image of D under the jump symmetry (inversion through the midpoint of the ideal sites, or the mirror plane there) on displacement vectors and atom labels: the surface has the symmetry of the jump and the end has the energy of the start; needs a moving set closed under the symmetry (both shells)'),
    'symmetric-data': ('CS2', 'GP2 is trained on every observation and on its image under the jump symmetry (same energy, transformed forces), exact on the symmetric cloud of CS1: the surrogate knows the far side of the midpoint instead of extrapolating the harmonic prior there; needs symmetric-cloud'),
    'thermal-average-energy': ('TA2', 'accurate energy = GP1 mean over the thermal snapshots, force = GP1 at their centre (the barrier of the thermal surface with the smoother search direction)'),
    'harmonic-prior': ('G1', 'GP2 learns the difference from the harmonic surface of FORCE_CONSTANTS at the start, so directions without data keep the start curvature instead of zero'),
    'length-scale-floor': ('L1', 'the GP2 kernel length scales are bounded below by gp_base.LENGTH_SCALE_FLOOR, so GP2 cannot shrink to its prior between observations one walker step apart'),
    'vineyard-accurate-hessian': ('V4', 'Vineyard nu*: the minimum Hessian is the FORCE_CONSTANTS block, the saddle Hessian comes from central differences of the accurate thermal forces (2 x 3N evaluations), not from GP2'),
    'translation-memory-reset': ('DM1', 'empty the Dimer\'s L-BFGS translation memory at the start of every relaxation on GP2: its stored steps and force differences belong to the GP2 surface of the last relaxation (or to the discarded steps of the initial rotations), and a zero step stored there makes every later step zero'),
    # --- secondary scripts ---
    'stdep-pooling': ('ST1', 'run_stdep.py fits the force constants on the configurations of the last 3 steps together, not on the fresh step alone'),
    'stdep-mixing': ('ST2', 'run_stdep.py samples the next step from the mean of the new and the previous force constants (damped fixed-point iteration)'),
    'stdep-stable-sampling': ('ST3', 'run_stdep.py raises the modes of the sampling force constants below k_B T / (0.25 A)^2 to that floor, repeated until the truncation to the stored pairs leaves none below (canonical_configuration gives imaginary modes zero amplitude and soft ones overlapping atoms)'),
    'stdep-energy-convergence': ('ST4', 'run_stdep.py converges on the mean potential energy per atom of each step\'s own configurations (with the force-constant norm), not on anharmonic_free_energy (interface differs between TDEP versions, undefined with imaginary modes)'),
    'neb-tangent': ('N1', 'Henkelman-Jonsson improved tangent in the NEB walkers'),
    'minimizer-updates': ('M1', 'correct L-BFGS / BFGS updates in minimizer.py (gradient differences, inverse update)'),
    'gp2-dimer-curvature': ('P1', 'GP2-dimer progress table shows the curvature with the right sign'),
    'start-orientation': ('O1', '--orient-atom-direction is kept, and a start direction from the forces lies on a moving atom'),
    'sd-barrier-reference': ('SD1', 'self-diffusion barrier from absolute energies of minimum and saddle; formation energy without the EAM backend\'s shift per cell'),
    'sd-entropy': ('SD2', 'self-diffusion formation entropy from total-cell vibrational entropies'),
    'sd-jump-distance': ('SD3', 'self-diffusion jump distance from the cubic lattice parameter, not the supercell'),
    'sd-vacancy-prefactor': ('SD4', 'self-diffusion vacancy model D = f (Z/6) d^2 C_v Gamma'),
    'sd-migration-multiplicity': ('SD5', 'self-diffusion migration model counts the Z equivalent jumps'),
    'toy-gradients': ('T1', 'analytic gradients of the toy surfaces consistent with their energies'),
    'toy-noise-floor': ('T2', 'non-zero GP1 energy noise in the dual-GP toy walker'),
    'toy-descriptor': ('T3', 'GP toy walkers: fixed anchor atoms make the atomic descriptor see the 2-D position; the Cartesian toy GP starts its length scale from the data extent'),
    'toy-step-cap': ('T4', 'dual-GP toy walker: cap each outer step at --max-step-size, not at 0.1 x the force (zero at a relaxed start)'),
    'toy-thermal-start': ('T5', 'dual-GP toy walker: every accurate energy and force is the mean over the snapshot cloud from the start, as the energy reference is, not the 0 K value until GP1 is first trained'),
    'toy-force-norm': ('T6', 'GP2-dimer toy walker: the convergence tests compare the norm of the 2-D force with their thresholds, as the pure-dimer and dual-GP toys do, not its largest component'),
    'toy-saddle-index': ('T7', 'toy walkers: an end point that passes the tests on the accurate force and the curvature along the dimer is accepted only if the accurate Hessian there (central differences of the accurate force, 4 evaluations) has exactly one negative eigenvalue; the curvature along the dimer is negative at a maximum too'),
    'tdep-fc-matching': ('F1', 'match TDEP supercell atoms in fractional coordinates (any cell shape)'),
}

ALL: FrozenSet[str] = frozenset(CORRECTIONS)
# Off by default; switched on only with --fix. X1: in TAD the dimer orientation
# is the chosen search direction (towards the vacancy), and stepping along
# +orient in convex regions keeps the search on that side; the textbook rule
# picks the side from the sign of F.orient, which is noise at the start minimum
# (docs/NUMERICAL_NOTES.pdf, "Examined and not corrected").
# TA1: the thermal average is the right estimator, but its run-to-run spread is
# 3-5x larger (docs/NUMERICAL_NOTES.pdf, "GP1 over the snapshot cloud").
# G1: needed when several atoms move (docs/NUMERICAL_NOTES.pdf, "Moving neighbours").
# V4: exact nu* costs 2 x 3N accurate evaluations (docs/NUMERICAL_NOTES.pdf, "Vineyard nu* ...").
# CS1, CS2: need a jump symmetry and a moving set closed under it. run_tad.py switches G1, TA1 and CS1
# on itself (run_tad.TAD_FIXES) and derives the jump symmetry and the moving set from the cell.
# T5, T6, T7: they act in the toys, whose runners switch them on themselves (TOY_FIXES of run_dual_gp_toy.py,
# run_gp2_dimer_toy.py, run_pure_dimer_toy.py); opt-in elsewhere, so that the active set run_tad.py records
# (run.json, pinned by frozen goldens) stays as it was. DM1: on in the two GP toy runners (TOY_FIXES),
# opt-in for run_tad.py, whose default stays as it was.
OPT_IN: FrozenSet[str] = frozenset({'convex-step', 'thermal-average', 'thermal-average-energy', 'harmonic-prior', 'vineyard-accurate-hessian', 'symmetric-cloud', 'symmetric-data', 'toy-thermal-start', 'toy-force-norm', 'toy-saddle-index', 'translation-memory-reset'})
DEFAULT: FrozenSet[str] = ALL - OPT_IN
_active: FrozenSet[str] = DEFAULT


def enabled(name: str) -> bool:
    """True if correction `name` is active (unknown names are a programming error)."""
    if name not in CORRECTIONS:
        raise KeyError(f"unknown numerical correction {name!r}")
    return name in _active


def active() -> FrozenSet[str]:
    return _active


def configure(legacy: Iterable[str] = (), fix: Iterable[str] = ()) -> FrozenSet[str]:
    """Set the active corrections: the default set, minus `legacy` ('all' = every
    one), plus `fix` ('all' = every one, OPT_IN included)."""
    global _active
    legacy, fix = list(legacy or ()), list(fix or ())
    for name in legacy + fix:
        if name != 'all' and name not in CORRECTIONS:
            raise ValueError(f"unknown numerical correction {name!r}; choose from {sorted(CORRECTIONS)}")
    off = ALL if 'all' in legacy else frozenset(legacy)
    _active = (DEFAULT - off) | (ALL if 'all' in fix else frozenset(fix))
    return _active


def describe(active_set: FrozenSet[str] = None) -> str:
    """One line for the console / metadata: which corrections are active."""
    active_set = _active if active_set is None else active_set
    if active_set == DEFAULT:
        return "default numerical corrections active (--legacy all reproduces version 1.x)"
    if not active_set:
        return "legacy numerics: no corrections active (version 1.x behaviour)"
    off, extra = sorted(DEFAULT - active_set), sorted(active_set - DEFAULT)
    parts = []
    if off:
        parts.append(f"default corrections switched off: {', '.join(off)}")
    if extra:
        parts.append(f"opt-in corrections switched on: {', '.join(extra)}")
    return "; ".join(parts)


def add_arguments(parser: argparse.ArgumentParser, on: Iterable[str] = ()) -> None:
    """Add --legacy and --fix to a script's parser; on: the OPT_IN corrections the script switches on itself."""
    choices = ['all'] + list(CORRECTIONS)
    parser.add_argument('--legacy', nargs='+', action='extend', default=[], choices=choices, metavar='NAME',
                        help='Switch numerical corrections off to reproduce version 1.x results: '
                             '"all", or names from: ' + ', '.join(CORRECTIONS)
                             + '. See docs/NUMERICAL_NOTES.pdf.')
    parser.add_argument('--fix', nargs='+', action='extend', default=[], choices=choices, metavar='NAME',
                        help='Switch named corrections on: after --legacy, or the opt-in ones ('
                             + ', '.join(sorted(OPT_IN - set(on))) + '), which are off by default'
                             + (f' ({", ".join(on)} are on unless --legacy names them).' if on else '.'))


def configure_from_args(args: argparse.Namespace, announce: bool = True) -> FrozenSet[str]:
    """Configure from parsed --legacy / --fix and (optionally) print one line."""
    result = configure(getattr(args, 'legacy', ()), getattr(args, 'fix', ()))
    if announce:
        print(f"Numerics: {describe(result)}")
    return result
