#!/usr/bin/env python3
"""TDEP force constants to phonopy's format.

parse_tdep_forceconstant reads a TDEP second-order file (infile.forceconstant) with its unit cell and
supercell (files, or ASE Atoms) into the array phonopy uses; run_stdep.py converts its final force
constants with it, and tests and analyses parse TDEP files through it.

As a script, in a directory holding infile.forceconstant, infile.ucposcar and infile.ssposcar:
    python convert_tdep_fc_to_phonopy.py [--legacy NAME ...] [--fix NAME ...]
writes FORCE_CONSTANTS (phonopy's format), phonopy_force_constants.npy (the array) and .txt (a sample)
and force_constants_summary.txt; it prints the numerics in force and nothing else, and stops with
status 1 when an input file is missing.
"""
import argparse
import contextlib
import io
import os
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read
from phonopy.file_IO import write_FORCE_CONSTANTS
from vibes.phonopy.utils import remap_force_constants

import numerics


def _cell(cell, default):
    """ASE Atoms of a cell given as Atoms or as a POSCAR path (default when None)."""
    if isinstance(cell, Atoms):
        return cell
    cell = cell or default
    if not os.path.exists(cell):
        raise RuntimeError(f"cell file not found: {cell}")
    return read(cell, format="vasp")


def parse_tdep_forceconstant(fc_file="infile.forceconstant", primitive=None, supercell=None, two_dim=True,
                             symmetrize=False, reduce_fc=True, eps=1e-13, tol=1e-5):
    """The force constants of a TDEP second-order file for phonopy: (n_uc, n_sc, 3, 3) with reduce_fc, else
    remapped to the supercell by vibes (n_sc, n_sc, 3, 3), flattened to (3 n_sc, 3 n_sc) with two_dim.
    primitive and supercell are Atoms or POSCAR paths (infile.ucposcar, infile.ssposcar by default); every
    block is placed on the supercell atom at its lattice vector (F1, tdep-fc-matching: in wrapped fractional
    coordinates, for any cell shape; legacy: the absolute Cartesian difference, exact for cubic cells only)."""
    uc, sc = _cell(primitive, "infile.ucposcar"), _cell(supercell, "infile.ssposcar")
    uc.wrap(eps=tol)
    sc.wrap(eps=tol)
    n_uc, n_sc = len(uc), len(sc)
    force_constants = np.zeros((n_uc, n_sc, 3, 3))
    match_fractional = numerics.enabled('tdep-fc-matching')
    sc_cell = sc.get_cell(complete=True)
    with open(fc_file) as fo:
        n_atoms = int(next(fo).split()[0])
        next(fo)   # the cutoff
        assert n_atoms == n_uc, f"Mismatch: n_atoms {n_atoms} vs n_uc {n_uc}"
        for i1 in range(n_atoms):
            n_neighbors = int(next(fo).split()[0])
            for _ in range(n_neighbors):
                i2 = int(next(fo).split()[0]) - 1
                lp = np.array(next(fo).split(), dtype=float)
                phi = np.array([next(fo).split() for _ in range(3)], dtype=float)
                r_target = uc.positions[i2] + np.dot(lp, uc.cell[:])
                if match_fractional:
                    # F1 (docs/NUMERICAL_NOTES.pdf): signed fractional difference, wrapped
                    # to the nearest lattice vector, so any cell shape matches
                    d_frac = np.linalg.solve(sc_cell.T, (r_target - sc.positions).T).T
                    d_frac -= np.round(d_frac)
                    for ii in np.flatnonzero(np.sum(np.abs(d_frac), axis=1) < tol):
                        force_constants[i1, ii, :, :] += phi
                    continue
                for ii, r1 in enumerate(sc.positions):
                    r_diff = np.abs(r_target - r1)
                    sc_temp = sc.get_cell(complete=True)
                    r_diff = np.linalg.solve(sc_temp.T, r_diff.T).T % 1.0
                    r_diff -= np.floor(r_diff + eps)
                    if np.sum(r_diff) < tol:
                        force_constants[i1, ii, :, :] += phi
    if not reduce_fc or two_dim:
        with contextlib.redirect_stdout(io.StringIO()):   # vibes prints its timer
            force_constants = remap_force_constants(force_constants, uc, sc, symmetrize=symmetrize)
    if two_dim:
        return force_constants.swapaxes(2, 1).reshape(2 * (3 * n_sc,))
    return force_constants


def save_force_constants(fc_array, filename, description=""):
    """The array as filename.npy and, as filename.txt, a readable sample (the first pairs)."""
    np.save(filename + ".npy", fc_array)
    with open(filename + ".txt", 'w') as f:
        f.write("# Force Constants\n")
        if description:
            f.write(f"# {description}\n")
        f.write(f"# Shape: {fc_array.shape}\n")
        f.write("# Format: fc[i_atom_prim, j_atom_supercell, alpha, beta]\n")
        f.write("#\n")
        n_prim, n_super, _, _ = fc_array.shape
        max_pairs = min(5, n_prim)
        f.write(f"# Showing first {max_pairs} atom pairs (out of {n_prim}x{n_super} total)\n\n")
        for i in range(max_pairs):
            for j in range(min(3, n_super)):
                f.write(f"\n# Atom pair: ({i}, {j})\n")
                for alpha in range(3):
                    for beta in range(3):
                        f.write(f"fc[{i},{j},{alpha},{beta}] = {fc_array[i,j,alpha,beta]:16.10f}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert TDEP force constants (infile.forceconstant, infile.ucposcar, "
                    "infile.ssposcar in the current directory) to phonopy format.")
    numerics.add_arguments(parser)
    numerics.configure_from_args(parser.parse_args(argv))
    missing = [name for name in ("infile.forceconstant", "infile.ucposcar", "infile.ssposcar") if not Path(name).exists()]
    if missing:
        print(f"Error: required file(s) not found: {', '.join(missing)}", file=sys.stderr)
        return 1
    fc_phonopy = parse_tdep_forceconstant(fc_file="infile.forceconstant", primitive=os.path.abspath("infile.ucposcar"),
                                          supercell=os.path.abspath("infile.ssposcar"), two_dim=False, reduce_fc=False)
    save_force_constants(fc_phonopy, "phonopy_force_constants", description="Force constants parsed from TDEP format")
    write_FORCE_CONSTANTS(fc_phonopy, filename="FORCE_CONSTANTS")
    prim_ase = read("infile.ucposcar", format="vasp")
    with open("force_constants_summary.txt", 'w') as f:
        f.write("Force Constants Conversion Summary\n")
        f.write("==================================\n\n")
        f.write(f"Primitive cell atoms: {len(prim_ase)}\n")
        f.write(f"Primitive cell composition: {prim_ase.get_chemical_formula()}\n")
        f.write(f"Force constants shape: {fc_phonopy.shape}\n")
        f.write(f"Supercell atoms: {fc_phonopy.shape[1]}\n\n")
        f.write("Files created:\n")
        f.write("- phonopy_force_constants.npy: Binary format for Python/NumPy\n")
        f.write("- phonopy_force_constants.txt: Human-readable format (sample)\n")
        f.write("- FORCE_CONSTANTS: Phonopy standard format\n")
        f.write("- force_constants_summary.txt: This summary file\n\n")
        f.write("To load force constants in Python:\n")
        f.write(">>> import numpy as np\n")
        f.write(">>> fc = np.load('phonopy_force_constants.npy')\n\n")
        f.write("To use with Phonopy:\n")
        f.write(">>> from phonopy import Phonopy\n")
        f.write(">>> from phonopy.file_IO import parse_FORCE_CONSTANTS\n")
        f.write(">>> force_constants = parse_FORCE_CONSTANTS('FORCE_CONSTANTS')\n")


if __name__ == "__main__":
    sys.exit(main())
