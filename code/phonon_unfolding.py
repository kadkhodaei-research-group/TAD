"""Read phonopy force constants for a supercell used as its own unit cell.

Only read_phonopy() is used by the TAD pipeline (walker_tad.py).
The phonon-unfolding tool that used to live here is kept in archive/phonon_unfolding_legacy.py.
"""
import numpy as np
from numpy.linalg import inv
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.file_IO import parse_FORCE_CONSTANTS
from phonopy.interface.vasp import read_vasp


def read_phonopy(sposcar='SPOSCAR', sc_mat=np.eye(3), force_constants='FORCE_CONSTANTS'):
    """Read phonopy data with proper primitive cell setup"""
    atoms = read_vasp(sposcar)
    primitive_matrix = inv(sc_mat)
    
    bulk = PhonopyAtoms(
        symbols=atoms.get_chemical_symbols(),
        scaled_positions=atoms.get_scaled_positions(),
        cell=atoms.get_cell())

    phonon = Phonopy(
        bulk,
        supercell_matrix=np.eye(3),
        primitive_matrix=primitive_matrix)
    
    fc = parse_FORCE_CONSTANTS(force_constants)
    phonon.force_constants = fc
    
    return phonon

