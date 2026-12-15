"""Physical constants shared by the TAD modules (CODATA 2018 exact or recommended values).

Modules that still carry their own differently rounded literals keep them for
the legacy numerics (--legacy exact-constants); see docs/NUMERICAL_NOTES.pdf (K1, K2).
"""
import numpy as np

KB_EV_PER_K = 8.617333262145e-5   # Boltzmann constant, eV/K (CODATA 2018)
k_B = KB_EV_PER_K                 # historical name
plank_h = 4.135667696e-15         # Planck constant, eV*s (eV/Hz)
pi = np.pi

# Atomic units (CODATA 2018)
HARTREE_EV = 27.211386245988          # Hartree energy, eV
BOHR_ANGSTROM = 0.529177210903        # Bohr radius, Angstrom
AU_TIME_S = 2.4188843265857e-17       # atomic unit of time hbar/E_h, s
KB_HARTREE_PER_K = KB_EV_PER_K / HARTREE_EV                        # Boltzmann constant, Hartree/K
ANGSTROM_PER_PS_IN_AU = AU_TIME_S * 1e12 / BOHR_ANGSTROM          # 1 Angstrom/ps in Bohr per atomic time

# OpenKIM model used whenever no KIM model is given (Zr, Mendelev-Ackland 2007).
DEFAULT_KIM_MODEL = "EAM_Dynamo_MendelevAckland_2007_Zr__MO_537826574817_000"

# A, a mode is soft when k_B T / eigenvalue, its classical mean-square amplitude, exceeds this squared: the floor of the
# s-TDEP sampling (run_stdep.py, ST3) and the threshold of run_tad.py's snapshot count
SOFT_AMPLITUDE = 0.25
