"""GAOP2 potential through LAMMPS (charged ionic with Ewald summation) for ZrO2 and HfO2 cells.

GAOP is an ASE calculator: it writes the LAMMPS input of a structure in its own scratch directory,
runs LAMMPS (the python library when importable, else an executable) and reads energy and forces back,
transformed between the Cartesian and the LAMMPS triclinic frames. ase_calculator.load_calculator builds
it for gaop:FILE (run_tad.py, run_stdep.py and the secondary runners all evaluate through it).
"""
import os
import sys
import shutil
import subprocess
import tempfile
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.lammpsrun import Prism

try:
    from lammps import lammps as _lammps   # in-process library: same input file, no MPI start per call; the executable is the fallback
except ImportError:
    _lammps = None


def _serial_lammps(cmdargs):
    """A LAMMPS instance created with mpi4py hidden: the lammps module imports it when it can, and
    its MPI_Finalize at interpreter exit spins forever with MPICH on macOS. Hidden only here, as
    ase.parallel also probes sys.modules for it."""
    hidden = "mpi4py" not in sys.modules
    if hidden:
        sys.modules["mpi4py"] = None
    try:
        return _lammps(cmdargs=cmdargs)
    finally:
        if hidden:
            del sys.modules["mpi4py"]


class GAOP(Calculator):
    """The GAOP2 potential of a LAMMPS potential file, as an ASE calculator."""
    implemented_properties = ['energy', 'forces']
    # Charge map for GAOP2 potential
    CHARGE_MAP = {'Zr': 2.044, 'Y': 1.533, 'O': -1.022}
    # LAMMPS atom type map (Hf takes the Zr type: the HfO2 inputs map types 1 2 3 to Hf Hf O)
    TYPE_MAP = {'Zr': 1, 'Y': 2, 'O': 3, 'Hf': 1}

    def __init__(self, potential_file, lmp_executable=None, timeout=120, **kwargs):
        """potential_file: the gaop2.lammps potential definition; lmp_executable: a LAMMPS binary
        (found on the PATH when None and the python library is missing); timeout in seconds."""
        super().__init__(**kwargs)
        self.potential_file = os.path.abspath(potential_file)
        self.timeout = timeout
        if lmp_executable is None:
            lmp_executable = next((shutil.which(n) for n in ('lmp', 'lmp_serial', 'lmp_mpi') if shutil.which(n)), None)
            if lmp_executable is None and _lammps is None:
                raise RuntimeError("LAMMPS not found: neither the python module nor an executable")
        self.lmp_executable = lmp_executable
        if not os.path.exists(self.potential_file):
            raise FileNotFoundError(f"GAOP potential file not found: {self.potential_file}")
        self.work_dir = tempfile.mkdtemp(prefix='gaop_')

    def calculate(self, atoms=None, properties=('energy',), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        energy, forces = self._compute(self.atoms, self.work_dir)
        self.results = dict(energy=energy, forces=forces)

    def _compute(self, atoms, work_dir):
        """Run LAMMPS GAOP2 calculation and return energy, forces."""
        atoms = atoms.copy()
        atoms.wrap(eps=1e-11)

        # Assign charges
        symbols = atoms.get_chemical_symbols()
        charges = [self.CHARGE_MAP.get(sym, 0.0) for sym in symbols]

        # Enforce charge neutrality by uniform redistribution
        # (handles O vacancy defects where the missing O leaves excess positive charge)
        total_charge = sum(charges)
        if abs(total_charge) > 1e-6:
            correction = -total_charge / len(atoms)
            charges = [c + correction for c in charges]

        # Atom types
        atom_types = [self.TYPE_MAP.get(sym, 1) for sym in symbols]

        # Prism for coordinate transformation
        prism = Prism(atoms.get_cell())
        xhi, yhi, zhi, xy, xz, yz = prism.get_lammps_prism()

        positions = atoms.get_positions()
        n_atoms = len(atoms)

        # Write lammps.data
        data_file = os.path.join(work_dir, 'lammps.data')
        with open(data_file, 'w') as f:
            f.write('GAOP2 calculation\n\n')
            f.write(f'{n_atoms} atoms\n')
            f.write('3 atom types\n\n')
            f.write(f'{0.0:.10f} {xhi:.10f} xlo xhi\n')
            f.write(f'{0.0:.10f} {yhi:.10f} ylo yhi\n')
            f.write(f'{0.0:.10f} {zhi:.10f} zlo zhi\n')
            if abs(xy) > 1e-10 or abs(xz) > 1e-10 or abs(yz) > 1e-10:
                f.write(f'{xy:.10f} {xz:.10f} {yz:.10f} xy xz yz\n')
            f.write('\nMasses\n\n')
            f.write('1 91.224   # Zr\n')
            f.write('2 88.906   # Y\n')
            f.write('3 15.999   # O\n')
            f.write('\nAtoms  # charge\n\n')
            for i, (pos, at, ch) in enumerate(zip(positions, atom_types, charges), 1):
                lp = prism.vector_to_lammps(pos)
                f.write(f'{i} {at} {ch:.6f} {lp[0]:.10f} {lp[1]:.10f} {lp[2]:.10f}\n')

        # Write lammps.in
        in_file = os.path.join(work_dir, 'lammps.in')
        with open(in_file, 'w') as f:
            f.write('units metal\n')
            f.write('atom_style charge\n')
            f.write('boundary p p p\n\n')
            f.write(f'read_data {data_file}\n\n')
            # Insert potential (replace ewald with pppm for speed)
            with open(self.potential_file, 'r') as pf:
                content = pf.read().replace('kspace_style  ewald', 'kspace_style pppm')
                content = content.replace('kspace_style ewald', 'kspace_style pppm')
                f.write(content)
            f.write('\nneigh_modify every 1 delay 0 check yes\n')
            f.write('thermo 0\n')
            f.write('compute pe all pe\n\n')
            f.write('run 0\n\n')
            f.write(f'dump fd all custom 1 {os.path.join(work_dir, "forces.dump")} id type q fx fy fz\n')
            f.write('dump_modify fd format line "%d %d %.6f %.15g %.15g %.15g"\n')
            f.write('run 0\n\n')
            f.write(f'print "Energy: $(c_pe)" file {os.path.join(work_dir, "energy.txt")}\n')

        # Run LAMMPS
        if _lammps is not None:
            lmp = _serial_lammps(['-log', os.path.join(work_dir, 'lammps.log'), '-screen', 'none', '-nocite'])
            lmp.file(in_file)
            lmp.close()
        else:
            result = subprocess.run(
                [self.lmp_executable, '-in', 'lammps.in', '-log', 'lammps.log'],
                capture_output=True, text=True, timeout=self.timeout,
                cwd=work_dir, env=os.environ
            )
            if result.returncode != 0:
                raise RuntimeError(f"LAMMPS failed in {work_dir}:\n{result.stderr[-500:]}")

        # Parse energy
        energy_file = os.path.join(work_dir, 'energy.txt')
        with open(energy_file) as f:
            energy = float(f.read().split()[-1])

        # Parse forces with coordinate back-transformation
        forces = np.zeros((n_atoms, 3))
        dump_file = os.path.join(work_dir, 'forces.dump')
        with open(dump_file) as f:
            lines = f.readlines()

        data_start = 0
        for i, line in enumerate(lines):
            if line.startswith('ITEM: ATOMS'):
                data_start = i + 1
                break

        for line in lines[data_start:]:
            parts = line.split()
            if len(parts) >= 6:
                aid = int(parts[0])
                f_lmp = np.array([float(parts[3]), float(parts[4]), float(parts[5])])
                forces[aid - 1] = prism.vector_to_ase(f_lmp)  # Back-transform to Cartesian

        return energy, forces
