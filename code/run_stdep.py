#!/usr/bin/env python
"""run_stdep.py: temperature-dependent force constants by stochastic TDEP (sTDEP).

Each step draws canonical configurations from the current force constants (TDEP's canonical_configuration;
the first step from --max-frequency or --debye-temperature), computes their energies and forces (an ASE
calculator in this process for the eam, gaop and ase modes, VASP for the others), collects them with TDEP's
process.py and fits new force constants (extract_forceconstants). The loop stops when the step-to-step
change of the monitor (ST4: the mean potential energy per atom of the step's own configurations; with
--legacy stdep-energy-convergence TDEP's anharmonic_free_energy) is below --convergence-threshold, with the
force-constant norm (--fc-convergence) and the soft modes at q = 2/3 [111] (--eigenvalue-convergence) when
asked, and adds --snapshot-increment configurations after a step whose change exceeded --convergence-factor
times the threshold. ST1-ST3 (docs/NUMERICAL_NOTES.pdf, "Temperature-dependent force constants with TDEP")
pool the last three steps, damp the force constants and floor their soft modes before sampling.

TDEP's working files stay in <output-dir>/<run-name>/tdep_calculations/ (the cells as infile.*, step_N/ with
its calc_* directories, and at the end final_forceconstant with the phonopy FORCE_CONSTANTS beside it, the
file run_tad.py reads); the run archive <output-dir>/<run-name>.zip (output_manager) records run.json (the
parameters, the TDEP command lines in force, the verdict), steps.json (one row per step), FORCE_CONSTANTS.npy,
TDEP's program output (tdep/step_N/<program>) and the console text. --continue resumes from both. The
console shows a header, one line per step and the verdict.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import traceback

import numpy as np
from pymatgen.io.vasp import Poscar

import numerics
import output_manager
from output_manager import archive, work_dir
from runner_common import execution_mode, __version__
from constants import SOFT_AMPLITUDE, DEFAULT_KIM_MODEL
from ase_calculator import load_calculator, LEGACY_ENERGY_SHIFT

try:
    from convert_tdep_fc_to_phonopy import parse_tdep_forceconstant   # needs vibes: the ST3 floor, the soft modes, FORCE_CONSTANTS
except ImportError:
    parse_tdep_forceconstant = None

STDEP_POOL_STEPS = 3    # ST1: steps whose configurations are fitted together
STDEP_MIXING = 0.5      # ST2: weight of the new force constants in the sampling ones
STDEP_AMPLITUDE = SOFT_AMPLITUDE  # ST3: A, the largest classical rms amplitude a mode of the sampling force constants may have
K_B = 8.617333262e-5    # eV/K
SOFT_MODE_Q = (2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0)   # the bcc soft mode (LA at 2/3 [111]) of --eigenvalue-convergence
OVERLAP_FORCE = 20.0    # eV/A: a configuration with a larger force has overlapping atoms
VASP_MODES = ('mpi', 'slurm', 'stampede3', 'anvil')
VASP_INPUTS = ('INCAR', 'KPOINTS', 'POTCAR', 'job.sh')   # beside the cells; job.sh only where the mode submits it
TDEP_FILES = ('infile.meta', 'infile.positions', 'infile.forces', 'infile.stat')   # what process.py writes
CODE_DIR = os.path.dirname(os.path.abspath(__file__))


def sampling_floor(temperature):
    """ST3: the floor of the sampling force constants' eigenvalues at this temperature,
    k_B T / STDEP_AMPLITUDE^2: the stiffness whose classical rms amplitude is STDEP_AMPLITUDE.
    Softer modes would be sampled far outside the harmonic region (overlapping atoms)."""
    return K_B * temperature / STDEP_AMPLITUDE ** 2


def pool_configurations(step_dirs, dest="."):
    """ST1: concatenate the own configurations (own.positions/forces/stat, saved by
    STDEP.collect) of the given step directories into infile.* of dest; infile.meta keeps
    the atom count, time step and temperature of the last step. Returns the configuration count."""
    pos, frc, stat = [], [], []
    for d in step_dirs:
        pos.append(open(os.path.join(d, "own.positions")).read())
        frc.append(open(os.path.join(d, "own.forces")).read())
        stat += [line for line in open(os.path.join(d, "own.stat")).read().splitlines() if line.strip()]
    meta = open(os.path.join(step_dirs[-1], "own.meta")).read().splitlines()
    open(os.path.join(dest, "infile.positions"), "w").write("".join(pos))
    open(os.path.join(dest, "infile.forces"), "w").write("".join(frc))
    open(os.path.join(dest, "infile.stat"), "w").write(
        "".join(f"{i + 1} " + " ".join(line.split()[1:]) + "\n" for i, line in enumerate(stat)))
    open(os.path.join(dest, "infile.meta"), "w").write("\n".join([meta[0], str(len(stat))] + meta[2:]) + "\n")
    return len(stat)


def _tdep_blocks(lines):
    """(first line, atom, neighbour) of the 3 x 3 block of every neighbour in a TDEP
    second-order force-constant file (header, then per atom: count; per neighbour: index,
    lattice vector, three block lines)."""
    i = 2
    for atom in range(int(lines[0].split()[0])):
        n_neigh = int(lines[i].split()[0])
        i += 1
        for _ in range(n_neigh):
            neigh = int(lines[i].split()[0]) - 1
            i += 2
            yield i, atom, neigh
            i += 3


def mix_forceconstants(new, old, weight, dest):
    """ST2: dest = weight * new + (1 - weight) * old, block by block (same neighbour lists)."""
    a, b = open(new).read().splitlines(), open(old).read().splitlines()
    for i, _, _ in _tdep_blocks(a):
        for r in range(i, i + 3):
            va, vb = np.array(a[r].split(), float), np.array(b[r].split(), float)
            a[r] = "  " + "  ".join(f"{v: .16e}" for v in weight * va + (1 - weight) * vb)
    open(dest, "w").write("\n".join(a) + "\n")


def fc_norm(path):
    """Frobenius norm of the blocks of a TDEP second-order force-constant file."""
    lines = open(path).read().splitlines()
    total = 0.0
    for i, _, _ in _tdep_blocks(lines):
        for r in range(i, i + 3):
            total += sum(float(x) ** 2 for x in lines[r].split())
    return float(np.sqrt(total))


def exact_symmetry(path, symprec=5e-4):
    """Make the cell PATH exactly symmetric under the space group it has within SYMPREC (A): TDEP's
    extract_forceconstants stops ("exit code 4: symmetry error") on a cell it finds symmetric but whose
    positions are not exactly so, as cells relaxed with single-precision models are (MatterSim's: 4e-7 A;
    DPA-4.1's: mirrors broken by 7.5e-5 A, which TDEP still sees and spglib only from 3e-4 A on). Distortions
    larger than SYMPREC are kept (the bulk cells' 1e-3 A shift), and a cell symmetric to 1e-9 A (round-off;
    TDEP takes 5e-9 A) is left as it is. Returns the largest move (A), 0.0 if the file was not rewritten."""
    from ase.io import read, write
    from ase.spacegroup.symmetrize import refine_symmetry
    atoms = read(path, format="vasp"); exact = atoms.copy()
    refine_symmetry(exact, symprec=symprec)
    d = exact.get_scaled_positions(wrap=False) - atoms.get_scaled_positions(wrap=False)
    move = max(float(np.linalg.norm((d - np.round(d)) @ exact.cell.array, axis=1).max()),
               float(np.abs(exact.cell.array - atoms.cell.array).max()))
    if move <= 1e-9:
        return 0.0
    write(path, exact, format="vasp", direct=True, sort=False, vasp5=True)
    return move


def floor_forceconstants(src, floor, dest, unitcell="infile.ucposcar", supercell="infile.ssposcar"):
    """ST3: eigenvalues of the full force-constant matrix below `floor` (eV/A^2; the three
    translations excluded) are raised to it and the blocks rewritten. The file holds only the
    pairs within its cutoff, so the written matrix is the floored one truncated to those pairs
    and can again have modes below the floor: flooring and truncation are repeated until no
    mode is more than 1e-3 eV/A^2 below it (at most 50 passes). Needs unit cell = supercell
    (the TAD cell); returns the number of eigenvalues raised in the first pass, None if the
    cells differ."""
    from convert_tdep_fc_to_phonopy import parse_tdep_forceconstant
    if os.path.abspath(src) != os.path.abspath(dest):
        shutil.copyfile(src, dest)
    raised = None
    for _ in range(50):
        fc = parse_tdep_forceconstant(fc_file=dest, primitive=os.path.abspath(unitcell), supercell=os.path.abspath(supercell),
                                      two_dim=False, reduce_fc=False)
        if fc.shape[0] != fc.shape[1]:
            return None
        n = fc.shape[0]
        H = fc.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        H = 0.5 * (H + H.T)
        t = np.zeros((3 * n, 3))                      # the three translations, projected out so that they
        for a in range(3):                            # stay at zero whatever the other modes do
            t[a::3, a] = 1 / np.sqrt(n)
        P = np.eye(3 * n) - t @ t.T
        w, v = np.linalg.eigh(P @ H @ P)
        physical = ((v.T @ t) ** 2).sum(axis=1) < 0.5
        if raised is None:
            raised = int(np.sum(physical & (w < floor)))
        if not np.any(physical & (w < floor - 1e-3)):
            break
        w[physical] = np.maximum(w[physical], floor)
        H = (v * w) @ v.T
        lines = open(dest).read().splitlines()
        for i, atom, neigh in _tdep_blocks(lines):
            for r in range(3):
                lines[i + r] = "  " + "  ".join(f"{x: .16e}" for x in H[3 * atom + r, 3 * neigh:3 * neigh + 3])
        open(dest, "w").write("\n".join(lines) + "\n")
    return raised


def write_outcar(path, atoms, energy, forces, temperature, model):
    """The OUTCAR TDEP's process.py reads: the header values it stops on (IBRION first, as VASP prints it),
    the lattice, a zero stress block, the energy block and the positions with the forces, at VASP's digits
    (energies 1e-8 eV, positions 1e-6 A, forces 1e-6 eV/A)."""
    lines = ["VASP compatible output of an in-process calculation", f"# {model}", "",
             "   IBRION =      0    ionic relax: 0-MD 1-quasi-New 2-CG", "",
             "   POTIM  =    1.0000    time-step for ionic-motion", "",
             f"   IONS per primitive cell:   NIONS =    {len(atoms)}", "",
             f"   TEBEG  =    {temperature:.1f}; TEEND  =   {temperature:.1f}     temperature during run", "",
             "   ISMEAR =     -1; SIGMA  =   0.20000   broadening in eV -4-tet -1-fermi 0-gaus", "",
             "   PSTRESS=    0.0 pullay stress", "",
             "      direct lattice vectors                 reciprocal lattice vectors"]
    lines += [f"    {c[0]:11.7f}  {c[1]:11.7f}  {c[2]:11.7f}     {0.0:11.7f}  {0.0:11.7f}  {0.0:11.7f}" for c in atoms.get_cell()]
    zeros = "     0.00000" * 6
    lines += ["", "  FORCE on cell =-STRESS in cart. coord.  units (eV):",
              "  Direction    XX          YY          ZZ          XY          YZ          ZX",
              "  Total  " + zeros, "  in kB  " + zeros,
              "  external pressure =        0.00 kB  Pullay stress =        0.00 kB", "",
              f"%  ion-electron   TOTEN  =     {energy:15.8f} eV",
              "   energy EKIN   =        0.001000",
              f" kin. lattice  EKIN_LAT=        0.001000  (temperature {temperature:8.2f} K)",
              " nose E_kin+E_pot  =        0.000000 (temperature     0.00 K)",
              " nose E_kin+E_pot  =        0.000000 (temperature     0.00 K)",
              " ---------------------------------------------------",
              f" total energy   ETOTAL =      {energy:15.8f} eV", "",
              " POSITION                                       TOTAL-FORCE (eV/Angst)",
              " -----------------------------------------------------------------------------------"]
    lines += [f"     {p[0]:10.6f}  {p[1]:10.6f}  {p[2]:10.6f}     {f[0]:12.6f}  {f[1]:12.6f}  {f[2]:12.6f}"
              for p, f in zip(atoms.get_positions(), forces)]
    lines += [" -----------------------------------------------------------------------------------", ""]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def fit_quality(report):
    """From extract_forceconstants' report: R^2 of the forces and the normalized residual (its "anharmonicity
    measure") of the highest order fitted, and U0 (eV/atom); None where the report has no such line."""
    q, forces = {"R2": None, "anharmonicity": None, "U0": None}, False
    for line in report.splitlines():
        words = line.split()
        if words[:1] in (["FORCES"], ["ENERGIES"], ["BASELINE"]):
            forces = words[0] == "FORCES"
        try:
            if forces and "order:" in line:
                values = words[:words.index("<--")] if "<--" in words else words
                q["R2"], q["anharmonicity"] = float(values[-2]), float(values[-1])
            elif words[:1] == ["U0:"]:
                q["U0"] = float(words[1])
        except (IndexError, ValueError):
            pass
    return q


class InProcessForces:
    """eam, gaop, ase: the energy and forces of each configuration from the ASE calculator SPEC names
    (ase_calculator.load_calculator: kim:MODEL, eam:FILE, gaop:FILE or FILE.py:CLASS), in this process,
    written as the OUTCAR process.py reads. `shift` is added to every energy (LEGACY_ENERGY_SHIFT for a
    bare EAM potential file under --legacy raw-energies, as version 1.x's executor shifted them)."""

    def __init__(self, spec, temperature, shift=0.0):
        self.calculator, self.spec, self.temperature, self.shift = load_calculator(spec), spec, temperature, shift

    def evaluate(self, calc_dirs):
        from ase.io import read
        for d in calc_dirs:
            atoms = read(os.path.join(d, "POSCAR"), format="vasp")
            atoms.calc = self.calculator
            energy, forces = float(atoms.get_potential_energy()) + self.shift, atoms.get_forces()
            write_outcar(os.path.join(d, "OUTCAR"), atoms, energy, forces, self.temperature, self.spec)


class VASPForces:
    """mpi, slurm, stampede3, anvil: VASP in every calc_* directory (its POSCAR with the INCAR, KPOINTS, POTCAR
    and job.sh of the inputs), all submitted, then waited for, through vasp_executors."""

    def __init__(self, mode, base, mpi_command=None, vasp_command="vasp_gam"):
        import vasp_executors as ve
        build = {"mpi": lambda: ve.MPIVASPExecutor(mpi_command or "mpirun -np 64", vasp_command),
                 "slurm": ve.SLURMVASPExecutor, "stampede3": lambda: ve.Stampede3VASPExecutor(base),
                 "anvil": ve.AnvilVASPExecutor}
        self.executor = build[mode]()

    def evaluate(self, calc_dirs):
        jobs = [self.executor.submit_job(d, "thermal") for d in calc_dirs]
        self.executor.wait_for_batch(jobs, list(calc_dirs))


def calculator_spec(p):
    """The ase_calculator SPEC of the in-process modes (None for the VASP modes) and the energy shift:
    eam takes --eam-potential-file as an EAM table (shifted by LEGACY_ENERGY_SHIFT under --legacy
    raw-energies, P2) or else --kim-model (DEFAULT_KIM_MODEL when neither is given), gaop its LAMMPS
    input, ase --eam-potential-file as the SPEC itself."""
    mode, model = p["execution_mode"], p["eam_potential_file"]
    if mode in VASP_MODES:
        return None, 0.0
    if mode == "gaop":
        return "gaop:" + model, 0.0
    if mode == "ase":
        return model, 0.0
    if model:
        return "eam:" + model, 0.0 if numerics.enabled("raw-energies") else LEGACY_ENERGY_SHIFT
    return "kim:" + (p["kim_model"] or DEFAULT_KIM_MODEL), 0.0


def input_file(name, input_dir, default=False):
    """An input file: as given, else in the input directory; a default name (infile.ssposcar) is looked up
    in the input directory first, then in the current directory."""
    candidates = (os.path.join(input_dir, name), name) if default else (name, os.path.join(input_dir, name))
    for path in candidates:
        if os.path.exists(path):
            return os.path.abspath(path)
    raise FileNotFoundError(f"{name} not found as given or in {input_dir}")


def supercell_species(args):
    """The species of the supercell (--supercell, else infile.ssposcar)."""
    path = input_file(args.supercell or "infile.ssposcar", args.input_dir, default=not args.supercell)
    return [site.specie.symbol for site in Poscar.from_file(path, check_for_potcar=False).structure]


class STDEP:
    """The loop. p: the parameters (run.json's), base: the TDEP working directory
    (<run>/tdep_calculations), table: the rows of the steps done (--continue)."""

    def __init__(self, p, base, table=()):
        self.p, self.base, self.table = p, base, list(table)
        self.key = "energy" if numerics.enabled("stdep-energy-convergence") else "free_energy"   # ST4
        self.monitor = {"energy": "mean potential energy", "free_energy": "free energy"}[self.key]
        self.keep_output = not p.get("no_tdep_output")
        self.forces = None

    # --- the inputs -------------------------------------------------------------------------------------
    def prepare(self):
        """The cells (--supercell, --unitcell: as given, else in the input directory; by default infile.ssposcar
        and infile.ucposcar in the input directory, else in the current directory) into the working directory
        as infile.ssposcar and infile.ucposcar, made exactly symmetric for TDEP; the VASP inputs beside them
        (INCAR, KPOINTS and POTCAR, needed; job.sh if there); the force backend. A continued run keeps them."""
        p, run = self.p, archive()["run"]
        os.makedirs(self.base, exist_ok=True)
        tdep = run.setdefault("tdep", {})
        for option, name in (("supercell", "infile.ssposcar"), ("unitcell", "infile.ucposcar")):
            dest = os.path.join(self.base, name)
            if not os.path.exists(dest):
                shutil.copy2(input_file(p[option] or name, p["input_dir"], default=not p[option]), dest)
                move = exact_symmetry(dest)
                if move:
                    tdep.setdefault("symmetrised", {})[name] = move
        if p["execution_mode"] in VASP_MODES:
            for name in VASP_INPUTS:
                dest = os.path.join(self.base, name)
                if not os.path.exists(dest) and (name != "job.sh" or os.path.exists(os.path.join(p["input_dir"], name))):
                    shutil.copy2(input_file(name, p["input_dir"], default=True), dest)
            self.forces = VASPForces(p["execution_mode"], self.base, p["mpi_command"], p["vasp_command"])
        else:
            spec, shift = calculator_spec(p)
            self.forces = InProcessForces(spec, p["temperature"], shift)
        first = (["--debye_temperature", str(p["debye_temperature"])] if p["debye_temperature"] is not None
                 else ["--maximum_frequency", str(p["max_frequency"])])
        tdep.update(canonical_configuration=["-n", "N", "-t", str(p["temperature"])], first_step=first,
                    extract_forceconstants=self.extract_command(), monitor=self.monitor,
                    anharmonic_free_energy=None if self.key == "energy" else self.free_energy_command(),
                    floor=sampling_floor(p["temperature"]) if numerics.enabled("stdep-stable-sampling") else None)

    def extract_command(self):
        p = self.p
        return (["extract_forceconstants", "-rc2", str(p["rc2"]), "-rc3", str(p["rc3"]), "-U0", "--printforcemap"]
                + [f"--{flag}" for flag in ("norotational", "nohuang", "nohermitian") if p[flag]])

    def free_energy_command(self):
        return ["anharmonic_free_energy", "--qpoint_grid"] + [str(q) for q in self.p["qpoint_grid"]]

    # --- the loop ---------------------------------------------------------------------------------------
    def run(self):
        """The steps after those of the table; returns the verdict recorded in run.json."""
        p = self.p
        self.prepare()
        n = self.next_count(self.table[-1]["snapshots"] if self.table else p["snapshots"])
        converged = self.converged()
        for step in range(len(self.table) + 1, p["steps"] + 1):
            self.table.append(self.step(step, n))
            archive()["steps"] = self.table
            archive().save()
            print(self.line())
            converged = self.converged()
            if converged:
                break
            n = self.next_count(n, more_steps=step < p["steps"])
        return self.verdict(converged)

    def values(self, key):
        """The rows' values of `key` that exist (a step without a free energy has None there)."""
        return [row[key] for row in self.table if row.get(key) is not None]

    def next_count(self, n, more_steps=True):
        """The configuration count of the step after the table's last: n, raised by --snapshot-increment
        while n is below --max-snapshots, when the last change of the monitor exceeded --convergence-factor
        times the threshold, the last step has no free energy (imaginary modes) or the soft modes moved by
        --eigenvalue-threshold or more; n when no step follows."""
        p = self.p
        if not self.table or not more_steps or n >= p["max_snapshots"]:
            return n
        F, modes = self.values(self.key), self.values("softmode")
        raise_count = self.table[-1][self.key] is None
        if len(F) >= 2 and abs(F[-1] - F[-2]) > p["convergence_threshold"] * p["convergence_factor"]:
            raise_count = True
        if p["eigenvalue_convergence"] and len(modes) >= 2 and self.softmode_change(modes) >= p["eigenvalue_threshold"]:
            raise_count = True
        return n + p["snapshot_increment"] if raise_count else n

    @staticmethod
    def softmode_change(modes):
        return float(np.max(np.abs(np.array(modes[-1]) - np.array(modes[-2]))))

    def converged(self):
        """After --min-steps: the monitor's last change below --convergence-threshold and, when asked, the
        force-constant norm's relative change below --fc-convergence-threshold and the soft modes' largest
        change below --eigenvalue-threshold."""
        p, F = self.p, self.values(self.key)
        if len(self.table) < p["min_steps"] or len(F) < 2:
            return False
        ok = abs(F[-1] - F[-2]) < p["convergence_threshold"]
        norms = self.values("fc_norm")
        if p["fc_convergence"] and len(norms) >= 2:
            change = abs(norms[-1] - norms[-2]) / norms[-2] if norms[-2] > 0 else float("inf")
            ok = ok and change < p["fc_convergence_threshold"]
        modes = self.values("softmode")
        if p["eigenvalue_convergence"] and len(modes) >= 2:
            ok = ok and self.softmode_change(modes) < p["eigenvalue_threshold"]
        return ok

    # --- one step ---------------------------------------------------------------------------------------
    def step(self, k, n):
        """Step k on n fresh configurations, in base/step_k (emptied first); returns its row."""
        p, d = self.p, os.path.join(self.base, f"step_{k}")
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        for name in ("infile.ssposcar", "infile.ucposcar"):
            shutil.copy2(os.path.join(self.base, name), os.path.join(d, name))
        if k > 1:   # the force constants the step samples from (copy2 copies what the symlink points to)
            shutil.copy2(os.path.join(self.base, f"step_{k - 1}", "infile.forceconstant"), os.path.join(d, "infile.forceconstant"))
        self.sample(d, k, n)
        self.forces.evaluate(self.calc_dirs(d))
        fitted, energy_pooled = self.collect(d, k)
        fit = self.extract(d, k)
        energy, forces = self.statistics(os.path.join(d, "own.meta"), os.path.join(d, "own.stat"), os.path.join(d, "own.forces"))
        norms = self.values("fc_norm")
        return dict(step=k, snapshots=n, fitted=fitted, energy=energy, energy_pooled=energy_pooled,
                    free_energy=None if self.key == "energy" else self.free_energy(d, k),
                    fc_change=abs(fit["fc_norm"] - norms[-1]) / norms[-1] if norms and norms[-1] > 0 else None,
                    softmode=self.softmode(d) if p["eigenvalue_convergence"] else None, **fit, **forces)

    def program(self, cmd, d, k, name=None, timeout=None):
        """Run a TDEP program (or process.py) in the step directory d; its output is kept in the archive
        (tdep/step_k/<name>) unless --no-tdep-output. Returns (exit code, output)."""
        result = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=timeout)
        output = result.stdout + result.stderr
        if self.keep_output and output:
            archive()[f"tdep/step_{k}/{name or cmd[0]}"] = output
        return result.returncode, output

    def sample(self, d, k, n):
        """n canonical configurations (contcar_confNNNN) from infile.forceconstant; at step 1 from the fake
        force constants of --max-frequency or --debye-temperature."""
        p = self.p
        cmd = ["canonical_configuration", "-n", str(n), "-t", str(p["temperature"])]
        if k == 1:
            cmd += archive()["run"]["tdep"]["first_step"]
        code, output = self.program(cmd, d, k)
        confs = glob.glob(os.path.join(d, "contcar_conf[0-9][0-9][0-9][0-9]"))
        if code or len(confs) != n:
            raise RuntimeError(f"canonical_configuration wrote {len(confs)} of {n} configurations in {d} (exit code {code}):\n{output}")

    def calc_dirs(self, d):
        """calc_NNNN/POSCAR for every configuration, with the VASP inputs of a VASP mode."""
        dirs = []
        for i, conf in enumerate(sorted(glob.glob(os.path.join(d, "contcar_conf[0-9][0-9][0-9][0-9]"))), 1):
            calc = os.path.join(d, f"calc_{i:04d}")
            os.makedirs(calc)
            shutil.copy2(conf, os.path.join(calc, "POSCAR"))
            for name in VASP_INPUTS:
                if os.path.exists(os.path.join(self.base, name)):
                    shutil.copy2(os.path.join(self.base, name), os.path.join(calc, name))
            dirs.append(calc)
        return dirs

    def collect(self, d, k):
        """process.py on the calc_*/OUTCAR of the step: infile.* (kept as own.*, the step's own configurations),
        then with ST1 the pooled infile.* of the last STDEP_POOL_STEPS steps. Returns the number of configurations
        fitted and their mean potential energy per atom."""
        outcars = sorted(glob.glob(os.path.join(d, "calc_*", "OUTCAR")))
        code, output = self.program([sys.executable, os.path.join(CODE_DIR, "process.py")] + outcars, d, k, name="process")
        missing = [name for name in TDEP_FILES if not os.path.exists(os.path.join(d, name))]
        if code or missing:
            raise RuntimeError(f"process.py failed in {d} (exit code {code}; {', '.join(missing) or 'files written'}):\n{output}")
        for name in TDEP_FILES:
            shutil.copy(os.path.join(d, name), os.path.join(d, name.replace("infile.", "own.")))
        if self.p["cleanup_calc"]:
            for calc in glob.glob(os.path.join(d, "calc_*")):
                shutil.rmtree(calc)
        if numerics.enabled("stdep-pooling"):
            steps = [os.path.join(self.base, f"step_{j}") for j in range(1, k + 1)]
            pool_configurations([s for s in steps if os.path.exists(os.path.join(s, "own.positions"))][-STDEP_POOL_STEPS:], d)
        energy, _ = self.statistics(os.path.join(d, "infile.meta"), os.path.join(d, "infile.stat"))
        return int(open(os.path.join(d, "infile.meta")).read().splitlines()[1]), energy

    def extract(self, d, k):
        """extract_forceconstants on infile.*: outfile.forceconstant, the fit; the force constants the next step
        samples from (ST2 mixed with the previous step's, ST3 floored: sampling.forceconstant; else the fit itself)
        as infile.forceconstant; with ST1 the own configurations back as infile.* (the pooled ones were for the
        fit only). Returns the fit's norm, the fit quality and the number of modes ST3 raised."""
        p = self.p
        code, output = self.program(self.extract_command(), d, k)
        fit = os.path.join(d, "outfile.forceconstant")
        if code or not os.path.exists(fit):
            raise RuntimeError(f"extract_forceconstants failed in {d} (exit code {code}):\n{output}")
        sampling, raised = "outfile.forceconstant", None
        if numerics.enabled("stdep-mixing") or numerics.enabled("stdep-stable-sampling"):
            sampling = "sampling.forceconstant"
            previous = os.path.join(self.base, f"step_{k - 1}", sampling)
            if numerics.enabled("stdep-mixing") and os.path.exists(previous):
                mix_forceconstants(fit, previous, STDEP_MIXING, os.path.join(d, sampling))
            else:
                shutil.copy(fit, os.path.join(d, sampling))
            if numerics.enabled("stdep-stable-sampling"):
                raised = floor_forceconstants(os.path.join(d, sampling), sampling_floor(p["temperature"]), os.path.join(d, sampling),
                                              os.path.join(d, "infile.ucposcar"), os.path.join(d, "infile.ssposcar"))
        link = os.path.join(d, "infile.forceconstant")
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(sampling, link)
        if numerics.enabled("stdep-pooling"):
            for name in TDEP_FILES:
                shutil.copy(os.path.join(d, name.replace("infile.", "own.")), os.path.join(d, name))
        return dict(fc_norm=fc_norm(fit), raised=raised, **fit_quality(output))

    @staticmethod
    def statistics(meta, stat, forces=None):
        """Mean potential energy per atom of the configurations of a stat file (meta: the atom count) and,
        given their forces file, their largest forces: the mean and the maximum over the configurations and
        how many have overlapping atoms (a force above OVERLAP_FORCE)."""
        n_atoms = int(open(meta).readline().split()[0])
        energies = np.loadtxt(stat, ndmin=2)[:, 3]
        if forces is None:
            return float(energies.mean()) / n_atoms, None
        largest = np.abs(np.loadtxt(forces)).reshape(len(energies), -1).max(axis=1)
        return float(energies.mean()) / n_atoms, dict(max_force=float(largest.max()), max_force_mean=float(largest.mean()),
                                                      overlapping=int(np.sum(largest > OVERLAP_FORCE)))

    def free_energy(self, d, k):
        """The legacy monitor: anharmonic_free_energy's second-order value (eV/atom), None when it gives none
        (imaginary modes; a TDEP build with another interface)."""
        try:
            self.program(self.free_energy_command(), d, k, timeout=600)
        except subprocess.TimeoutExpired:
            pass
        except Exception:
            return None
        for name in ("outfile.anharmonic_energy", "outfile.anharmonic_free_energy"):
            if os.path.exists(os.path.join(d, name)):
                for line in open(os.path.join(d, name)):
                    words = line.split()
                    if len(words) >= 2 and not line.lstrip().startswith("#"):
                        try:
                            return float(words[1])
                        except ValueError:
                            continue
        return None

    def softmode(self, d):
        """The phonon frequencies (THz, ascending) of outfile.forceconstant at SOFT_MODE_Q (phonopy)."""
        from ase.io import read
        from phonopy import Phonopy
        from phonopy.structure.atoms import PhonopyAtoms
        uc, sc = (read(os.path.join(d, name), format="vasp") for name in ("infile.ucposcar", "infile.ssposcar"))
        fc = parse_tdep_forceconstant(fc_file=os.path.join(d, "outfile.forceconstant"), primitive=uc, supercell=sc,
                                      two_dim=False, reduce_fc=False)
        phonon = Phonopy(PhonopyAtoms(symbols=uc.get_chemical_symbols(), cell=uc.get_cell(), scaled_positions=uc.get_scaled_positions()),
                         np.round(np.linalg.solve(uc.get_cell().array.T, sc.get_cell().array.T).T).astype(int))
        phonon.force_constants = fc
        phonon.run_qpoints([list(SOFT_MODE_Q)])
        return sorted(float(f) for f in phonon.get_qpoints_dict()["frequencies"][0])

    # --- the console and the verdict --------------------------------------------------------------------
    def line(self):
        """The console line of the last row."""
        rows, F = self.table, self.values(self.key)
        row = rows[-1]
        text = (f"step {row['step']}: {row['snapshots']} configurations (fitted on {row['fitted']}), "
                f"<E> {row['energy']:.6f} eV/atom")
        if self.key == "free_energy":
            text += f", F {row['free_energy']:.6f} eV/atom" if row["free_energy"] is not None else ", no free energy (imaginary modes)"
        if len(F) >= 2 and row[self.key] is not None:
            text += f" (change {abs(F[-1] - F[-2]):.6f})"
        text += f", |Phi| {row['fc_norm']:.4f}" + (f" (change {row['fc_change']:.2%})" if row["fc_change"] is not None else "")
        if row["raised"]:
            text += f", {row['raised']} mode(s) floored"
        if row["softmode"] is not None:
            text += f", soft modes {' '.join(f'{f:.3f}' for f in row['softmode'])} THz"
        text += f", max |F| {row['max_force']:.2f} eV/A"
        if row["overlapping"]:
            text += f" ({row['overlapping']} configuration(s) above {OVERLAP_FORCE:g}: overlapping atoms)"
        if row["R2"] is not None:
            text += f", R^2 {row['R2']:.3f}"
        return text

    def verdict(self, converged):
        """The verdict: the final force constants (the last step's outfile.forceconstant) as final_forceconstant
        and, converted (convert_tdep_fc_to_phonopy, when vibes is there), as the phonopy FORCE_CONSTANTS beside
        it and the archive's FORCE_CONSTANTS array; the last changes."""
        rows, F = self.table, self.values(self.key)
        v = dict(converged=converged, steps=len(rows), snapshots=rows[-1]["snapshots"] if rows else 0,
                 final_energy=rows[-1]["energy"] if rows else None,
                 final_free_energy=rows[-1]["free_energy"] if rows else None, monitor=self.monitor,
                 last_change=abs(F[-1] - F[-2]) if len(F) >= 2 else None,
                 fc_change=rows[-1]["fc_change"] if rows else None, force_constants=None, FORCE_CONSTANTS=None)
        fits = [os.path.join(self.base, f"step_{k}", "outfile.forceconstant") for k in range(len(rows), 0, -1)]
        final = next((f for f in fits if os.path.exists(f)), None)
        if final:
            v["force_constants"] = os.path.join(self.base, "final_forceconstant")
            shutil.copy2(final, v["force_constants"])
            if parse_tdep_forceconstant is not None:
                from phonopy.file_IO import write_FORCE_CONSTANTS
                fc = parse_tdep_forceconstant(fc_file=final, primitive=os.path.join(self.base, "infile.ucposcar"),
                                              supercell=os.path.join(self.base, "infile.ssposcar"), two_dim=False, reduce_fc=False)
                v["FORCE_CONSTANTS"] = os.path.join(self.base, "FORCE_CONSTANTS")
                write_FORCE_CONSTANTS(fc, filename=v["FORCE_CONSTANTS"])
                archive()["FORCE_CONSTANTS"] = fc
        return v


def header(p, path, first_step=1):
    """The run's description for the console."""
    mode = p["execution_mode"]
    model = f"VASP ({mode})" if mode in VASP_MODES else calculator_spec(p)[0]
    monitor = "mean potential energy" if numerics.enabled("stdep-energy-convergence") else "free energy"
    tests = [f"the {monitor} changes by less than {p['convergence_threshold']:g} eV/atom"]
    if p["fc_convergence"]:
        tests.append(f"the force-constant norm by less than {p['fc_convergence_threshold']:.1%}")
    if p["eigenvalue_convergence"]:
        tests.append(f"the soft modes at q = 2/3 [111] by less than {p['eigenvalue_threshold']:g} THz")
    first = (f"Debye temperature {p['debye_temperature']:g} K" if p["debye_temperature"] is not None
             else f"{p['max_frequency']:g} THz")
    steps = f"steps {first_step} to {p['steps']}" if first_step > 1 else f"up to {p['steps']} steps"
    return (f"sTDEP {__version__} -> {path}\n"
            f"T = {p['temperature']:g} K, {p['snapshots']} configurations per step (+{p['snapshot_increment']} after a step whose "
            f"change exceeds {p['convergence_factor']:g} x the threshold, up to {p['max_snapshots']}), {steps}; converged "
            f"{'from step ' + str(p['min_steps']) + ' on ' if p['min_steps'] > 1 else ''}when {' and '.join(tests)}; "
            f"rc2 {p['rc2']:g} A, rc3 {p['rc3']:g} A, the first step's modes up to {first}; {model}; {numerics.describe()}")


def verdict(v, p):
    """The console's last line."""
    monitor, threshold = v["monitor"], p["convergence_threshold"]
    if v["converged"]:
        text = f"converged after {v['steps']} steps: last {monitor} change {v['last_change']:.6f} eV/atom (threshold {threshold:g})"
    else:
        reasons = []
        if v["last_change"] is not None and v["last_change"] >= threshold:
            reasons.append(f"last {monitor} change {v['last_change']:.6f} eV/atom (threshold {threshold:g})")
        if p["fc_convergence"] and v["fc_change"] is not None and v["fc_change"] >= p["fc_convergence_threshold"]:
            reasons.append(f"force-constant norm change {v['fc_change']:.2%} (threshold {p['fc_convergence_threshold']:.1%})")
        if v["steps"] < p["min_steps"]:
            reasons.append(f"fewer steps than --min-steps {p['min_steps']}")
        text = f"not converged after {v['steps']} steps (--steps {p['steps']})" + (": " + "; ".join(reasons) if reasons else "")
    if v["final_energy"] is not None:
        text += f"; <E> {v['final_energy']:.6f} eV/atom over {v['snapshots']} configurations"
    if v["force_constants"]:
        text += f"; force constants {v['force_constants']}" + (" and FORCE_CONSTANTS beside it" if v["FORCE_CONSTANTS"] else "")
    return text


def build_parser():
    parser = argparse.ArgumentParser(
        description="sTDEP: temperature-dependent force constants from the forces of canonical configurations, step "
                    "after step until converged (docs/NUMERICAL_NOTES.pdf, \"Temperature-dependent force constants "
                    "with TDEP\"). Needs the supercell and the unit cell, --temperature, the energy model (for VASP: "
                    "INCAR, KPOINTS and POTCAR in the input directory) and TDEP's binaries on PATH. Writes "
                    "<output-dir>/<run-name>.zip (docs/OUTPUTS.pdf) and works in <output-dir>/<run-name>/tdep_calculations/, "
                    "where the final force constants end up as final_forceconstant (TDEP) and FORCE_CONSTANTS (phonopy).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    parser.add_argument('-n', '--snapshots', type=int, default=100, help='Number of configurations per step')
    parser.add_argument('-t', '--temperature', type=float, default=1400.0, help='Temperature in Kelvin')
    parser.add_argument('--max-frequency', type=float, default=None,
                        help="Maximum frequency (THz) of the first step's fake force constants (6.0 when neither "
                             "this nor --debye-temperature is given)")
    parser.add_argument('--debye-temperature', type=float, default=None,
                        help='Debye temperature (K) of the first step instead of --max-frequency')
    parser.add_argument('--steps', type=int, default=10, help='Number of TDEP iterations at most')
    parser.add_argument('--rc2', type=float, default=12.0, help='Cutoff for second order force constants')
    parser.add_argument('--rc3', type=float, default=4.0, help='Cutoff for third order force constants (-1 to disable)')
    parser.add_argument('--qpoint-grid', nargs=3, type=int, default=[5, 5, 5],
                        help='Q-point grid of anharmonic_free_energy, the convergence monitor with --legacy '
                             'stdep-energy-convergence (not used otherwise)')
    parser.add_argument('--execution-mode', choices=VASP_MODES + ('eam', 'gaop', 'ase'), default=None,
                        help="Force backend, in this process: 'eam' (an EAM potential file or a KIM model), 'gaop' (a "
                             "LAMMPS input), 'ase' (any ASE calculator, named by --eam-potential-file); VASP in each "
                             "calculation directory: 'mpi' (with --mpi-command), 'slurm', 'stampede3', 'anvil' (those "
                             "clusters' queues). Default: from the energy model, 'gaop' for a LAMMPS input (an "
                             "--eam-potential-file with a pair_style line), 'ase' for a calculator (kim:MODEL, eam:FILE, "
                             "FILE.py:CLASS or FILE.json: Quantum ESPRESSO, LAMMPS or any other ASE calculator with its "
                             "keyword arguments, see examples/), 'eam' for any other potential file or a --kim-model, "
                             "else 'mpi' (with --legacy all always 'mpi', as in version 1.x).")
    parser.add_argument('--mpi-command', default=None,
                        help='Launcher of VASP for --execution-mode mpi, e.g. "mpirun -np 16". Default: mpirun -np 64.')
    parser.add_argument('--vasp-command', default='vasp_gam', help='VASP executable for --execution-mode mpi')
    parser.add_argument('--eam-potential-file', default=None,
                        help='Path to EAM potential file (the LAMMPS potential file for gaop); for ase the '
                             'calculator: kim:MODEL, eam:FILE or FILE.py:CLASS (an ASE calculator class in '
                             'FILE, made without arguments)')
    parser.add_argument('--kim-model', default=None, help='KIM model name for eam')
    parser.add_argument('--output-dir', default=None, help='Directory of the run archive and the working directory. Default: ./outputs')
    parser.add_argument('--run-name', default=None, help='Name of the run (the archive is <run-name>.zip). Default: a timestamp')
    parser.add_argument('--input-dir', default=None,
                        help='Directory of the input files (the cells, the VASP inputs). Default: ./inputs if it exists, '
                             'else the current directory')
    parser.add_argument('--skip-existing', action='store_true', help='Skip the run if its archive exists')
    parser.add_argument('--continue', dest='continue_run', default=None, metavar='RUN',
                        help='Continue an interrupted run from its directory <output-dir>/<run-name> (or its archive): the '
                             'parameters not given again are those recorded, the steps done are kept')
    parser.add_argument('--no-tdep-output', action='store_true',
                        help="Do not keep the TDEP programs' output in the archive (tdep/step_N/<program>)")
    parser.add_argument('--convergence-threshold', type=float, default=0.001,
                        help="Threshold (eV/atom) of the step-to-step change of the convergence monitor: the "
                             "mean potential energy per atom of each step's own configurations (ST4), with "
                             "--legacy stdep-energy-convergence the anharmonic free energy")
    parser.add_argument('--convergence-factor', type=float, default=2.0,
                        help='A step whose change exceeds this factor times the threshold adds --snapshot-increment '
                             'configurations to the next')
    parser.add_argument('--snapshot-increment', type=int, default=50, help='Configurations added to a step after a poor one')
    parser.add_argument('--max-snapshots', type=int, default=500, help='No configurations are added beyond this count')
    parser.add_argument('--omp-threads', type=int, default=1, help='OpenMP threads of the TDEP programs and the other subprocesses')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print the configuration, with the backend resolved, and exit without running or writing anything')
    parser.add_argument('--norotational', action='store_true', help='extract_forceconstants --norotational (no rotational invariance)')
    parser.add_argument('--nohuang', action='store_true', help='extract_forceconstants --nohuang (no Huang invariances)')
    parser.add_argument('--nohermitian', action='store_true', help='extract_forceconstants --nohermitian (no hermitian constraint)')
    parser.add_argument('--supercell', default=None,
                        help="Supercell POSCAR (as given, else in the input directory), copied into the run's "
                             "tdep_calculations/ as infile.ssposcar. Default: infile.ssposcar in the input "
                             "directory, else in the current directory")
    parser.add_argument('--unitcell', default=None,
                        help="Unit cell POSCAR (as given, else in the input directory), copied into the run's "
                             "tdep_calculations/ as infile.ucposcar. Default: infile.ucposcar in the input "
                             "directory, else in the current directory")
    parser.add_argument('--min-steps', type=int, default=1, help='Minimum number of TDEP steps before checking convergence')
    parser.add_argument('--fc-convergence', action='store_true', help='Converge on the force-constant norm too')
    parser.add_argument('--fc-convergence-threshold', type=float, default=0.005,
                        help='Threshold of the relative change of the force-constant norm (Mo reaches 0.001-0.004 when converged)')
    parser.add_argument('--eigenvalue-convergence', action='store_true',
                        help='Converge on the soft modes at q = 2/3 [111] too (the bcc soft mode; needs phonopy)')
    parser.add_argument('--eigenvalue-threshold', type=float, default=0.03,
                        help='Threshold (THz) of the largest change of the soft-mode frequencies (Zr: 0.01-0.03 THz when converging)')
    parser.add_argument('--cleanup-calc', action='store_true', help='Delete the calc_* directories of a step once processed')
    numerics.add_arguments(parser)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.max_frequency is not None and args.debye_temperature is not None:
        parser.error("--max-frequency and --debye-temperature are mutually exclusive")
    if args.eigenvalue_convergence and parse_tdep_forceconstant is None:
        parser.error("--eigenvalue-convergence needs phonopy and vibes")
    if args.continue_run:   # the run's directory or its archive: its output directory and name
        run = args.continue_run[:-4] if args.continue_run.endswith('.zip') else args.continue_run.rstrip(os.sep)
        args.output_dir, args.run_name = os.path.dirname(os.path.abspath(run)), os.path.basename(run)
    if args.input_dir is None and not args.continue_run:
        args.input_dir = 'inputs' if os.path.isdir('inputs') else os.getcwd()
    numerics.configure_from_args(args, announce=False)
    if args.execution_mode is None and not args.continue_run:   # as in run_tad.py: the backend the energy model implies (1.x: mpi)
        args.execution_mode = 'mpi' if 'all' in args.legacy else execution_mode(
            args.kim_model, args.eam_potential_file, supercell_species(args))
    if args.max_frequency is None and args.debye_temperature is None and not args.continue_run:
        args.max_frequency = 6.0
    if args.dry_run:
        print("DRY RUN - Configuration:")
        print(f"Script version: {__version__}")
        for key, value in vars(args).items():
            print(f"  {key}: {value}")
        return
    if args.skip_existing and args.run_name and os.path.exists(os.path.join(args.output_dir or 'outputs', args.run_name + '.zip')):
        print(f"{os.path.join(args.output_dir or 'outputs', args.run_name + '.zip')} exists: skipped (--skip-existing)")
        return
    output_manager.start(args.output_dir, args.run_name, args.input_dir, resume=bool(args.continue_run))
    table = []
    if args.continue_run:   # the recorded parameters, but for the options given again
        run = archive()['run']
        for name, value in run.get('parameters', {}).items():
            if hasattr(args, name) and getattr(args, name) == parser.get_default(name) and name != 'continue_run':
                setattr(args, name, value)
        if args.input_dir is None:
            args.input_dir = 'inputs' if os.path.isdir('inputs') else os.getcwd()
        archive().input_dir = os.path.abspath(args.input_dir)
        numerics.configure_from_args(args, announce=False)
        table = archive()['steps'] if 'steps' in archive() else []
        if run.get('converged'):
            print(f"{archive().path}: already converged after {run['steps']} steps")
            return
    p = vars(args)
    archive()['run'].update(version=__version__, parameters=p)
    base = work_dir('tdep_calculations')
    if not args.continue_run:   # a fresh run starts from an empty working directory
        shutil.rmtree(base)
        os.makedirs(base)
    os.environ['OMP_NUM_THREADS'] = str(args.omp_threads)
    loop = STDEP(p, base, table)
    print(header(p, archive().path, len(table) + 1))
    try:
        result = loop.run()
    except Exception:
        output_manager.finish('failed', error=traceback.format_exc())
        raise
    print(verdict(result, p))
    output_manager.finish('finished', **result)


if __name__ == "__main__":
    main()
