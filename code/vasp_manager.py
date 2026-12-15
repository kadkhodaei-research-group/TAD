"""VASPManager: run directories, input files and the choice of executor.

Creates ``<work dir>/vasp_runs/dimer_runs/<n>`` and ``.../thermal_snapshots/<batch>/<n>``
(scratch: everything the walker needs goes to the run archive), writes the POSCAR of
each configuration, copies or generates INCAR/KPOINTS/POTCAR/job.sh, and delegates the
calculation to the executor selected by --execution-mode (one _build_<mode>_executor
method per mode). VASPRun reads the energy and forces of a finished run back.
Module-level helpers read and write structures and read energies/forces from OUTCARs.
"""
from typing import Tuple, List, Optional, Any
import logging
import os
import shutil
import numpy as np
import json
import numpy.typing as npt
from pymatgen.core import Structure
from pymatgen.io.vasp import Poscar, Incar, Kpoints
from vasp_executors import detect_hpc_system
from output_manager import input_path

logger = logging.getLogger(__name__)


def read_structure(filename: str) -> Tuple[Structure, List[str], List[int]]:
    """(structure, species symbols, atoms per species) of a POSCAR/CONTCAR file."""
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Structure file {filename} not found")
    if os.path.getsize(filename) == 0:
        raise ValueError(f"Structure file {filename} is empty")
    poscar = Poscar.from_file(filename, check_for_potcar=False)
    return poscar.structure, poscar.site_symbols, poscar.natoms

def read_latest_structure(directory: str) -> Structure:
    """Structure of a run directory: its CONTCAR if readable, else its POSCAR."""
    contcar = os.path.join(directory, 'CONTCAR')
    poscar = os.path.join(directory, 'POSCAR')
    if os.path.exists(contcar) and os.path.getsize(contcar) > 0:
        try:
            return Poscar.from_file(contcar).structure
        except Exception:
            logger.warning("Warning: CONTCAR exists but is corrupted. Falling back to POSCAR.")
    if not os.path.exists(poscar):
        raise FileNotFoundError("Neither CONTCAR nor POSCAR found")
    return Poscar.from_file(poscar).structure

def write_structure(
        filename: str,
        structure: Structure,
        direct_coords: bool = True
    ) -> None:
    """Write structure to POSCAR format (with the element names)."""
    poscar = Poscar(
        structure=structure,
        selective_dynamics=None,
        true_names=True
    )
    if not direct_coords:
        poscar.structure.add_oxidation_state_by_site([0] * len(structure))
        poscar.structure.convert_to_cartesian()
    poscar.write_file(filename)

def read_forces(filename: str) -> npt.NDArray[np.float64]:
    """Nx3 forces of the first TOTAL-FORCE block of an OUTCAR."""
    forces = []
    with open(filename, 'r') as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if 'TOTAL-FORCE' in line:
            for row in lines[i + 2:]:
                parts = row.split()
                if '----------' in row or not parts:
                    break
                if len(parts) >= 6:
                    try:
                        forces.append([float(parts[3]), float(parts[4]), float(parts[5])])
                    except ValueError:
                        break
            break
    if not forces:
        raise ValueError("No forces found in OUTCAR")
    return np.array(forces)

def read_energy(filename: str) -> float:
    """First 'free energy TOTEN' of an OUTCAR."""
    with open(filename, 'r') as f:
        for line in f:
            if 'free  energy   TOTEN' in line:
                return float(line.split()[4])
    raise ValueError("No energy found in OUTCAR")


def get_structure_from_positions(
        positions: npt.NDArray[np.float64],
        template_structure: Structure
    ) -> Structure:
    """Copy of template_structure (lattice, species) at the given Cartesian
    positions (Nx3 or flat 3N)."""
    if positions.size != len(template_structure) * 3:
        raise ValueError(f"Expected {len(template_structure) * 3} coordinates, got {positions.size}")
    return Structure(
        lattice=template_structure.lattice,
        species=[site.specie for site in template_structure],
        coords=positions.reshape(-1, 3),
        coords_are_cartesian=True
    )


def setup_next_vasp_run(
        prev_run_dir: str,
        next_run_dir: str,
        positions: npt.NDArray[np.float64],
        copy_wavecar: bool = True
    ) -> None:
    """Set up next VASP calculation directory."""
    logging.info(f"Setting up VASP run: prev={prev_run_dir}, next={next_run_dir}")
    os.makedirs(next_run_dir, exist_ok=True)

    for fname, cls in (('INCAR', Incar), ('POTCAR', None), ('KPOINTS', Kpoints), ('job.sh', None)):
        src = os.path.join(prev_run_dir, fname)
        dst = os.path.join(next_run_dir, fname)
        if os.path.exists(src) and not os.path.exists(dst):
            if cls is None:
                shutil.copy2(src, dst)
            else:
                cls.from_file(src).write_file(dst)

    # Template structure: the previous run, else (or on a size mismatch) the user POSCAR
    user_poscar = getattr(VASPManager, '_user_poscar_path', None)
    try:
        template_structure = read_latest_structure(prev_run_dir)
        logger.debug(f"Read template structure from {prev_run_dir}")
        logger.debug(f"Template structure species: {[str(s) for s in template_structure.species]}")
    except Exception:
        if not user_poscar:
            raise ValueError(f"Cannot find template structure for {positions.size} coordinates")
        template_structure = read_structure(user_poscar)[0]
        logger.debug(f"Read template structure from user POSCAR: {user_poscar}")
        logger.debug(f"Template structure species: {[str(s) for s in template_structure.species]}")

    if len(template_structure) * 3 != positions.size:
        if not user_poscar:
            raise ValueError(f"Position size mismatch: expected {len(template_structure)*3}, got {positions.size}")
        try:
            user_struct = read_structure(user_poscar)[0]
        except Exception:
            raise ValueError(f"Cannot find template structure matching {positions.size} coordinates")
        if len(user_struct) * 3 != positions.size:
            raise ValueError(f"Cannot find template structure matching {positions.size} coordinates")
        template_structure = user_struct
        logger.debug("Using user POSCAR due to size mismatch")
        logger.debug(f"User POSCAR species: {[str(s) for s in template_structure.species]}")

    new_structure = get_structure_from_positions(positions, template_structure)
    write_structure(os.path.join(next_run_dir, 'POSCAR'), new_structure)

    for fname in ['INCAR', 'POTCAR', 'KPOINTS', 'job.sh', 'POSCAR']:
        if not os.path.exists(os.path.join(next_run_dir, fname)):
            raise FileNotFoundError(f"Required file {fname} not created in {next_run_dir}")

class VASPRun:
    """Energy, forces and structure of a finished run (eam_results.json or OUTCAR)."""

    def __init__(self, directory: str) -> None:
        self.directory = directory
        self.has_error = False
        self.error_message = None
        poscar_path = os.path.join(directory, 'POSCAR')

        eam_results_file = os.path.join(directory, 'eam_results.json')
        if os.path.exists(eam_results_file):
            try:
                with open(eam_results_file, 'r') as f:
                    results = json.load(f)
            except json.JSONDecodeError as e:
                logger.warning(f"ERROR: Failed to parse JSON from {eam_results_file}")
                logger.warning(f"  JSONDecodeError: {e}")
                file_size = os.path.getsize(eam_results_file)
                raise RuntimeError(f"EAM results file is {'empty' if file_size == 0 else 'corrupted'}: "
                                   f"{eam_results_file}")

            if 'error' in results:
                logger.warning(f"WARNING: EAM calculation had error in directory {directory}")
                logger.warning(f"  Error message: {results['error']}")
                self.energy = results.get('energy', -1750.0)
                self.forces = np.array(results.get('forces', [[0.0, 0.0, 0.0]] * results.get('n_atoms', 215)))
                self.has_error = True
                self.error_message = results['error']
                return

            if not os.path.exists(poscar_path):
                raise FileNotFoundError(f"POSCAR not found in {directory}")
            self.structure, self.atom_types, self.atom_counts = read_structure(poscar_path)
            self.energy = results['energy']
            self.forces = np.array(results['forces'])
            if self.forces.shape != (len(self.structure), 3) and self.forces.ndim == 1:
                self.forces = self.forces.reshape(-1, 3)
        else:
            outcar = os.path.join(directory, 'OUTCAR')
            if os.path.exists(poscar_path) and not os.path.exists(outcar):
                # An EAM calculation that produced no results
                logger.warning(f"ERROR: No eam_results.json found in {directory}")
                raise RuntimeError(f"EAM calculation failed: No results file found in {directory}")

            contcar = os.path.join(directory, 'CONTCAR')
            self.structure, self.atom_types, self.atom_counts = read_structure(
                contcar if os.path.exists(contcar) else poscar_path)
            if not os.path.exists(outcar):
                raise FileNotFoundError(f"OUTCAR not found in {directory}")
            self.forces = read_forces(outcar)
            self.energy = read_energy(outcar)

    @property
    def positions(self) -> npt.NDArray[np.float64]:
        """Get atomic positions as Nx3 array."""
        return self.structure.cart_coords

    @property
    def flattened_positions(self) -> npt.NDArray[np.float64]:
        """Get flattened atomic positions as 3N array."""
        return self.positions.flatten()

    @property
    def flattened_forces(self) -> npt.NDArray[np.float64]:
        """Get flattened forces as 3N array."""
        return self.forces.flatten()


class VASPManager:
    """Manages VASP calculations with support for different execution modes."""

    def __init__(self,
                base_dir: str,
                *,
                main_dir: str = "dimer_runs",
                thermal_dir: str = "thermal_snapshots",
                user_poscar_path: Optional[str] = None,
                snapshots_per_batch: int = 1000,
                execution_mode: str = "mpi",
                mpi_command: Optional[str] = None,  # e.g. "mpirun -np 64" or "srun -n 48"
                vasp_command: str = "vasp_gam",
                skip_thermal: bool = False,
                vasp_input_dir: Optional[str] = None,  # Directory with VASP input files (INCAR, KPOINTS, POTCAR)
                temperature: Optional[int] = None,  # Temperature for temperature-specific VASP inputs
) -> None:
        """Runs go to <base_dir>/<main_dir> (dimer) and <base_dir>/<thermal_dir>/<batch>
        (thermal snapshots, unless skip_thermal); execution_mode picks the executor."""
        self.base_dir = base_dir
        if user_poscar_path and not os.path.isabs(user_poscar_path):
            self.user_poscar_path = input_path(user_poscar_path)
        else:
            self.user_poscar_path = user_poscar_path
        # Class attribute for the module-level setup_next_vasp_run
        VASPManager._user_poscar_path = user_poscar_path
        logger.debug(f"VASPManager initialized with user_poscar_path: {user_poscar_path}")
        self.snapshots_per_batch = snapshots_per_batch
        self.execution_mode = execution_mode.lower()
        self.vasp_input_dir = vasp_input_dir
        self.temperature = temperature

        self.run_dirs = {"main": os.path.join(base_dir, main_dir)}
        if not skip_thermal:
            self.run_dirs["thermal"] = os.path.join(base_dir, thermal_dir)
        for path in self.run_dirs.values():
            os.makedirs(path, exist_ok=True)

        self._init_executor(execution_mode, mpi_command, vasp_command)
        self.run_counters = {k: self._get_next_run_number(v) for k, v in self.run_dirs.items()}
        if not skip_thermal:
            os.makedirs(os.path.join(self.run_dirs["thermal"], "1"), exist_ok=True)

        self.current_thermal_batch = 0
        self.thermal_run_counter = 1
        self.current_thermal_batch_dirs: List[str] = []
        self.current_thermal_batch_info: Any = None  # Stores job IDs/processes
        self._pending_thermal_dirs: List[str] = []

    def _init_executor(self, execution_mode: str, mpi_command: Optional[str], vasp_command: str):
        """Create self.executor for the requested execution mode (one builder per mode)."""
        self.detected_system = detect_hpc_system()

        builders = {
            "mock": self._build_mock_executor,
            "mpi": self._build_mpi_executor,
            "slurm": self._build_slurm_executor,
            "stampede3": self._build_stampede3_executor,
            "anvil": self._build_anvil_executor,
            "vasp": self._build_vasp_executor,
        }
        if execution_mode not in builders:
            raise ValueError(f"Unknown execution mode: {execution_mode}")
        builders[execution_mode](mpi_command, vasp_command)

    def _build_mock_executor(self, mpi_command, vasp_command):
        """Executor for --execution-mode mock."""
        from vasp_executors import MockVASPExecutor
        self.executor = MockVASPExecutor(self.user_poscar_path)

    def _build_mpi_executor(self, mpi_command, vasp_command):
        """Executor for --execution-mode mpi."""
        if mpi_command is None:
            mpi_command = "mpirun -np 64"
        from vasp_executors import MPIVASPExecutor
        self.executor = MPIVASPExecutor(mpi_command, vasp_command)

    def _build_slurm_executor(self, mpi_command, vasp_command):
        """Executor for --execution-mode slurm."""
        from vasp_executors import SLURMVASPExecutor
        self.executor = SLURMVASPExecutor()

    def _build_stampede3_executor(self, mpi_command, vasp_command):
        """Executor for --execution-mode stampede3."""
        from vasp_executors import Stampede3VASPExecutor
        if self.detected_system == "stampede3":
            # On Stampede3 compute node - use direct execution
            self.executor = Stampede3VASPExecutor(self.base_dir)
        elif self.detected_system == "anvil":
            from vasp_executors import AnvilVASPExecutor
            self.executor = AnvilVASPExecutor()
        else:
            # Unknown system - try Stampede3 executor anyway
            self.executor = Stampede3VASPExecutor(self.base_dir)

    def _build_anvil_executor(self, mpi_command, vasp_command):
        """Executor for --execution-mode anvil."""
        from vasp_executors import AnvilVASPExecutor
        self.executor = AnvilVASPExecutor()

    def _build_vasp_executor(self, mpi_command, vasp_command):
        """Executor for --execution-mode vasp."""
        from vasp_executors import VASPLocalExecutor
        import re
        num_ranks = 4  # default, or "-np N" from mpi_command
        if mpi_command:
            match = re.search(r'-np\s+(\d+)', mpi_command)
            if match:
                num_ranks = int(match.group(1))

        self.executor = VASPLocalExecutor(
            vasp_command=vasp_command,
            mpi_command=mpi_command,
            num_mpi_ranks=num_ranks,
            user_poscar_path=self.user_poscar_path
        )

    def _get_next_run_number(self, directory: str) -> int:
        """Get next available run number for given directory."""
        if not os.path.exists(directory):
            return 1
        existing_dirs = [d for d in os.listdir(directory)
                        if os.path.isdir(os.path.join(directory, d))
                        and d.isdigit()]
        return max(map(int, existing_dirs), default=0) + 1

    def get_reference_run_dir(self, run_type: str) -> str:
        """Directory the next run copies its inputs from: the user's POSCAR
        directory for the first run, else the previous run."""
        counter = self.thermal_run_counter if run_type == "thermal" else self.run_counters["main"]
        if counter == 1:
            if self.user_poscar_path and os.path.exists(self.user_poscar_path):
                return os.path.dirname(self.user_poscar_path)
            return self.base_dir
        if run_type == "thermal":
            return os.path.join(self.run_dirs["thermal"], str(self.current_thermal_batch), str(counter - 1))
        return os.path.join(self.run_dirs["main"], str(max(1, counter - 1)))

    def _submit(self, current_dir: str, run_type: str, pending: bool) -> str:
        """Submit the run in current_dir; thermal runs join the current batch
        (and, if pending, the dirs submit_pending_thermal_batch submits)."""
        self.executor.submit_job(current_dir, run_type)
        if run_type == "thermal":
            self.current_thermal_batch_dirs.append(current_dir)
            self.thermal_run_counter += 1
            if pending:
                self._pending_thermal_dirs.append(current_dir)
        return current_dir

    def setup_and_run_vasp(self,
                        positions: np.ndarray,
                        run_type: str = "main",
                        *,
                        snapshots_per_batch: int | None = None,
                        start_new_batch: bool = False) -> str:
        """Set up and run VASP calculation."""
        if run_type not in self.run_dirs:
            raise ValueError(f"Invalid run type: {run_type!r}")

        max_snaps = snapshots_per_batch or self.snapshots_per_batch
        if run_type == "thermal":
            if start_new_batch or self.thermal_run_counter > max_snaps:
                self.start_new_thermal_batch(reference_positions=positions)
            batch_dir = os.path.join(self.run_dirs["thermal"], str(self.current_thermal_batch))
            current_dir = os.path.join(batch_dir, str(self.thermal_run_counter))
        else:
            next_idx = self._get_next_run_number(self.run_dirs["main"])
            self.run_counters["main"] = next_idx
            current_dir = os.path.join(self.run_dirs["main"], str(next_idx))
        os.makedirs(current_dir, exist_ok=True)

        if self.execution_mode == "vasp":
            if not (self.user_poscar_path and os.path.exists(self.user_poscar_path)):
                raise ValueError("user_poscar_path must be set for VASP execution mode")
            template_structure = read_structure(self.user_poscar_path)[0]
            new_structure = get_structure_from_positions(positions, template_structure)
            write_structure(os.path.join(current_dir, 'POSCAR'), new_structure)

            ref_dir = os.path.dirname(os.path.abspath(self.user_poscar_path))
            for fname in ['INCAR', 'KPOINTS', 'POTCAR']:
                dst = os.path.join(current_dir, fname)
                if not os.path.exists(dst):
                    src = self._find_vasp_input_file(fname, ref_dir, template_structure)
                    if src:
                        shutil.copy2(src, dst)
                    else:
                        self._generate_default_vasp_input(fname, current_dir, template_structure)
            return self._submit(current_dir, run_type, pending=True)

        # Other modes: inputs are copied from the reference run
        prev_dir = self.get_reference_run_dir(run_type)
        try:
            setup_next_vasp_run(prev_run_dir=prev_dir,
                            next_run_dir=current_dir,
                            positions=positions)
            return self._submit(current_dir, run_type, pending=self.execution_mode in ("stampede3", "anvil"))
        except Exception:
            shutil.rmtree(current_dir, ignore_errors=True)
            raise

    def start_new_thermal_batch(self, reference_positions: np.ndarray = None) -> str:
        """Begin the next batch of thermal-snapshot VASP runs."""
        self.current_thermal_batch += 1
        self.thermal_run_counter = 1
        batch_dir = os.path.join(self.run_dirs["thermal"], str(self.current_thermal_batch))
        os.makedirs(batch_dir, exist_ok=True)
        self.current_thermal_batch_dirs = []
        self.current_thermal_batch_info = None
        return batch_dir

    @staticmethod
    def _species(template_structure: Structure) -> List[str]:
        """Element symbols in order of first appearance."""
        return list(dict.fromkeys(str(site.specie) for site in template_structure))

    def _find_vasp_input_file(self, fname: str, poscar_ref_dir: str,
                               template_structure: Structure) -> Optional[str]:
        """First existing input file (INCAR, KPOINTS or POTCAR) among: in vasp_input_dir,
        temperature-specific names (INCAR_2600K), the plain name and species-suffixed
        POTCARs (POTCAR_ZrO, POTCAR_ZrO2); then the plain name in poscar_ref_dir."""
        candidates = []
        if self.vasp_input_dir and os.path.isdir(self.vasp_input_dir):
            vasp_dir = self.vasp_input_dir
            if fname == 'INCAR' and self.temperature is not None:
                for t in (int(self.temperature), self.temperature):
                    candidates += [os.path.join(vasp_dir, f'INCAR_{t}K'), os.path.join(vasp_dir, f'INCAR_{t}')]
            if fname == 'POTCAR':
                species_str = "".join(self._species(template_structure))
                candidates += [os.path.join(vasp_dir, f'POTCAR_{species_str}'),
                               os.path.join(vasp_dir, f'POTCAR_{species_str}2')]
            if fname in ('INCAR', 'KPOINTS', 'POTCAR'):
                candidates.append(os.path.join(vasp_dir, fname))
        candidates.append(os.path.join(poscar_ref_dir, fname))

        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return None

    def _generate_default_vasp_input(self, fname: str, run_dir: str,
                                       template_structure: Structure) -> None:
        """Write a default INCAR/KPOINTS (Gamma 1x1x1), or a POTCAR from pymatgen's
        pseudopotential library (VASP_PSP_DIR), into run_dir."""
        fpath = os.path.join(run_dir, fname)
        if fname == 'INCAR':
            incar = Incar({
                'SYSTEM': 'TD_SPF_calculation',
                'PREC': 'Accurate',
                'ENCUT': 520,
                'EDIFF': 1E-6,
                'IBRION': -1,
                'NSW': 0,
                'ISMEAR': 0,
                'SIGMA': 0.05,
                'LREAL': 'Auto',
                'ALGO': 'Normal',
                'NELM': 200,
                'LWAVE': False,
                'LCHARG': False,
            })
            incar.write_file(fpath)

        elif fname == 'KPOINTS':
            Kpoints.gamma_automatic(kpts=(1, 1, 1)).write_file(fpath)

        elif fname == 'POTCAR':
            try:
                from pymatgen.io.vasp import Potcar
                species = self._species(template_structure)
                Potcar(species).write_file(fpath)
            except Exception as e:
                logger.warning(f"  WARNING: POTCAR not found and could not be auto-generated: {e}")

    def submit_pending_thermal_batch(self) -> Any:
        """Submit all pending thermal calculations as a batch (batch modes only)."""

        if self.execution_mode not in ["stampede3", "anvil", "eam", "vasp"]:
            return None
        if not self._pending_thermal_dirs:
            logger.warning("  WARNING: _pending_thermal_dirs is empty!")
            return None
        batch_info = self.executor.submit_batch(self._pending_thermal_dirs)
        self.current_thermal_batch_info = batch_info
        self.current_thermal_batch_dirs = self._pending_thermal_dirs.copy()
        self._pending_thermal_dirs = []
        return batch_info

    def wait_for_current_thermal_batch(self, check_interval: int = 30) -> List[VASPRun]:
        """Wait for all jobs in the current thermal batch to complete."""
        if not self.current_thermal_batch_dirs:
            return []

        if self.execution_mode == "eam" and self.current_thermal_batch_info is None:
            if self._pending_thermal_dirs:
                logger.warning(f"  WARNING: {len(self._pending_thermal_dirs)} jobs still pending!")

        results = self.executor.wait_for_batch(
            self.current_thermal_batch_info,
            self.current_thermal_batch_dirs
        )
        self.current_thermal_batch_dirs.clear()
        self.current_thermal_batch_info = None
        return results

    def wait_for_completion(self, run_dir: str,
                          max_wait_time: int = 86400,
                          check_interval: int = 30) -> VASPRun:
        """Wait for a specific VASP job to complete."""
        if run_dir in self.current_thermal_batch_dirs and self.execution_mode == "stampede3":
            # A Stampede3 thermal run completes with its whole batch
            results = self.wait_for_current_thermal_batch(check_interval)
            for vr in results:
                if getattr(vr, 'run_dir', None) == run_dir:
                    return vr
            raise ValueError(f"Run directory {run_dir} not found in batch results")

        return self.executor.wait_for_completion(run_dir,
                                               max_wait_time=max_wait_time,
                                               check_interval=check_interval)
