"""Executors that run VASP (or a stand-in) in prepared run directories.

VASPExecutor is the interface every backend implements (submit_job,
wait_for_completion, submit_batch, wait_for_batch). This module holds the mock
executor (random numbers, for smoke tests), direct MPI execution, SLURM
submission, the Stampede3 and Anvil cluster executors and the local
multi-directory VASP executor. The EAM, GAOP and ASE executors live in their own
modules; vasp_manager.VASPManager picks one per --execution-mode.
"""
import logging
from typing import Optional, List, Dict, Any
import json
import subprocess
import os
import time
import shutil
import numpy as np
from abc import ABC, abstractmethod
from pymatgen.io.vasp import Poscar

logger = logging.getLogger(__name__)

class VASPExecutor(ABC):
    """Abstract base class for VASP execution strategies."""
    
    @abstractmethod
    def submit_job(self, run_dir: str, run_type: str) -> Any:
        """Submit a VASP job."""
        pass
    
    @abstractmethod
    def wait_for_completion(self, run_dir: str, job_info: Any = None, **kwargs) -> Any:
        """Wait for job completion and return results."""
        pass
    
    @abstractmethod
    def submit_batch(self, run_dirs: List[str]) -> Any:
        """Submit multiple jobs as a batch."""
        pass
    
    @abstractmethod
    def wait_for_batch(self, batch_info: Any, run_dirs: List[str]) -> List[Any]:
        """Wait for batch completion and return results."""
        pass

    # OUTCAR text that marks a finished calculation (the Stampede3 and local
    # executors also accept 'Total CPU time used').
    COMPLETION_MARKERS = ('General timing and accounting informations',)

    def _is_calculation_complete(self, run_dir: str) -> bool:
        """Check if VASP calculation has completed successfully."""
        try:
            with open(os.path.join(run_dir, 'OUTCAR'), 'r') as f:
                outcar_content = f.read()
        except Exception:
            return False
        return any(marker in outcar_content for marker in self.COMPLETION_MARKERS)

    def _parse_when_complete(self, run_dir: str) -> Any:
        """Wait (polling every 5 s) until run_dir is complete, then parse it."""
        while not self._is_calculation_complete(run_dir):
            time.sleep(5)
        from vasp_manager import VASPRun
        return VASPRun(run_dir)


def _sbatch(run_dir: str) -> str:
    """Submit run_dir/job.sh with sbatch; return the SLURM job id."""
    cwd = os.getcwd()
    try:
        os.chdir(run_dir)
        result = subprocess.run(['sbatch', 'job.sh'], capture_output=True, text=True)
    finally:
        os.chdir(cwd)
    if result.returncode != 0:
        raise RuntimeError(f"SLURM submission failed: {result.stderr}")
    # Output like "Submitted batch job 12345"
    return result.stdout.strip().split()[-1]


def detect_hpc_system() -> str:
    """Name of the HPC system we run on: "stampede3", "anvil", "bridges2" or "unknown"."""
    # Check TACC_SYSTEM for Stampede3
    if os.environ.get('TACC_SYSTEM', '').lower() == 'stampede3':
        return 'stampede3'
    
    # Check hostname for Anvil
    hostname = os.environ.get('HOSTNAME', '').lower()
    if 'anvil' in hostname:
        return 'anvil'
    
    # Check for Anvil-specific environment
    if any(env.startswith('ANVIL') for env in os.environ):
        return 'anvil'
    
    # Check SLURM cluster name
    cluster_name = os.environ.get('SLURM_CLUSTER_NAME', '').lower()
    if 'anvil' in cluster_name:
        return 'anvil'
    elif 'stampede' in cluster_name:
        return 'stampede3'
    elif 'bridges' in cluster_name:
        return 'bridges2'
    
    # Check for PSC (Pittsburgh Supercomputing Center) for Bridges-2
    if 'PSC' in os.environ or 'BRIDGES' in os.environ:
        return 'bridges2'
    
    # Try to detect from module system
    try:
        result = subprocess.run(['module', 'list'], capture_output=True, text=True)
        module_output = result.stdout + result.stderr
        if 'TACC' in module_output:
            return 'stampede3'
        elif 'anvil' in module_output.lower():
            return 'anvil'
    except Exception:
        pass
    
    return 'unknown'

class MockVASPExecutor(VASPExecutor):
    """Mock VASP executor for testing - generates fake results instantly."""
    
    def __init__(self, user_poscar_path: str):
        self.user_poscar_path = user_poscar_path
        
    def submit_job(self, run_dir: str, run_type: str) -> None:
        """Create mock output files immediately."""
        self._create_mock_vasp_output(run_dir)

    def wait_for_completion(self, run_dir: str, job_info: Any = None, **kwargs) -> Any:
        """Instant return for mock runs."""
        from vasp_manager import VASPRun  # here: vasp_manager imports this module
        return VASPRun(run_dir)

    def submit_batch(self, run_dirs: List[str]) -> None:
        """Create mock outputs for all directories."""
        for run_dir in run_dirs:
            self._create_mock_vasp_output(run_dir)

    def wait_for_batch(self, batch_info: Any, run_dirs: List[str]) -> List[Any]:
        """Return mock results for all directories."""
        from vasp_manager import VASPRun
        return [VASPRun(run_dir) for run_dir in run_dirs]

    def _create_mock_vasp_output(self, run_dir: str) -> None:
        """Generate fake VASP output files with random energy + forces."""
        template = Poscar.from_file(self.user_poscar_path).structure
        n_atoms = len(template)
        mock_forces = np.random.uniform(-0.5, 0.5, (n_atoms, 3))
        total_energy = -123.0 + np.random.uniform(-2.0, 2.0)

        with open(os.path.join(run_dir, "OUTCAR"), "w") as f:
            f.write("POSITION                                       TOTAL-FORCE (eV/Angst)\n")
            f.write("----------------------------------------------------\n")
            for fx, fy, fz in mock_forces:
                f.write(f"  0.000000  0.000000  0.000000   {fx:.6f}  {fy:.6f}  {fz:.6f}\n")
            f.write("----------------------------------------------------\n")
            f.write("FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\n")
            f.write(f"free  energy   TOTEN  =       {total_energy: .8f} eV\n")
            f.write("General timing and accounting informations\n")
        shutil.copy(self.user_poscar_path, os.path.join(run_dir, "CONTCAR"))


class MPIVASPExecutor(VASPExecutor):
    """Regular MPI VASP executor for systems like Bridges2."""
    
    def __init__(self, mpi_command: str = "mpirun -np 64", vasp_command: str = "vasp_gam"):
        self.mpi_command = mpi_command
        self.vasp_command = vasp_command
        self.active_jobs = {}  # run_dir -> subprocess.Popen
        
    def submit_job(self, run_dir: str, run_type: str) -> subprocess.Popen:
        """Submit VASP job using mpirun; its output goes to vasp.out in run_dir."""
        cwd = os.getcwd()
        try:
            os.chdir(run_dir)
            cmd = f"{self.mpi_command} {self.vasp_command}"
            # a file, not a pipe: nothing reads a pipe, and a job blocks once it is full
            with open('vasp.out', 'w') as out:
                process = subprocess.Popen(cmd, shell=True, stdout=out, stderr=subprocess.STDOUT)
            self.active_jobs[run_dir] = process
            return process
        finally:
            os.chdir(cwd)
    
    def wait_for_completion(self, run_dir: str, job_info: Any = None, 
                          max_wait_time: int = 86400, check_interval: int = 30) -> Any:
        """Wait for VASP job to complete."""
        process = job_info or self.active_jobs.get(run_dir)
        
        if process:
            process.wait()
            del self.active_jobs[run_dir]
            self._stop_on_failure([(run_dir, process)])
        
        # Verify calculation completed
        start_time = time.time()
        while not self._is_calculation_complete(run_dir):
            if time.time() - start_time > max_wait_time:
                raise TimeoutError(f"VASP job in {run_dir} did not complete within {max_wait_time/3600:.1f} hours")
            time.sleep(check_interval)

        from vasp_manager import VASPRun
        return VASPRun(run_dir)

    def submit_batch(self, run_dirs: List[str]) -> List[subprocess.Popen]:
        """Submit multiple jobs in parallel."""
        return [self.submit_job(run_dir, 'thermal') for run_dir in run_dirs]

    def wait_for_batch(self, batch_info: Any, run_dirs: List[str]) -> List[Any]:
        """Wait for all processes in batch to complete (the ones submit_job started for
        run_dirs: VASPManager's mpi mode passes no batch_info)."""
        jobs = [(run_dir, self.active_jobs.pop(run_dir)) for run_dir in run_dirs if run_dir in self.active_jobs]
        for _, process in jobs:
            process.wait()
        self._stop_on_failure(jobs)
        return [self._parse_when_complete(run_dir) for run_dir in run_dirs]

    @staticmethod
    def _stop_on_failure(jobs: List[tuple]) -> None:
        """Raise if a finished job (run_dir, process) failed: its OUTCAR never completes,
        so waiting for it would hang the run."""
        failed = [f"{run_dir} (exit code {process.returncode})" for run_dir, process in jobs
                  if process.returncode != 0]
        if failed:
            raise RuntimeError(f"VASP failed in {', '.join(failed)}; see vasp.out there")


class SLURMVASPExecutor(VASPExecutor):
    """SLURM-based VASP executor for systems with regular SLURM access."""
    
    def __init__(self):
        self.active_jobs = {}  # run_dir -> job_id
        
    def submit_job(self, run_dir: str, run_type: str) -> str:
        """Submit VASP job to SLURM queue."""
        job_script = os.path.join(run_dir, 'job.sh')
        if not os.path.exists(job_script):
            raise FileNotFoundError(f"Job script not found: {job_script}")
        job_id = _sbatch(run_dir)
        self.active_jobs[run_dir] = job_id
        return job_id
    
    def wait_for_completion(self, run_dir: str, job_info: Any = None,
                          max_wait_time: int = 86400, check_interval: int = 30) -> Any:
        """Wait for SLURM job to complete."""
        job_id = job_info or self.active_jobs.get(run_dir)
        
        if job_id:
            # Wait for SLURM job
            while not self._is_slurm_job_complete(job_id):
                time.sleep(check_interval)
            
            del self.active_jobs[run_dir]
        
        # Verify calculation completed
        start_time = time.time()
        while not self._is_calculation_complete(run_dir):
            if time.time() - start_time > max_wait_time:
                raise TimeoutError(f"VASP job in {run_dir} did not complete")
            time.sleep(check_interval)
        from vasp_manager import VASPRun
        return VASPRun(run_dir)
    
    def submit_batch(self, run_dirs: List[str]) -> List[str]:
        """Submit multiple jobs individually."""
        return [self.submit_job(run_dir, 'thermal') for run_dir in run_dirs]

    def wait_for_batch(self, batch_info: Any, run_dirs: List[str]) -> List[Any]:
        """Wait for all jobs in batch to complete."""
        for job_id in batch_info or []:
            while not self._is_slurm_job_complete(job_id):
                time.sleep(30)
        for run_dir in run_dirs:
            self.active_jobs.pop(run_dir, None)
        return [self._parse_when_complete(run_dir) for run_dir in run_dirs]
    
    def _is_slurm_job_complete(self, job_id: str) -> bool:
        """Check if a SLURM job has completed."""
        try:
            result = subprocess.run(['squeue', '-j', job_id, '-h'], 
                                  capture_output=True, text=True)
            return len(result.stdout.strip()) == 0
        except Exception:
            return True


class Stampede3VASPExecutor(VASPExecutor):
    """Executor for Stampede3 that runs VASP directly on allocated compute nodes."""

    COMPLETION_MARKERS = VASPExecutor.COMPLETION_MARKERS + ('Total CPU time used',)
    
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.pending_thermal_dirs = []
        self.current_thermal_batch_dirs = []
        
        # Detect number of allocated nodes from SLURM environment
        self.num_nodes = self._get_allocated_nodes()
        self.processes_per_node = 48  # Stampede3 SKX nodes have 48 cores
        
    
    def _get_allocated_nodes(self) -> int:
        """Number of nodes allocated to the current SLURM job."""
        if 'SLURM_JOB_NUM_NODES' in os.environ:
            return int(os.environ['SLURM_JOB_NUM_NODES'])
        elif 'SLURM_NNODES' in os.environ:
            return int(os.environ['SLURM_NNODES'])
        else:
            logger.warning("Warning: Could not detect number of allocated nodes, defaulting to 1")
            return 1
    
    def submit_job(self, run_dir: str, run_type: str) -> None:
        """Queue job for execution (thermal runs) or execute immediately (dimer runs)."""
        if run_type == 'thermal':
            self.pending_thermal_dirs.append(run_dir)
        else:
            # Dimer runs execute immediately on all nodes
            self._run_vasp_on_nodes(run_dir, self.num_nodes)
    
    def wait_for_completion(self, run_dir: str, job_info: Any = None, **kwargs) -> Any:
        """For dimer runs, VASP has already completed. Just parse results."""
        max_wait = kwargs.get('max_wait_time', 300)
        start_time = time.time()
        
        while not self._is_calculation_complete(run_dir):
            if time.time() - start_time > max_wait:
                raise TimeoutError(f"VASP calculation in {run_dir} did not complete within {max_wait}s")
            time.sleep(5)

        from vasp_manager import VASPRun
        return VASPRun(run_dir)
    
    def submit_batch(self, run_dirs: List[str]) -> None:
        """Execute pending thermal calculations in parallel batches."""
        if not run_dirs:
            run_dirs = self.pending_thermal_dirs
        
        if not run_dirs:
            return None
        
        self.current_thermal_batch_dirs = run_dirs.copy()
        self.pending_thermal_dirs = []
        
        
        # Process in batches based on number of available nodes
        for i in range(0, len(run_dirs), self.num_nodes):
            batch = run_dirs[i:i + self.num_nodes]
            
            # Run VASP jobs in parallel
            processes = []
            for j, run_dir in enumerate(batch):
                proc = self._start_vasp_on_node_subset(run_dir, j, 1)
                processes.append((run_dir, proc))
            
            # Wait for all processes in this batch to complete
            for run_dir, proc in processes:
                proc.wait()
                if proc.returncode == 0:
                    pass
                else:
                    if os.path.exists(os.path.join(run_dir, 'vasp.err')):
                        with open(os.path.join(run_dir, 'vasp.err'), 'r') as f:
                            logger.warning(f"    Error: {f.read()}")
    
    def wait_for_batch(self, batch_info: Any, run_dirs: List[str]) -> List[Any]:
        """Parse results from completed thermal calculations."""
        results = []
        failed_runs = []
        
        for i, run_dir in enumerate(run_dirs):
            
            if self._is_calculation_complete(run_dir):
                try:
                    from vasp_manager import VASPRun
                    vr = VASPRun(run_dir)
                    vr.run_dir = run_dir
                    results.append(vr)
                except Exception:
                    failed_runs.append(run_dir)
            else:
                failed_runs.append(run_dir)
        
        if failed_runs:
            logger.warning(f"\nWarning: {len(failed_runs)} calculations failed:")
            for run_dir in failed_runs[:5]:  # Show first 5
                pass
            if len(failed_runs) > 5:
                pass
        
        self.current_thermal_batch_dirs = []
        return results
    
    def _run_vasp_on_nodes(self, run_dir: str, num_nodes: int) -> None:
        """Run VASP using multiple nodes and wait for completion."""
        proc = self._start_vasp_on_node_subset(run_dir, 0, num_nodes)
        proc.wait()
        
        if proc.returncode != 0:
            raise RuntimeError(f"VASP failed with return code {proc.returncode}")
    
    def _start_vasp_on_node_subset(self, run_dir: str, node_offset: int, num_nodes: int) -> subprocess.Popen:
        """Start VASP on num_nodes nodes from node_offset on (ibrun rank offset)."""
        cmd = ['ibrun',
               '-n', str(num_nodes * self.processes_per_node),
               '-o', str(node_offset * self.processes_per_node),
               'vasp_gam']
        with open(os.path.join(run_dir, 'vasp.out'), 'w') as out, \
                open(os.path.join(run_dir, 'vasp.err'), 'w') as err:
            return subprocess.Popen(cmd, cwd=run_dir, stdout=out, stderr=err,
                                    env={**os.environ, 'OMP_NUM_THREADS': '1'})


class AnvilVASPExecutor(VASPExecutor):
    """Anvil executor: submits run_dir/job.sh (the one beside the POSCAR) with sbatch and batches the thermal jobs."""
    
    def __init__(self):
        self.active_jobs = {}  # run_dir -> job_id
        self.pending_thermal_dirs = []
        self.current_thermal_batch_info = None
        self.current_thermal_batch_dirs = []
        
    def submit_job(self, run_dir: str, run_type: str) -> str:
        """Submit VASP job to SLURM queue on Anvil."""
        
        if not os.path.exists(os.path.join(run_dir, 'job.sh')):   # the job.sh beside the POSCAR, copied by VASPManager
            raise FileNotFoundError(f"Job script not found: {os.path.join(run_dir, 'job.sh')}")

        # Every job type is submitted immediately (like Bridges2)
        job_id = _sbatch(run_dir)
        self.active_jobs[run_dir] = job_id

        # Thermal jobs are collected as a batch later
        if run_type == 'thermal':
            self.pending_thermal_dirs.append(run_dir)
            self.current_thermal_batch_dirs.append(run_dir)
            if self.current_thermal_batch_info is None:
                self.current_thermal_batch_info = {}
            self.current_thermal_batch_info[run_dir] = job_id
        return job_id
    
    def wait_for_completion(self, run_dir: str, job_info: Any = None,
                          max_wait_time: int = 86400, check_interval: int = 30) -> Any:
        """Wait for SLURM job to complete."""
        job_id = job_info or self.active_jobs.get(run_dir)
        
        if job_id:
            # Wait for SLURM job
            start_time = time.time()
            while not self._is_slurm_job_complete(job_id):
                if time.time() - start_time > max_wait_time:
                    raise TimeoutError(f"Job {job_id} did not complete within {max_wait_time/3600:.1f} hours")
                time.sleep(check_interval)
            
            self.active_jobs.pop(run_dir, None)

        # Verify calculation completed
        start_time = time.time()
        while not self._is_calculation_complete(run_dir):
            if time.time() - start_time > 300:  # 5 minute timeout for file completion
                raise TimeoutError(f"VASP output in {run_dir} not complete after job finished")
            time.sleep(5)
        from vasp_manager import VASPRun
        return VASPRun(run_dir)
    
    def submit_batch(self, run_dirs: List[str]) -> Dict[str, str]:
        """For Anvil, jobs are already submitted individually, just return the job IDs."""
        
        # Since jobs were already submitted in submit_job, just return the collected info
        if self.current_thermal_batch_info:
            self.pending_thermal_dirs = []
            return self.current_thermal_batch_info
        
        logger.warning("  WARNING: No batch info found")
        return {}
    
    def wait_for_batch(self, batch_info: Any, run_dirs: List[str]) -> List[Any]:
        """Wait for all jobs in batch to complete."""
        job_ids = batch_info or self.current_thermal_batch_info
        
        
        if not job_ids:
            logger.warning("ERROR: No job IDs to wait for!")
            return []
        
        
        completed = set()
        start_time = time.time()
        max_wait = 3600  # 1 hour max for thermal calculations
        
        while len(completed) < len(job_ids):
            for run_dir, job_id in job_ids.items():
                if run_dir in completed:
                    continue
                
                if self._is_slurm_job_complete(job_id):
                    completed.add(run_dir)
            
            if time.time() - start_time > max_wait:
                logger.warning(f"Warning: Timeout waiting for jobs. {len(completed)}/{len(job_ids)} completed.")
                break
            
            if len(completed) < len(job_ids):
                time.sleep(30)  # Check every 30 seconds
        
        for run_dir in job_ids:
            self.active_jobs.pop(run_dir, None)
        
        # Wait a bit for file system sync
        time.sleep(5)
        
        results = []
        failed_runs = []
        for run_dir in run_dirs:
            if run_dir not in completed:
                logger.warning(f"  Warning: {run_dir} did not complete")
                failed_runs.append(run_dir)
                continue
            
            # Wait for OUTCAR to be complete
            wait_count = 0
            while not self._is_calculation_complete(run_dir) and wait_count < 60:
                time.sleep(2)
                wait_count += 1
            
            if not self._is_calculation_complete(run_dir):
                failed_runs.append(run_dir)
                continue
            
            try:
                from vasp_manager import VASPRun
                vr = VASPRun(run_dir)
                vr.run_dir = run_dir
                results.append(vr)
            except Exception:
                failed_runs.append(run_dir)
        
        if failed_runs:
            logger.warning(f"\nWarning: {len(failed_runs)} calculations failed or incomplete")
        
        self.current_thermal_batch_info = None
        self.current_thermal_batch_dirs = []
        
        
        return results
    # Same queue check as the generic SLURM executor.
    _is_slurm_job_complete = SLURMVASPExecutor._is_slurm_job_complete


class VASPLocalExecutor(VASPExecutor):
    """GPU-aware executor for running VASP locally using mpirun.

    Distributes VASP calculations across available GPUs:
    - Thermal snapshots: 1 job per GPU in parallel (1 MPI rank each).
    - Dimer/main runs: all GPUs together (1 MPI rank per GPU).
    No MPS daemon is used – each VASP process owns its GPU exclusively.
    """

    MPIRUN_PATH = "/opt/nvidia/hpc_sdk/Linux_x86_64/23.11/comm_libs/12.3/openmpi4/openmpi-4.1.5/bin/mpirun"
    OPAL_PREFIX = "/opt/nvidia/hpc_sdk/Linux_x86_64/23.11/comm_libs/12.3/openmpi4/openmpi-4.1.5"
    VASP_DIR = "/opt/vasp/vasp.6.3.0/bin"

    # GPU + static-calc INCAR overrides
    GPU_INCAR_SETTINGS = {
        'ALGO': 'Normal',       # Blocked Davidson – most stable on GPU
        'LREAL': 'Auto',        # Real-space projection
        'NCORE': '1',           # 1 core per orbital band for GPU
        'NSIM': '8',            # Bands optimised simultaneously
    }

    # Files removed before a retry
    RETRY_CLEANUP_FILES = [
        'WAVECAR', 'CHGCAR', 'CHG', 'vasprun.xml', 'OUTCAR',
        'OSZICAR', 'CONTCAR', 'EIGENVAL', 'DOSCAR', 'PCDAT',
        'XDATCAR', 'IBZKPT', 'REPORT', 'vasp.out', 'vasp.err',
        'job_info.json',
    ]

    MAX_RETRIES = 3
    COMPLETION_MARKERS = VASPExecutor.COMPLETION_MARKERS + ('Total CPU time used',)

    def __init__(self,
                 vasp_command: str = "vasp_gam",
                 mpi_command: Optional[str] = None,
                 num_mpi_ranks: int = 1,
                 user_poscar_path: Optional[str] = None,
                 gpu_ids: Optional[List[int]] = None,
                 batch_size: Optional[int] = None):
        self.vasp_command = vasp_command
        self.user_poscar_path = user_poscar_path
        self.active_jobs: Dict[str, str] = {}

        self.vasp_path = self._find_binary(
            vasp_command,
            [f"{self.VASP_DIR}/{vasp_command}",
             f"/opt/vasp/bin/{vasp_command}",
             f"/usr/local/bin/{vasp_command}"])
        self.mpi_path = mpi_command or self._find_binary(
            "mpirun",
            [self.MPIRUN_PATH, "/usr/local/bin/mpirun"])

        self.gpu_ids = list(gpu_ids) if gpu_ids is not None else self._detect_gpus()
        self.num_gpus = len(self.gpu_ids)

        if self.num_gpus > 0:
            self.batch_size = batch_size or 50
            self.ranks_per_job = 1          # 1 MPI rank per GPU (standard for GPU VASP)
        else:
            self.batch_size = 1
            self.ranks_per_job = num_mpi_ranks

        self._rr_counter = 0  # round-robin GPU assignment of single jobs
        self._kill_stale_mps()


    @staticmethod
    def _find_binary(name: str, search_paths: List[str]) -> str:
        for p in search_paths:
            if os.path.exists(p):
                return p
        try:
            r = subprocess.run(['which', name], capture_output=True, text=True, timeout=5)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip()
        except Exception:
            pass
        logger.warning(f"  WARNING: Could not locate {name}, will rely on PATH")
        return name

    @staticmethod
    def _detect_gpus() -> List[int]:
        """Detect available NVIDIA GPUs via nvidia-smi."""
        try:
            r = subprocess.run(
                ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                ids = [int(x.strip()) for x in r.stdout.strip().split('\n')]
                return ids
        except Exception:
            pass
        return []

    @staticmethod
    def _kill_stale_mps() -> None:
        """Kill any leftover MPS daemon that can block CUDA init."""
        try:
            subprocess.run(['pkill', '-9', '-f', 'nvidia-cuda-mps'],
                           capture_output=True, timeout=5)
        except Exception:
            pass

    def _prepare_incar_for_gpu(self, run_dir: str) -> None:
        """Add GPU-optimal settings to the INCAR copy in *run_dir*.

        Only touches ALGO, LREAL, NCORE, NSIM — all other user-provided
        INCAR tags are left exactly as-is.
        """
        incar_path = os.path.join(run_dir, 'INCAR')
        if not os.path.exists(incar_path):
            return

        with open(incar_path, 'r') as f:
            lines = f.readlines()

        new_lines = []
        updated_keys: set = set()

        for line in lines:
            stripped = line.upper().strip()
            parts = stripped.replace('=', ' ').split()
            key = parts[0] if parts else None
            if stripped.startswith(('!', '#')) or key not in self.GPU_INCAR_SETTINGS:
                new_lines.append(line)
            else:
                new_lines.append(f'{key} = {self.GPU_INCAR_SETTINGS[key]}\n')
                updated_keys.add(key)

        # Append any GPU settings not already present
        missing = set(self.GPU_INCAR_SETTINGS) - updated_keys
        if missing:
            new_lines.append('\n! GPU settings (added automatically)\n')
            for key in sorted(missing):
                new_lines.append(f'{key} = {self.GPU_INCAR_SETTINGS[key]}\n')

        with open(incar_path, 'w') as f:
            f.writelines(new_lines)

    def _make_env(self, gpu_id: Optional[int] = None,
                  all_gpus: bool = False) -> Dict[str, str]:
        """Copy of os.environ with the GPU / MPI variables set and no MPS ones."""
        env = os.environ.copy()
        env.pop('CUDA_MPS_PIPE_DIRECTORY', None)
        env.pop('CUDA_MPS_LOG_DIRECTORY', None)
        if all_gpus:
            env['CUDA_VISIBLE_DEVICES'] = ','.join(str(g) for g in self.gpu_ids)
        elif gpu_id is not None:
            env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        env['OMP_NUM_THREADS'] = '1'
        env['OPAL_PREFIX'] = self.OPAL_PREFIX
        env['OMPI_ALLOW_RUN_AS_ROOT'] = '1'
        env['OMPI_ALLOW_RUN_AS_ROOT_CONFIRM'] = '1'
        return env

    def _start_vasp_async(self, run_dir: str, gpu_id: int) -> subprocess.Popen:
        """Launch VASP asynchronously on a single GPU, return Popen handle."""
        self._prepare_incar_for_gpu(run_dir)
        env = self._make_env(gpu_id=gpu_id)
        cmd = f"{self.mpi_path} -np {self.ranks_per_job} {self.vasp_path}"

        out_f = open(os.path.join(run_dir, 'vasp.out'), 'w')
        err_f = open(os.path.join(run_dir, 'vasp.err'), 'w')

        proc = subprocess.Popen(cmd, shell=True, cwd=run_dir,
                                stdout=out_f, stderr=err_f, env=env)
        proc._out_file = out_f
        proc._err_file = err_f
        proc._run_dir = run_dir
        proc._gpu_id = gpu_id
        proc._start_time = time.time()
        return proc

    def _finish_vasp_async(self, proc: subprocess.Popen) -> str:
        """Wait for an async VASP process and return 'COMPLETED' or 'FAILED'."""
        proc.wait()
        proc._out_file.close()
        proc._err_file.close()
        elapsed = time.time() - proc._start_time
        status = "COMPLETED" if proc.returncode == 0 else "FAILED"
        self.active_jobs[proc._run_dir] = status.lower()

        info = {"status": status, "run_dir": proc._run_dir,
                "gpu_id": proc._gpu_id, "mpi_ranks": self.ranks_per_job,
                "elapsed_seconds": elapsed}
        with open(os.path.join(proc._run_dir, 'job_info.json'), 'w') as f:
            json.dump(info, f, indent=2)
        return status

    def _run_vasp_single_gpu(self, run_dir: str) -> str:
        """Run a single VASP job on one GPU (blocking), assigned round-robin."""
        self._prepare_incar_for_gpu(run_dir)
        gpu_id = self.gpu_ids[self._rr_counter % self.num_gpus] if self.num_gpus else 0
        self._rr_counter += 1
        env = self._make_env(gpu_id=gpu_id)
        cmd = f"{self.mpi_path} -np {self.ranks_per_job} {self.vasp_path}"

        out_f = os.path.join(run_dir, 'vasp.out')
        err_f = os.path.join(run_dir, 'vasp.err')
        with open(out_f, 'w') as out, open(err_f, 'w') as err:
            p = subprocess.Popen(cmd, shell=True, cwd=run_dir,
                                 stdout=out, stderr=err, env=env)
            p.wait()

        status = "COMPLETED" if p.returncode == 0 else "FAILED"
        if status == "FAILED":
            msg = ""
            try:
                with open(err_f) as f:
                    msg = f.read()[:500]
            except Exception:
                pass
            logger.warning(f"  WARNING: VASP {status} (rc={p.returncode}) in {run_dir}")
            if msg:
                pass
        else:
            pass
        self.active_jobs[run_dir] = status.lower()
        return status

    def _run_parallel_on_gpus(self, run_dirs: List[str],
                              retry_attempt: int = 0) -> Dict[str, dict]:
        """Run *run_dirs* in parallel batches across GPUs."""
        results: Dict[str, dict] = {}

        for batch_start in range(0, len(run_dirs), self.batch_size):
            batch = run_dirs[batch_start:batch_start + self.batch_size]

            # Assign GPUs round-robin and launch
            active: List[subprocess.Popen] = [
                self._start_vasp_async(rd, self.gpu_ids[i % self.num_gpus] if self.num_gpus else 0)
                for i, rd in enumerate(batch)]

            # Poll until all are done
            while active:
                still_running = []
                for proc in active:
                    if proc.poll() is None:
                        still_running.append(proc)
                    else:
                        st = self._finish_vasp_async(proc)
                        results[proc._run_dir] = {'status': st,
                                                   'run_dir': proc._run_dir}
                active = still_running
                if active:
                    time.sleep(5)

        # Retry failed jobs
        failed = [rd for rd, info in results.items() if info['status'] == 'FAILED']
        missing = [rd for rd in run_dirs if rd not in results]
        to_retry = failed + missing

        if to_retry and retry_attempt < self.MAX_RETRIES:
            for rd in to_retry:
                self._cleanup_failed_run(rd)
            results.update(self._run_parallel_on_gpus(to_retry, retry_attempt + 1))
        elif to_retry:
            logger.warning(f"  WARNING: {len(to_retry)} jobs still failed after "
                  f"{self.MAX_RETRIES} retries")

        return results

    def _cleanup_failed_run(self, run_dir: str) -> None:
        """Remove VASP output files before retrying."""
        for fname in self.RETRY_CLEANUP_FILES:
            fpath = os.path.join(run_dir, fname)
            if os.path.exists(fpath):
                try:
                    os.remove(fpath)
                except OSError:
                    pass

    def submit_job(self, run_dir: str, run_type: str) -> None:
        """Submit a VASP job.

        Thermal runs are queued for parallel batch execution.
        Main/dimer runs are executed immediately using all GPUs.
        """
        if run_type == 'thermal':
            self.active_jobs[run_dir] = 'queued'
            return
        self._run_vasp_single_gpu(run_dir)

    def wait_for_completion(self, run_dir: str, job_info: Any = None,
                            **kwargs) -> Any:
        """Return parsed results (job already finished)."""
        if not self._is_calculation_complete(run_dir):
            raise RuntimeError(
                f"VASP calculation not complete in {run_dir}. "
                "Check vasp.err for details.")
        from vasp_manager import VASPRun
        return VASPRun(run_dir)

    def submit_batch(self, run_dirs: List[str]) -> Dict[str, dict]:
        """Execute thermal snapshots in GPU-parallel batches."""
        if not run_dirs:
            return {}

        results = self._run_parallel_on_gpus(run_dirs)

        return results

    def wait_for_batch(self, batch_info: Any, run_dirs: List[str]) -> List[Any]:
        """Parse VASPRun objects from completed calculations."""
        results = []
        failed_runs = []

        for run_dir in run_dirs:
            if self._is_calculation_complete(run_dir):
                try:
                    from vasp_manager import VASPRun
                    vr = VASPRun(run_dir)
                    vr.run_dir = run_dir
                    results.append(vr)
                except Exception:
                    failed_runs.append(run_dir)
            else:
                failed_runs.append(run_dir)

        if failed_runs:
            logger.warning(f"\nWARNING: {len(failed_runs)}/{len(run_dirs)} "
                  "calculations failed or incomplete")

        return results
