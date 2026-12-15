# TAD - Temperature-Aware Dimer

<img src="https://mirrors.creativecommons.org/presskit/buttons/88x31/png/by-nc-sa.png" alt="Creative Commons License" width="75"> [LICENSE](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.en)

This code has been developed by **Seyyedfaridoddin Fattahpour** under supervision of  Prof. **Sara Kadkhodaei**.

## What TAD is

TAD is a saddle-point search (a *dimer* method) that works on the
finite-temperature energy landscape instead of the 0 K one. It is meant for
diffusion transition states in strongly anharmonic solids, in particular solids
that are mechanically (phonon) unstable at 0 K, where ordinary 0 K forces give
the dimer nothing sensible to follow.

## Installation

Reference environment: Python 3.11, numpy 1.26.4, scipy 1.12.0, torch 2.0.1, gpytorch 1.11,
linear-operator 0.6, pymatgen 2024.2.8, ase 3.22.0, phonopy 2.23.1, matplotlib 3.8.2,
spglib 2.3.0. `requirements.txt` pins
exactly these direct dependencies (their own dependencies float); `environment.yml` is the
same recipe for conda, with the reference OpenBLAS build pinned: another BLAS/LAPACK build
changes the last bits of the force-constant eigenvectors, hence the thermal snapshots (the
physics is unchanged).

```bash
# pip, in a fresh Python 3.11 environment
python3.11 -m venv tad-env
tad-env/bin/python -m pip install -r requirements.txt

# or conda
conda env create -f environment.yml
conda activate tad
```

A C compiler is needed: phonopy 2.23.1 has no binary wheel on PyPI and pymatgen 2024.2.8
none for macOS x86_64, so pip builds them from source (on macOS the Xcode Command Line
Tools suffice). A shell that exports `CC`/`CXX`/`FC` pointing at a compiler that is not
there makes the build fail with `No such file or directory: '.../gcc'`: unset them. A
check, from the repository root:

```bash
python code/run_tad.py --version    # run_tad.py 2.5.0
```

Optional backends (none is needed for an EAM potential file, VASP or the toy models):

- `kimpy` 2.1.3 (conda-forge; it brings the kim-api) for OpenKIM models, `--kim-model MODEL`
  or the energy model `kim:MODEL`, through ASE's KIM calculator.
- LAMMPS for the `gaop` mode (the GAOP2 potential of ZrO2 and HfO2): the `lammps` Python
  module when importable, else an executable `lmp`, `lmp_serial` or `lmp_mpi` on the path.
  `run_stdep.py` takes `--execution-mode` from the energy model as `run_tad.py` does; with the
  GAOP2 LAMMPS input that is `gaop`, the s-TDEP loop with GAOP2 (give the perfect 2x2x2
  cell as both `--unitcell` and `--supercell`: TDEP's fit then takes seconds and the floor
  of the imaginary modes, which needs unit cell = supercell, applies).
- `fhi-vibes` 1.1.0 (module `vibes`) for `convert_tdep_fc_to_phonopy.py`, which `run_stdep.py`
  imports for the soft-mode floor, the soft-mode count and the phonopy `FORCE_CONSTANTS` of its
  final fit.
- TDEP's programs (`canonical_configuration`, `extract_forceconstants`) on the path for
  `run_stdep.py`.

macOS note: the code sets `KMP_DUPLICATE_LIB_OK=TRUE` before torch loads
(`gp_kernels.py`) to avoid the duplicate-OpenMP crash of conda builds.

**OpenKIM models on Apple silicon** (with an x86_64 Python under Rosetta the model must be
built for x86_64). The KIM installer calls CMake without arguments, which ignores `FC`/`CC`,
so give it a toolchain file through the environment:

    # kim_tc.cmake
    set(CMAKE_C_COMPILER /usr/bin/clang)
    set(CMAKE_CXX_COMPILER /usr/bin/clang++)
    set(CMAKE_Fortran_COMPILER <an x86_64 gfortran, e.g. conda's x86_64-apple-darwin13.4.0-gfortran>)
    set(CMAKE_OSX_SYSROOT <output of: xcrun --show-sdk-path>)
    set(CMAKE_OSX_ARCHITECTURES x86_64)
    set(CMAKE_SHARED_LINKER_FLAGS_INIT "-L<sdk>/usr/lib")   # likewise EXE_ and MODULE_

    export CMAKE_TOOLCHAIN_FILE=$PWD/kim_tc.cmake SDKROOT=$(xcrun --show-sdk-path)
    arch -x86_64 kim-api-collections-management install user SNAP__MD_536750310735_000
    arch -x86_64 kim-api-collections-management install user SNAP_ChenDengTran_2017_Mo__MO_698578166685_000

Apple's clang for C/C++ (conda's clang 18 headers fail on `__builtin_ctzg`); the
Fortran compiler is only probed by CMake; without the SDK path the link fails
(`library not found for -lm`).

The PolyMLP driver of bcc Hf, `PolyMLP__MD_367995833009_000`, needs C++14: unpack
its archive from openkim.org, change `set(CMAKE_CXX_STANDARD 11)` to 14 in its
`CMakeLists.txt`, and run the install command from the folder that holds the
unpacked driver.

## Quick start

The runners live in `code/` and are run from the repository root, `python code/<script>.py`.
A relative input name is looked up in `--input-dir` (default: `./inputs` when it exists, else
the POSCAR's directory; for `run_stdep.py` the current directory), then in the current
directory; a potential file is relative to the current directory. Results go to
`--output-dir` (default `./outputs`), one archive `<run-name>.zip` per run.

The potentials and structures used in the examples below are not part of the repository.

A complete run needs the POSCAR (a supercell with one vacancy), its force
constants, the temperature and the energy model, here an OpenKIM model; every
other option has a default, and the defaults that depend on the system are
derived from the cell and printed at the start of the run:

```bash
python code/run_tad.py --poscar-file inputs/POSCAR --force-constants-file inputs/FORCE_CONSTANTS \
    --temperature 1300 --kim-model EAM_Dynamo_MendelevAckland_2007_Zr__MO_537826574817_000 \
    --output-dir outputs --run-name zr_1300K --seed 0
```

`--execution-mode` selects how energies and forces are computed (by default
from the energy model: `gaop` for a LAMMPS input given as
`--eam-potential-file`, `eam` for any other potential file or a `--kim-model`,
else `mpi`):

| Mode | What it does | What it needs |
|---|---|---|
| `mock` | random energies/forces, no calculator (dry runs) | nothing |
| `mpi` | runs VASP with `mpirun -np 64` (or `--mpi-command`) in each run directory, waits for it | VASP on the path (`--vasp-command`, default `vasp_gam`); INCAR, KPOINTS, POTCAR **and** job.sh next to the POSCAR |
| `vasp` | local VASP executor: with GPUs, thermal snapshots run in batches over the detected GPUs; without GPUs, MPI with `--mpi-command` as the launcher | VASP on the path; inputs from `--vasp-input-dir` (also `INCAR_<T>K`, `POTCAR_<species>`), then next to the POSCAR; missing ones are generated |
| `slurm` | submits `job.sh` found in each run directory with `sbatch` and polls for the OUTCAR | SLURM; INCAR, KPOINTS, POTCAR and job.sh next to the POSCAR |
| `stampede3`, `anvil` | direct execution on a TACC Stampede3 node, or SLURM submission on Purdue Anvil | being on that machine; INCAR, KPOINTS, POTCAR and job.sh next to the POSCAR |
| `eam` | an EAM potential file or an OpenKIM model through ASE, in this process | `--eam-potential-file` (a `.eam.fs` / `.eam.alloy` file) or `--kim-model` with kim-api installed; `--parallel-eam` evaluates the snapshots in a thread pool (`--eam-n-workers`) |
| `gaop` | the GAOP2 potential (ZrO2, HfO2) through LAMMPS, an ASE calculator in this process | the `lammps` Python module, else a LAMMPS executable on the path; `--eam-potential-file` pointing at the LAMMPS potential file |
| `ase` | any ASE calculator, made once and evaluated in this process | `--eam-potential-file` with `kim:MODEL`, `eam:FILE` or `FILE.py:CLASS` (an ASE calculator class in FILE, made without arguments); `code/examples/` holds settings files for Quantum ESPRESSO and LAMMPS |

A VASP run with the local executor and the VASP inputs in `inputs/vasp`:

```bash
python code/run_tad.py --poscar-file inputs/POSCAR --force-constants-file inputs/FORCE_CONSTANTS \
    --temperature 2600 --execution-mode vasp --vasp-command vasp_std --vasp-input-dir inputs/vasp \
    --output-dir outputs
```

Re-start an interrupted run from its last checkpoint with the same command
plus `--continuation` (and the same `--run-name`). The continued run resumes after the
last completed outer step, keeps the GP1 energy reference and appends to the archive's
console text; `--max-dimer-steps` then counts the additional steps.

`python code/run_tad.py --help` lists every option with its default.

### The three systems of the study

bcc Mo, bcc Zr and cubic ZrO2 with one vacancy, ten seeds (`--seed 0` to `9`) at each temperature,
every other option at its default. Each temperature has its own cell at the potential's lattice
constant at that temperature and its own force constants (`POSCAR_<T>`, `FORCE_CONSTANTS_<T>`,
here in `inputs/<system>/`). The Mo force constants are the 0 K Hessian of the relaxed cell; the Zr
and ZrO2 ones are temperature-dependent (self-consistent harmonic) force constants.

```bash
# bcc Mo (SNAP, OpenKIM): 200, 300, 1400, 1800 and 2200 K
python code/run_tad.py --poscar-file inputs/mo/POSCAR_1400 --force-constants-file inputs/mo/FORCE_CONSTANTS_1400 \
    --temperature 1400 --kim-model SNAP_ChenDengTran_2017_Mo__MO_698578166685_000 \
    --output-dir outputs/mo/T1400 --run-name s0 --seed 0

# bcc Zr (EAM, OpenKIM): 1300 to 1800 K in steps of 100 K
python code/run_tad.py --poscar-file inputs/zr/POSCAR_1300 --force-constants-file inputs/zr/FORCE_CONSTANTS_1300 \
    --temperature 1300 --kim-model EAM_Dynamo_MendelevAckland_2007_Zr__MO_537826574817_000 \
    --output-dir outputs/zr/T1300 --run-name s0 --seed 0

# cubic ZrO2 with an oxygen vacancy (GAOP2 through LAMMPS): 2600, 2800, 2900 and 3000 K
python code/run_tad.py --poscar-file inputs/zro2/POSCAR_2600 --force-constants-file inputs/zro2/FORCE_CONSTANTS_2600 \
    --temperature 2600 --eam-potential-file inputs/zro2/gaop2.lammps \
    --output-dir outputs/zro2/T2600 --run-name s0 --seed 0
```

Temperature-dependent force constants of a cell come from `run_stdep.py` with the same calculator.
The cell is its own TDEP unit cell and supercell (copied to `infile.ssposcar` and `infile.ucposcar`
in the current directory); the loop starts from `--max-frequency`, fits second-order force constants
within 6 Å and stops when, between steps, the mean potential energy changes by less than 5 meV/atom and the
force-constant norm by less than 0.5 %. The phonopy `FORCE_CONSTANTS` lands next to the TDEP output. The options
below are those of the study's sTDEP runs (`--max-frequency 25 --qpoint-grid 3 3 3 --snapshots 400`
for ZrO2, with `--eam-potential-file inputs/zro2/gaop2.lammps` in place of the KIM model):

```bash
python code/run_stdep.py --supercell infile.ssposcar --unitcell infile.ucposcar --temperature 1300 \
    --kim-model EAM_Dynamo_MendelevAckland_2007_Zr__MO_537826574817_000 \
    --max-frequency 6 --qpoint-grid 5 5 5 --rc2 6 --rc3 -1 \
    --snapshots 100 --steps 8 --min-steps 3 --snapshot-increment 50 --max-snapshots 500 \
    --convergence-threshold 0.005 --fc-convergence --fc-convergence-threshold 0.005 \
    --output-dir outputs/zr/fc --run-name T1300
```

## Inputs

| File | Purpose |
|---|---|
| `POSCAR` | a supercell with one vacancy, with the moving atoms relaxed (TAD starts from a minimum) and the others on ideal lattice sites, so that the end of the jump is the image of its start; the jump, the moving atoms and the jump symmetry are derived from it, and it is the template for every calculator run |
| `FORCE_CONSTANTS` | phonopy-format force constants of the same supercell; GP1 draws its thermal snapshots from these phonon modes (`convert_tdep_fc_to_phonopy.py` converts TDEP output) |
| `INCAR`, `KPOINTS`, `POTCAR` | VASP modes only. Looked up in `--vasp-input-dir` first (also as `INCAR_2600K`, `POTCAR_ZrO2`), then next to the POSCAR |
| `job.sh` | the `slurm` and `anvil` modes submit it with `sbatch` from each run directory |
| EAM / GAOP potential file, ASE calculator | `eam` and `gaop` modes, path given with `--eam-potential-file`; `ase` mode, the calculator given the same way (`kim:MODEL`, `eam:FILE` or `FILE.py:CLASS`) |

## Outputs

Every run writes one file, the run archive `<output-dir>/<run-name>.zip`: a zip of NumPy
arrays, JSON objects and text members grouped by purpose. To look at a run:

```bash
unzip -l outputs/zr_1300K.zip                 # the members
unzip -p outputs/zr_1300K.zip run.json        # options and verdict: converged, steps, evaluations, barrier, nu*
unzip -p outputs/zr_1300K.zip log.txt         # the console text
PYTHONPATH=code python -c "from output_manager import load; r = load('outputs/zr_1300K.zip'); print(r['walk']['table'][-1], r['walk/E'])"
```

| Member | What it holds |
|---|---|
| `run.json` | the options (with the values derived from the cell), the jumps into the vacancy, the host and times, and the verdict: `converged`, `outer_steps`, `evaluations`, `calculations`, `final_energy`, `final_max_force`, `migration_barrier` ± `migration_barrier_error`, `vineyard_THz`, and `warnings` when the converged barrier is below 1.5 k_B T |
| `walk.json`, `walk/*` | one row per outer step (GP1, GP2 and accurate energies and forces, dimer curvature, exit reason), every accurate observation and every step on the GP2 surface |
| `cloud.json`, `cloud/*` | every thermal snapshot with its energy and forces |
| `cloud_end.json`, `cloud_end/*` | the two clouds the barrier is measured on, at the minimum and at the saddle |
| `gp1.json`, `gp1/states`, `gp2.json`, `gp2/states` | every GP training: hyperparameters, loss history, training errors and the model's parameters |
| `modes.json`, `modes/*` | the Vineyard analysis: Hessians, modes and frequencies at the start minimum and the saddle |
| `state.json`, `state/*` | what `--continuation` restores |
| `POSCAR`, `FORCE_CONSTANTS`, `POSCAR_final`, `log.txt` | the inputs as read, the end point, the console text |

Energies of the walk are relative to the thermal average at the start (`energy_reference`
in `run.json`); the cloud energies are the calculator's raw values. The archive is written
whole, atomically, at every `--checkpoint-interval` outer steps and at the end.

## Secondary search methods

The same inputs and the same run archive as `run_tad.py`; each has its own `--help`.

| Script | Method |
|---|---|
| `run_pure_dimer.py` | dimer on the backend forces directly, no GP |
| `run_minimizer.py` | local minimisation (FIRE, steepest descent, ...) to find the minimum next to a saddle |
| `run_pure_neb.py` | nudged elastic band on the backend forces |
| `run_gp2_neb.py` | NEB on a GP2 surrogate |
| `run_tad.py --temperature 0` | the GP2-accelerated dimer on the bare surface: no cloud, no GP1 |
| `run_pure_dimer_toy.py`, `run_gp2_dimer_toy.py`, `run_dual_gp_toy.py` | the three methods on 2-D analytic potentials (`potentials_toy_models.py`) |
| `run_stdep.py` | iterative stochastic TDEP (s-TDEP) force constants with the same calculators as `run_tad.py` |
| `convert_tdep_fc_to_phonopy.py` | TDEP `infile.forceconstant` (with `infile.ucposcar`, `infile.ssposcar`) to phonopy `FORCE_CONSTANTS` |

## Repository map

The modules of `code/`, a flat directory (the groups below are roles, not sub-folders).

**Main pipeline**

| File | Role |
|---|---|
| `run_tad.py` | command line, input resolution, moving-atom detection, the backend, the header and verdict |
| `walker_tad.py` | the TAD search loop (GP1 evaluation, GP2 training, dimer walk, Vineyard frequency); `save()` writes the archive, `restore()` continues from it |
| `walker_common.py` | methods shared by the GP dimer walkers and by the full-system walkers |
| `dimer.py` | the dimer optimiser (rotation and translation steps) |
| `gp_base.py` | the GP surrogate base class on gpytorch: training, prediction, likelihood |
| `gp_kernels.py` | the atomic RBF kernels and gpytorch model classes |
| `gp1_model.py` | GP1: thermal snapshot generation and evaluation, the clouds |
| `gp2_model.py` | GP2: the surrogate the dimer walks on |
| `trgp1_model.py` | thermodynamic-residence GP1: heat capacity and thermal noise estimate |
| `thermal_sampling_utils.py` | normal sampling used for the snapshots |
| `phonon_unfolding.py` | reads the force constants with phonopy |
| `atomic_structure.py` | moving/frozen atom bookkeeping and interatomic distance helpers |
| `constants.py` | physical constants (CODATA 2018) |
| `numerics.py` | the registry of numerical settings behind the `--legacy` / `--fix` options every script accepts |
| `output_manager.py` | the run archive: writing, reading, continuation |
| `runner_common.py` | mass vector, nearest-neighbour and vacancy-jump helpers shared by the runners |

**Force/energy backends**

| File | Role |
|---|---|
| `vasp_interface.py` | what the walkers call: energy and forces of a position, snapshot queueing and harvesting |
| `ase_calculator.py` | the ASE calculator of `kim:MODEL`, `eam:FILE`, `gaop:FILE` or `FILE.py:CLASS`; evaluation in this process, a thread pool with `--parallel-eam` |
| `gaop_executor.py` | the GAOP2 potential through LAMMPS as an ASE calculator |
| `vasp_manager.py` | the VASP modes: creates the run directories under `<output-dir>/<run-name>/vasp_runs/`, copies or generates the inputs, picks the executor |
| `vasp_executors.py` | mock, MPI, SLURM, Stampede3, Anvil and local VASP executors |

**Secondary methods, toy models, phonons**

| File | Role |
|---|---|
| `run_pure_dimer.py`, `walker_pure_dimer.py` | dimer without GP |
| `run_minimizer.py`, `walker_minimizer.py`, `minimizer.py` | local minimisation |
| `run_pure_neb.py`, `walker_pure_neb.py`, `run_gp2_neb.py`, `walker_gp2_neb.py` | NEB without and with GP2 |
| `potentials_toy_models.py`, `toy_model_interface.py`, `run_*_toy.py`, `walker_*_toy.py` | 2-D analytic potentials and the three methods on them |
| `run_stdep.py`, `process.py`, `convert_tdep_fc_to_phonopy.py` | s-TDEP force constants, the OUTCAR collector of the TDEP workflow, the TDEP to phonopy converter |

## Reference / Citation

Please cite the following works if you use any part of this code, workflow, or data:

1. **Seyyedfaridoddin Fattahpour, Sara Kadkhodaei** (2026). *Finite Temperature Diffusion Transition States in Strongly Anharmonic Solids*. Under preparation.

2. **Seyyedfaridoddin Fattahpour, Sara Kadkhodaei** (2024). Improving ab initio diffusion calculations in materials through Gaussian process regression. *Physical Review Materials* **8**, 013804. [DOI: 10.1103/PhysRevMaterials.8.013804](https://doi.org/10.1103/PhysRevMaterials.8.013804)

3. **Seyyedfaridoddin Fattahpour et al.** (2022). Understanding the role of anharmonic phonons in diffusion of bcc metals. *Physical Review Materials* **6**, 023803. [DOI: 10.1103/PhysRevMaterials.6.023803](https://doi.org/10.1103/PhysRevMaterials.6.023803)

## License

This work is licensed under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)**. See the `LICENSE` file for the full legal text.

You may share and adapt this material for non-commercial purposes, provided that you give appropriate credit, link to the license, indicate if changes were made, and distribute any adapted material under the same license.

License deed: [https://creativecommons.org/licenses/by-nc-sa/4.0/](https://creativecommons.org/licenses/by-nc-sa/4.0/)

Until October 2026 the `LICENSE` file held the CC0 1.0 text, which contradicted this statement; it now holds the CC BY-NC-SA 4.0 legal code that this README has always named.
