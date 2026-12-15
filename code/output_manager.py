"""The run archive: one compressed file per run, <output-dir>/<run-name>.zip, holding everything the run produced.

Its members are .npy arrays (np.load opens the archive directly), .json objects and text files, grouped by what they
hold (docs/OUTPUTS.pdf lists every member):
  run.json          the run: script, version, command, options (with the values derived from the cell), numerics,
                    host, times, status, verdict
  POSCAR, FORCE_CONSTANTS, POSCAR_final, log.txt     the inputs as read, the end point, the console text
  walk.json, walk/  the search: the outer-step table, every accurate observation, every step on the GP2 surface
  cloud.json, cloud/   every thermal snapshot with its energy and forces
  gp1.json, gp1/, gp2.json, gp2/   every GP training: hyperparameters, loss history, model state
  modes.json, modes/   the Vineyard analysis: Hessians, modes, frequencies at the start minimum and the saddle
  state.json, state/   what --continuation restores
The archive is rewritten whole, atomically, at every checkpoint and at the end, so a run stopped at any moment leaves
its last checkpoint. Calculators that exchange files (VASP) work in <output-dir>/<run-name>/, scratch that the
archive does not need.
"""
import io
import json
import os
import socket
import sys
import time
import zipfile
from collections.abc import Mapping

import numpy as np

_run = None   # the process's archive (start() opens it)


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"{type(obj).__name__} is not JSON serializable")


def _decode(name, data):
    """A member's value: an array, a JSON object or text, by its extension."""
    if name.endswith('.npy'):
        return np.load(io.BytesIO(data), allow_pickle=False)
    if name.endswith('.json'):
        return json.loads(data)
    return data.decode()


class Archive:
    """The run's members, kept in memory and written whole by save().

    archive[name] = value stores an array as name.npy, a dictionary or list as name.json and text under the name
    as given (POSCAR, log.txt); archive[name] reads a member back under the same name."""

    def __init__(self, path):
        self.path = path
        self.members = {}
        self.console = io.StringIO()   # the console text, mirrored by start()
        if os.path.exists(path):
            with zipfile.ZipFile(path) as z:
                for info in z.infolist():
                    self.members[info.filename] = _decode(info.filename, z.read(info))
            self.console.write(self.members.pop('log.txt', ''))

    @staticmethod
    def _member(name, value):
        if isinstance(value, np.ndarray):
            return name + '.npy'
        if isinstance(value, str):
            return name
        return name + '.json'

    def __setitem__(self, name, value):
        self.members[self._member(name, value)] = value

    def __getitem__(self, name):
        for member in (name, name + '.npy', name + '.json'):
            if member in self.members:
                return self.members[member]
        raise KeyError(name)

    def __contains__(self, name):
        return any(m in self.members for m in (name, name + '.npy', name + '.json'))

    def group(self, name, **arrays):
        """Store arrays as name/<key>.npy."""
        for key, value in arrays.items():
            self[f'{name}/{key}'] = np.asarray(value)

    def view(self, prefix):
        """This archive seen under a prefix, so that several walks share one run (calculate_self_diffusion.py
        stores its minimisation as initial_minimum/walk/R where a runner with one walk writes walk/R)."""
        return _View(self, prefix)

    def save(self):
        """Write every member (atomically: a complete file replaces the previous one)."""
        tmp = f'{self.path}.{os.getpid()}'
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
            for name, value in self.members.items():
                if name.endswith('.npy'):
                    buf = io.BytesIO()
                    np.save(buf, value)
                    z.writestr(name, buf.getvalue())
                elif name.endswith('.json'):
                    z.writestr(name, json.dumps(value, indent=1, default=_json_default))
                else:
                    z.writestr(name, value)
            z.writestr('log.txt', self.console.getvalue())
        os.replace(tmp, self.path)


class _Tee:
    """stdout mirrored into the archive's console text."""

    def __init__(self, terminal, console):
        self.terminal, self.console = terminal, console

    def write(self, text):
        self.terminal.write(text)
        self.console.write(text)

    def flush(self):
        self.terminal.flush()

    def fileno(self):
        return self.terminal.fileno()


class _View:
    def __init__(self, archive, prefix):
        self.archive, self.prefix = archive, prefix

    def __setitem__(self, name, value):
        self.archive[self.prefix + name] = value

    def __getitem__(self, name):
        return self.archive[self.prefix + name]

    def __contains__(self, name):
        return self.prefix + name in self.archive

    def group(self, name, **arrays):
        self.archive.group(self.prefix + name, **arrays)

    def save(self):
        self.archive.save()


def start(base_dir=None, run_name=None, input_dir=None, resume=False):
    """Open the run's archive, <base_dir>/<run_name>.zip (default outputs/run_<date>_<time>.zip), mirror the console
    into it and write run.json's first fields. resume=True continues an existing archive (--continuation)."""
    global _run
    base_dir = os.path.abspath(base_dir or 'outputs')
    run_name = run_name or f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(base_dir, exist_ok=True)
    path = os.path.join(base_dir, run_name + '.zip')
    if resume and not os.path.exists(path):
        raise FileNotFoundError(f"--continuation: no archive {path}")
    if not resume and os.path.exists(path):
        os.remove(path)
    _run = Archive(path)
    _run.input_dir = os.path.abspath(input_dir) if input_dir else None
    _run.work = path[:-4]
    sys.stdout = _Tee(getattr(sys.stdout, 'terminal', sys.stdout), _run.console)
    run = _run['run'] if 'run' in _run else {}
    run.update(script=os.path.basename(sys.argv[0]), command=' '.join(sys.argv[1:]), host=socket.gethostname(),
               started=run.get('started', time.strftime('%Y-%m-%d %H:%M:%S')), status='running')
    _run['run'] = run
    return _run


def archive():
    """The process's archive (start() first)."""
    if _run is None:
        raise RuntimeError("no run started: call output_manager.start() first")
    return _run


def work_dir(*paths):
    """A path in the run's scratch directory <base_dir>/<run_name>/ (created), for calculators that exchange files."""
    path = os.path.join(archive().work, *paths)
    os.makedirs(path, exist_ok=True)
    return path


def input_path(*paths):
    """A path in the run's input directory (--input-dir, else the current directory)."""
    return os.path.join(archive().input_dir or os.getcwd(), *paths)


def finish(status='finished', **verdict):
    """Record the end of the run (status, duration, the verdict) and write the archive."""
    run = archive()['run']
    run.update(status=status, finished=time.strftime('%Y-%m-%d %H:%M:%S'), **verdict)
    archive().save()


class Run(Mapping):
    """A stored archive, read member by member on demand: Run(path)['walk/E'], Run(path)['run']['verdict'].

    Keys are the member names without .npy / .json; Run(path).files lists the members as stored."""

    def __init__(self, path):
        self.path = path
        self.zip = zipfile.ZipFile(path)
        self.files = self.zip.namelist()
        self._keys = {f[:-5] if f.endswith('.json') else f[:-4] if f.endswith('.npy') else f: f for f in self.files}

    def __getitem__(self, name):
        return _decode(self._keys[name], self.zip.read(self._keys[name]))

    def __iter__(self):
        return iter(self._keys)

    def __len__(self):
        return len(self._keys)

    def __repr__(self):
        return f"Run({self.path!r}: {len(self)} members)"


def load(path):
    """The stored archive at `path` (a .zip, or a directory holding one run's archive)."""
    if os.path.isdir(path):
        zips = sorted(f for f in os.listdir(path) if f.endswith('.zip'))
        if len(zips) != 1:
            raise FileNotFoundError(f"{path}: {len(zips)} archives, expected one")
        path = os.path.join(path, zips[0])
    return Run(path)


def pack(run_dir, path=None):
    """The archive of a run directory written by version 2.4 or earlier (python output_manager.py DIR...):
    its pickles, JSON and text files become the members of <DIR>.zip (or `path`); the thermal clouds of
    those runs hold positions only (their energies and forces were in the calculator directories), and
    the GP model states are absent (data_gp*/ was not kept). Returns the archive's path."""
    import pickle
    nan = lambda v: np.nan if v is None else v

    def pkl(*parts):
        f = os.path.join(run_dir, *parts)
        return pickle.load(open(f, 'rb')) if os.path.exists(f) else None

    a = Archive(path or run_dir.rstrip(os.sep) + '.zip')
    meta = json.load(open(os.path.join(run_dir, 'run_metadata.json')))
    p = meta['parameters']
    results = pkl('results', 'dual_gp_results_enhanced.pkl') or {}
    shift = -1750.0 if p.get('execution_mode') == 'eam' and (p.get('parallel_eam') or p.get('eam_potential_file')) else 0.0
    a['run'] = {'script': meta.get('script', 'run_tad.py'), 'packed_from': run_dir, 'version': '2.4', 'status': 'finished',
                'parameters': p, 'poscar_file': meta.get('poscar_file'), 'converged': results.get('converged'),
                'convergence_type': results.get('convergence_type'), 'outer_steps': results.get('outer_iterations'),
                'inner_steps': results.get('inner_iterations'), 'evaluations': results.get('obs_total'),
                'final_energy': results.get('final_energy'), 'migration_barrier': results.get('migration_barrier'),
                'migration_barrier_error': results.get('migration_barrier_error'),
                'gp1_training_failures': results.get('gp1_training_failures'),
                'legacy_energy_shift': shift}   # version 1.x shifted the EAM energies of this executor by it
    trajectory = pkl('dimer_runs', 'trajectory.pkl') or {}
    log = pkl('dimer_runs', 'relaxation_log.pkl') or []
    steps = [e for e in log if 'exit_reason' not in e]
    a['walk'] = {'table': trajectory.get('table_history', []),
                 'exits': [{'outer_iteration': e['outer_iteration'], 'inner_iterations': e['inner_iteration'],
                            'reason': e['exit_reason'], 'trust_region_radius': e.get('trust_region_radius')}
                           for e in log if 'exit_reason' in e],
                 'oscillations': [{k: v for k, v in e.items() if k != 'position'} for e in results.get('oscillation_events', [])],
                 'force_minima': results.get('force_minimum_events', [])}
    if results:
        E = np.asarray(results['E_all'], float)
        a.group('walk', R=np.asarray(results['R_all'], float), E=E.ravel(), G=np.asarray(results['G_all'], float),
                E_outer=np.asarray(results['E_R_acc'], float), F_outer=np.asarray(results['maxF_R_acc'], float),
                E_inner=np.asarray(results['E_R_gp'], float), F_inner=np.asarray(results['maxF_R_gp'], float))
        a.group('state', R=np.asarray(results['final_position'], float))
        a['run']['final_max_force'] = float(np.max(np.abs(results['final_forces'])))
    if steps:
        a.group('walk', steps=np.array([[e['outer_iteration'], e['inner_iteration'], e['energy'], e['max_force'],
                                          nan(e.get('curvature')), nan(e.get('trust_region_radius'))] for e in steps]),
                steps_R=np.array([e['position'] for e in steps]), steps_G=np.array([e['forces'] for e in steps]))
    clouds = [c for c in (pkl('thermal_snapshots.pkl') or []) if c.get('context') != 'thermal_noise_calculation']
    if clouds:
        a['cloud'] = [{'context': {'unspecified': 'evaluation'}.get(c['context'], c['context']), 'step': None} for c in clouds]
        a['cloud/positions'] = np.array([c['snapshots'] for c in clouds])
        f = os.path.join(run_dir, 'thermal_diagnostics.json')   # the referenced mean energy of each evaluation's cloud
        if os.path.exists(f):
            for c, d in zip([c for c in a['cloud'] if c['context'] != 'reference_establishment'], json.load(open(f))):
                c['energy_mean'] = d['energy_stats']['mean']
    for name in ('gp1', 'gp2'):
        d = pkl('gp_diagnostics', f'{name}_diagnostics.pkl')
        if d:
            a[name] = {'trainings': [{'points': t.get('n_training_points'), 'initial': t['hyperparameters'].get('initial_values'),
                                      'final': t['hyperparameters'].get('final_values'), 'errors': t.get('training_metrics'),
                                      'loss': t.get('loss_history', [])} for t in d.get('training_history', [])], 'layout': []}
    modes = pkl('dimer_runs', 'vineyard_normal_modes.pkl')
    if modes:
        names = {'pos_min_full': 'pos_min', 'pos_saddle_full': 'pos_saddle', 'masses_moving_amu': 'masses_amu',
                 'vineyard_not_computed_reason': 'not_computed'}
        skip = ('description', 'hessian_epsilon_angstrom', 'pos_min_moving', 'pos_saddle_moving', 'signs_min', 'signs_saddle',
                'n_moving', 'search_converged', 'vineyard_frequency_Hz')
        modes = {names.get(k, k): v for k, v in modes.items() if k not in skip}
        a['modes'] = {k: v for k, v in modes.items() if not isinstance(v, np.ndarray)}
        a.group('modes', **{k: v for k, v in modes.items() if isinstance(v, np.ndarray)})
        a['run']['vineyard_THz'] = modes.get('vineyard_frequency_THz')
    state = pkl('checkpoints', 'gp2_dimer_final.pkl') or pkl('checkpoints', 'gp2_dimer_latest.pkl')
    if state:
        a['state'] = {k: state.get(k) for k in ('iteration', 'converged', 'energy_reference', 'reference_set', 'obs_total',
                                                 'obs_initrot', 'num_es1', 'num_es2', 'min_force_achieved')}
        a.group('state', **{k: np.asarray(state[k], float) for k in ('R', 'orient', 'R_latest_conv', 'orient_latest_conv',
                                                                     'orient_initial') if state.get(k) is not None})
    for name, member in (('results/POSCAR_final', 'POSCAR_final'), ('POSCAR_symmetrised', 'POSCAR')):
        f = os.path.join(run_dir, name)
        if os.path.exists(f):
            a[member] = open(f, errors='replace').read()
    if os.path.exists(os.path.join(run_dir, 'std.out')):
        a.console.write(open(os.path.join(run_dir, 'std.out'), errors='replace').read())
    if 'POSCAR' not in a and meta.get('poscar_file') and os.path.exists(meta['poscar_file']):
        a['POSCAR'] = open(meta['poscar_file']).read()
    a.save()
    return a.path


if __name__ == '__main__':
    for directory in sys.argv[1:]:
        print(pack(directory))
