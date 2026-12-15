"""GPSurrogateModel: training, prediction and saving of the atomic GP models.

Base class of GP1 and GP2. train() fits either the multitask model (energy
and forces as correlated tasks, MultitaskGPModel_rbf_atomic) or the model with
derivative observations (GPModelWithDerivatives_rbf_atomic); get_likelihood()
builds the noise model (fixed thermal noise for GP1, trainable for GP2, or the
heteroscedastic / Student-t variants); predict() returns energies, forces and
their variances. Every training leaves its record in `trainings` (points, initial and
final hyperparameters, loss history, training-set errors, seconds) and the model's
state in `states`; the walker writes both to the run archive.
The module also holds the toy-model trainer used by the 2-D walkers.
"""
import logging
import time
import numpy as np
import numpy.typing as npt
# gp_kernels is imported first: it sets KMP_DUPLICATE_LIB_OK before torch loads.
from gp_kernels import MultitaskGPModel_rbf_atomic, GPModelWithDerivatives_rbf_atomic
import torch
import gpytorch
from gpytorch.priors import NormalPrior, LogNormalPrior
from typing import List, Optional, Tuple, Dict

from atomic_structure import calculate_atomic_distance_measure
import numerics

# L1 (docs/NUMERICAL_NOTES.pdf): lower bound of the GP2 kernel length scales, in the units of
# the inverse-distance descriptor (1/Å); one 0.25 Å walker step changes 1/r by about 0.05/Å
# per pair, 0.3 is where the ZrO2 replays' force error stops falling (docs/NUMERICAL_NOTES.pdf)
LENGTH_SCALE_FLOOR = 0.3

torch.set_default_dtype(torch.float64)
logger = logging.getLogger(__name__)


def _as_numpy(a):
    return a.numpy() if hasattr(a, 'numpy') else np.asarray(a)


def _hp_values(hp):
    """The four hyperparameters of an initialize_hyperparameters() dict as floats/lists."""
    return {'magnitude': float(hp['magnitude']), 'lengthscales': hp['lengthscales'].tolist(),
            'energy_noise': float(hp['energy_noise']), 'force_noise': float(hp['force_noise'])}


def _floored_noise(noise, minimum_noise):
    """|noise| as (force, energy), raised to |minimum_noise| when that is given."""
    force_noise_val, energy_noise_val = abs(float(noise[0])), abs(float(noise[1]))
    if minimum_noise is not None:
        min_force_noise, min_energy_noise = abs(float(minimum_noise[0])), abs(float(minimum_noise[1]))
        force_noise_val = max(force_noise_val, min_force_noise)
        energy_noise_val = max(energy_noise_val, min_energy_noise)
    return force_noise_val, energy_noise_val


def model_state(model):
    """The model's learned parameters and buffers (its likelihood's included) as float arrays, by name;
    the constraint bounds and prior settings, which never change, are left out."""
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()
            if '_constraint' not in k and '_prior' not in k}


def pack_states(states):
    """A list of model_state() dicts of one layout as (one row per state, [[name, shape], ...])."""
    layout = [[k, list(v.shape)] for k, v in states[0].items()]
    return np.array([np.concatenate([s[k].ravel() for k, _ in layout]) for s in states]), layout


def unpack_state(row, layout):
    """One row of pack_states() back into a {name: array} dict (torch.load_state_dict takes tensors of it)."""
    state, k = {}, 0
    for name, shape in layout:
        n = int(np.prod(shape))
        state[name] = row[k:k + n].reshape(shape)
        k += n
    return state


def _set_task_noises(likelihood, energy_noise, force_noise, num_tasks, dtype, device,
                     trainable, strict_batch_check=True):
    """Write per-task noise values (task 0 = energy, others = forces) into a
    gpytorch multitask likelihood through its constraint, and set whether they train.

    strict_batch_check: when the likelihood carries a leading batch dimension,
    only copy if that dimension is 1 (the historical behaviour at most call sites).
    If the likelihood has no raw_task_noises the call is a no-op, and the
    requires_grad flag is then only changed when trainable=True.
    """
    noise_values_per_task = torch.full((num_tasks,), force_noise, dtype=dtype, device=device)
    noise_values_per_task[0] = energy_noise
    if hasattr(likelihood, 'raw_task_noises') and hasattr(likelihood, 'raw_task_noises_constraint'):
        raw_values = likelihood.raw_task_noises_constraint.inverse_transform(noise_values_per_task)
        with torch.no_grad():
            if likelihood.raw_task_noises.shape == raw_values.shape:
                likelihood.raw_task_noises.data.copy_(raw_values)
            elif likelihood.raw_task_noises.dim() == raw_values.dim() + 1 and \
                    (not strict_batch_check or likelihood.raw_task_noises.shape[0] == 1):
                likelihood.raw_task_noises.data.copy_(raw_values.unsqueeze(0))
        likelihood.raw_task_noises.requires_grad_(trainable)
    elif trainable and hasattr(likelihood, 'raw_task_noises'):
        likelihood.raw_task_noises.requires_grad_(True)


class _EarlyStopping:
    """Stopping rule of the Adam loops: the loss changed by less than 1e-6 per epoch
    over the last `window` epochs, or (after epoch 500) it has not improved by 1e-5
    for `patience` epochs. Call once per epoch with the loss history and the epoch."""

    def __init__(self, window=10, patience=50):
        self.window, self.patience = window, patience
        self.best_loss, self.counter = float('inf'), 0

    def __call__(self, loss_history, j):
        if len(loss_history) > self.window:
            # Average loss change per epoch over the window
            if abs(loss_history[-1] - loss_history[-self.window]) / self.window < 1e-6:
                return True
        if loss_history[-1] < self.best_loss - 1e-5:
            self.best_loss, self.counter = loss_history[-1], 0
        else:
            self.counter += 1
        return self.counter >= self.patience and j > 500


class GPSurrogateModel(object):
    """Base class of the GP surrogate models (GP1, GP2) of the potential energy surface
    and its forces; `model` and `likelihood` hold the trained gpytorch objects."""
    def __init__(
            self,
            min_epoch: int = 10000,
            model_type: str = 'MultitaskGPModel',
            atomic_info: Optional[Dict] = None,
            use_gpu: bool = False
        ) -> None:
        """min_epoch: upper bound on Adam iterations (historical name). Both models may
        stop earlier (_EarlyStopping; legacy derivative training stops after its first
        iteration, D1). atomic_info: structure information of the moving atoms."""
        torch.set_default_dtype(torch.float64)  # very important
        self.device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        self.epoch = min_epoch
        self.model_type = model_type
        self.model = None
        self.likelihood = None
        self.atomic_info = atomic_info
        self.energy_reference = None  # For energy referencing
        self.trainings = []   # one record per training (see _record)
        self.states = []      # the model's parameters after each training (model_state)

    def _correction(self, name: str, switch: Optional[str] = None) -> bool:
        """Whether numerical correction `name` (numerics.py) applies to this model.

        A per-model switch attribute (`switch`, e.g. negate_derivative_forces) set by
        the caller wins; then the owning walker's set (self.numerical_fixes, given by
        WalkerTAD); otherwise the process-wide set from numerics.py.
        """
        if switch is not None and getattr(self, switch, None) is not None:
            return bool(getattr(self, switch))
        own = getattr(self, 'numerical_fixes', None)
        return numerics.enabled(name) if own is None else name in own

    def _is_gp1(self, model_name):
        return "GP1" in self.__class__.__name__ or model_name == "GP1"

    def set_current_iteration(self, iteration: int):
        """Set the current iteration number for tracking."""
        self.current_iteration = iteration

    def _prepare_training_tensors(self, training_data: List[any]) -> tuple:
        """Check [positions, energies, forces] against the moving-atom count; return the
        float64 tensors on the device and the numpy arrays: (x, y, g, x_np, y_np, g_np)."""
        x_np, y_np, g_np = (_as_numpy(a) for a in training_data)
        n_moving = len(self.atomic_info["moving_indices"])
        expected_dim = n_moving * 3
        for name, data in (("Position", x_np), ("Force", g_np)):
            if data.shape[1] != expected_dim:
                raise ValueError(
                    f"{name} dimension mismatch. Expected {expected_dim} "
                    f"(3*{n_moving} moving atoms), got {data.shape[1]}"
                )
        x = torch.tensor(x_np, dtype=torch.float64).to(self.device)
        y = torch.tensor(y_np, dtype=torch.float64).reshape(-1).to(self.device)
        g = torch.tensor(g_np, dtype=torch.float64).to(self.device)
        return x, y, g, x_np, y_np, g_np

    def _record(self, points, hp_init, final_hyperparams, thermal_noise, loss_history):
        """Append this training's record and model state (trainings, states)."""
        self.trainings.append({
            'points': int(points), 'seconds': round(time.time() - self._started, 2),
            'thermal_noise': list(thermal_noise) if thermal_noise else None,
            'initial': _hp_values(hp_init), 'final': final_hyperparams,
            'errors': getattr(self, '_last_training_metrics', None),
            'loss': [float(v) for v in loss_history]})
        self.states.append(model_state(self.model))

    # --- multitask model (energy and force components as correlated tasks) ---

    def _build_multitask_model(self, g, minimum_noise, model_name, thermal_noise, training_data, x, y):
        """Build the likelihood and MultitaskGPModel_rbf_atomic with data-driven initial
        hyperparameters, priors and constraints, and move both to the device."""
        stacked_y_g = torch.cat([y.unsqueeze(1), g], dim=1)
        hp_init, energy_range, range_x = self.initialize_hyperparameters(training_data)
        likelihood = self.get_likelihood(x, stacked_y_g, thermal_noise, model_name, minimum_noise)
        num_tasks = stacked_y_g.shape[1]
        likelihood.num_tasks = num_tasks
        model = MultitaskGPModel_rbf_atomic(
            train_x=x,
            train_y=stacked_y_g,
            likelihood=likelihood,
            conf_info=self.atomic_info
        )

        base_kernel = model.covar_module.data_covar_module
        with torch.no_grad():
            # raw values set directly (log), not through the constraint transform
            base_kernel.raw_magnitude.data = torch.log(torch.tensor([hp_init['magnitude']], dtype=torch.float64, device=self.device))
            base_kernel.raw_lengthscale.data = torch.log(torch.tensor(hp_init['lengthscales'], dtype=torch.float64, device=self.device))
        base_kernel.raw_magnitude.requires_grad = True
        base_kernel.register_prior('magnitude_prior', NormalPrior(0.0, max(1.0, energy_range/3)), 'raw_magnitude')
        base_kernel.raw_lengthscale.requires_grad = True
        base_kernel.register_prior('lengthscale_prior', NormalPrior(0.0, max(1.0, range_x/3)), 'raw_lengthscale')
        for param in model.parameters():
            param.requires_grad_(True)

        if thermal_noise is None:
            likelihood.noise.fill_(hp_init['energy_noise'])
            if hasattr(likelihood, 'raw_task_noises'):
                noise_values = torch.full((num_tasks,), hp_init['force_noise'], dtype=torch.float64, device=self.device)
                noise_values[0] = hp_init['energy_noise']
                if hasattr(likelihood, 'raw_task_noises_constraint'):
                    likelihood.raw_task_noises.data = likelihood.raw_task_noises_constraint.inverse_transform(noise_values)

        if hasattr(base_kernel, 'raw_magnitude_constraint'):
            base_kernel.raw_magnitude_constraint = gpytorch.constraints.Interval(
                0.01 * hp_init['magnitude'],
                100 * hp_init['magnitude']
            )
        if not self._is_gp1(model_name) and self._correction('length-scale-floor'):
            # L1: with a length scale far below one walker step GP2 reverts to its prior
            # (G1: the harmonic surface) between observations
            base_kernel.raw_lengthscale_constraint = gpytorch.constraints.GreaterThan(LENGTH_SCALE_FLOOR)

        if model_name == "GP1" and getattr(self, '_use_heteroscedastic', False):
            # One trainable noise level per task (not input-dependent despite the
            # name), with a log-normal prior (see NUMERICAL_NOTES H1).
            if hasattr(likelihood, 'raw_task_noises'):
                if hasattr(self, '_heteroscedastic_init_noise'):
                    force_noise, energy_noise = self._heteroscedastic_init_noise
                    mean_noise = (force_noise + energy_noise) / 2.0
                else:
                    mean_noise = 0.1
                noise_prior = LogNormalPrior(loc=torch.log(torch.tensor(mean_noise)), scale=1.0)
                likelihood.raw_task_noises.requires_grad = True
                if self._correction('heteroscedastic-prior'):
                    # H1 (docs/NUMERICAL_NOTES.pdf): the log-normal prior belongs on the
                    # (positive) noise; on the raw parameter it fails in the first
                    # training iteration and GP1 is never trained
                    likelihood.register_prior('noise_prior', noise_prior, lambda m: m.task_noises,
                                              lambda m, v: m._set_task_noises(v))
                else:
                    likelihood.register_prior('noise_prior', noise_prior, lambda m: m.raw_task_noises)

        model = model.to(self.device)
        likelihood = likelihood.to(self.device)
        return base_kernel, hp_init, likelihood, model, num_tasks, stacked_y_g

    def _optimise_multitask(self, likelihood, model, model_name, thermal_noise):
        """Adam on the exact marginal log likelihood with loss-slope / patience early
        stopping (failures are logged); installs the model and likelihood on self."""
        model.train()
        likelihood.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

        # GP1 with fixed thermal noise: freeze the task noises and drop them from the optimizer
        if model_name == "GP1" and thermal_noise is not None and getattr(self, 'noise_model', 'fixed') == "fixed":
            if hasattr(likelihood, 'raw_task_noises'):
                likelihood.raw_task_noises.requires_grad_(False)
                for group in optimizer.param_groups:
                    group['params'] = [p for p in group['params'] if p is not likelihood.raw_task_noises]

        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
        loss_history = []
        converged = _EarlyStopping()
        try:
            for j in range(self.epoch):
                optimizer.zero_grad()
                output = model(model.train_inputs[0])
                loss = -mll(output, model.train_targets)
                loss.backward()
                optimizer.step()
                loss_history.append(loss.item())
                if converged(loss_history, j):
                    break
        except Exception as e:
            # Training failed: keep whatever state the model reached (historical
            # behaviour) but say so loudly instead of silently.
            logger.error(f"{model_name} training loop aborted: {e}", exc_info=True)

        self.model = model = model.to(self.device)
        self.likelihood = likelihood = likelihood.to(self.device)
        return likelihood, loss_history, model

    def _log_multitask_training(self, base_kernel, hp_init, likelihood, loss_history, thermal_noise, training_data, x_np):
        """Training errors, final hyperparameters and noise values, recorded in `trainings`."""
        self._calculate_training_metrics(training_data)
        final_hyperparams = {
            'magnitude': float(base_kernel.magnitude.detach().cpu().numpy()),
            'lengthscales': base_kernel.lengthscale.detach().cpu().numpy().tolist(),
        }
        if hasattr(likelihood, 'noise'):
            final_hyperparams['energy_noise'] = float(likelihood.noise.detach().cpu().numpy())
        if hasattr(likelihood, 'raw_task_noises'):
            # task 0 is the energy, tasks 1+ the force components
            task_noises_np = likelihood.raw_task_noises_constraint.transform(likelihood.raw_task_noises).detach().cpu().numpy()
            if len(task_noises_np) > 0:
                final_hyperparams['energy_noise'] = float(task_noises_np[0])
            if len(task_noises_np) > 1:
                final_hyperparams['force_noise'] = float(task_noises_np[1])
            final_hyperparams['all_task_noises'] = task_noises_np.tolist()
        self._record(len(x_np), hp_init, final_hyperparams, thermal_noise, loss_history)

    def _train_multitask(self, prep, minimum_noise, model_name, thermal_noise, training_data) -> 'GPSurrogateModel':
        """Train the MultitaskGPModel_rbf_atomic model (energy + force tasks)."""
        x, y, g, x_np, y_np, g_np = prep
        base_kernel, hp_init, likelihood, model, num_tasks, stacked_y_g = self._build_multitask_model(g, minimum_noise, model_name, thermal_noise, training_data, x, y)
        likelihood, loss_history, model = self._optimise_multitask(likelihood, model, model_name, thermal_noise)
        self._log_multitask_training(base_kernel, hp_init, likelihood, loss_history, thermal_noise, training_data, x_np)
        return self

    # --- model with derivative observations ---

    def _derivative_training_data(self, g, x, y):
        """One observation row per energy and per gradient component (-force) of every
        point. Returns the 0/1 derivative indicator (column 0 = energy, k = d/dx_k), the
        repeated positions, positions + indicator, and the targets."""
        n_data, n_dims = x.shape
        train_x = x.repeat_interleave(n_dims + 1, dim=0)
        train_y = torch.cat([y.unsqueeze(1), -g], dim=1).reshape(-1)
        derivative_indicator = torch.eye(n_dims + 1).repeat(n_data, 1)
        return derivative_indicator, train_x, torch.cat([train_x, derivative_indicator], dim=1), train_y

    def _build_derivative_model(self, model_name, positions, thermal_noise, train_x_augmented, train_y, training_data):
        """Likelihood, GPModelWithDerivatives_rbf_atomic and data-driven initial
        hyperparameters (fixed thermal noise for GP1); returns (hp_init, is_gp1)."""
        n_data, n_dims = positions.shape
        is_gp1 = self._is_gp1(model_name)
        if is_gp1 and thermal_noise:
            noise_force, noise_energy = thermal_noise
            noise_values = torch.tensor(([noise_energy] + [noise_force] * n_dims) * n_data, dtype=torch.float64)
            if self._correction('noise-variance', 'square_thermal_noise'):
                # S3: the thermal noise is a standard deviation; the likelihood wants variances
                noise_values = noise_values ** 2
            self.likelihood = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
                noise=noise_values,
                learn_additional_noise=False
            )
        else:
            self.likelihood = gpytorch.likelihoods.GaussianLikelihood(
                noise_constraint=gpytorch.constraints.Interval(1e-8, 1e-1)
            )
            self.likelihood.noise = 1e-4

        self.model = GPModelWithDerivatives_rbf_atomic(
            train_x_augmented, train_y, self.likelihood, self.atomic_info
        )
        # D1 trains for many epochs: build the kernel matrix in vectorised form
        self.model.covar_module.vectorised = self._correction('derivative-training')

        hp_init, energy_range, range_x = self.initialize_hyperparameters(training_data)
        if is_gp1 and thermal_noise:
            hp_init['energy_noise'] = noise_energy
            hp_init['force_noise'] = noise_force

        with torch.no_grad():
            self.model.covar_module.outputscale = hp_init['magnitude'] ** 2
            self.model.covar_module.lengthscale = torch.tensor(
                hp_init['lengthscales'],
                dtype=torch.float64
            )
            if not is_gp1 and hasattr(self.likelihood, 'noise'):
                self.likelihood.noise = max(hp_init['energy_noise'], 1e-4)

        # With atom pair types the lengthscales and outputscale above are replaced by
        # half the median atomic distance and (half the target std)^2
        n_pt = self.atomic_info['n_pt']
        if n_pt > 0:
            with torch.no_grad():
                lengthscale_value = 1.0
                if positions.shape[0] > 1:
                    conf_info_np = {
                        'conf_fro': self.atomic_info['conf_fro'].cpu().numpy() if isinstance(self.atomic_info['conf_fro'], torch.Tensor) else self.atomic_info['conf_fro'],
                        'atomtype_mov': self.atomic_info['atomtype_mov'],
                        'atomtype_fro': self.atomic_info['atomtype_fro'],
                        'pairtype': self.atomic_info['pairtype'],
                        'n_pt': self.atomic_info['n_pt']
                    }
                    pos_np = positions.cpu().numpy()
                    atomic_dists = calculate_atomic_distance_measure(pos_np, pos_np, conf_info_np, np.ones(n_pt))
                    valid_dists = atomic_dists[atomic_dists > 0]
                    if len(valid_dists) > 0:
                        lengthscale_value = max(np.median(valid_dists) / 2.0, 0.1)
                self.model.covar_module.lengthscale = lengthscale_value * torch.ones(n_pt, dtype=torch.float64)
                y_std = train_y.std()
                if y_std > 0:
                    self.model.covar_module.outputscale = (0.5 * y_std) ** 2
                else:
                    self.model.covar_module.outputscale = 1.0
        return hp_init, is_gp1

    def _optimise_derivative(self, derivative_indicator, train_x_augmented, train_y):
        """Adam on the exact marginal log likelihood with the multitask model's early
        stopping (legacy: one step, D1 in docs/NUMERICAL_NOTES.pdf); leaves model and
        likelihood in eval mode."""
        self.model.train()
        self.likelihood.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.1)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)

        loss_history = []
        full_training = self._correction('derivative-training')  # D1 (docs/NUMERICAL_NOTES.pdf)
        converged = _EarlyStopping()
        for i in range(self.epoch):
            optimizer.zero_grad()
            try:
                output = self.model(train_x_augmented)
                loss = -mll(output, train_y)
                loss.backward()
            except RuntimeError as e:
                if i == 0:
                    raise
                # A later epoch failed (D1 path only): keep the state of the last step
                logger.error(f"Derivative GP training stopped at epoch {i}: {e}")
                break
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_history.append(loss.item())
            if not full_training:
                break  # legacy: stop after the first Adam step (D1)
            if converged(loss_history, i):
                break

        self.model = self.model.to(self.device)
        self.likelihood = self.likelihood.to(self.device)
        self.model.eval()
        self.likelihood.eval()
        # augmented data for predictions
        self.train_x_augmented = train_x_augmented
        self.derivative_indicator = derivative_indicator
        return loss_history

    def _log_derivative_training(self, training_data, hp_init, is_gp1, loss_history, n_dims, thermal_noise, x_np):
        """Training errors and final hyperparameters, recorded in `trainings`."""
        self._calculate_training_metrics(training_data)
        covar = self.model.covar_module
        final_hyperparams = {}
        if hasattr(covar, 'outputscale'):  # magnitude squared
            final_hyperparams['magnitude'] = float(torch.sqrt(covar.outputscale).detach().cpu().numpy())
        if hasattr(covar, 'lengthscale'):
            lengthscales_tensor = covar.lengthscale
            if lengthscales_tensor.dim() > 1:
                lengthscales_tensor = lengthscales_tensor.squeeze()
            final_hyperparams['lengthscales'] = lengthscales_tensor.detach().cpu().numpy().tolist()
        if is_gp1 and thermal_noise:
            noise_force, noise_energy = thermal_noise
            final_hyperparams['energy_noise'] = float(noise_energy)
            final_hyperparams['force_noise'] = float(noise_force)
            final_hyperparams['all_task_noises'] = [float(noise_energy)] + [float(noise_force)] * n_dims
        elif hasattr(self.likelihood, 'noise'):
            learned_noise_std = float(np.sqrt(self.likelihood.noise.detach().cpu().numpy()))
            final_hyperparams['energy_noise'] = learned_noise_std
            final_hyperparams['force_noise'] = learned_noise_std
            final_hyperparams['all_task_noises'] = [learned_noise_std] * (n_dims + 1)
        self._record(len(x_np), hp_init, final_hyperparams, thermal_noise, loss_history)

    def _train_derivative(self, prep, model_name, thermal_noise, training_data) -> list:
        """Train the GPModelWithDerivatives_rbf_atomic model; returns the loss history."""
        x, y, g, x_np, y_np, g_np = prep
        n_dims = x.shape[1]
        derivative_indicator, train_x, train_x_augmented, train_y = self._derivative_training_data(g, x, y)
        hp_init, is_gp1 = self._build_derivative_model(model_name, x, thermal_noise, train_x_augmented, train_y, training_data)
        loss_history = self._optimise_derivative(derivative_indicator, train_x_augmented, train_y)
        self._log_derivative_training(training_data, hp_init, is_gp1, loss_history, n_dims, thermal_noise, x_np)
        return loss_history

    def train(
        self,
        training_data: List[any],
        thermal_noise: Optional[Tuple[float, float]] = None,
        model_name: str = "GP",
        minimum_noise: Optional[Tuple[float, float]] = None,
    ) -> 'GPSurrogateModel':
        """Train the GP model on [positions, energies, forces].

        thermal_noise and minimum_noise (the floor from TRGP1) are (force_noise, energy_noise).
        """
        self._started = time.time()
        prep = self._prepare_training_tensors(training_data)
        if self.model_type == "MultitaskGPModel_rbf_atomic":
            return self._train_multitask(prep, minimum_noise, model_name, thermal_noise, training_data)
        if self.model_type != "GPModelWithDerivatives_rbf_atomic":
            raise ValueError(f"Unknown model type: {self.model_type}")
        self._train_derivative(prep, model_name, thermal_noise, training_data)
        if self.model is None:
            raise RuntimeError("Model creation failed during training")

    # --- prediction ---

    def _predict_multitask(self, test_data):
        """Energy/force prediction with a multitask model; returns
        (energies, forces, var_energies, var_forces)."""
        with torch.no_grad():
            self.model.eval()
            self.likelihood.eval()
            predictions = self.likelihood(self.model(test_data))
            shape = (len(test_data), self.likelihood.num_tasks)
            mean = predictions.mean.reshape(shape)
            var = predictions.variance.reshape(shape)
            return (mean[:, 0].detach().cpu().numpy(), mean[:, 1:].detach().cpu().numpy(),
                    var[:, 0].detach().cpu().numpy(), var[:, 1:].detach().cpu().numpy())

    def _predict_derivative(self, test_data):
        """Energy/force prediction with the derivative model; same return layout."""
        if not hasattr(self, 'train_x_augmented'):
            if getattr(self, 'training_data', None) is None:
                raise RuntimeError("No training data available for model training")
            self.train(
                training_data=self.training_data,
                thermal_noise=getattr(self, 'thermal_noise', None),
                model_name="GP1" if "GP1" in self.__class__.__name__ else "GP2"
            )

        # one query row per energy and gradient component, as in _derivative_training_data
        test_x = torch.tensor(test_data, dtype=torch.float64)
        n_test, n_dims = test_x.shape
        test_x_augmented = torch.cat([test_x.repeat_interleave(n_dims + 1, dim=0),
                                      torch.eye(n_dims + 1, dtype=torch.float64).repeat(n_test, 1)], dim=1)
        self.model.eval()
        self.likelihood.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            predictions = self.likelihood(self.model(test_x_augmented))
            mean = predictions.mean
            var = predictions.variance
        mean = mean.numpy().reshape(n_test, n_dims + 1)
        var = var.numpy().reshape(n_test, n_dims + 1)

        # The model is trained on -F (gradients, see _derivative_training_data), so the
        # derivative outputs are negated to give forces (D2 in docs/NUMERICAL_NOTES.pdf;
        # legacy returns the gradients as forces).
        forces = mean[:, 1:]
        if self._correction('derivative-force-sign', 'negate_derivative_forces'):
            forces = -forces
        return mean[:, 0].copy(), forces.copy(), var[:, 0].copy(), var[:, 1:].copy()

    def predict(
            self,
            test_data: npt.NDArray[np.float64]
        ) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64],
                npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Make predictions using the trained model."""
        if self.model is None or self.likelihood is None:
            raise RuntimeError("Model must be trained before prediction")

        n_moving = len(self.atomic_info["moving_indices"])
        expected_dim = n_moving * 3
        if test_data.ndim == 1:
            test_data = test_data.reshape(1, -1)
        if test_data.shape[1] != expected_dim:
            raise ValueError(
                f"Test data dimension mismatch. Expected {expected_dim} "
                f"(3*{n_moving} moving atoms), got {test_data.shape[1]}"
            )

        # data is already in moving-atom-only format
        test_data = torch.tensor(test_data, dtype=torch.float64).to(self.device)
        if self.model_type in ('MultitaskGPModel_rbf_atomic', 'MultitaskGPModel'):
            return self._predict_multitask(test_data)
        if self.model_type == 'GPModelWithDerivatives_rbf_atomic':
            return self._predict_derivative(test_data)
        raise ValueError(f"Unknown model type: {self.model_type}")

    # --- likelihoods ---

    def _gp1_heteroscedastic_likelihood(self, device, dtype, minimum_noise, model_name, noise, num_tasks):
        """GP1 'heteroscedastic' model: one trainable noise level per task, initialised
        from the thermal noise (and minimum_noise), with a log-normal prior added later."""
        likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
            num_tasks=num_tasks,
            noise_constraint=gpytorch.constraints.GreaterThan(1e-8),
            has_global_noise=False,  # Each task can have different noise
            has_task_noise=True
        )
        if noise is not None:
            self._heteroscedastic_init_noise = noise
            if minimum_noise is not None:
                self._heteroscedastic_min_noise = minimum_noise
            force_noise_val, energy_noise_val = _floored_noise(noise, minimum_noise)
            _set_task_noises(likelihood, energy_noise_val, force_noise_val, num_tasks,
                             dtype, device, trainable=True, strict_batch_check=False)

        self._use_heteroscedastic = True  # the training adds the noise prior
        return likelihood

    def _gp1_student_t_likelihood(self, device, dtype, minimum_noise, model_name, noise, num_tasks):
        """GP1 'student_t' model: a Gaussian likelihood whose thermal noise is inflated
        by max(1, 4/df) (df optionally adaptive: linear from student_t_df to the target
        between the start and end evaluation); noise stays trainable."""
        effective_df = self.student_t_df
        if getattr(self, 'use_adaptive_df', False) and hasattr(self, 'current_iteration'):
            iter_str = str(self.current_iteration)
            iter_num = int(iter_str.split('_')[-1]) if 'eval_' in iter_str else 0
            start_iter = getattr(self, 'adaptive_df_start_iter', 15)
            end_iter = getattr(self, 'adaptive_df_end_iter', 25)
            target_df = getattr(self, 'adaptive_df_target', 1.0)
            if iter_num >= end_iter:
                effective_df = target_df
            elif iter_num > start_iter:
                progress = (iter_num - start_iter) / (end_iter - start_iter)
                effective_df = self.student_t_df + progress * (target_df - self.student_t_df)

        # gpytorch's StudentTLikelihood is single-task: heavy tails are imitated by
        # inflating the noise of a Gaussian likelihood
        likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
            num_tasks=num_tasks,
            noise_constraint=gpytorch.constraints.GreaterThan(1e-6)  # Larger floor for robustness
        )
        if noise is not None:
            force_noise_val, energy_noise_val = _floored_noise(noise, minimum_noise)
            # Lower df means heavier tails, so more inflation
            inflation_factor = max(1.0, 4.0 / effective_df)
            force_noise_val *= inflation_factor
            energy_noise_val *= inflation_factor
            _set_task_noises(likelihood, energy_noise_val, force_noise_val, num_tasks,
                             dtype, device, trainable=True)

        self._using_robust_gaussian = True
        return likelihood

    def _gp1_fixed_likelihood(self, device, dtype, noise, num_tasks):
        """GP1 'fixed' model (default): the thermal noise from TRGP1, not trained."""
        likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
            num_tasks=num_tasks,
            noise_constraint=gpytorch.constraints.GreaterThan(1e-8)
        )
        if noise is not None:
            force_noise_val = abs(float(noise[0]))
            energy_noise_val = abs(float(noise[1]))
            if self._correction('noise-variance', 'square_thermal_noise'):
                # S3: the thermal noise is a standard deviation; the likelihood wants a variance
                force_noise_val, energy_noise_val = force_noise_val ** 2, energy_noise_val ** 2
            _set_task_noises(likelihood, energy_noise_val, force_noise_val, num_tasks,
                             dtype, device, trainable=False)
        return likelihood

    def _gp1_likelihood(self, device, dtype, minimum_noise, model_name, noise, num_tasks):
        """Likelihood for GP1: fixed thermal noise, or the heteroscedastic / Student-t
        variants selected by self.noise_model."""
        noise_model = getattr(self, 'noise_model', 'fixed')
        if noise_model == "fixed":
            return self._gp1_fixed_likelihood(device, dtype, noise, num_tasks)
        if noise_model == "heteroscedastic":
            return self._gp1_heteroscedastic_likelihood(device, dtype, minimum_noise, model_name, noise, num_tasks)
        if noise_model == "student_t":
            return self._gp1_student_t_likelihood(device, dtype, minimum_noise, model_name, noise, num_tasks)
        raise ValueError(f"Unknown noise model: {self.noise_model}")

    def _gp2_likelihood(self, device, dtype, num_tasks):
        """Likelihood for GP2: trainable noise, initially 1e-4 for every task."""
        likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
            num_tasks=num_tasks,
            noise_constraint=gpytorch.constraints.GreaterThan(1e-8)
        )
        if hasattr(likelihood, 'raw_task_noises'):
            _set_task_noises(likelihood, 1e-4, 1e-4, num_tasks, dtype, device,
                             trainable=True, strict_batch_check=False)
        else:
            with torch.no_grad():
                likelihood.noise = 1e-4
        return likelihood

    def get_likelihood(self, x: torch.Tensor, y: torch.Tensor, noise: Optional[Tuple[float, float]] = None, model_name: str = "GP", minimum_noise: Optional[Tuple[float, float]] = None):
        """Multitask likelihood for targets y (one task per column); noise and
        minimum_noise (the floor from TRGP1) are (force_noise, energy_noise); x is unused."""
        num_tasks = y.size(1)
        if self._is_gp1(model_name):
            return self._gp1_likelihood(y.device, y.dtype, minimum_noise, model_name, noise, num_tasks)
        return self._gp2_likelihood(y.device, y.dtype, num_tasks)

    def _calculate_training_metrics(self, training_data):
        """Training-set errors of the multitask model in self._last_training_metrics (None when
        the prediction fails or is not finite); leaves model and likelihood in training mode."""
        x, y, g = (a.to(self.device) if hasattr(a, 'to') else a for a in training_data)
        self._last_training_metrics = None
        try:
            with torch.no_grad():
                self.model.eval()
                self.likelihood.eval()
                if self.model_type == "GPModelWithDerivatives_rbf_atomic":
                    if hasattr(self, 'train_x_augmented'):  # evaluated on the training inputs, no errors recorded
                        self.likelihood(self.model(self.train_x_augmented)).mean
                    return
                x_test = torch.tensor(_as_numpy(x), dtype=torch.float64)
                if torch.isnan(x_test).any():
                    return
                model_output = self.model(x_test)
                if torch.isnan(model_output.mean).any() or torch.isnan(model_output.covariance_matrix).any():
                    return
                pred_mean = self.likelihood(model_output).mean
                pred_energy, pred_forces = pred_mean[:, 0].numpy(), pred_mean[:, 1:].numpy()
                if np.isnan(pred_energy).any() or np.isnan(pred_forces).any():
                    return
                energy_error = pred_energy - _as_numpy(y)
                force_error = pred_forces - _as_numpy(g)
                self._last_training_metrics = {
                    'energy_mae': float(np.mean(np.abs(energy_error))),
                    'energy_rmse': float(np.sqrt(np.mean(energy_error**2))),
                    'energy_max': float(np.max(np.abs(energy_error))),
                    'force_mae': float(np.mean(np.abs(force_error))),
                    'force_rmse': float(np.sqrt(np.mean(force_error**2))),
                    'force_max': float(np.max(np.abs(force_error)))
                }
        except Exception:
            return
        finally:
            if self.model is not None:
                self.model.train()
            if self.likelihood is not None:
                self.likelihood.train()

    def initialize_hyperparameters(self, training_data):
        """Initial magnitude and lengthscales from the data ranges as in the reference
        code (75th percentile of N(0, range/3)); returns (hp_init, range_y, range_x)."""
        from scipy.stats import norm

        x, y, g = training_data
        x_np, y_np = _as_numpy(x), _as_numpy(y)

        mean_y = np.mean(y_np)
        range_y = np.max(y_np) - np.min(y_np)
        if range_y < 1e-6:  # all energies (nearly) equal
            range_y = max(1.0, abs(mean_y))

        # Spatial scale: largest atomic distance (unit lengthscales) between the first
        # 20 points, else the largest Euclidean distance between the first 10
        n_samples = x_np.shape[0]
        has_atomic_info = getattr(self, 'atomic_info', None) is not None
        range_x = 1.0
        if n_samples > 1 and has_atomic_info:
            distances = []
            for i in range(min(n_samples, 20)):
                for j in range(i+1, min(n_samples, 20)):
                    try:
                        dist = calculate_atomic_distance_measure(
                            x_np[i], x_np[j],
                            self.atomic_info,
                            np.ones(self.atomic_info['n_pt'])
                        )
                        if not np.isnan(dist) and not np.isinf(dist):
                            distances.append(dist)
                    except Exception:
                        pass
            if distances:
                range_x = np.max(distances)
            else:
                dists = [np.linalg.norm(x_np[i] - x_np[j])
                         for i in range(min(n_samples, 10)) for j in range(i+1, min(n_samples, 10))]
                range_x = np.max(dists) if dists else 1.0

        initial_magnitude = max(norm.ppf(0.75, 0, range_y/3), 0.1)
        if range_y < 0.1:  # very small energy range: more conservative
            initial_magnitude = max(0.5, range_y * 2)

        n_lengthscales = self.atomic_info['n_pt'] if has_atomic_info else 1
        initial_lengthscales = np.maximum(norm.ppf(0.75, 0, range_x/3) * np.ones(n_lengthscales), 0.05)

        # The reference code uses the same small fixed noise for both tasks
        return {
            'magnitude': initial_magnitude,
            'lengthscales': initial_lengthscales,
            'energy_noise': 1e-8,
            'force_noise': 1e-8
        }, range_y, range_x


class MultitaskGPModel(gpytorch.models.ExactGP):
    """Multitask GP with a standard ARD RBF kernel (bounded lengthscales) for the 2-D
    toy models, instead of the atomic kernel."""

    def __init__(self, train_x, train_y, likelihood, num_tasks, rank=1):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.MultitaskMean(
            gpytorch.means.ZeroMean(), num_tasks=num_tasks
        )
        self.covar_module = gpytorch.kernels.MultitaskKernel(
            gpytorch.kernels.RBFKernel(
                ard_num_dims=train_x.shape[-1],
                lengthscale_constraint=gpytorch.constraints.Interval(0.01, 10.0)
            ),
            num_tasks=num_tasks,
            rank=rank
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)


def train_multitask_gp_toy_model(
    self,
    training_data: List[any],
    thermal_noise: Optional[Tuple[float, float]] = None,
    model_name: str = "GP",
    initial_lengthscale: Optional[float] = None,
) -> 'GPSurrogateModel':
    """Train MultitaskGPModel on [positions, energies, forces] for the toy models
    (`self` is the walker's GP). The initial lengthscale is half the largest distance
    between training points, at least 0.1 (T3; legacy: half the median), unless given;
    thermal_noise is only recorded with the training."""
    started = time.time()
    train_positions = training_data[0]
    train_energies = training_data[1]
    train_forces = training_data[2]
    n_train = len(train_positions)
    n_dims = train_positions.shape[1]

    train_x = torch.tensor(train_positions, dtype=torch.float64).to(self.device)
    train_y_energy = torch.tensor(train_energies, dtype=torch.float64).unsqueeze(-1).to(self.device)
    train_y_forces = torch.tensor(train_forces, dtype=torch.float64).to(self.device)
    train_y = torch.cat([train_y_energy, train_y_forces], dim=-1)

    num_tasks = 1 + n_dims  # energy + force components
    self.likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
        num_tasks=num_tasks,
        noise_constraint=gpytorch.constraints.Interval(1e-8, 1e-4)
    )
    self.model = MultitaskGPModel(train_x, train_y, self.likelihood, num_tasks).to(self.device)
    self.likelihood = self.likelihood.to(self.device)

    if initial_lengthscale is None:
        dists = []
        for i in range(min(n_train, 50)):  # Sample to avoid O(n^2)
            for j in range(i+1, min(n_train, 50)):
                dist = np.linalg.norm(train_positions[i] - train_positions[j])
                if dist > 0:
                    dists.append(dist)
        if numerics.enabled('toy-descriptor'):  # T3: the median spacing of clustered dimer data collapses it
            initial_lengthscale = max(0.1, min(np.max(dists) * 0.5, 10.0)) if dists else 0.3
        else:
            initial_lengthscale = max(0.01, min(np.median(dists) * 0.5, 10.0)) if dists else 0.3
    self.model.covar_module.data_covar_module.lengthscale = initial_lengthscale

    # Only reported: the MultitaskKernel scale is learned
    energy_std = np.std(train_energies) if len(train_energies) > 1 else 1.0
    force_magnitudes = np.linalg.norm(train_forces, axis=1)
    force_std = np.std(force_magnitudes) if len(force_magnitudes) > 1 else 1.0
    initial_magnitude = max(np.sqrt(energy_std * force_std), 0.1)

    self.likelihood.noise = 1e-4

    self.model.train()
    self.likelihood.train()
    optimizer = torch.optim.Adam(self.model.parameters(), lr=0.1)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)

    # Early stopping: no 1e-4 improvement for 50 epochs
    best_loss = float('inf')
    patience_counter = 0
    max_patience = 50
    for i in range(self.epoch):
        optimizer.zero_grad()
        output = self.model(train_x)
        loss = -mll(output, train_y)
        loss.backward()
        optimizer.step()
        if loss.item() < best_loss - 1e-4:
            best_loss = loss.item()
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= max_patience:
            break

    self.model = self.model.to(self.device)
    self.likelihood = self.likelihood.to(self.device)
    self.trainings.append({
        'points': int(n_train), 'seconds': round(time.time() - started, 2),
        'thermal_noise': list(thermal_noise) if thermal_noise else None,
        'initial': {'lengthscale': float(initial_lengthscale), 'magnitude': float(initial_magnitude)},
        'final': {'lengthscales': self.model.covar_module.data_covar_module.lengthscale.detach().cpu().numpy().ravel().tolist(),
                  'noise': float(self.likelihood.noise.item())},
        'loss': [float(best_loss)], 'epochs': i + 1})
    self.states.append(model_state(self.model))
