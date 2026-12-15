"""Atomic kernels and gpytorch model classes used by the GP surrogates.

RBFAtomicKernel compares two configurations of the moving atoms through the
inverse inter-atomic distances to each other and to the frozen atoms, with one
length scale per pair of species (see its docstring for the formula).
RBFAtomicKernelGrad adds the derivative blocks needed when forces are used as
gradient observations. The two model classes wrap them for gpytorch.
"""
from __future__ import annotations
import os

# Must be set before torch/MKL load their OpenMP runtime (duplicate-runtime guard on macOS/conda).
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import gpytorch
import torch
from typing import Optional, Dict
from gpytorch.kernels import Kernel
from gpytorch.constraints import Positive


class RBFAtomicKernel(gpytorch.kernels.Kernel):
    """Fixed implementation matching the reference rbf_atomic.py exactly"""

    def __init__(self, conf_info: dict, **kwargs):
        super().__init__(**kwargs)

        required = {"n_pt", "pairtype", "atomtype_mov", "atomtype_fro", "conf_fro"}
        missing = required.difference(conf_info)
        if missing:
            raise KeyError(f"conf_info missing keys: {', '.join(missing)}")

        self.conf_info = conf_info
        self.n_mov = len(conf_info["atomtype_mov"])

        # Hyperparameters
        n_pt = int(conf_info["n_pt"])
        self.register_parameter("raw_lengthscale", torch.nn.Parameter(torch.ones(n_pt)))
        self.register_constraint("raw_lengthscale", gpytorch.constraints.Positive())

        self.register_parameter("raw_magnitude", torch.nn.Parameter(torch.tensor(1.0)))
        self.register_constraint("raw_magnitude", gpytorch.constraints.Positive())

        # Store frozen atom coordinates as buffer
        self.register_buffer("conf_fro", torch.as_tensor(conf_info["conf_fro"], dtype=torch.double))

    @property
    def lengthscale(self):
        return self.raw_lengthscale_constraint.transform(self.raw_lengthscale)

    @property
    def magnitude(self):
        return self.raw_magnitude_constraint.transform(self.raw_magnitude)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor | None = None, *, diag=False, **params):
        x2 = x1 if x2 is None else x2
        
        expected_dim = self.n_mov * 3
        if x1.shape[-1] != expected_dim:
            raise ValueError(f"Input dimension mismatch: expected {expected_dim}, got {x1.shape[-1]}")

        # Compute squared atomic distances between configurations
        dist2 = self._dist2_atomic(x1, x2)

        if diag:
            return self.magnitude.pow(2).expand(dist2.shape[0])

        # Apply RBF kernel
        K = self.magnitude.pow(2) * torch.exp(-0.5 * dist2)
        
        # Add jitter for numerical stability (CRITICAL FIX)
        if x1.shape[0] == x2.shape[0] and torch.equal(x1, x2.to(x1.device)):
            # Adaptive jitter based on kernel magnitude
            base_jitter = 1e-3
            adaptive_jitter = base_jitter * self.magnitude.pow(2)
            jitter_matrix = adaptive_jitter * torch.eye(K.shape[0], device=K.device, dtype=K.dtype)
            K = K + jitter_matrix
            
            # Ensure positive definiteness
            min_eigenval = torch.linalg.eigvalsh(K).min()
            if min_eigenval < 1e-6:
                K = K + (1e-6 - min_eigenval) * torch.eye(K.shape[0], device=K.device, dtype=K.dtype)
        
        
        return K

    def _dist2_atomic(self, X1: torch.Tensor, X2: torch.Tensor) -> torch.Tensor:
        """
        Compute squared atomic distance measure between configurations.
        This matches the reference _dist2_atomic exactly.
        
        Returns tensor of shape (n1, n2) where each element is the squared
        distance between configuration i in X1 and configuration j in X2.
        """
        # Extract configuration info
        atomtype_mov = self.conf_info['atomtype_mov']
        atomtype_fro = self.conf_info['atomtype_fro'] 
        pairtype = self.conf_info['pairtype']
        
        n1, n2 = X1.shape[0], X2.shape[0]
        N_mov = len(atomtype_mov)
        N_fro = len(atomtype_fro)
        
        # Inverse squared lengthscales
        s2 = 1.0 / self.lengthscale.pow(2)  # shape: (n_pt,)
        
        # Initialize distance matrix
        dist2 = torch.zeros(n1, n2, device=X1.device, dtype=X1.dtype)
        
        # Add small epsilon for numerical stability
        eps = 1e-6
        
        # Distances between moving atoms (if more than one moving atom)
        if N_mov > 1:
            for i in range(N_mov - 1):
                for j in range(i + 1, N_mov):
                    # Extract coordinates for atoms i and j
                    coords_i_X1 = X1[:, (i*3):(i*3+3)]  # (n1, 3)
                    coords_j_X1 = X1[:, (j*3):(j*3+3)]  # (n1, 3)
                    coords_i_X2 = X2[:, (i*3):(i*3+3)]  # (n2, 3)
                    coords_j_X2 = X2[:, (j*3):(j*3+3)]  # (n2, 3)
                    
                    # Compute distances
                    dist_ij_X1 = torch.clamp(
                        torch.norm(coords_i_X1 - coords_j_X1, dim=1), min=eps
                    )  # (n1,)
                    dist_ij_X2 = torch.clamp(
                        torch.norm(coords_i_X2 - coords_j_X2, dim=1), min=eps  
                    )  # (n2,)
                    
                    # Compute inverse distances
                    invr_ij_X1 = 1.0 / dist_ij_X1  # (n1,)
                    invr_ij_X2 = 1.0 / dist_ij_X2  # (n2,)
                    
                    # Broadcast to get (n1, n2) matrix
                    invr_ij_X1_expanded = invr_ij_X1.unsqueeze(1)  # (n1, 1)
                    invr_ij_X2_expanded = invr_ij_X2.unsqueeze(0)  # (1, n2)
                    
                    # Get pair type index
                    pt = pairtype[atomtype_mov[i], atomtype_mov[j]]
                    if pt >= 0:  # Only include active pair types
                        diff_squared = (invr_ij_X1_expanded - invr_ij_X2_expanded).pow(2)
                        dist2 += s2[pt] * diff_squared
        
        # Distances from moving atoms to frozen atoms: all inverse distances at once,
        # then the terms added pair by pair in the original order (values and
        # lengthscale gradients bit-identical to the former pair-by-pair loop)
        if N_fro > 0:
            fro = self.conf_fro[:, :3]
            for i in range(N_mov):
                invr_X1 = 1.0 / torch.clamp(torch.norm(X1[:, None, (i*3):(i*3+3)] - fro, dim=2), min=eps)  # (n1, N_fro)
                invr_X2 = 1.0 / torch.clamp(torch.norm(X2[:, None, (i*3):(i*3+3)] - fro, dim=2), min=eps)  # (n2, N_fro)
                diff_squared = (invr_X1[:, None, :] - invr_X2[None, :, :]).pow(2)  # (n1, n2, N_fro)
                for j in range(N_fro):
                    pt = pairtype[atomtype_mov[i], atomtype_fro[j]]
                    if pt >= 0:  # Only include active pair types
                        dist2 += s2[pt] * diff_squared[:, :, j]
        
        return dist2

    def Kdiag(self, X):
        """Diagonal of kernel matrix (all ones times magnitude^2)"""
        return self.magnitude.pow(2).expand(X.shape[0])




class MultitaskGPModel_rbf_atomic(gpytorch.models.ExactGP):
    def __init__(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        likelihood: gpytorch.likelihoods.MultitaskGaussianLikelihood,
        conf_info,
        *,
        rank: int | None = None,
    ) -> None:
        # Standard ExactGP initialisation – stores the data inside the model
        super().__init__(train_x, train_y, likelihood)

        if train_y.ndim != 2:
            raise ValueError(
                "train_y must have shape (N, T).  Got " f"{train_y.shape} instead."
            )
        num_tasks: int = train_y.size(1)
        if likelihood.num_tasks != num_tasks:
            raise ValueError(
                "likelihood.num_tasks (" f"{likelihood.num_tasks}) != "
                f"train_y.shape[1] ({num_tasks})."
            )

        # ────────────────────────────────────────────────────────────────
        # Mean: independent constant for each task
        # ────────────────────────────────────────────────────────────────
        self.mean_module = gpytorch.means.MultitaskMean(
            gpytorch.means.ConstantMean(), num_tasks=num_tasks
        )

        # ────────────────────────────────────────────────────────────────
        # Covariance: multitask coregionalisation of custom RBFAtomicKernel
        # ────────────────────────────────────────────────────────────────
        base_kernel = RBFAtomicKernel(conf_info)
        self.covar_module = gpytorch.kernels.MultitaskKernel(
            base_kernel,
            num_tasks=num_tasks,
            rank=rank if rank is not None else min(3, num_tasks),
        )
    def forward(self, x: torch.Tensor):
        """Return predictive distribution at inputs *x*."""
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)

class RBFAtomicKernelGrad(Kernel):
    """
    RBF Atomic Kernel with Gradient Support for GPyTorch.
    
    This kernel implements the atomic distance measure from GPy's RBF_atomic kernel:
    dist(C,C') = sqrt(SUM_ij{[(1/r_ij-1/r_ij')/l_ij]^2})
    
    And extends it to handle gradient observations following GPyTorch's RBFKernelGrad pattern.
    """
    
    def __init__(self, conf_info: Optional[Dict] = None, 
                 batch_shape=torch.Size(), active_dims=None, 
                 lengthscale_prior=None, lengthscale_constraint=None,
                 outputscale_prior=None, outputscale_constraint=None,
                 eps=1e-10, **kwargs):
        
        if conf_info is None:
            raise ValueError("conf_info dictionary must be provided for atomic kernel")
            
        self.conf_info = conf_info
        self._validate_conf_info()
        
        # Initialize parent without any dimension specifications
        super().__init__(has_lengthscale=False, batch_shape=batch_shape, **kwargs)
        
        # Now manually set up lengthscale parameters
        self.ard_num_dims = self.conf_info['n_pt']
        
        # Set lengthscale constraint
        if lengthscale_constraint is None:
            lengthscale_constraint = Positive()
            
        # Register the raw lengthscale parameter
        self.register_parameter(
            name="raw_lengthscale",
            parameter=torch.nn.Parameter(torch.zeros(*self.batch_shape, 1, self.ard_num_dims))
        )
        
        # Set the constraint
        self.register_constraint("raw_lengthscale", lengthscale_constraint)
        
        # Set the prior if specified
        if lengthscale_prior is not None:
            self.register_prior(
                "lengthscale_prior",
                lengthscale_prior,
                lambda m: m.lengthscale,
                lambda m, v: m._set_lengthscale(v),
            )
            
        # Add magnitude (outputscale) parameter
        if outputscale_constraint is None:
            outputscale_constraint = Positive()
            
        self.register_parameter(
            name="raw_outputscale",
            parameter=torch.nn.Parameter(torch.zeros(*self.batch_shape, 1))
        )
        
        self.register_constraint("raw_outputscale", outputscale_constraint)
        
        if outputscale_prior is not None:
            self.register_prior(
                "outputscale_prior",
                outputscale_prior,
                lambda m: m.outputscale,
                lambda m, v: m._set_outputscale(v),
            )
            
        self.eps = eps
        self.include_derivatives = True  # Always include derivatives for this kernel
        # True: build the kernel matrix in vectorised form (same values to rounding);
        # set with D1 (derivative-training) in gp_base, which trains for many epochs
        self.vectorised = False
        
    def __call__(self, x1, x2=None, diag=False, last_dim_is_batch=False, **params):
        """
        Override the base class __call__ to bypass dimension checking.
        """
        # Just call forward directly, bypassing the parent's dimension checks
        return self.forward(x1, x2, diag=diag, last_dim_is_batch=last_dim_is_batch, **params)
        
    @property
    def lengthscale(self):
        return self.raw_lengthscale_constraint.transform(self.raw_lengthscale)
    
    @lengthscale.setter
    def lengthscale(self, value):
        self._set_lengthscale(value)
    
    def _set_lengthscale(self, value):
        if not torch.is_tensor(value):
            value = torch.as_tensor(value).to(self.raw_lengthscale)
        
        # Ensure the value is positive (add small epsilon to avoid numerical issues)
        value = value.clamp(min=1e-6)
        
        # Handle shape - ensure it matches ard_num_dims
        if value.dim() == 0:
            value = value.unsqueeze(0).unsqueeze(0)  # Add batch and dimension
        elif value.dim() == 1:
            value = value.unsqueeze(0)  # Add batch dimension
        
        # Ensure correct number of lengthscales
        if value.shape[-1] == 1 and self.ard_num_dims > 1:
            value = value.expand(*value.shape[:-1], self.ard_num_dims)
        elif value.shape[-1] != self.ard_num_dims:
            raise ValueError(f"Expected {self.ard_num_dims} lengthscales, got {value.shape[-1]}")
        
        # Apply constraint
        self.initialize(raw_lengthscale=self.raw_lengthscale_constraint.inverse_transform(value))

    @property
    def outputscale(self):
        return self.raw_outputscale_constraint.transform(self.raw_outputscale)
    
    @outputscale.setter  
    def outputscale(self, value):
        self._set_outputscale(value)
        
    def _set_outputscale(self, value):
        if not torch.is_tensor(value):
            value = torch.as_tensor(value).to(self.raw_outputscale)
        
        # Ensure the value is positive
        value = value.clamp(min=1e-6)
        
        # Handle shape
        if value.dim() == 0:
            value = value.unsqueeze(0)  # Add batch dimension
        
        self.initialize(raw_outputscale=self.raw_outputscale_constraint.inverse_transform(value))

    @property
    def magnitude(self):
        """Alias for outputscale to match GPy naming."""
        return self.outputscale

    @magnitude.setter
    def magnitude(self, value):
        self.outputscale = value
        
    def _validate_conf_info(self):
        """Validate the conf_info dictionary has all required fields."""
        required_keys = ['conf_fro', 'atomtype_mov', 'atomtype_fro', 'pairtype', 'n_pt']
        for key in required_keys:
            if key not in self.conf_info:
                raise ValueError(f"conf_info must contain '{key}'")
                
        # Convert numpy arrays to torch tensors
        self.conf_fro = torch.tensor(self.conf_info['conf_fro'], dtype=torch.float64)
        self.atomtype_mov = torch.tensor(self.conf_info['atomtype_mov'], dtype=torch.long)
        self.atomtype_fro = torch.tensor(self.conf_info['atomtype_fro'], dtype=torch.long)
        self.pairtype = torch.tensor(self.conf_info['pairtype'], dtype=torch.long)
        self.n_pt = self.conf_info['n_pt']
            
    
    def _dist2_atomic(self, x1, x2=None):
        """
        Compute the square of the atomic distance measure between configurations.
        
        Args:
            x1: Tensor of shape (n1, 3*N_mov) - positions of moving atoms
            x2: Tensor of shape (n2, 3*N_mov) - positions of moving atoms (optional)
            
        Returns:
            dist2: Tensor of shape (n1, n2) - squared atomic distances
        """
        if x2 is None:
            x2 = x1
            
        n1 = x1.shape[0]
        n2 = x2.shape[0]
        N_mov = self.atomtype_mov.shape[0]
        N_fro = self.atomtype_fro.shape[0]
        
        # Get squared inverse lengthscales
        ls = self.lengthscale.squeeze(0)  # Remove batch dimension if present
        if ls.dim() == 0:
            ls = ls.unsqueeze(0)
        s2 = 1.0 / ls.pow(2)  # Shape: (n_pt,)
        
        dist2 = torch.zeros(n1, n2, dtype=x1.dtype, device=x1.device)
        
        # Distances between moving atoms
        if N_mov > 1:
            for i in range(N_mov - 1):
                for j in range(i + 1, N_mov):
                    # Extract positions for atoms i and j
                    pos_i_1 = x1[:, i*3:(i+1)*3]  # Shape: (n1, 3)
                    pos_j_1 = x1[:, j*3:(j+1)*3]  # Shape: (n1, 3)
                    pos_i_2 = x2[:, i*3:(i+1)*3]  # Shape: (n2, 3)
                    pos_j_2 = x2[:, j*3:(j+1)*3]  # Shape: (n2, 3)
                    
                    # Compute inverse distances
                    r_ij_1 = torch.sqrt(torch.sum((pos_i_1 - pos_j_1)**2, dim=1, keepdim=True) + self.eps)
                    r_ij_2 = torch.sqrt(torch.sum((pos_i_2 - pos_j_2)**2, dim=1) + self.eps)
                    
                    invr_ij_1 = 1.0 / r_ij_1  # Shape: (n1, 1)
                    invr_ij_2 = 1.0 / r_ij_2  # Shape: (n2,)
                    
                    # Get pair type
                    pt = self.pairtype[self.atomtype_mov[i], self.atomtype_mov[j]]
                    if pt >= 0:
                        dist2 += s2[pt] * (invr_ij_1 - invr_ij_2.unsqueeze(0))**2
        
        # Distances from moving atoms to frozen atoms
        if N_fro > 0:
            for i in range(N_mov):
                for j in range(N_fro):
                    # Extract position for moving atom i
                    pos_i_1 = x1[:, i*3:(i+1)*3]  # Shape: (n1, 3)
                    pos_i_2 = x2[:, i*3:(i+1)*3]  # Shape: (n2, 3)
                    
                    # Frozen atom position
                    pos_fro_j = self.conf_fro[j:j+1, :]  # Shape: (1, 3)
                    
                    # Compute inverse distances
                    r_ij_1 = torch.sqrt(torch.sum((pos_i_1 - pos_fro_j)**2, dim=1, keepdim=True) + self.eps)
                    r_ij_2 = torch.sqrt(torch.sum((pos_i_2 - pos_fro_j)**2, dim=1) + self.eps)
                    
                    invr_ij_1 = 1.0 / r_ij_1  # Shape: (n1, 1)
                    invr_ij_2 = 1.0 / r_ij_2  # Shape: (n2,)
                    
                    # Get pair type
                    pt = self.pairtype[self.atomtype_mov[i], self.atomtype_fro[j]]
                    if pt >= 0:
                        dist2 += s2[pt] * (invr_ij_1 - invr_ij_2.unsqueeze(0))**2
                        
        return dist2
    
    
    def forward(self, x1, x2=None, diag=False, last_dim_is_batch=False, **params):
        """
        Compute the kernel matrix including derivative information.
        """
        if last_dim_is_batch:
            x1 = x1.transpose(-1, -2).unsqueeze(-1)
            if x2 is not None:
                x2 = x2.transpose(-1, -2).unsqueeze(-1)
                
        # Get dimensions
        N_mov = self.atomtype_mov.shape[0]
        n_dims = 3 * N_mov
        
        # Check if input includes derivative indicators
        if x1.shape[-1] > n_dims:
            # Extract positions and derivative indicators
            positions_1 = x1[..., :n_dims]
            indicators_1 = x1[..., n_dims:]
            
            if x2 is not None:
                positions_2 = x2[..., :n_dims]
                indicators_2 = x2[..., n_dims:]
            else:
                positions_2 = positions_1
                indicators_2 = indicators_1
                
            # Compute the kernel with derivative information
            K = self._compute_derivative_kernel(positions_1, positions_2, 
                                            indicators_1, indicators_2, diag)
            
            # Ensure positive definiteness
            if not diag and (x2 is None or (positions_1.shape == positions_2.shape and 
                                        torch.allclose(positions_1, positions_2))):
                # Add small jitter to diagonal
                jitter = 1e-4
                K = K + jitter * torch.eye(K.shape[0], device=K.device, dtype=K.dtype)
                
            return K
        else:
            # Standard case - just positions, no derivatives
            if diag:
                # For diagonal, we just need the kernel values at the same points
                return self.outputscale * torch.ones(x1.shape[0], dtype=x1.dtype, device=x1.device)
            else:
                # Compute base kernel
                dist2 = self._dist2_atomic(x1, x2)
                K = self.outputscale * torch.exp(-0.5 * dist2)
                
                # Add jitter if computing K(X, X)
                if x2 is None:
                    jitter = 1e-4
                    K = K + jitter * torch.eye(K.shape[0], device=K.device, dtype=K.dtype)
                    
                return K

    def _compute_derivative_kernel(self, pos1, pos2, ind1, ind2, diag=False):
        """
        Compute kernel values based on derivative indicators with proper derivatives.
        This is the accurate implementation following the GPy version.
        """
        n1 = pos1.shape[0]
        n2 = pos2.shape[0] if pos2 is not None else n1
        
        if diag:
            # Diagonal elements - need special handling
            result = torch.zeros(n1, dtype=pos1.dtype, device=pos1.device)
            
            for i in range(n1):
                if ind1[i, 0] == 1:  # Function value
                    result[i] = self.outputscale
                else:  # Derivative
                    dim = torch.where(ind1[i, 1:] == 1)[0]
                    if len(dim) > 0:
                        result[i] = self._compute_derivative_diagonal_exact(pos1[i:i+1], dim[0].item())
                    else:
                        result[i] = self.outputscale * 0.1
            
            return result + 1e-4  # Small jitter for stability
        
        if self.vectorised and pos2 is not None:
            return self._derivative_kernel_vectorised(pos1, pos2, ind1, ind2)

        # Full kernel matrix computation
        result = torch.zeros(n1, n2, dtype=pos1.dtype, device=pos1.device)
        
        # Precompute base kernel
        dist2 = self._dist2_atomic(pos1, pos2)
        K_base = self.outputscale * torch.exp(-0.5 * dist2)
        
        # Process each element based on type
        for i in range(n1):
            for j in range(n2):
                # Determine observation types
                is_val1 = (ind1[i, 0] == 1)
                is_val2 = (ind2[j, 0] == 1)
                
                if is_val1 and is_val2:
                    # Both function values: K(x1, x2)
                    result[i, j] = K_base[i, j]
                    
                elif is_val1 and not is_val2:
                    # x1 is function, x2 is derivative: dK/dx2
                    dim2 = torch.where(ind2[j, 1:] == 1)[0]
                    if len(dim2) > 0:
                        dim2 = dim2[0].item()
                        # Note: derivative is w.r.t. second argument
                        ddist2 = self._ddist2_dX_single(pos2[j:j+1], pos1[i:i+1], dim2)
                        result[i, j] = -0.5 * K_base[i, j] * ddist2
                    
                elif not is_val1 and is_val2:
                    # x1 is derivative, x2 is function: dK/dx1
                    dim1 = torch.where(ind1[i, 1:] == 1)[0]
                    if len(dim1) > 0:
                        dim1 = dim1[0].item()
                        # Derivative w.r.t. first argument
                        ddist2 = self._ddist2_dX_single(pos1[i:i+1], pos2[j:j+1], dim1)
                        result[i, j] = -0.5 * K_base[i, j] * ddist2
                    
                else:
                    # Both derivatives: d²K/dx1dx2
                    dim1 = torch.where(ind1[i, 1:] == 1)[0]
                    dim2 = torch.where(ind2[j, 1:] == 1)[0]
                    
                    if len(dim1) > 0 and len(dim2) > 0:
                        dim1 = dim1[0].item()
                        dim2 = dim2[0].item()
                        
                        # Second derivative term
                        d2dist2 = self._d2dist2_dXdX2_single(pos1[i:i+1], pos2[j:j+1], dim1, dim2)
                        term1 = -0.5 * K_base[i, j] * d2dist2
                        
                        # Product of first derivatives term
                        if pos2 is None and i == j:  # Same point
                            ddist2_1 = self._ddist2_dX_single(pos1[i:i+1], pos1[j:j+1], dim1)
                            ddist2_2 = self._ddist2_dX_single(pos1[j:j+1], pos1[i:i+1], dim2)
                            term2 = 0.25 * K_base[i, j] * ddist2_1 * ddist2_2
                        else:
                            ddist2_1 = self._ddist2_dX_single(pos1[i:i+1], pos2[j:j+1], dim1)
                            ddist2_2 = self._ddist2_dX_single(pos2[j:j+1], pos1[i:i+1], dim2)
                            term2 = 0.25 * K_base[i, j] * ddist2_1 * ddist2_2
                        
                        result[i, j] = term1 + term2
        
        # Ensure positive definiteness for training
        if pos2 is None:
            # Symmetrize
            result = 0.5 * (result + result.t())
            
            # Check minimum eigenvalue and add to diagonal if needed
            try:
                min_eig = torch.linalg.eigvalsh(result).min()
                if min_eig < 1e-4:
                    result = result + (1e-4 - min_eig + 1e-5) * torch.eye(n1, device=result.device)
            except Exception:
                # If eigenvalue computation fails, add conservative jitter
                result = result + 1e-3 * torch.eye(n1, device=result.device)
        
        return result
    
    def _inverse_distances(self, x):
        """Inverse distance u[n, p] of every weighted atom pair p (moving-moving, then
        moving-frozen, as in _dist2_atomic) for each row n of x, its gradient
        J[n, p, d] with respect to the moving coordinates d, and the pair types."""
        n, n_mov = x.shape[0], self.atomtype_mov.shape[0]
        pairs = [(i, j, False) for i in range(n_mov - 1) for j in range(i + 1, n_mov)]
        pairs += [(i, j, True) for i in range(n_mov) for j in range(self.atomtype_fro.shape[0])]
        x3 = x.reshape(n, n_mov, 3)
        u_list, j_list, types = [], [], []
        for i, j, frozen in pairs:
            other = self.atomtype_fro[j] if frozen else self.atomtype_mov[j]
            pt = int(self.pairtype[self.atomtype_mov[i], other])
            if pt < 0:
                continue
            diff = x3[:, i] - (self.conf_fro[j] if frozen else x3[:, j])       # (n, 3)
            u = 1.0 / torch.sqrt(torch.sum(diff ** 2, dim=1) + self.eps)
            grad = torch.zeros(n, n_mov, 3, dtype=x.dtype, device=x.device)
            grad[:, i] = -diff * u[:, None] ** 3                                 # d(1/r)/dx_i
            if not frozen:
                grad[:, j] = diff * u[:, None] ** 3
            u_list.append(u)
            j_list.append(grad.reshape(n, -1))
            types.append(pt)
        return torch.stack(u_list, dim=1), torch.stack(j_list, dim=1), types

    def _derivative_kernel_vectorised(self, pos1, pos2, ind1, ind2):
        """The full-matrix branch of _compute_derivative_kernel without Python loops
        over matrix elements: with u, J from _inverse_distances and pair weights s_p,
        dist2 = sum_p s_p (u1_p - u2_p)^2, so
          d dist2/dx1_d       =  2 sum_p s_p (u1_p - u2_p) J1_pd
          d dist2/dx2_e       = -2 sum_p s_p (u1_p - u2_p) J2_pe
          d2 dist2/dx1_d dx2_e = -2 sum_p s_p J1_pd J2_pe
        and K = s exp(-dist2/2) gives the derivative blocks."""
        ls = self.lengthscale.squeeze()
        if ls.dim() == 0:
            ls = ls.unsqueeze(0)
        u1, J1, types = self._inverse_distances(pos1)
        u2, J2, _ = self._inverse_distances(pos2)
        s = (1.0 / ls.pow(2))[types]

        def selected(J, ind):
            # row type: function value, derivative d (J along d), or neither (zero row)
            is_val = ind[:, 0] == 1
            has_dim = (ind[:, 1:] == 1).any(dim=1) & ~is_val
            dim = torch.argmax((ind[:, 1:] == 1).to(torch.int64), dim=1)
            Jsel = torch.gather(J, 2, dim[:, None, None].expand(-1, J.shape[1], 1)).squeeze(2)
            return is_val, has_dim, Jsel * has_dim[:, None]

        val1, der1, J1s = selected(J1, ind1)
        val2, der2, J2s = selected(J2, ind2)
        D1 = 2.0 * ((u1 * s * J1s).sum(dim=1)[:, None] - (J1s * s) @ u2.T)
        D2 = -2.0 * ((u1 * s) @ J2s.T - (u2 * s * J2s).sum(dim=1)[None, :])
        C = -2.0 * (J1s * s) @ J2s.T
        K_base = self.outputscale * torch.exp(-0.5 * self._dist2_atomic(pos1, pos2))
        zero = torch.zeros_like(K_base)
        v1, v2, d1, d2 = val1[:, None], val2[None, :], der1[:, None], der2[None, :]
        return (torch.where(v1 & v2, K_base, zero)
                + torch.where(v1 & d2, -0.5 * K_base * D2, zero)
                + torch.where(d1 & v2, -0.5 * K_base * D1, zero)
                + torch.where(d1 & d2, K_base * (-0.5 * C + 0.25 * D1 * D2), zero))

    def _ddist2_dX_single(self, x1, x2, dim_x):
        """
        Compute derivative of squared distance for a single point pair.
        More efficient than the full matrix version.
        """
        N_mov = self.atomtype_mov.shape[0]
        N_fro = self.atomtype_fro.shape[0]
        
        ls = self.lengthscale.squeeze()
        if ls.dim() == 0:
            ls = ls.unsqueeze(0)
        s2 = 1.0 / ls.pow(2)
        
        i = dim_x // 3  # Which atom
        xyz = dim_x % 3  # Which coordinate
        
        # Reshape inputs
        x1_3d = x1.reshape(-1, 3)
        x2_3d = x2.reshape(-1, 3)
        
        result = torch.tensor(0.0, dtype=x1.dtype, device=x1.device)
        
        # Moving atom contributions
        if N_mov > 1:
            for j in range(N_mov):
                if j != i:
                    pt = self.pairtype[self.atomtype_mov[i], self.atomtype_mov[j]]
                    if pt >= 0:
                        # Positions
                        pos_i_1 = x1_3d[i]
                        pos_j_1 = x1_3d[j]
                        pos_i_2 = x2_3d[i]
                        pos_j_2 = x2_3d[j]
                        
                        # Compute inverse distances
                        r_ij_1 = torch.sqrt(torch.sum((pos_i_1 - pos_j_1)**2) + self.eps)
                        r_ij_2 = torch.sqrt(torch.sum((pos_i_2 - pos_j_2)**2) + self.eps)
                        
                        invr_ij_1 = 1.0 / r_ij_1
                        invr_ij_2 = 1.0 / r_ij_2
                        
                        # Derivative contribution
                        deriv = -2.0 * s2[pt] * (invr_ij_1 - invr_ij_2)
                        deriv = deriv * (invr_ij_1**3) * (pos_i_1[xyz] - pos_j_1[xyz])
                        result += deriv
        
        # Frozen atom contributions
        if N_fro > 0:
            for j in range(N_fro):
                pt = self.pairtype[self.atomtype_mov[i], self.atomtype_fro[j]]
                if pt >= 0:
                    pos_i_1 = x1_3d[i]
                    pos_i_2 = x2_3d[i]
                    pos_fro = self.conf_fro[j]
                    
                    r_ij_1 = torch.sqrt(torch.sum((pos_i_1 - pos_fro)**2) + self.eps)
                    r_ij_2 = torch.sqrt(torch.sum((pos_i_2 - pos_fro)**2) + self.eps)
                    
                    invr_ij_1 = 1.0 / r_ij_1
                    invr_ij_2 = 1.0 / r_ij_2
                    
                    deriv = -2.0 * s2[pt] * (invr_ij_1 - invr_ij_2)
                    deriv = deriv * (invr_ij_1**3) * (pos_i_1[xyz] - pos_fro[xyz])
                    result += deriv
        
        return result

    def _d2dist2_dXdX2_single(self, x1, x2, dim_x1, dim_x2):
        """
        Compute second derivative of squared distance for a single point pair.
        """
        N_mov = self.atomtype_mov.shape[0]
        N_fro = self.atomtype_fro.shape[0]
        
        ls = self.lengthscale.squeeze()
        if ls.dim() == 0:
            ls = ls.unsqueeze(0)
        s2 = 1.0 / ls.pow(2)
        
        i_1 = dim_x1 // 3
        xyz_1 = dim_x1 % 3
        i_2 = dim_x2 // 3
        xyz_2 = dim_x2 % 3
        
        x1_3d = x1.reshape(-1, 3)
        x2_3d = x2.reshape(-1, 3)
        
        result = torch.tensor(0.0, dtype=x1.dtype, device=x1.device)
        
        if i_1 != i_2:
            # Different atoms
            pt = self.pairtype[self.atomtype_mov[i_1], self.atomtype_mov[i_2]]
            if pt >= 0:
                # Positions  
                pos_i1_1 = x1_3d[i_1]
                pos_i2_1 = x1_3d[i_2]
                pos_i1_2 = x2_3d[i_1]
                pos_i2_2 = x2_3d[i_2]
                
                # Distances
                r_12_1 = torch.sqrt(torch.sum((pos_i1_1 - pos_i2_1)**2) + self.eps)
                r_12_2 = torch.sqrt(torch.sum((pos_i1_2 - pos_i2_2)**2) + self.eps)
                
                invr_12_1 = 1.0 / r_12_1
                invr_12_2 = 1.0 / r_12_2
                
                # Second derivative
                temp = 2.0 * s2[pt] * (invr_12_1**3) * (invr_12_2**3)
                deriv = temp * (pos_i1_1[xyz_1] - pos_i2_1[xyz_1]) * (pos_i1_2[xyz_2] - pos_i2_2[xyz_2])
                result += deriv
        else:
            # Same atom
            i = i_1
            
            # Moving atoms
            if N_mov > 1:
                for j in range(N_mov):
                    if j != i:
                        pt = self.pairtype[self.atomtype_mov[i], self.atomtype_mov[j]]
                        if pt >= 0:
                            pos_i_1 = x1_3d[i]
                            pos_j_1 = x1_3d[j]
                            pos_i_2 = x2_3d[i]
                            pos_j_2 = x2_3d[j]
                            
                            r_ij_1 = torch.sqrt(torch.sum((pos_i_1 - pos_j_1)**2) + self.eps)
                            r_ij_2 = torch.sqrt(torch.sum((pos_i_2 - pos_j_2)**2) + self.eps)
                            
                            invr_ij_1 = 1.0 / r_ij_1
                            invr_ij_2 = 1.0 / r_ij_2
                            
                            temp = -2.0 * s2[pt] * (invr_ij_1**3) * (invr_ij_2**3)
                            deriv = temp * (pos_i_1[xyz_1] - pos_j_1[xyz_1]) * (pos_i_2[xyz_2] - pos_j_2[xyz_2])
                            result += deriv
            
            # Frozen atoms
            if N_fro > 0:
                for j in range(N_fro):
                    pt = self.pairtype[self.atomtype_mov[i], self.atomtype_fro[j]]
                    if pt >= 0:
                        pos_i_1 = x1_3d[i]
                        pos_i_2 = x2_3d[i]
                        pos_fro = self.conf_fro[j]
                        
                        r_ij_1 = torch.sqrt(torch.sum((pos_i_1 - pos_fro)**2) + self.eps)
                        r_ij_2 = torch.sqrt(torch.sum((pos_i_2 - pos_fro)**2) + self.eps)
                        
                        invr_ij_1 = 1.0 / r_ij_1
                        invr_ij_2 = 1.0 / r_ij_2
                        
                        temp = -2.0 * s2[pt] * (invr_ij_1**3) * (invr_ij_2**3)
                        deriv = temp * (pos_i_1[xyz_1] - pos_fro[xyz_1]) * (pos_i_2[xyz_2] - pos_fro[xyz_2])
                        result += deriv
        
        return result

    
    def _compute_derivative_diagonal_exact(self, x, dim):
        """
        Diagonal element for a derivative observation (diag=True path only).

        Despite the name this is a clamped heuristic built from d2(1/r)/dx2, not
        the exact d2K/dx dx' at x = x' (the full-matrix derivative blocks are
        exact). The diag=True path is never reached by the TAD code.
        """
        atom_idx = dim // 3
        coord_idx = dim % 3  # 0=x, 1=y, 2=z
        
        N_mov = self.atomtype_mov.shape[0]
        N_fro = self.atomtype_fro.shape[0]
        
        # Reshape position
        x_3d = x.reshape(-1, 3)
        
        # Get lengthscales
        ls = self.lengthscale.squeeze()
        if ls.dim() == 0:
            ls = ls.unsqueeze(0)
        s2 = 1.0 / ls.pow(2)
        
        # For d²K/dx² at same point, the kernel value is K(x,x) = outputscale
        # We need d²(dist²)/dx² at the same point
        
        d2dist2_dx2 = torch.tensor(0.0, dtype=x.dtype, device=x.device)
        
        # Contribution from moving atoms
        if N_mov > 1:
            for j in range(N_mov):
                if j != atom_idx:
                    pt = self.pairtype[self.atomtype_mov[atom_idx], self.atomtype_mov[j]]
                    if pt >= 0:
                        # Distance between atoms i and j
                        diff = x_3d[atom_idx] - x_3d[j]
                        r2 = torch.sum(diff**2) + self.eps
                        r = torch.sqrt(r2)
                        
                        # Second derivative of 1/r w.r.t. coordinate
                        # d²(1/r)/dx² = 3*x²/r^5 - 1/r³
                        coord_diff = diff[coord_idx]
                        term = s2[pt] * (3 * coord_diff**2 / r**5 - 1 / r**3)
                        d2dist2_dx2 += 2 * term  # Factor of 2 from the squared term
        
        # Contribution from frozen atoms
        if N_fro > 0:
            for j in range(N_fro):
                pt = self.pairtype[self.atomtype_mov[atom_idx], self.atomtype_fro[j]]
                if pt >= 0:
                    # Distance to frozen atom
                    diff = x_3d[atom_idx] - self.conf_fro[j]
                    r2 = torch.sum(diff**2) + self.eps
                    r = torch.sqrt(r2)
                    
                    coord_diff = diff[coord_idx]
                    term = s2[pt] * (3 * coord_diff**2 / r**5 - 1 / r**3)
                    d2dist2_dx2 += 2 * term
        
        # The diagonal element is K(x,x) * d²(dist²)/dx²
        # For the exponential, we also get a term from the square of first derivative
        # But at the same point, dist² = 0, so K(x,x) = outputscale
        
        # However, we need to be careful about the limiting behavior
        # For numerical stability, we use a finite difference approximation
        # or a reasonable bounded value
        
        if abs(d2dist2_dx2) > 1e6:  # Avoid numerical issues
            d2dist2_dx2 = torch.sign(d2dist2_dx2) * 1e6
        
        # The full expression includes both the second derivative term and
        # the squared first derivative term
        result = self.outputscale * max(0.1, min(abs(d2dist2_dx2), 10.0))
        
        return result
    
    

    def Kdiag(self, x):
        """Compute only the diagonal of the kernel matrix"""
        ret = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        ret[:] = self.outputscale
        return ret

class GPModelWithDerivatives_rbf_atomic(gpytorch.models.ExactGP):
    """
    GP model that uses RBFAtomicKernelGrad for handling derivative observations.
    """
    def __init__(self, train_x, train_y, likelihood, atomic_info):
        super().__init__(train_x, train_y, likelihood)
        
        # Extract number of moving atoms from atomic_info
        self.n_moving = len(atomic_info['moving_indices'])
        self.input_dim = 3 * self.n_moving
        
        # Store dimensions for later use
        self.n_dims = self.input_dim
        
        # Create mean module that handles augmented inputs
        self.mean_module = gpytorch.means.ConstantMean()
        
        # Create covariance module with RBFAtomicKernelGrad
        self.covar_module = RBFAtomicKernelGrad(
            conf_info=atomic_info,
            lengthscale_constraint=gpytorch.constraints.Positive()
        )
        
        # Enable derivative mode
        self.covar_module.include_derivatives = True
        
    def forward(self, x):
        # The input x has shape (n_samples, n_dims + n_dims + 1)
        # where the last n_dims + 1 columns are derivative indicators
        
        # For the mean, we just need a constant value regardless of derivative type
        batch_shape = x.shape[:-1]
        mean_x = self.mean_module(torch.zeros(*batch_shape, 1, device=x.device, dtype=x.dtype))
        
        # The covariance module will handle the augmented input
        covar_x = self.covar_module(x)
        
        # Ensure positive definiteness by adding jitter through lazy evaluation
        if self.training:
            # Use GPyTorch's built-in jitter handling
            with gpytorch.settings.cholesky_jitter(1e-2):
                return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
        else:
            return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)