"""GP2: the surrogate the dimer walks on in TAD and in the GP2 dimer/NEB methods.

GP2 is trained on all accurate observations collected so far (for TAD: the
GP1 thermal evaluations) and gives energies and forces anywhere in between;
training and prediction come from gp_base.GPSurrogateModel.
"""
import numpy as np

from gp_base import GPSurrogateModel
from typing import List, Optional, Any, Dict


class GP2(GPSurrogateModel):
    """Gaussian Process model for saddle point search guidance.
    
    This class extends GPSurrogateModel to provide a surrogate model
    that guides the dimer method in finding saddle points. It maintains
    a training dataset of positions, energies, and forces, and updates
    the model as new points are explored.
    
    Attributes:
        training_data (List): List containing:
            - positions: Array of explored configurations
            - energies: Array of energy values
            - forces: Array of force vectors
        path (Optional[str]): Path for saving model data
        atomic_info (Optional[Dict]): Atomic information for GP2
    """
    def __init__(
        self,
        training_data: List[Any],
        path: Optional[str] = None,
        atomic_info: Optional[Dict] = None,
        use_gpu: bool = False,
    ) -> None:
        """Initialize GP2 with initial training data.
        
        Args:
            training_data: Initial [positions, energies, forces] dataset
                - positions: moving-atom coordinates (N_samples, 3*N_moving)
                - energies: Energy values (N_samples,)
                - forces: moving-atom forces (N_samples, 3*N_moving)
            path: Optional path for saving model data
            atomic_info: Atomic information for GP2
            use_gpu: Use GPU acceleration for training and inference
        """
        super().__init__(atomic_info=atomic_info, use_gpu=use_gpu)

        self.energy_reference = None  # Will be set by Walker when first energy is calculated

        # Validate training data dimensions
        positions, energies, forces = training_data
        n_moving = len(atomic_info['moving_indices'])
        n_atoms_total = positions.shape[1] // 3  # equals n_moving (moving-atom data); name kept for compatibility
        expected_dim = n_moving * 3
        
        # Check dimensions - should be moving atoms only
        if positions.shape[1] != expected_dim:
            raise ValueError(
                f"Position dimension mismatch. Expected {expected_dim} "
                f"(3*{n_moving} moving atoms), got {positions.shape[1]}"
            )
        
        if forces.shape[1] != expected_dim:
            raise ValueError(
                f"Force dimension mismatch. Expected {expected_dim} "
                f"(3*{n_moving} moving atoms), got {forces.shape[1]}"
            )
        
        self.training_data = [positions, energies, forces]
        self.path = path
        self.n_atoms_total = n_atoms_total
        self.n_moving = n_moving
        # G1 (docs/NUMERICAL_NOTES.pdf): (H0, x0), the moving-atom Hessian at the start x0;
        # GP2 then learns the difference from the harmonic surface E = dx.H0.dx/2, F = -H0 dx
        self.harmonic = None

    def _harmonic_part(self, positions):
        """Energy and force of the harmonic surface at positions (n, 3N) or (3N,)."""
        H0, x0 = self.harmonic
        dx = np.atleast_2d(positions) - x0
        return 0.5 * np.einsum('ni,ij,nj->n', dx, H0, dx), -dx @ H0

    def train(self, training_data, **kwargs):
        if self.harmonic is not None:
            x, e, f = training_data
            eh, fh = self._harmonic_part(x)
            training_data = [x, np.asarray(e).reshape(-1) - eh, np.asarray(f) - fh]
        return super().train(training_data, **kwargs)

    def predict(self, test_data):
        e, f, var_e, var_f = super().predict(test_data)
        if self.harmonic is not None:
            eh, fh = self._harmonic_part(test_data)
            e, f = np.asarray(e).reshape(-1) + eh, np.asarray(f) + fh
        return e, f, var_e, var_f




