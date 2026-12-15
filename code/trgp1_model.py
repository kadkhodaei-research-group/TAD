"""Thermodynamic-residence GP1: the thermal noise level used by GP1.

ThermodynamicResidenceGP1 estimates, from the phonon frequencies and the
temperature, how much the energies and forces of thermal snapshots scatter
(the harmonic potential-energy scatter of the snapshots; legacy: from the heat
capacity in units of k_B), then the noise standard deviations. The walker
divides the result by the number of atoms and passes it to GP1. At 0 K there
is no scatter and no noise.
"""
import numpy as np
from constants import KB_EV_PER_K
from gp1_model import GP1


class ThermodynamicResidenceGP1(GP1):
    def __init__(self, current_location, temperature, mass, local_pes, atomic_info=None):
        super().__init__(current_location, temperature, mass, local_pes, atomic_info=atomic_info)

    def calculate_heat_capacity(self, eigenvalues_tr):
        """Calculate heat capacity Cv in units of k_B (dimensionless)."""
        k_B_au = self._k_B_au()
        Cv_total = 0.0
        for omega in eigenvalues_tr:
            if omega > 1e-6:  # Skip acoustic modes
                x = omega / (k_B_au * self.temperature)  # hbar omega / k_B T (hbar = 1)
                if x < 1e-6:  # High temperature limit
                    Cv_total += 1.0
                elif x < 50:  # (x >= 50, the low temperature limit, adds 0)
                    exp_x = np.exp(x)
                    Cv_total += (x**2) * exp_x / ((exp_x - 1)**2)
        return Cv_total

    def potential_energy_scatter(self, eigenvalues_tr):
        """Standard deviation (eV) of the harmonic potential energy of the snapshots
        that generate_thermal_snapshot draws.

        Mode s contributes U_s = omega_s^2 Q_s^2 / 2 with a Gaussian Q_s of variance
        <Q_s^2>, so Var(U) = sum_s 2 <U_s>^2. Classically <U_s> = k_B T / 2 and
        sigma_U = k_B T sqrt(N_modes / 2); with zero-point motion (--legacy classical-snapshots)
        <U_s> = hbar omega_s (2 n_s + 1) / 4, the amplitude used for the snapshots.
        Modes are filtered as in calculate_heat_capacity.
        """
        omega = np.asarray(eigenvalues_tr, dtype=float)
        omega = omega[omega > 1e-6]
        z = omega / (self._k_B_au() * self.temperature)  # hbar omega / k_B T (hbar = 1)
        if not self._correction('classical-snapshots'):
            n = np.zeros_like(z)
            n[z <= 50] = 1.0 / np.expm1(z[z <= 50])       # as in generate_thermal_snapshot
            mean_u = z * (2 * n + 1) / 4                   # <U_s> / k_B T
        else:
            mean_u = np.full_like(z, 0.5)
        return KB_EV_PER_K * self.temperature * np.sqrt(2 * np.sum(mean_u ** 2))

    def calculate_thermal_noise(self, eigenvalues_tr, eigenvectors_tr, num_snapshots=50):
        """(sigma_F, sigma_E): force (eV/Å) and energy (eV) noise of thermal snapshots."""
        if self.temperature == 0:
            return 0.0, 0.0
        displacements = self.generate_thermal_snapshot(num_snapshots, eigenvalues_tr, eigenvectors_tr) - self.current_location
        average_u_squared = np.mean(np.linalg.norm(displacements, axis=1) ** 2)
        Cv_dimensionless = self.calculate_heat_capacity(eigenvalues_tr)

        sigma_E = KB_EV_PER_K * self.temperature * np.sqrt(Cv_dimensionless)   # energy fluctuation
        sigma_F = sigma_E / np.sqrt(average_u_squared)                           # force fluctuation

        if self._correction('thermal-energy-noise'):
            # N2 (docs/NUMERICAL_NOTES.pdf): GP1 is trained on snapshot potential
            # energies; k_B T sqrt(Cv) is the canonical total-energy fluctuation, which
            # is sqrt(2) too large classically and misses the zero-point scatter. The
            # force noise above keeps its own (unchanged) estimate.
            sigma_E = self.potential_energy_scatter(eigenvalues_tr)
        return sigma_F, sigma_E
