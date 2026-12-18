import numpy as np

from .powerflow_base import PowerFlowBase


class PowerFlowIncremental(PowerFlowBase):
    """AC power flow with one increment or decrement per voltage component."""

    # binary_representation = "incremental"

    def generate_discretization(
        self,
        *,
        mu_center=None,
        omega_center=None,
        delta_mu=None,
        delta_omega=None,
    ):
        """Represent each non-slack voltage component by a single signed step."""
        self._set_aqpf_parameters(mu_center, omega_center, delta_mu, delta_omega)
        self._initialize_voltages(1)

    def _voltage_polys(self, i, q_mu, q_omega):
        mu = float(self.mu_center[i]) + float(self.delta_mu[i]) * (2 * q_mu[0] - 1)
        omega = float(self.omega_center[i]) + float(self.delta_omega[i]) * (2 * q_omega[0] - 1)
        return mu, omega

    def _solution_fields(self, mu, omega):
        return {"adaptive_vars": None}

    def _set_aqpf_parameters(self, mu_center, omega_center, delta_mu, delta_omega):
        """Validate scalar or bus indexed parameters and fix the slack voltage."""
        n = self.data.n_bus

        def bus_array(value, default, name):
            arr = np.asarray(default if value is None else value, dtype=float)
            if arr.ndim == 0:
                arr = np.full(n, float(arr))
            if arr.shape != (n,) or not np.isfinite(arr).all():
                raise ValueError(f'{name} must be a finite scalar or a bus indexed array.')
            return arr.copy()

        if delta_mu is None or delta_omega is None:
            raise ValueError('Provide delta_mu and delta_omega.')

        mc = bus_array(mu_center, 1., 'mu_center')
        wc = bus_array(omega_center, 0., 'omega_center')
        dm = bus_array(delta_mu, None, 'delta_mu')
        dw = bus_array(delta_omega, None, 'delta_omega')

        free = np.arange(n) != self.data.ref_bus

        # Validate that non-slack step sizes are positive
        if np.any(dm[free] <= 0) or np.any(dw[free] <= 0):
            raise ValueError('Non-slack step sizes must be positive.')

        # Set slack bus parameters to fixed values
        mc[self.data.ref_bus], wc[self.data.ref_bus] = 1., 0.
        self.mu_center, self.omega_center = mc, wc
        self.delta_mu, self.delta_omega = dm, dw

    def update_aqpf_solution(self, mu_sol, omega_sol, delta_mu, delta_omega):
        """Update centers and step sizes and rebuild the power flow model."""
        if not hasattr(self, "n_qubits_per_var"):
            raise RuntimeError("Call generate_discretization first.")
        self._set_aqpf_parameters(mu_sol, omega_sol, delta_mu, delta_omega)
        self.update_formulation()

    def get_aqpf_parameters(self):
        """Return copies of voltage centers and step sizes."""
        if not hasattr(self, "n_qubits_per_var"):
            raise RuntimeError("Call generate_discretization first.")
        return (
            self.mu_center.copy(),
            self.omega_center.copy(),
            self.delta_mu.copy(),
            self.delta_omega.copy(),
        )
