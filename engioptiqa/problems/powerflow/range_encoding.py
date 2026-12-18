import numpy as np

from engioptiqa.variables.real_number import RealNumber

from .common import PowerFlow


class RangePowerFlow(PowerFlow):
    """AC power flow with binary ranges for both voltage components."""

    binary_representation = "adaptive_range_binary"

    def generate_discretization(
        self,
        n_qubits_per_var,
        lower_lim_mu=None,
        upper_lim_mu=None,
        lower_lim_omega=None,
        upper_lim_omega=None,
    ):
        """Initialize the real and imaginary voltage ranges at every bus."""
        bits = self._validate_bits(n_qubits_per_var)
        bounds = (lower_lim_mu, upper_lim_mu, lower_lim_omega, upper_lim_omega)
        if any(value is None for value in bounds):
            raise ValueError("Provide both bounds for both voltage components.")

        ml, mh, wl, wh = map(float, bounds)
        if not np.isfinite([ml, mh, wl, wh]).all() or ml >= mh or wl >= wh:
            raise ValueError("Voltage bounds must be finite and increasing.")

        n = self.data.n_bus
        self.a_min_mu, self.a_max_mu = np.full(n, ml), np.full(n, mh)
        self.a_min_omega, self.a_max_omega = np.full(n, wl), np.full(n, wh)
        self.real_number_mu = RealNumber.create(
            bits, self.binary_representation, a_min=ml, a_max=mh
        )
        self.real_number_omega = RealNumber.create(
            bits, self.binary_representation, a_min=wl, a_max=wh
        )
        self._initialize_voltages(bits)

    def _voltage_polys(self, i, q_mu, q_omega):
        self.real_number_mu.set_range(float(self.a_min_mu[i]), float(self.a_max_mu[i]))
        self.real_number_omega.set_range(float(self.a_min_omega[i]), float(self.a_max_omega[i]))
        return self.real_number_mu.evaluate(q_mu), self.real_number_omega.evaluate(q_omega)

    def _solution_fields(self, mu, omega):
        return {"adaptive_vars": self.get_adaptive_vars(mu.copy(), omega.copy())}

    def update_formulation(self, best_solution=None):
        """Check updated ranges before rebuilding the shared power flow model."""
        self.validate_adaptive_ranges()
        super().update_formulation(best_solution)

    def validate_adaptive_ranges(self):
        """Validate adaptive voltage ranges at non-slack buses."""

        if not self.has_adaptive_variables():
            return

        free = np.arange(self.data.n_bus) != self.data.ref_bus

        for i_group, name in enumerate(("mu", "omega")):

            a_min, a_max = self.get_range_limits(i_group)

            invalid = np.flatnonzero(
                free & (
                    ~np.isfinite(a_min)
                    | ~np.isfinite(a_max)
                    | (a_max <= a_min)
                )
            )

            if invalid.size:
                i = int(invalid[0])

                raise ValueError(
                    f"Invalid adaptive range for {name} "
                    f"at bus {i}: "
                    f"min={a_min[i]}, max={a_max[i]}"
                )

    def update_solution(self, i_group, sol_bit_array, sol_encoded):
        """Update encoded bits after range adjustment."""

        if not self.has_adaptive_variables():
            raise RuntimeError("Call generate_discretization first.")

        for i, bits in enumerate(sol_encoded):
            start, end = self.get_position_in_bit_array(i_group, i)

            if start is not None:
                if len(bits) != end - start:
                    raise ValueError("Wrong number of encoded bits.")

                sol_bit_array[start:end] = bits

        return sol_bit_array

    def has_adaptive_variables(self):
        return hasattr(self, 'real_number_mu') and hasattr(self, 'real_number_omega')

    def get_number_of_adaptive_vars(self):
        """Return the number of bus indexed variables per adaptive group."""
        if self.has_adaptive_variables():
            return np.array([self.data.n_bus, self.data.n_bus])
        return np.array([0])

    def get_adaptive_vars(self, mu_sol, omega_sol):
        """Return the two voltage groups after discretization."""
        return [mu_sol, omega_sol] if self.has_adaptive_variables() else None

    def get_position_in_bit_array(self, i_group, i_var):
        # Return the start and end indices in the bit array for the specified group (0=mu, 1=omega) and bus index.
        if i_group not in (0, 1):
            raise ValueError(f'Invalid group: {i_group}')
        if not 0 <= i_var < self.data.n_bus:
            raise IndexError(f'Invalid bus: {i_var}')
        if i_var == self.data.ref_bus:
            return None, None

        offset = i_var - int(i_var > self.data.ref_bus) # Adjust index for skipping the slack bus
        start = (2*offset+i_group)*self.n_qubits_per_var # Calculate the starting index in the bit array
        return start, start+self.n_qubits_per_var

    def get_real_number_object(self, i_group):
        # Return the RealNumber object for mu (i_group=0) or omega (i_group=1), or None if not adaptive.
        if i_group not in (0, 1):
            raise ValueError(f'Invalid group: {i_group}')
        if not self.has_adaptive_variables():
            return None
        return (self.real_number_mu, self.real_number_omega)[i_group]

    def get_range_limits(self, i_group):
        # Return the adaptive range limits for mu (i_group=0) or omega (i_group=1), or None if not adaptive.
        if i_group not in (0, 1):
            raise ValueError(f'Invalid group: {i_group}')
        if not self.has_adaptive_variables():
            return None, None
        return ((self.a_min_mu, self.a_max_mu),
                (self.a_min_omega, self.a_max_omega))[i_group]
