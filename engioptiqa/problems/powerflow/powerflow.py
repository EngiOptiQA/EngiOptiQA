import numpy as np

from engioptiqa.variables.real_number import AdaptiveRange, RealNumber

from .powerflow_base import PowerFlowBase


class PowerFlow(PowerFlowBase):
    """AC power flow with binary ranges for both voltage components."""

    RANGE_REPRESENTATIONS = (
        "range_binary", "range_unary", "range_bce",
        "adaptive_range_binary", "adaptive_range_unary", "adaptive_range_bce",
    )
    DEFAULT_REPRESENTATION = "adaptive_range_binary"
    _adaptive_components = ()

    def generate_discretization(
        self,
        n_qubits_per_var,
        lower_lim_mu=None,
        upper_lim_mu=None,
        lower_lim_omega=None,
        upper_lim_omega=None,
        *,
        binary_representation=DEFAULT_REPRESENTATION,
        binary_representation_mu=None,
        binary_representation_omega=None,
        weight_upper_bound=None,
    ):
        """Set the range representation for both components or override either one.

        Bounds are shared across buses initially. Only adaptive representations
        allow per bus range changes. BCE requires a positive integer weight cap.
        """
        bits = self._validate_bits(n_qubits_per_var)
        bounds = (lower_lim_mu, upper_lim_mu, lower_lim_omega, upper_lim_omega)
        if any(value is None for value in bounds):
            raise ValueError("Provide both bounds for both voltage components.")

        ml, mh, wl, wh = map(float, bounds)
        if not np.isfinite([ml, mh, wl, wh]).all() or ml >= mh or wl >= wh:
            raise ValueError("Voltage bounds must be finite and increasing.")

        for rep in (binary_representation, binary_representation_mu, binary_representation_omega):
            if rep is not None and rep not in self.RANGE_REPRESENTATIONS:
                raise ValueError(
                    f"Unknown range representation {rep!r}. Choose from {self.RANGE_REPRESENTATIONS}."
                )
        mu_rep = binary_representation_mu or binary_representation
        omega_rep = binary_representation_omega or binary_representation
        if not mu_rep or not omega_rep:
            raise ValueError("Provide a representation for each voltage component.")
        if weight_upper_bound is not None and not any(
            rep.endswith("_bce") for rep in (mu_rep, omega_rep)
        ):
            raise ValueError("weight_upper_bound applies only to BCE representations.")

        mu = RealNumber.create(
            bits, mu_rep, a_min=ml, a_max=mh, weight_upper_bound=weight_upper_bound
        )
        omega = RealNumber.create(
            bits, omega_rep, a_min=wl, a_max=wh, weight_upper_bound=weight_upper_bound
        )
        n = self.data.n_bus
        self.a_min_mu, self.a_max_mu = np.full(n, ml), np.full(n, mh)
        self.a_min_omega, self.a_max_omega = np.full(n, wl), np.full(n, wh)
        self.real_number_mu, self.real_number_omega = mu, omega
        # The adaptive group index can differ from the physical component index.
        self._adaptive_components = tuple(
            i for i, number in enumerate((mu, omega)) if isinstance(number, AdaptiveRange)
        )
        self._initialize_voltages(bits)

    def _voltage_polys(self, i, q_mu, q_omega):
        if isinstance(self.real_number_mu, AdaptiveRange):
            self.real_number_mu.set_range(float(self.a_min_mu[i]), float(self.a_max_mu[i]))
        if isinstance(self.real_number_omega, AdaptiveRange):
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

        for i_group, component in enumerate(self._adaptive_components):
            name = ("mu", "omega")[component]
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
        return bool(self._adaptive_components)

    def get_number_of_adaptive_vars(self):
        """Return the number of bus indexed variables per adaptive group."""
        if self.has_adaptive_variables():
            return np.full(len(self._adaptive_components), self.data.n_bus, dtype=int)
        return np.array([0])

    def get_adaptive_vars(self, mu_sol, omega_sol):
        """Return adaptive groups in component order, omitting fixed ranges."""
        if not self.has_adaptive_variables():
            return None
        return [(mu_sol, omega_sol)[i] for i in self._adaptive_components]

    def _component_index(self, i_group):
        if not 0 <= i_group < len(self._adaptive_components):
            raise ValueError(f"Invalid adaptive group: {i_group}")
        return self._adaptive_components[i_group]

    def get_position_in_bit_array(self, i_group, i_var):
        component = self._component_index(i_group)
        if not 0 <= i_var < self.data.n_bus:
            raise IndexError(f"Invalid bus: {i_var}")
        if i_var == self.data.ref_bus:
            return None, None

        offset = i_var - int(i_var > self.data.ref_bus)
        start = (2 * offset + component) * self.n_qubits_per_var
        return start, start + self.n_qubits_per_var

    def get_real_number_object(self, i_group):
        if not self.has_adaptive_variables():
            return None
        return (self.real_number_mu, self.real_number_omega)[self._component_index(i_group)]

    def get_range_limits(self, i_group):
        if not self.has_adaptive_variables():
            return None, None
        bounds = ((self.a_min_mu, self.a_max_mu), (self.a_min_omega, self.a_max_omega))
        return bounds[self._component_index(i_group)]
