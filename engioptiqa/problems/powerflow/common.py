from abc import abstractmethod
from pathlib import Path
from collections.abc import Mapping

import numpy as np
import pandas as pd
from amplify import Model, Values, sum_poly
from scipy.optimize import least_squares

from engioptiqa.problems.problem import Problem


class PowerFlowData:
    """
    Read case data from a directory containing the following files:
    pd.txt, qd.txt, pg.txt, qg.txt, bus_type.csv,
    g.csv, b.csv, vmin.txt, vmax.txt, pmin.txt, pmax.txt, qmin.txt, qmax.txt, cost.txt

    Bus types are encoded as slack=0, PV=1, PQ=2.

    v_set (optional): full bus indexed voltage magnitude array. If omitted,
    vset.txt is read when present; equal vmin/vmax at PV buses can also
    specify setpoints. Otherwise PV setpoints must be supplied explicitly.
    """

    def __init__(self, path, v_set=None):

        path = Path(path)

        # load bus types and indices
        buses = pd.read_csv(path / 'bus_type.csv')
        buses = buses.astype({'index': int, 'type': int})
        self.n_bus = len(buses)
        if sorted(buses['index']) != list(range(self.n_bus)):
            raise ValueError('Bus indices must be consecutive and zero-based.')
        refs = buses.loc[buses['type'] == 0, 'index'].tolist()

        # validate bus types and ensure there is exactly one slack bus
        if len(refs) != 1 or not buses['type'].isin([0, 1, 2]).all():
            raise ValueError('Expected one slack bus and valid PV/PQ bus types.')
        self.ref_bus = int(refs[0]) # index of the slack bus
        self.pv_buses = buses.loc[buses['type'] == 1, 'index'].tolist() # indices of PV buses
        self.pq_buses = buses.loc[buses['type'] == 2, 'index'].tolist() # indices of PQ buses

        # load power demand and generation data
        for name in ('pd', 'qd', 'pg', 'qg'):
            values = np.atleast_1d(np.loadtxt(path / f'{name}.txt'))
            if values.shape != (self.n_bus,) or not np.isfinite(values).all():
                raise ValueError(f'Invalid bus-indexed {name} data.')
            setattr(self, f'{name}_arr', values)

        # load line properties
        self.g_matrix = self._sparse_to_dense(path / 'g.csv', self.n_bus)
        self.b_matrix = self._sparse_to_dense(path / 'b.csv', self.n_bus)

        # load voltage and power limits and cost coefficients
        for attr, filename in (('v_min', 'vmin'), ('v_max', 'vmax'),
                               ('p_min', 'pmin'), ('p_max', 'pmax'),
                               ('q_min', 'qmin'), ('q_max', 'qmax'),
                               ('cost', 'cost')):
            setattr(self, attr, np.loadtxt(path / f'{filename}.txt'))

        # load voltage setpoints (optional)
        if v_set is None and (path / 'vset.txt').exists():
            v_set = np.loadtxt(path / 'vset.txt')
        self.v_set = np.full(self.n_bus, np.nan)
        if v_set is not None:
            self.v_set = np.asarray(v_set, dtype=float).copy()
            if self.v_set.shape != (self.n_bus,):
                raise ValueError('v_set must contain one entry per bus.')
        elif self.pv_buses:
            lo, hi = np.asarray(self.v_min), np.asarray(self.v_max)
            if lo.shape == hi.shape == (self.n_bus,):
                for i in self.pv_buses:
                    if np.isclose(lo[i], hi[i], rtol=0, atol=1e-12):
                        self.v_set[i] = lo[i]
        self.v_set[self.ref_bus] = 1.0


    @staticmethod
    def _sparse_to_dense(csv_file, n_bus):
        """
        Convert a sparse representation of a matrix in CSV format to a dense NumPy array.
        """

        edges = pd.read_csv(csv_file)
        rows = edges['source'].to_numpy(dtype=int) # source bus indices
        cols = edges['target'].to_numpy(dtype=int) # target bus indices
        values = edges['weight'].to_numpy(dtype=float) # weights
        if (np.any(rows < 0) or np.any(rows >= n_bus) or
                np.any(cols < 0) or np.any(cols >= n_bus) or
                not np.isfinite(values).all()):
            raise ValueError(f'Invalid admittance entries: {csv_file}')
        matrix = np.zeros((n_bus, n_bus))
        np.add.at(matrix, (rows, cols), values)

        return matrix


class PowerFlow(Problem):
    """Shared AC power flow model for rectangular voltage encodings.

    The objective combines active power mismatches at PV and PQ buses,
    reactive power mismatches at PQ buses and voltage magnitude errors at PV buses.

    The slack voltage is fixed at 1+0j. Power inputs and admittance must
    use consistent p.u. units. Generator reactive limits are not enforced.
    """

    def __init__(self, data, output_path=None):
        super().__init__(output_path)
        self.name = 'AC Power Flow Analysis'
        self.data = data
        self.print_and_log(self.name + '\n')

    @abstractmethod
    def generate_discretization(self, n_qubits_per_var, **kwargs):
        """Configure the voltage encoding and allocate its binary variables."""

    @abstractmethod
    def _voltage_polys(self, i, q_mu, q_omega):
        """Return the two voltage polynomials for a non-slack bus."""

    @abstractmethod
    def _solution_fields(self, mu, omega):
        """Return the encoding specific fields for a decoded solution."""

    @staticmethod
    def _validate_bits(n_qubits_per_var):
        if (not isinstance(n_qubits_per_var, (int, np.integer)) or
                isinstance(n_qubits_per_var, (bool, np.bool_)) or
                n_qubits_per_var < 1):
            raise ValueError('n_qubits_per_var must be a positive integer.')
        return int(n_qubits_per_var)

    def _initialize_voltages(self, bits):
        """Allocate a fresh set of binary variables for the voltage components."""
        self.n_qubits_per_var = bits
        self.initialize_discretization()
        self.generate_voltage_polys()

    def generate_voltage_polys(self):
        """Allocate bits in interleaved bus order, skipping the slack bus."""
        mu_polys, omega_polys = [], []
        for i in range(self.data.n_bus):
            if i == self.data.ref_bus:
                mu_polys.append(1.)
                omega_polys.append(0.)
                continue

            # Generate binary variables for the voltage components at bus i
            q_mu = self.variable_generator.array('Binary', self.n_qubits_per_var, name=f'q_mu_{i}')
            q_omega = self.variable_generator.array('Binary', self.n_qubits_per_var, name=f'q_omega_{i}')

            mu, omega = self._voltage_polys(i, q_mu, q_omega)
            mu_polys.append(mu)
            omega_polys.append(omega)

        self.mu_polys, self.omega_polys = mu_polys, omega_polys
        self.n_problem_variables = 2 * self.n_qubits_per_var * (self.data.n_bus-1)
        self._variable_ids = tuple(range(self.n_problem_variables)) # Store the original variable IDs for decoding results

    def update_formulation(self, best_solution=None):
        """Rebuild the problem using the updated discretization."""

        if hasattr(self, "results"):
            del self.results

        self._initialize_voltages(self.n_qubits_per_var)
        self.generate_problem_formulation()

    def _pv_setpoints(self):
        # Return the specified voltage magnitudes for PV buses, or an empty array if there are none.
        # Physical formulation shared by both encodings.
        pv = np.asarray(self.data.pv_buses, dtype=int)
        if not pv.size:
            return np.empty(0)
        values = np.asarray(getattr(self.data, 'v_set', None), dtype=float)
        if values.shape != (self.data.n_bus,) or not np.isfinite(values[pv]).all() or np.any(values[pv] <= 0):
            raise ValueError('Provide positive specified voltage magnitudes for all PV buses (v_set).')
        return values[pv]

    def _injection_polys(self, mu, omega):
        """Generate active and reactive power injection polynomials."""

        G, B = self.data.g_matrix, self.data.b_matrix
        p_poly, q_poly = [], []

        for i in range(self.data.n_bus):
            neighbors = np.flatnonzero((G[i] != 0) | (B[i] != 0))

            i_real = sum_poly(
                float(G[i, j]) * mu[j] - float(B[i, j]) * omega[j]
                for j in neighbors
            ) if neighbors.size else 0.0

            i_imag = sum_poly(
                float(B[i, j]) * mu[j] + float(G[i, j]) * omega[j]
                for j in neighbors
            ) if neighbors.size else 0.0

            p_poly.append(mu[i] * i_real + omega[i] * i_imag)
            q_poly.append(omega[i] * i_real - mu[i] * i_imag)

        return p_poly, q_poly

    def generate_problem_formulation(self):
        if not hasattr(self, 'mu_polys'):
            raise RuntimeError('Call generate_discretization first.')
        d = self.data
        targets = self._pv_setpoints()
        p, q = self._injection_polys(self.mu_polys, self.omega_polys)
        terms = [(p[i]+float(d.pd_arr[i]-d.pg_arr[i]))**2 for i in list(d.pq_buses)+list(d.pv_buses)]
        terms += [(q[i]+float(d.qd_arr[i]-d.qg_arr[i]))**2 for i in d.pq_buses]
        terms += [(self.mu_polys[i]**2+self.omega_polys[i]**2-float(v)**2)**2
                  for i,v in zip(d.pv_buses, targets)]
        if not terms:
            raise ValueError('Power flow requires at least one non-slack bus.')
        self.poly = sum_poly(terms)/(2*max(1,d.n_bus-1))
        self.binary_model = Model(self.poly)
        self.print_and_log(f'Number of binary variables: {len(self.binary_model.get_variables())}\n')

    def _residual_vector(self, mu, omega):
        d = self.data
        mu, omega = np.asarray(mu, dtype=float), np.asarray(omega, dtype=float)
        if mu.shape != (d.n_bus,) or omega.shape != (d.n_bus,):
            raise ValueError('Voltage arrays must contain one value per bus.')
        if not np.isfinite(mu).all() or not np.isfinite(omega).all():
            raise ValueError('Voltages must be finite.')
        if not np.isclose(mu[d.ref_bus],1.,rtol=0,atol=1e-12) or not np.isclose(omega[d.ref_bus],0.,rtol=0,atol=1e-12):
            raise ValueError('Slack voltage must be 1+0j.')
        ir = d.g_matrix@mu-d.b_matrix@omega
        ii = d.b_matrix@mu+d.g_matrix@omega
        p, q = mu*ir+omega*ii, omega*ir-mu*ii
        ip = np.asarray(list(d.pq_buses)+list(d.pv_buses), dtype=int)
        iq = np.asarray(d.pq_buses, dtype=int)
        iv = np.asarray(d.pv_buses, dtype=int)
        return np.concatenate((p[ip]+d.pd_arr[ip]-d.pg_arr[ip],
                               q[iq]+d.qd_arr[iq]-d.qg_arr[iq],
                               mu[iv]**2+omega[iv]**2-self._pv_setpoints()**2))

    def compute_residual_vector(self, mu, omega):
        """public wrapper to support OuterOpt:
        Return the physical AC power flow mismatch vector --> individual equation diagnostics"""
        return self._residual_vector(mu, omega)

    def compute_residual(self, mu, omega):
        """Compute the mean squared power flow residual --> optimization objective"""
        r = self._residual_vector(mu, omega)
        return float(np.mean(r**2)) if r.size else 0.0

    def compute_max_mismatch(self, mu, omega):
        """supports OuterOpt:
        Return the maximum absolute AC power flow mismatch --> physical convergence criterion"""

        residuals = self.compute_residual_vector(mu, omega)

        return float(np.max(np.abs(residuals), initial=0.0))

    def compute_reference_solution(self, tol=1e-12, max_iter=200):
        n = self.data.n_bus
        free = np.flatnonzero(np.arange(n) != self.data.ref_bus)
        def unpack(x):
            mu, omega = np.ones(n), np.zeros(n)
            mu[free], omega[free] = x[:len(free)], x[len(free):]
            return mu, omega
        x0 = np.r_[np.ones(len(free)), np.zeros(len(free))]
        result = least_squares(lambda x: self._residual_vector(*unpack(x)), x0,
                               ftol=tol, xtol=tol, gtol=tol, max_nfev=max_iter)
        max_mismatch = float(
            np.max(np.abs(result.fun), initial=0.0)
        )

        if not np.isfinite(max_mismatch) or max_mismatch > 1e-7:
            raise RuntimeError(
                f"Reference solver stopped with maximum "
                f"mismatch {max_mismatch:.3e}. "
                f"Solver message: {result.message}"
            )

        mu, omega = unpack(result.x)
        self.mu_reference = mu
        self.omega_reference = omega
        self.residual_reference = self.compute_residual(
            mu, omega
        )
        self.print_and_log(
            f"Reference residual: "
            f"{self.residual_reference:.3e}\n"
        )

        return mu, omega

    def get_bit_array(self, result):
        # Decode original decision variables, independent of sample key order.
        if isinstance(result, Mapping) or hasattr(result, 'keys'):
            values = result
        elif hasattr(result, 'values'):
            values = result.values
        else:
            values = result
        # Amplify Values uses single-variable polynomials as keys.
        if isinstance(values, Values):
            values = {variable.id: bit for variable, bit in values.items()}
        if hasattr(values, 'keys'):
            try:
                bits = [values[i] for i in self._variable_ids]
            except KeyError as exc:
                raise ValueError(f'Sample is missing original variable ID {exc}.') from exc
        else:
            bits = list(values)
        if len(bits) != self.n_problem_variables or any(b not in (0,1) for b in bits):
            raise ValueError('Expected a complete original binary assignment.')
        return [int(b) for b in bits]

    def decode_voltages(self, result):
        """Decode voltages by evaluating their binary polynomials."""

        bits = self.get_bit_array(result)
        values = dict(zip(self._variable_ids, bits))

        def decode(poly):
            if not hasattr(poly, 'as_dict'):
                return float(poly)

            return float(sum(
                c * np.prod([values[i] for i in ids])
                for ids, c in poly.as_dict().items()
            ))

        return (
            np.array([decode(p) for p in self.mu_polys]),
            np.array([decode(p) for p in self.omega_polys]),
        )

    def analyze_results(self, results=None, result_max=5):
        if results is None:
            if not hasattr(self, 'results'):
                raise RuntimeError('No solver results available.')
            results = self.results
        solutions = []
        for index,result in enumerate(results):
            bits = self.get_bit_array(result)
            mu, omega = self.decode_voltages(result)

            residual_vector = self.compute_residual_vector(mu, omega)
            residual = float(np.mean(residual_vector**2))
            max_mismatch = float(
                np.max(np.abs(residual_vector), initial=0.0)
            )

            magnitude, angle = self.voltage_observables(mu,omega)
            # QAOA currently supplies placeholder energy=0; report physical PUBO energy.
            if hasattr(results, 'record'):
                frequency = results.record[index]['num_occurrences']
                solver_energy = results.record[index]['energy']
            else:
                frequency = getattr(result,'frequency',np.nan)
                solver_energy = getattr(result,'energy',np.nan)

            solutions.append(dict(
                bit_array=bits,
                mu=mu,
                omega=omega,
                voltage_magnitude=magnitude,
                voltage_angle=np.deg2rad(angle),
                voltage_angle_deg=angle,
                residual=residual,
                objective=residual,
                max_mismatch=max_mismatch,
                **self._solution_fields(mu, omega),
                energy=residual,
                solver_energy=solver_energy,
                frequency=frequency,
            ))

        solutions.sort(key=lambda s:s['residual'])
        for i,entry in enumerate(solutions[:result_max]):
            self._report_solution(i,entry)
        self._summarise_best(solutions)
        return solutions

    def get_best_solution(self, results=None):
        solutions = self.analyze_results(results, result_max=0)
        return solutions[0] if solutions else None

    def _report_solution(self, i_result, entry):
        output = (f"Solution {i_result}\n\tenergy = {entry['energy']:.6g}, "
                  f"frequency = {entry['frequency']}\n\tresidual = {entry['residual']:.3e}\n")
        for i in range(self.data.n_bus):
            output += (f"\tBus {i}: |V| = {entry['voltage_magnitude'][i]:.4f}, "
                       f"theta = {entry['voltage_angle_deg'][i]:+7.3f} deg\n")
        self.print_and_log(output)

    def _summarise_best(self, solutions):
        if not solutions:
            return
        best = solutions[0]
        output = f"Best sampled residual: {best['residual']:.3e}\n"
        if hasattr(self,'residual_reference'):
            v,theta = self.voltage_observables(self.mu_reference,self.omega_reference)
            err = self.angle_error_deg(best['voltage_angle_deg'],theta)
            output += (f"Reference residual: {self.residual_reference:.3e}\n"
                       f"|V| max abs error: {np.max(np.abs(best['voltage_magnitude']-v)):.3e} p.u.\n"
                       f"theta max abs error: {np.max(np.abs(err)):.3e} deg\n")
        self.print_and_log(output)

    @staticmethod
    def voltage_observables(mu, omega):
        return np.hypot(mu,omega), np.rad2deg(np.arctan2(omega,mu))

    @staticmethod
    def angle_error_deg(angle, reference_angle):
        return (np.asarray(angle)-np.asarray(reference_angle)+180)%360-180
