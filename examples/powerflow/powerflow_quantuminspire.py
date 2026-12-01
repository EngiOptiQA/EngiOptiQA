"""One-shot EngiOptiQA PUBO solved using QAOA (Aer / Quantum Inspire).

Use identical encoding, bit count, bounds and increment sizes in powerflow_openjij.py
for an apples-to-apples binary optimization comparison.

  --encoding adaptive_range : RealNumber absolute grid (2/3/4 bits)
  --encoding increment_decrement : paper-style +/- with 2 bits

The increment/decrement encoding here is ONE SHOT with a fixed center.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from engioptiqa import PowerFlow, PowerFlowData
from engioptiqa.solvers.vqa_solvers.qaoa.solver_quantuminspire import (
    QuantumInspireQAOAExecutor,
)
def print_voltage_report(problem, mu, omega, tolerance=1e-4):
    magnitude, angle = problem.voltage_observables(mu, omega)
    residual = float(problem.compute_residual(mu, omega))
    print("\nBus          mu        omega        |V|       angle (deg)")
    for i in range(len(mu)):
        print(f"{i:3d} {mu[i]:12.6f} {omega[i]:12.6f} "
              f"{magnitude[i]:12.6f} {angle[i]:12.6f}")
    print(f"Physical AC residual: {residual:.9e}; "
          f"within tolerance {tolerance:g}: {residual <= tolerance}")
    return residual, magnitude, angle


def verify_model(problem, bits):
    actual = len(problem.binary_model.get_variables())
    expected = 2 * bits * (problem.data.n_bus - 1)
    if actual != expected:
        raise RuntimeError(f"Expected {expected} binary variables, found {actual}")
    return actual


def bits_to_assignment(bitstring, variable_ids):
    """Qiskit renders q_(n-1)..q_0; Amplify IDs match Qiskit q_0..q_(n-1)."""
    if len(bitstring) != len(variable_ids) or set(bitstring) - {'0', '1'}:
        raise ValueError('Invalid QAOA bitstring')
    return {int(k): int(bit) for k, bit in zip(variable_ids, reversed(bitstring))}


def backend_info(name):
    from qiskit_quantuminspire.qi_provider import QIProvider
    found = {backend.name: backend for backend in QIProvider().backends()}
    if name not in found:
        raise ValueError(f'Unknown backend {name!r}; available: {list(found)}')
    return found[name]


def main():
    parser = argparse.ArgumentParser(description='One-shot EngiOptiQA PUBO with QAOA')
    parser.add_argument('--bus', type=int, choices=[2, 4, 9, 14], default=2)
    parser.add_argument('--bits', type=int, default=2)
    parser.add_argument('--encoding', choices=['adaptive_range_binary', 'range_binary', 'increment_decrement'], default='adaptive_range_binary')
    parser.add_argument('--lower-lim', type=float, default=None,
                        help='Optional legacy common lower bound for both components')
    parser.add_argument('--upper-lim', type=float, default=None,
                        help='Optional legacy common upper bound for both components')
    parser.add_argument('--mu-lower', type=float, default=None)
    parser.add_argument('--mu-upper', type=float, default=None)
    parser.add_argument('--omega-lower', type=float, default=None)
    parser.add_argument('--omega-upper', type=float, default=None)
    parser.add_argument('--mu-base', type=float, default=1.0)
    parser.add_argument('--omega-base', type=float, default=0.0)
    parser.add_argument('--delta-mu', type=float, default=0.04)
    parser.add_argument('--delta-omega', type=float, default=0.06)
    parser.add_argument('--mode', choices=['local', 'qi'], default='local')
    parser.add_argument('--backend', default='QX emulator')
    parser.add_argument('--list-backends', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--allow-unavailable', action='store_true')
    parser.add_argument('--layers', type=int, default=1)
    parser.add_argument('--maxiter', type=int, default=60)
    parser.add_argument('--shots', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--tolerance', type=float, default=1e-4)
    parser.add_argument('--top-k', type=int, default=20,
                        help='Maximum bitstrings shown in stdout; CSV contains all measured states')
    args = parser.parse_args()

    if args.list_backends:
        from qiskit_quantuminspire.qi_provider import QIProvider
        for backend in QIProvider().backends():
            print(f'{backend.name}: {backend.num_qubits} qubits')
        print('Use `qi backends list` to check live operational status.')
        return
    if min(args.bits, args.layers, args.maxiter, args.shots, args.top_k) < 1:
        parser.error('bits/layers/maxiter/shots/top-k must be positive')
    if not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error('tolerance must be positive and finite')
    if args.encoding == 'increment_decrement' and args.bits != 2:
        parser.error('increment_decrement requires exactly 2 bits per component')
    if (args.lower_lim is None) != (args.upper_lim is None):
        parser.error('--lower-lim and --upper-lim must be provided together')
    if args.lower_lim is not None and args.lower_lim >= args.upper_lim:
        parser.error('Common voltage bounds must be increasing')
    for low, high in ((args.mu_lower, args.mu_upper), (args.omega_lower, args.omega_upper)):
        if low is not None and high is not None and low >= high:
            parser.error('Component voltage bounds must be increasing')

    case = HERE / 'data' / f'{args.bus}-bus'
    if not case.is_dir():
        parser.error(f'Case directory does not exist: {case}')
    data = PowerFlowData(str(case))
    if data.n_bus != args.bus:
        raise ValueError(f'Expected {args.bus} buses, got {data.n_bus}')
    problem = PowerFlow(data)
    n_qubits = 2 * args.bits * (data.n_bus - 1)
    print(f'Case: {args.bus}-bus | bits/component={args.bits} | logical qubits={n_qubits}')
    print(f'Encoding: {args.encoding}; mode: {args.mode}')
    if args.encoding == 'increment_decrement':
        print('Fixed center with paper-style +/- increments; not an iterative run')
    else:
        print('Voltage bounds come from the package discretizer')
    if data.pv_buses:
        print('WARNING: The current PowerFlow objective does not enforce PV voltage setpoints.')

    if args.mode == 'qi':
        backend = backend_info(args.backend)
        if n_qubits > backend.num_qubits:
            raise ValueError(f'{args.backend} has {backend.num_qubits} qubits; need {n_qubits}')
        print(f'QI backend: {backend.name} ({backend.num_qubits} qubits). '
              'Check availability with `qi backends list`.')
    if n_qubits > 12:
        print(f'Current executor supports at most 12 qubits; requested {n_qubits}.')
        if not args.check_only:
            raise ValueError('Too many qubits for current QAOA executor')
    if args.check_only:
        print('Capacity check complete: no PUBO constructed and no job submitted.')
        return

    if args.encoding == 'increment_decrement':
        problem.generate_discretization(
            n_qubits_per_var=args.bits,
            binary_representation=args.encoding,
            mu_center=args.mu_base, omega_center=args.omega_base,
            delta_mu=args.delta_mu, delta_omega=args.delta_omega,
        )
    else:
        problem.generate_discretization(
            n_qubits_per_var=args.bits,
            binary_representation=args.encoding,
            lower_lim=args.lower_lim, upper_lim=args.upper_lim,
            mu_lower=args.mu_lower, mu_upper=args.mu_upper,
            omega_lower=args.omega_lower, omega_upper=args.omega_upper,
        )
    problem.generate_problem_formulation()
    actual = verify_model(problem, args.bits)
    print(f'Generated PUBO using EngiOptiQA: {actual} binary variables')
    qaoa = QuantumInspireQAOAExecutor.from_problem(problem, expected_qubits=actual)
    if len(qaoa.variable_ids) != actual:
        raise RuntimeError('QAOA executor variable count differs from EngiOptiQA PUBO')

    # Check that the QAOA Hamiltonian diagonal agrees with the physical
    # residual evaluated using EngiOptiQA's OWN voltage decoder.
    for state in {0, (1 << actual) - 1, int(np.argmin(qaoa.energies))}:
        bitstring = format(state, f'0{actual}b')
        assignment = bits_to_assignment(bitstring, qaoa.variable_ids)
        mu, omega = problem.decode_voltages(assignment)
        physical = float(problem.compute_residual(mu, omega))
        encoded = float(qaoa.energies[state])
        if not np.isclose(physical, encoded, atol=1e-7, rtol=1e-6):
            raise RuntimeError(f'PUBO/voltage decode mismatch for {bitstring}: '
                               f'physical={physical}, Hamiltonian={encoded}')

    print(f'Exact discrete minimum residual: {qaoa.energies.min():.9e}')
    print('Optimizing angles with a local statevector...', flush=True)
    angles, optimization = qaoa.optimize_locally(
        layers=args.layers, maxiter=args.maxiter, seed=args.seed)
    print('Optimized angles:', angles)
    print(f'Ideal statevector mean residual: {optimization.fun:.9e}', flush=True)

    if args.mode == 'local':
        outcome = qaoa.sample_locally(angles, shots=args.shots, seed=args.seed)
    else:
        outcome = qaoa.submit_quantum_inspire(
            angles, backend_name=args.backend, shots=args.shots,
            allow_unavailable=args.allow_unavailable)

    assignment = bits_to_assignment(outcome.best_bitstring, qaoa.variable_ids)
    mu, omega = problem.decode_voltages(assignment)
    print(f'Best bitstring: {outcome.best_bitstring}')
    print(f'Best PUBO energy: {outcome.best_energy:.9e}')
    print(f'Sampled mean PUBO energy: {outcome.mean_energy:.9e}')
    print(f'Shots: {outcome.shots}')
    if outcome.job_id:
        print(f'Quantum Inspire job ID: {outcome.job_id}')
    residual, magnitudes, angles_deg = print_voltage_report(problem, mu, omega, args.tolerance)

    print('\n=== Measurement distribution (most frequent first) ===')
    print(f"{'Bitstring':>14} {'Counts':>8} {'Prob.':>10} {'Physical cost':>16}")
    measured = sorted(outcome.counts.items(), key=lambda pair: pair[1], reverse=True)
    for bits_str, count in measured[:args.top_k]:
        print(f'{bits_str:>14} {count:8d} {count/outcome.shots:10.3%} '
              f'{qaoa.energies[int(bits_str, 2)]:16.8e}')
    if len(measured) > args.top_k:
        print(f'... {len(measured) - args.top_k} more states in counts.csv')

    output = (HERE / 'results' / f'powerflow_{args.bus}bus_qaoa_{args.encoding}' /
              datetime.now().strftime('%Y_%m_%d-%H_%M_%S'))
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'voltages.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['bus', 'mu', 'omega', 'magnitude_pu', 'angle_deg'])
        for i in range(data.n_bus):
            writer.writerow([i, mu[i], omega[i], magnitudes[i], angles_deg[i]])
    with (output / 'counts.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['bitstring', 'counts', 'probability', 'physical_residual'])
        for bits_str, count in sorted(outcome.counts.items()):
            writer.writerow([bits_str, count, count / outcome.shots,
                             float(qaoa.energies[int(bits_str, 2)])])
    summary = dict(bus=args.bus, encoding=args.encoding, bits_per_component=args.bits,
                   qubits=n_qubits, backend=args.backend if args.mode == 'qi' else 'Aer',
                   angles=angles.tolist(), shots=outcome.shots,
                   best_bitstring=outcome.best_bitstring,
                   best_energy=float(outcome.best_energy),
                   mean_energy=float(outcome.mean_energy),
                   physical_residual=residual,
                   exact_discrete_minimum=float(qaoa.energies.min()),
                   qi_job_id=outcome.job_id)
    (output / 'run.json').write_text(json.dumps(summary, indent=2))
    print(f'Output: {output}', flush=True)


if __name__ == '__main__':
    main()
