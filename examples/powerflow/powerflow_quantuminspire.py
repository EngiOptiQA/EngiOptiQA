"""Discretized AC power flow analysis solved with QAOA on Quantum Inspire.

Examples:
    python examples/powerflow/powerflow_quantuminspire.py \
        --bus 2 --bits 2 --encoding adaptive_range_binary \
        --shots 200 --layers 1

    python examples/powerflow/powerflow_quantuminspire.py \
        --bus 2 --bits 1 --encoding increment_decrement \
        --mu-center 1.0 --omega-center 0.0 \
        --delta-mu 0.04 --delta-omega 0.06 \
        --shots 200 --layers 1
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from engioptiqa import (
    PowerFlow,
    PowerFlowData,
    QAOASolverQuantumInspire,
)


def print_voltage_report(problem, mu, omega, tolerance=1e-4):
    magnitude, angle = problem.voltage_observables(mu, omega)
    residual = float(problem.compute_residual(mu, omega))

    print("\nBus          mu        omega        |V|       angle (deg)")

    for i in range(len(mu)):
        print(
            f"{i:3d} {mu[i]:12.6f} {omega[i]:12.6f} "
            f"{magnitude[i]:12.6f} {angle[i]:12.6f}"
        )

    print(
        f"Physical AC residual: {residual:.9e}; "
        f"within tolerance {tolerance:g}: {residual <= tolerance}"
    )

    return residual, magnitude, angle


def verify_model(problem, bits):
    actual = len(problem.binary_model.get_variables())
    expected = 2 * bits * (problem.data.n_bus - 1)

    if actual != expected:
        raise RuntimeError(
            f"Expected {expected} binary variables, found {actual}"
        )

    return actual


def main():
    parser = argparse.ArgumentParser(
        description="AC power flow with EngiOptiQA/Quantum Inspire"
    )

    # Power flow settings
    parser.add_argument("--bus", type=int, choices=[2, 4, 9, 14], default=2)
    parser.add_argument("--bits", type=int, default=None)

    parser.add_argument(
        "--encoding",
        choices=["adaptive_range_binary", "increment_decrement"],
        default="adaptive_range_binary",
    )

    # adaptive-range-binary parameters
    parser.add_argument("--mu-lower", type=float, default=0.8)
    parser.add_argument("--mu-upper", type=float, default=1.2)
    parser.add_argument("--omega-lower", type=float, default=-0.2)
    parser.add_argument("--omega-upper", type=float, default=0.2)

    # increment-decrement parameters
    parser.add_argument("--mu-center", type=float, default=1.0)
    parser.add_argument("--omega-center", type=float, default=0.0)
    parser.add_argument("--delta-mu", type=float, default=0.04)
    parser.add_argument("--delta-omega", type=float, default=0.06)

    # QAOA settings
    parser.add_argument("--shots", type=int, default=200)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=3600)

    parser.add_argument(
        "--optimization-level",
        type=int,
        choices=[0, 1, 2, 3],
        default=3,
    )

    # Physical convergence settings
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--no-reference", action="store_true")

    args = parser.parse_args()

    if args.bits is None:
        args.bits = 1 if args.encoding == "increment_decrement" else 2

    if args.encoding == "increment_decrement" and args.bits != 1:
        parser.error("increment_decrement requires --bits 1")

    if (
        args.bits < 1
        or args.shots < 1
        or args.layers < 1
        or args.timeout < 1
    ):
        parser.error("bits, shots, layers and timeout must be positive")

    if not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("Tolerance must be finite and positive")

    # Load power-flow case
    case = HERE / "data" / f"{args.bus}-bus"

    if not case.is_dir():
        parser.error(f"Case directory does not exist: {case}")

    # Separate output directories for the two encodings
    output = (
        HERE
        / "results"
        / f"powerflow_{args.bus}bus_qi_{args.encoding}"
        / datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
    )

    output.mkdir(parents=True, exist_ok=True)

    data = PowerFlowData(str(case))

    if data.n_bus != args.bus:
        raise ValueError(f"Expected {args.bus} buses, got {data.n_bus}")

    problem = PowerFlow(data, output_path=str(output))

    print(
        f"Case: {args.bus}-bus; "
        f"solver=Quantum Inspire; "
        f"encoding={args.encoding}; bits={args.bits}",
        flush=True,
    )

    # Continuous reference solution
    if not args.no_reference:
        try:
            ref_mu, ref_omega = problem.compute_reference_solution()

            print("\n=== Continuous reference ===")

            print_voltage_report(
                problem, ref_mu, ref_omega, args.tolerance
            )

        except RuntimeError as exc:
            print(f"WARNING: Reference solver did not converge: {exc}")

    # Generate voltage discretization
    if args.encoding == "increment_decrement":

        problem.generate_discretization(
            n_qubits_per_var=args.bits,
            binary_representation=args.encoding,
            mu_center=args.mu_center,
            omega_center=args.omega_center,
            delta_mu=args.delta_mu,
            delta_omega=args.delta_omega,
        )

        print(
            f"Initial centers: "
            f"mu={args.mu_center}, omega={args.omega_center}"
        )

        print(
            f"Step sizes: "
            f"delta_mu={args.delta_mu}, delta_omega={args.delta_omega}"
        )

    else:

        problem.generate_discretization(
            n_qubits_per_var=args.bits,
            binary_representation=args.encoding,
            lower_lim_mu=args.mu_lower,
            upper_lim_mu=args.mu_upper,
            lower_lim_omega=args.omega_lower,
            upper_lim_omega=args.omega_upper,
        )

        print(f"Real range: [{args.mu_lower}, {args.mu_upper}]")
        print(
            f"Imaginary range: [{args.omega_lower}, {args.omega_upper}]"
        )

    # Generate PUBO formulation
    problem.generate_problem_formulation()

    n = verify_model(problem, args.bits)

    print(f"Logical binary variables: {n}", flush=True)
    print(f"Package discretization: {args.encoding}")

    # Quantum Inspire solver.
    # Automatically selects the QX emulator.
    solver = QAOASolverQuantumInspire(
        optimization_level=args.optimization_level,
    )

    print(f"Backend: {solver.backend.name}")
    print(f"QAOA layers: {args.layers}")
    print(f"Shots: {args.shots}")

    # Execute QAOA using fixed parameter implementation
    solver.solve_problem(
        problem,
        num_layers=args.layers,
        mode="fixed",
        shots=args.shots,
        timeout=args.timeout,
    )

    # Analyze sampled solutions using the physical objective
    solutions = problem.analyze_results(result_max=1)

    if not solutions:
        raise RuntimeError("Quantum Inspire returned no samples")

    best = solutions[0]

    mu = np.asarray(best["mu"])
    omega = np.asarray(best["omega"])

    residual, magnitudes, angles = print_voltage_report(
        problem, mu, omega, args.tolerance
    )

    # Save the best voltage solution
    with (output / "voltages.csv").open("w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "bus", "mu", "omega", "magnitude_pu", "angle_deg"
        ])

        for i in range(data.n_bus):
            writer.writerow([
                i, mu[i], omega[i], magnitudes[i], angles[i]
            ])

    print(f"Best physical residual: {residual:.9e}")
    print(f"Output: {output}", flush=True)


if __name__ == "__main__":
    main()