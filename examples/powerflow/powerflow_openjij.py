r"""Single step AC power flow with OpenJij simulated annealing.

Run from the EngiOptiQA repository root.

    python examples/powerflow/powerflow_openjij.py \
        --bus 2 --encoding range_encoding --bits 2 \
        --mu-lower 0.96 --mu-upper 1.04 --omega-lower -0.06 --omega-upper 0.06 \
        --num-reads 200 --seed 0

    python examples/powerflow/powerflow_openjij.py \
        --bus 2 --encoding incremental_encoding \
        --mu-center 1.0 --omega-center 0.0 --delta-mu 0.04 --delta-omega 0.06 \
        --num-reads 200 --seed 0

    python examples/powerflow/powerflow_openjij.py \
        --bus 2 --encoding range_encoding --bits 3 \
        --binary-representation-mu range_binary \
        --binary-representation-omega adaptive_range_unary

The output directory contains summary.csv, samples.csv and voltages.csv.
For small grids, the exact optimum is checked after the timed solver call.
Use --verify-max-bits 0 to skip this independent check.
"""

import argparse
import csv
import sys
import time
from datetime import datetime
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args():
    # Only the range formulation has a configurable bit depth.
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--encoding", choices=("range_encoding", "incremental_encoding"),
                          default="range_encoding")
    selected, _ = selector.parse_known_args()
    parser = argparse.ArgumentParser(parents=[selector], allow_abbrev=False,
                                     description="Single step AC power flow with OpenJij")
    parser.add_argument("--bus", type=int, choices=(2, 4, 9, 14), default=2)
    if selected.encoding == "range_encoding":
        from engioptiqa.problems.powerflow import PowerFlow

        choices = PowerFlow.RANGE_REPRESENTATIONS
        parser.add_argument("--binary-representation", choices=choices,
                            default=PowerFlow.DEFAULT_REPRESENTATION,
                            help="Representation for both components (default: %(default)s).")
        parser.add_argument("--binary-representation-mu", choices=choices,
                            help="Override the real component representation.")
        parser.add_argument("--binary-representation-omega", choices=choices,
                            help="Override the imaginary component representation.")
        parser.add_argument("--weight-upper-bound", type=positive_int,
                            help="Maximum bit weight, required for BCE representations.")
        parser.add_argument("--bits", type=positive_int, default=2,
                            help="Bits per range component (default 2).")
    parser.add_argument("--vset-file", type=Path, help="One voltage magnitude per bus in bus index order.")
    parser.add_argument("--mu-lower", type=float, default=0.96)
    parser.add_argument("--mu-upper", type=float, default=1.04)
    parser.add_argument("--omega-lower", type=float, default=-0.06)
    parser.add_argument("--omega-upper", type=float, default=0.06)
    parser.add_argument("--mu-center", type=float, default=1.0)
    parser.add_argument("--omega-center", type=float, default=0.0)
    parser.add_argument("--delta-mu", type=float, default=0.04)
    parser.add_argument("--delta-omega", type=float, default=0.06)
    parser.add_argument("--tolerance", type=float, default=1e-4, help="Report the mean squared AC residual against this value.")
    parser.add_argument("--no-reference", action="store_true", help="Skip the continuous reference solution.")
    parser.add_argument("--verify-max-bits", type=int, default=8, choices=range(17),
                        metavar="N", help="Verify the discrete optimum up to N bits (0 to disable, default 8, max 16).")
    parser.add_argument("--num-reads", type=positive_int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("--tolerance must be finite and positive")
    if args.vset_file is not None and not args.vset_file.is_file():
        parser.error("--vset-file must point to an existing file")
    if args.encoding == "range_encoding":
        mu_rep = args.binary_representation_mu or args.binary_representation
        omega_rep = args.binary_representation_omega or args.binary_representation
        uses_bce = any(rep.endswith("_bce") for rep in (mu_rep, omega_rep))
        if uses_bce and args.weight_upper_bound is None:
            parser.error("BCE requires --weight-upper-bound")
        if not uses_bce and args.weight_upper_bound is not None:
            parser.error("--weight-upper-bound applies only to BCE representations")
    return args


def print_voltage_report(problem, mu, omega, tolerance):
    magnitude, angle = problem.voltage_observables(mu, omega)
    residual = problem.compute_residual(mu, omega)
    mismatch = problem.compute_max_mismatch(mu, omega)
    print("\nBus          mu        omega        |V|       angle (deg)")
    for bus in range(problem.data.n_bus):
        print(f"{bus:3d} {mu[bus]:12.6f} {omega[bus]:12.6f} "
              f"{magnitude[bus]:12.6f} {angle[bus]:12.6f}")
    print(f"Physical AC residual (MSE): {residual:.9e}")
    print(f"Maximum absolute mismatch: {mismatch:.9e}")
    print(f"MSE within tolerance {tolerance:g}: {residual <= tolerance}")
    return magnitude, angle


def logical_samples(problem):
    """Keep record counts aligned even if the sampler iterates in energy order."""
    results = problem.results
    variables = list(results.variables)

    counts = {}
    for record in results.record:
        sample = dict(zip(variables, record.sample))
        count = record.num_occurrences
        bits = tuple(problem.get_bit_array(sample))
        previous = counts.get(bits, 0)
        if (previous is None or count is None or not isfinite(count)
                or count < 1 or int(count) != count):
            counts[bits] = None
        else:
            counts[bits] = previous + int(count)
    if not counts:
        raise RuntimeError("The solver returned no samples.")
    return [SimpleNamespace(values=bits, frequency=count) for bits, count in counts.items()]


def matches(value, target):
    return None if target is None else isclose(value, target, rel_tol=1e-10, abs_tol=1e-14)


def report_samples(solutions, summary, output):
    """Use probabilities only when the entire shot/read budget is accounted for."""
    total = summary["requested_samples"]
    available = all(s["frequency"] is not None for s in solutions)
    received = sum(s["frequency"] for s in solutions) if available else None
    valid = available and received == total
    if not valid:
        print(f"WARNING: Received {received} of {total} requested samples. Rates withheld.")
    optimum = summary["grid_min_mse"]
    best_mse = solutions[0]["residual"]
    rows = []
    print("\n=== Distinct returned logical assignments ===")
    print("Bits  |  Count  |  Fraction  |  MSE  |  Max mismatch  |  Grid optimum  |  MSE pass")
    for s in solutions:
        mse = s["residual"]
        count = s["frequency"]
        row = dict(bits="".join(map(str, s["bit_array"])),
                   reported_frequency=s["frequency"], count=count,
                   fraction=count / total if valid else None, mse=mse,
                   max_mismatch=s["max_mismatch"], grid_optimum=matches(mse, optimum),
                   mse_pass=mse <= summary["mse_tolerance"])
        rows.append(row)
        print("  |  ".join(display(v) for key, v in row.items() if key != "reported_frequency"))
    write_table(output / "samples.csv", rows)
    summary.update(distinct_returned_states=len(rows), returned_samples=received,
                   best_bits=rows[0]["bits"], best_mse=best_mse,
                   max_mismatch=rows[0]["max_mismatch"], mse_pass=rows[0]["mse_pass"],
                   found_grid_optimum=rows[0]["grid_optimum"])
    for key, predicate in [
        ("best_observed", lambda r: matches(r["mse"], best_mse)),
        ("grid_optimum", lambda r: r["grid_optimum"]),
        ("mse_pass", lambda r: r["mse_pass"]),
    ]:
        known = valid and (key != "grid_optimum" or optimum is not None)
        hits = sum(r["count"] for r in rows if predicate(r)) if known else None
        summary[key + "_count"] = hits
        summary[key + "_fraction"] = hits / total if known else None


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def display(value):
    if value is None:
        return "N/A"
    return f"{value:.10g}" if isinstance(value, (float, np.floating)) else str(value)


def report_voltage(problem, best, reference, tolerance, summary, output):
    mu, omega = best["mu"], best["omega"]
    print("\n=== Best returned solution ===")
    mag, angle = print_voltage_report(problem, mu, omega, tolerance)
    summary.update(reference_mse=None, reference_max_mismatch=None,
                   max_magnitude_error_pu=None, max_angle_error_deg=None)
    if reference is not None:
        v, theta = problem.voltage_observables(*reference)
        summary.update(
            reference_mse=problem.compute_residual(*reference),
            reference_max_mismatch=problem.compute_max_mismatch(*reference),
            max_magnitude_error_pu=np.max(np.abs(mag - v)),
            max_angle_error_deg=np.max(np.abs(problem.angle_error_deg(angle, theta))),
        )
    rows = [dict(bus=i, mu=mu[i], omega=omega[i], magnitude_pu=mag[i], angle_deg=angle[i])
            for i in range(len(mu))]
    write_table(output / "voltages.csv", rows)


def main():
    args = parse_args()
    from engioptiqa.problems.powerflow import PowerFlow, PowerFlowIncremental, PowerFlowData
    from engioptiqa.solvers import AnnealingSolverOpenJij

    case = HERE / "data" / f"{args.bus}-bus"
    if not case.is_dir():
        raise SystemExit(f"Case directory does not exist: {case}")
    v_set = np.loadtxt(args.vset_file) if args.vset_file is not None else None
    data = PowerFlowData(str(case), v_set=v_set)
    if data.n_bus != args.bus:
        raise ValueError(f"Expected {args.bus} buses, got {data.n_bus}")
    pv = data.v_set[data.pv_buses]
    if not np.isfinite(pv).all() or np.any(pv <= 0):
        raise SystemExit("Missing or invalid PV setpoints. Supply --vset-file with one magnitude per bus.")

    output = (HERE / "results" / f"powerflow_{args.bus}bus_openjij_{args.encoding}"
              / datetime.now().strftime("%Y_%m_%d-%H_%M_%S_%f"))
    print(f"Case: {args.bus}-bus | Solver: openjij | Encoding: {args.encoding}", flush=True)
    is_range = args.encoding == "range_encoding"
    cls = PowerFlow if is_range else PowerFlowIncremental
    problem = cls(data, output_path=str(output))
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if is_range:
        problem.generate_discretization(
            n_qubits_per_var=args.bits,
            binary_representation=args.binary_representation,
            binary_representation_mu=args.binary_representation_mu,
            binary_representation_omega=args.binary_representation_omega,
            weight_upper_bound=args.weight_upper_bound,
            lower_lim_mu=args.mu_lower, upper_lim_mu=args.mu_upper,
            lower_lim_omega=args.omega_lower, upper_lim_omega=args.omega_upper,
        )
    else:
        problem.generate_discretization(
            mu_center=args.mu_center, omega_center=args.omega_center,
            delta_mu=args.delta_mu, delta_omega=args.delta_omega,
        )
    discretization_s = time.perf_counter() - start

    reference = None
    reference_s = None
    if not args.no_reference:
        start = time.perf_counter()
        try:
            reference = problem.compute_reference_solution()
        except RuntimeError as exc:
            print(f"WARNING: Reference solver did not converge: {exc}")
        finally:
            reference_s = time.perf_counter() - start
        if reference is not None:
            print("\n=== Continuous reference ===")
            print_voltage_report(problem, *reference, args.tolerance)

    start = time.perf_counter()
    problem.generate_problem_formulation()
    formulation_s = time.perf_counter() - start
    n = len(problem.binary_model.get_variables())
    expected = 2 * problem.n_qubits_per_var * (data.n_bus - 1)
    if n != expected:
        raise RuntimeError(f"Expected {expected} logical variables, found {n}")
    summary = dict(solver="openjij", buses=args.bus, encoding=args.encoding,
                        bits_per_component=problem.n_qubits_per_var, logical_bits=n,
                        logical_states=2**n, mse_tolerance=args.tolerance,
                        discretization_s=discretization_s, reference_s=reference_s,
                        formulation_s=formulation_s)
    summary.update(
        binary_representation_mu=problem.real_number_mu.binary_representation if is_range else None,
        binary_representation_omega=problem.real_number_omega.binary_representation if is_range else None,
        weight_upper_bound=args.weight_upper_bound if is_range else None,
    )
    for key in ("mu_lower", "mu_upper", "omega_lower", "omega_upper",
                "mu_center", "omega_center", "delta_mu", "delta_omega"):
        is_bound = key.endswith(("lower", "upper"))
        summary[key] = getattr(args, key) if is_range == is_bound else None

    start = time.perf_counter()
    solver = AnnealingSolverOpenJij()
    solver.setup_solver()
    summary["solver_setup_s"] = time.perf_counter() - start
    summary.update(backend="openjij", requested_samples=args.num_reads,
                   sample_unit="reads", seed=args.seed)
    print(f"OpenJij simulated annealing | Reads: {args.num_reads} | Seed: {args.seed}", flush=True)

    # Keep decoding, reporting and exact verification outside the solver timer.
    start = time.perf_counter()
    try:
        solver.solve_problem(problem, num_reads=args.num_reads, seed=args.seed)
    finally:
        summary["solve_problem_s"] = time.perf_counter() - start
        print(f"Solver execution time (solve_problem): {summary['solve_problem_s']:.9f} s",
              flush=True)

    start = time.perf_counter()
    samples = logical_samples(problem)
    solutions = problem.analyze_results(results=samples, result_max=0)
    summary["analysis_s"] = time.perf_counter() - start
    if not solutions:
        raise RuntimeError("No decoded power-flow solutions.")
    summary["pipeline_s"] = sum(summary[k] for k in (
        "discretization_s", "formulation_s", "solver_setup_s", "solve_problem_s", "analysis_s"
    ))

    # Never substitute an enumerated solution for a sampled one.
    summary.update(verify_max_bits=args.verify_max_bits, verification_s=None, grid_min_mse=None)
    if n <= args.verify_max_bits:
        start = time.perf_counter()
        summary["grid_min_mse"] = min(
            problem.compute_residual(*problem.decode_voltages(bits))
            for bits in product((0, 1), repeat=n)
        )
        summary["verification_s"] = time.perf_counter() - start
    else:
        print("Grid optimum unavailable. Exact verification disabled or above the bit limit.")

    report_samples(solutions, summary, output)
    report_voltage(problem, solutions[0], reference, args.tolerance, summary, output)
    print("\n=== Single step summary (times in seconds, fractions from 0 to 1) ===")
    for key, value in summary.items():
        print(f"{key}: {display(value)}")
    write_table(output / "summary.csv", [summary])
    print(f"Output: {output}", flush=True)


if __name__ == "__main__":
    main()