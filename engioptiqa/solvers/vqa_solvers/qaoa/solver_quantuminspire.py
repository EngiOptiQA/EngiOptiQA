from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Mapping

import numpy as np


def binary_to_z(
    terms: Mapping[tuple[int, ...], float],
    variable_ids,
):
    """Convert a PUBO into a sum of Pauli-Z products.

    The binary-to-spin transformation is q_i = (1 - Z_i) / 2.
    """

    ids = tuple(variable_ids)
    positions = {v: i for i, v in enumerate(ids)}

    if len(positions) != len(ids):
        raise ValueError("Variable IDs must be distinct")

    coefficients = defaultdict(float)

    for variables, coefficient in terms.items():
        positions_in_term = tuple(
            sorted({positions[int(v)] for v in variables})
        )

        k = len(positions_in_term)

        for size in range(k + 1):
            for subset in combinations(positions_in_term, size):
                mask = sum(1 << i for i in subset)

                sign = -1.0 if size % 2 else 1.0

                coefficients[mask] += (
                    float(coefficient) * sign / (2**k)
                )

    return {
        mask: value
        for mask, value in coefficients.items()
        if abs(value) > 1e-14
    }


def diagonal_energies(z_coefficients, n_qubits):
    """Evaluate the Hamiltonian energy for every bitstring."""

    energies = np.zeros(1 << n_qubits, dtype=float)

    for state in range(1 << n_qubits):
        energies[state] = sum(
            coefficient
            * (
                -1
                if (state & mask).bit_count() % 2
                else 1
            )
            for mask, coefficient in z_coefficients.items()
        )

    return energies


@dataclass
class QAOAOutcome:
    counts: dict[str, int]
    best_bitstring: str
    best_energy: float
    mean_energy: float
    shots: int
    job_id: str | None = None


class QuantumInspireQAOAExecutor:
    """Optimize QAOA locally, then execute locally or on Quantum Inspire."""

    def __init__(self, terms, variable_ids, max_qubits=12):
        self.variable_ids = tuple(int(i) for i in variable_ids)
        self.n_qubits = len(self.variable_ids)

        if not 1 <= self.n_qubits <= max_qubits:
            raise ValueError(
                f"Supports 1..{max_qubits} qubits for now"
            )

        self.z = binary_to_z(terms, self.variable_ids)

        self.energies = diagonal_energies(
            self.z,
            self.n_qubits,
        )

        nonconstant_norm = sum(
            abs(coefficient)
            for mask, coefficient in self.z.items()
            if mask
        )

        self.scale = max(nonconstant_norm, 1e-12)

    @classmethod
    def from_problem(cls, problem, expected_qubits=None):
        """Extract the native PUBO from EngiOptiQA."""

        polynomial = problem.binary_model

        if not hasattr(polynomial, "as_dict"):
            if hasattr(polynomial, "objective"):
                polynomial = polynomial.objective

        if not hasattr(polynomial, "as_dict"):
            raise TypeError(
                "Expected an Amplify polynomial with as_dict()"
            )

        terms = polynomial.as_dict()

        variable_ids = sorted({
            int(variable)
            for term in terms
            for variable in term
        })

        if (
            expected_qubits is not None
            and len(variable_ids) != expected_qubits
        ):
            raise ValueError(
                f"PUBO contains {len(variable_ids)} variables; "
                f"expected {expected_qubits}"
            )

        return cls(terms, variable_ids)

    def circuit(self, angles, measure=False):
        """Construct a p-layer QAOA circuit."""

        from qiskit import QuantumCircuit
        from qiskit.circuit.library import PauliEvolutionGate
        from qiskit.quantum_info import SparsePauliOp

        angles = np.asarray(angles, dtype=float)

        if angles.ndim != 1 or len(angles) % 2:
            raise ValueError(
                "Angles must be [gamma0, beta0, gamma1, beta1, ...]"
            )

        n = self.n_qubits

        circuit = QuantumCircuit(n)
        circuit.h(range(n))

        labels = []

        for mask, coefficient in self.z.items():
            if not mask:
                continue

            label = "".join(
                "Z" if mask & (1 << i) else "I"
                for i in reversed(range(n))
            )

            labels.append(
                (label, coefficient / self.scale)
            )

        if not labels:
            raise ValueError(
                "The PUBO is constant; QAOA cannot optimize it"
            )

        hamiltonian = SparsePauliOp.from_list(labels)

        for gamma, beta in angles.reshape(-1, 2):
            circuit.append(
                PauliEvolutionGate(
                    hamiltonian,
                    time=float(gamma),
                ),
                range(n),
            )

            for wire in range(n):
                circuit.rx(
                    2 * float(beta),
                    wire,
                )

        if measure:
            circuit.measure_all()

        return circuit

    def optimize_locally(
        self,
        layers=1,
        maxiter=60,
        seed=0,
    ):
        """Optimize QAOA parameters using exact statevectors."""

        from qiskit.quantum_info import Statevector
        from scipy.optimize import minimize

        rng = np.random.default_rng(seed)

        initial = rng.uniform(
            0,
            np.pi,
            size=2 * layers,
        )

        def expectation(angles):
            state = Statevector.from_instruction(
                self.circuit(angles)
            )

            return float(
                np.dot(
                    state.probabilities(),
                    self.energies,
                )
            )

        result = minimize(
            expectation,
            initial,
            method="COBYLA",
            options={"maxiter": maxiter},
        )

        return np.asarray(result.x, dtype=float), result

    def evaluate_counts(self, counts, job_id=None):
        """Convert measurement counts to original PUBO energies."""

        cleaned = {}
        for bitstring, count in counts.items():
            bits = str(bitstring).replace(" ", "")
            if len(bits) != self.n_qubits or set(bits) - {"0", "1"}:
                raise ValueError(f"Invalid measurement bitstring: {bitstring!r}")
            if not isinstance(count, (int, np.integer)) or count < 0:
                raise ValueError(f"Invalid measurement count: {count!r}")
            if count:
                cleaned[bits] = cleaned.get(bits, 0) + int(count)

        if not cleaned:
            raise RuntimeError(
                "No measurement counts were returned"
            )

        values = {
            bitstring: float(
                self.energies[int(bitstring, 2)]
            )
            for bitstring in cleaned
        }

        best_bitstring = min(
            values,
            key=values.get,
        )

        shots = sum(cleaned.values())

        mean_energy = sum(
            cleaned[bitstring] * values[bitstring]
            for bitstring in cleaned
        ) / shots

        return QAOAOutcome(
            counts=cleaned,
            best_bitstring=best_bitstring,
            best_energy=values[best_bitstring],
            mean_energy=mean_energy,
            shots=shots,
            job_id=job_id,
        )

    def sample_locally(
        self,
        angles,
        shots=1024,
        seed=0,
    ):
        """Sample QAOA on the local Qiskit Aer simulator."""

        from qiskit import transpile
        from qiskit_aer import AerSimulator

        backend = AerSimulator()

        compiled = transpile(
            self.circuit(angles, measure=True),
            backend=backend,
        )

        result = backend.run(
            compiled,
            shots=shots,
            seed_simulator=seed,
        ).result()

        return self.evaluate_counts(
            result.get_counts()
        )

    @staticmethod
    def list_quantum_inspire_backends():
        """Print the backends visible to the logged-in account."""

        from qiskit_quantuminspire.qi_provider import QIProvider

        provider = QIProvider()
        backends = provider.backends()

        print("\n=== Quantum Inspire Backends ===")

        for backend in backends:
            available = getattr(
                backend,
                "available",
                None,
            )

            if callable(available):
                available = available()

            status_text = (
                "available" if available is True
                else "unavailable" if available is False
                else "not reported"
            )

            print(
                f"{backend.name:15s} "
                f"qubits={backend.num_qubits:<3d} "
                f"availability={status_text}"
            )

        print(
            "\nFor detailed live status, also run: "
            "qi backends list"
        )

    def submit_quantum_inspire(
        self,
        angles,
        backend_name="QX emulator",
        shots=1024,
        allow_unavailable=False,
    ):
        """Compile and submit one QAOA circuit to a selected QI backend."""

        from qiskit import transpile
        from qiskit_quantuminspire.qi_provider import QIProvider

        provider = QIProvider()

        backends = {
            backend.name: backend
            for backend in provider.backends()
        }

        if backend_name not in backends:
            raise ValueError(
                f"Unknown backend '{backend_name}'. "
                f"Available names: {list(backends)}"
            )

        backend = backends[backend_name]

        if self.n_qubits > backend.num_qubits:
            raise ValueError(
                f"QAOA needs {self.n_qubits} qubits, "
                f"but {backend_name} has {backend.num_qubits}"
            )

        if shots < 1:
            raise ValueError("Shots must be positive")

        available = getattr(
            backend,
            "available",
            None,
        )

        if callable(available):
            available = available()

        if available is False:
            message = (
                f"Backend '{backend_name}' is reported "
                "as unavailable."
            )

            if not allow_unavailable:
                raise RuntimeError(
                    message
                    + " Check 'qi backends list'. "
                    "Use --allow-unavailable only if "
                    "you deliberately want to try submission."
                )

            print("WARNING:", message)

        backend_type = backend.get_backend_type()

        max_shots = getattr(
            backend_type,
            "max_number_of_shots",
            None,
        )

        if max_shots is not None and shots > max_shots:
            raise ValueError(
                f"Backend '{backend_name}' allows at most "
                f"{max_shots} shots; requested {shots}"
            )

        print("\n=== Quantum Inspire Submission ===")
        print("Selected backend:", backend_name)
        print("Logical qubits:", self.n_qubits)
        print("Backend qubits:", backend.num_qubits)
        print("Requested shots:", shots)

        circuit = self.circuit(
            angles,
            measure=True,
        )

        compiled = transpile(
            circuit,
            backend=backend,
            optimization_level=3,
        )

        print("Compiled circuit depth:", compiled.depth())
        print(
            "Compiled gate counts:",
            dict(compiled.count_ops()),
        )

        print("Submitting circuit...")

        job = backend.run(
            compiled,
            shots=shots,
        )

        job_id = str(job.job_id())

        print("Quantum Inspire job ID:", job_id)
        print("Retrieving result...")

        result = job.result()

        if not result.success:
            raise RuntimeError(
                "Quantum Inspire execution failed. "
                f"System messages: "
                f"{getattr(result, 'system_messages', None)}"
            )

        return self.evaluate_counts(
            result.get_counts(),
            job_id=job_id,
        )
