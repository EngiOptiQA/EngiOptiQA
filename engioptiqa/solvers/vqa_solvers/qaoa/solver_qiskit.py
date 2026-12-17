from collections import defaultdict
from statistics import mode
from qiskit import QuantumCircuit, transpile
from qiskit.primitives import PrimitiveJob
from qiskit_aer import AerSimulator
import time


from .solver_base import QAOASolverBase

class QAOASolverQiskit(QAOASolverBase):
    """Shot-based QAOA solver on Qiskit backends through OpenQASM and Qiskit."""

    def __init__(self, token_file=None, proxy=None, backend=None, optimization_level=3,
                 *args, use_ibm_sampler=False, **kwargs):
        super().__init__(token_file=token_file, proxy=proxy, *args, **kwargs)
        if backend is not None:
            self.backend = backend
        else:
            self.setup_backend()
        if optimization_level not in range(4):
            raise ValueError("optimization_level must be an integer from 0 to 3.")
        self.optimization_level = optimization_level
        self.use_ibm_sampler = use_ibm_sampler

    def setup_backend(self):
        self.backend = AerSimulator()
        print(f"Using Qiskit backend: {self.backend.name}")

    def prepare_circuit(self, betas, gammas):
        circuit = QuantumCircuit.from_qasm_str(
            self.export_ansatz_qasm(betas, gammas)
        )

        print(f"Transpiling for backend {self.backend.name} with optimization level {self.optimization_level}...")
        transpiled_circuit = transpile(
            circuit,
            backend=self.backend,
            optimization_level=self.optimization_level,
        )

        return circuit, transpiled_circuit

    def sample_counts(self, betas, gammas, shots, timeout=None):
        self.circuit, self.transpiled = self.prepare_circuit(betas, gammas)
        print(f"Run transpiled circuit on {self.backend.name} with {shots} shots...")

        if self.use_ibm_sampler:
            try:
                from qiskit_ibm_runtime import SamplerV2
            except ModuleNotFoundError as error:
                if error.name != "qiskit_ibm_runtime":
                    raise
                raise ImportError(
                    "IBM Runtime sampling requires optional dependencies. "
                    "Install them with `pip install 'engioptiqa[ibm]'`."
                ) from error
            job = SamplerV2(mode=self.backend).run([self.transpiled], shots=shots)
        else:
            job = self.backend.run(self.transpiled, shots=shots)

        if isinstance(job, PrimitiveJob):
            result = job.result()
        else:
            result = job.result(timeout=timeout)

        if self.use_ibm_sampler:
            register_names = [register.name for register in reversed(self.transpiled.cregs)]
            counts = result[0].join_data(register_names).get_counts()
        elif not result.success:
            raise RuntimeError(
                "Backend execution failed.\nSystem messages: "
                f"{getattr(result, 'system_messages', None)}"
            )
        else:
            counts = result.get_counts(0)

        return self._result_to_counts(counts)

    def _result_to_counts(self, counts):
        return defaultdict(
            int,
            {
                tuple(
                    int(bit)
                    for bit in reversed(bitstring.replace(" ", ""))
                ): count
                for bitstring, count in counts.items()
                if count
            },
        )

    def select_parameters(self, mode, optimization_iterations=0, tau=None):
        if mode != "fixed":
            raise ValueError(f"Only 'fixed' mode is supported for {type(self).__name__}.")
        elif mode == "fixed" and optimization_iterations > 0:
            raise ValueError(f"Optimization iterations are not supported for 'fixed' mode in {type(self).__name__}.")
        return self.fixed_parameters(tau=tau)

    def execute(self, problem, betas, gammas, shots, timeout=None):
        start_time = time.perf_counter()
        counts = self.sample_counts(betas, gammas, shots, timeout=timeout)
        print(f"Sampling completed in {time.perf_counter() - start_time:.3f} s")
        return self.store_sample_results(problem, counts, shots)

    def solve_problem(self, problem, num_layers=1, mode='fixed',
                      shots=None, timeout=3600, tau=None, optimization_iterations=0):
        if not isinstance(num_layers, int) or num_layers <= 0:
            raise ValueError("Number of layers must be a positive integer.")
        if shots is None or not isinstance(shots, int) or shots <= 0:
            raise ValueError("Number of shots must be a positive integer.")
        if mode != "fixed":
            if not isinstance(optimization_iterations, int) or optimization_iterations <= 0:
                raise ValueError("optimization_iterations must be a positive integer.")
        self.prepare_problem_and_ansatz(problem, num_layers)
        betas, gammas = self.select_parameters(mode=mode, optimization_iterations=optimization_iterations, tau=tau)
        return self.execute(problem, betas, gammas, shots, timeout=timeout)