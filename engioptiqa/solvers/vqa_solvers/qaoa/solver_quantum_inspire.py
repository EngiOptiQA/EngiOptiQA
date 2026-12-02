from .solver_qiskit import QAOASolverQiskit

class QAOASolverQuantumInspire(QAOASolverQiskit):
    """Shot-based QAOA solver on Quantum Inspire backends through OpenQASM and Qiskit."""

    def __init__(self, token_file=None, proxy=None, backend_noise=False, backend=None,
                 optimization_level=3, *args, **kwargs):
        self.backend_noise = backend_noise
        super().__init__(token_file=token_file, proxy=proxy, backend=backend,
                         optimization_level=optimization_level, *args, **kwargs)

    def setup_backend(self):
        try:
            from qiskit_quantuminspire.qi_provider import QIProvider
        except ImportError as error:
            raise ImportError(
                "Quantum Inspire dependencies are required to use QAOASolverQuantumInspire. "
            ) from error

        provider = QIProvider()
        self.backend = provider.get_backend(name="QX emulator")
        print(f"Using Quantum Inspire backend: {self.backend.name}")
