from .solver_pennylane import QAOASolverPennylane
from .solver_qiskit import QAOASolverQiskit

__all__ = ["QAOASolverPennylane", "QAOASolverQiskit"]

try:
    import qiskit_aqt_provider
except ImportError:
    pass
else:
    from .solver_aqt import QAOASolverAQT
    __all__.append("QAOASolverAQT")

try:
    import qiskit_quantuminspire
except ImportError:
    pass
else:
    from .solver_quantum_inspire import QAOASolverQuantumInspire
    __all__.append("QAOASolverQuantumInspire")
