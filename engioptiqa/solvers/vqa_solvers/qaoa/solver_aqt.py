from .solver_qiskit import QAOASolverQiskit

class QAOASolverAQT(QAOASolverQiskit):
    """Shot-based QAOA solver on AQT backends through OpenQASM and Qiskit."""

    def __init__(self, token_file=None, proxy=None, backend_noise=False, backend=None,
                 optimization_level=3, *args, **kwargs):
        self.backend_noise = backend_noise
        super().__init__(token_file=token_file, proxy=proxy, backend=backend,
                         optimization_level=optimization_level, *args, **kwargs)

    def setup_backend(self):
        try:
            from qiskit_aqt_provider import AQTProvider
        except ImportError as error:
            raise ImportError(
                "Optional AQT dependencies are required to use QAOASolverAQT. "
                "Install them with `pip install engioptiqa[aqt]`."
            ) from error

        provider = AQTProvider()
        if self.backend_noise:
            self.backend = provider.offline.noisy()
        else:
            self.backend = provider.offline.ideal()
        print(f"Using AQT backend: {self.backend.name}")

    def get_sampler(self):
        from qiskit_aqt_provider.primitives import AQTSampler
        return AQTSampler(backend=self.backend)



