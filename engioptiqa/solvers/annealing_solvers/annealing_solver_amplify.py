from amplify import solve, ToshibaSQBM2Client
from amplify import AmplifyAEClient
from amplify.client.ocean import DWaveSamplerClient, LeapHybridSamplerClient
from datetime import timedelta

from .annealing_solver import AnnealingSolver

class AnnealingSolverAmplify(AnnealingSolver):
    """
        Annealing solver that uses the Amplify SDK.

        :param client_type: The client type.
        :param token_file: The path of the file that includes the token for the Fixstars Amplify Annealing Engine.
        :param proxy: Optional address of a proxy server
    """
    def __init__(self, client_type, token_file, proxy=None):
        self.client_type = client_type
        super().__init__(token_file, proxy)


    def setup_client(self):

        if self.client_type == 'fixstars':
            self.client = AmplifyAEClient(token=self.token)
        elif self.client_type == 'dwave':
            self.client = DWaveSamplerClient(token=self.token)
        elif self.client_type == 'dwave_hybrid':
            self.client = LeapHybridSamplerClient(token=self.token)
        elif self.client_type == 'toshiba':
            self.client = ToshibaSQBM2Client(token=self.token)
        else:
            raise Exception('Unknown client type', self.client_type)
        if self.proxy:
            self.client.proxy = self.proxy
        if self.client_type in ['dwave','dwave_hybrid']:
            print('Available solvers:', self.client.solver_names)


    def setup_solver(self):

        if self.client_type == 'fixstars':
            print('Setting default time limit (ms): 800')
            self.client.parameters.time_limit_ms = timedelta(milliseconds=800)
        elif self.client_type == 'dwave':
            print('Choosing default solver: Advantage_system4.1')
            self.client.solver = "Advantage_system4.1"
            print('Setting default num_reads: 200')
            self.client.parameters.num_reads = 200
        elif self.client_type == 'dwave_hybrid':
            print('Choosing default solver: hybrid_binary_quadratic_model_version2')
            self.client.solver = 'hybrid_binary_quadratic_model_version2'
        elif self.client_type == 'toshiba':
            print('Choosing default solver: Pubo')
            self.client.solver = "Pubo"
            print('Setting default timeout (ms): 1000')
            self.client.parameters.timeout = timedelta(milliseconds=1000)

        print("Created solver")

    def solve_problem(self, problem):
        problem.results = solve(problem.binary_model, self.client)
        print('Number of solutions:', len(problem.results))
