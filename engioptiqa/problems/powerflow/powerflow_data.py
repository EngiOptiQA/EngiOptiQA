from pathlib import Path

import numpy as np
import pandas as pd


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