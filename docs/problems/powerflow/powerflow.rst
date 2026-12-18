AC Power Flow
=============

**Contributors**

* Zeynab Kaseb (z.kaseb@tudelft.nl)
* Matthias Moller (m.moller@tudelft.nl)

EngiOptiQA represents each bus voltage by its real and imaginary components.
It minimizes the mean squared AC power flow residual as a polynomial
unconstrained binary optimization (PUBO) problem.

The example in ``examples/powerflow/powerflow_openjij.py`` builds one PUBO
and solves it once with OpenJij simulated annealing. Choose **range encoding**
to search a uniform voltage grid or **incremental encoding** to try one
positive or negative step per component. Each run keeps the grid fixed.

Run the OpenJij example
-----------------------

Run both commands from the repository root to compare the encodings on the
two-bus case. Each command requests 200 reads with seed 0.

**Range encoding** (default)

.. code-block:: bash

   python examples/powerflow/powerflow_openjij.py \
       --bus 2 --encoding range_encoding --bits 2 \
       --mu-lower 0.96 --mu-upper 1.04 \
       --omega-lower -0.06 --omega-upper 0.06 \
       --num-reads 200 --seed 0

**Incremental encoding**

.. code-block:: bash

   python examples/powerflow/powerflow_openjij.py \
       --bus 2 --encoding incremental_encoding \
       --mu-center 1.0 --omega-center 0.0 \
       --delta-mu 0.04 --delta-omega 0.06 \
       --num-reads 200 --seed 0

The commands show the default settings for each formulation. Only
``range_encoding`` accepts ``--bits``. Incremental encoding always uses one
bit per voltage component.

Choosing a range representation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``--binary-representation`` to set the representation for both voltage
components. The default is ``adaptive_range_binary``. The options
``--binary-representation-mu`` and ``--binary-representation-omega`` override
the shared choice for the real and imaginary components, respectively.

.. list-table:: Representations supported by the range formulation
   :header-rows: 1

   * - Bit weights
     - Fixed bounds
     - Adaptive bounds
   * - Binary
     - ``range_binary``
     - ``adaptive_range_binary``
   * - Unary
     - ``range_unary``
     - ``adaptive_range_unary``
   * - Bounded-coefficient (BCE)
     - ``range_bce``
     - ``adaptive_range_bce``

For example, use binary weights for the real component and unary weights
for the imaginary component.

.. code-block:: bash

   python examples/powerflow/powerflow_openjij.py \
       --bus 2 --encoding range_encoding --bits 3 \
       --binary-representation-mu range_binary \
       --binary-representation-omega adaptive_range_unary

Both BCE variants require a positive integer ``--weight-upper-bound``.
The same cap applies to every component using BCE.

.. code-block:: bash

   python examples/powerflow/powerflow_openjij.py \
       --bus 2 --encoding range_encoding --bits 3 \
       --binary-representation range_bce --weight-upper-bound 2

Only adaptive representations support changing bounds between solves.
For the same initial bounds and weights, the fixed and adaptive variants
give the same grid in this single step example. Incremental encoding uses
its own signed steps and accepts none of the range representation options.

Case data and PV setpoints
~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``--bus`` option selects 2, 4, 9 or 14 buses. The example loads
``examples/powerflow/data/<bus>-bus/`` using ``PowerFlowData``. Bus indices
start at zero. Use consistent per unit (p.u.) values for all network data.

The supplied 9- and 14-bus cases contain PV buses. Provide their voltage
setpoints with ``--vset-file PATH`` or place ``vset.txt`` in the case
directory. Supply one numeric magnitude per line in bus index order,
including entries for the slack and PQ buses. Only PV entries determine
the setpoint residuals, and each must be finite and positive.

An explicit file takes precedence over ``vset.txt``. If neither is supplied,
the loader can infer a PV setpoint only when the per bus minimum and maximum
voltage magnitudes coincide. The example stops if any PV setpoint is missing.

AC power flow equations
-----------------------

For a network of :math:`n` buses, let :math:`Y=G+\mathrm{j}B` be the bus
admittance matrix. The voltage and complex power injection at bus :math:`i` are

.. math::

   V_i = \mu_i + \mathrm{j}\omega_i, \qquad
   P_i + \mathrm{j}Q_i
   = V_i\,\overline{\sum_{k=0}^{n-1} Y_{ik} V_k}.

In rectangular coordinates, the injections are quadratic in the voltages.

.. math::

   P_i &= \sum_{k=0}^{n-1} \left[
       G_{ik}(\mu_i\mu_k + \omega_i\omega_k)
       + B_{ik}(\omega_i\mu_k - \mu_i\omega_k)\right], \\
   Q_i &= \sum_{k=0}^{n-1} \left[
       G_{ik}(\omega_i\mu_k - \mu_i\omega_k)
       - B_{ik}(\mu_i\mu_k + \omega_i\omega_k)\right].

The model fixes exactly one slack bus at :math:`1+\mathrm{j}0` p.u.
Every other bus contributes two residuals.

.. list-table:: Bus types in ``bus_type.csv``
   :header-rows: 1
   :widths: 18 42 40

   * - Type
     - Specified quantities
     - Residuals in the objective
   * - Slack (0)
     - Real and imaginary voltage
     - None
   * - PV (1)
     - Active injection and voltage magnitude
     - Active power and squared voltage magnitude
   * - PQ (2)
     - Active and reactive injections
     - Active and reactive power

Objective
~~~~~~~~~

Let :math:`P_{d,i},Q_{d,i}` denote demand, :math:`P_{g,i},Q_{g,i}`
generation and :math:`V_i^{\mathrm{set}}` the specified PV voltage magnitude.
The residuals are

.. math::

   r_{P,i} &= P_i + P_{d,i} - P_{g,i}, \\
   r_{Q,i} &= Q_i + Q_{d,i} - Q_{g,i}, \\
   r_{V,i} &= \mu_i^2 + \omega_i^2 - (V_i^{\mathrm{set}})^2.

The mean squared error (MSE) is

.. math::

   \mathcal{L}(\mu,\omega) = \frac{1}{2(n-1)}
   \left[
       \sum_{i\in\mathrm{PQ}\cup\mathrm{PV}} r_{P,i}^2
       + \sum_{i\in\mathrm{PQ}} r_{Q,i}^2
       + \sum_{i\in\mathrm{PV}} r_{V,i}^2
   \right].

The PV term penalizes deviations from the specified squared voltage
magnitude. Generator reactive power limits are outside this formulation.
Squaring the residuals produces a PUBO of degree at most four. The OpenJij
solver samples this polynomial directly, without introducing auxiliary
variables for conversion to a quadratic model.

Voltage encodings
-----------------

Both encodings allocate variables only to non-slack buses. For each
component :math:`x\in\{\mu_i,\omega_i\}`, the encoding determines which
values the solver can select.

Range encoding
~~~~~~~~~~~~~~

``PowerFlow`` uses EngiOptiQA's ``RealNumber`` factory to create one
representation per component. With :math:`N` bits and positive weights
:math:`w_\ell`, the value of a component is

.. math::

   x = x_{\min} + (x_{\max}-x_{\min})
       \frac{\sum_{\ell=0}^{N-1} w_\ell q_\ell}
            {\sum_{\ell=0}^{N-1} w_\ell},
   \qquad q_\ell \in \{0,1\}.

Binary weights :math:`w_\ell=2^\ell` give :math:`2^N` distinct levels.
Unary weights :math:`w_\ell=1` give :math:`N+1` levels. BCE limits the
largest weight. With unary or BCE weights, different bitstrings can
represent the same voltage.

The model uses :math:`2(n-1)N` logical binary variables. The default
binary weights and :math:`N=2` give four levels per component. The default
intervals are :math:`[0.96,1.04]` for :math:`\mu` and :math:`[-0.06,0.06]` for
:math:`\omega`, in p.u.

Incremental encoding
~~~~~~~~~~~~~~~~~~~~

``PowerFlowIncremental`` assigns one bit to each component. The bit
selects a decrease or increase from the center :math:`x_c` by a positive
step :math:`\Delta x`.

.. math::

   x = x_c + \Delta x\,(2q-1), \qquad q\in\{0,1\}.

The model uses :math:`2(n-1)` logical binary variables. With the default
centers and steps, :math:`\mu_i\in\{0.96,1.04\}` and
:math:`\omega_i\in\{-0.06,0.06\}`. A single bit cannot select the center
itself.

The default encodings share the same endpoints. Range encoding also
includes interior values. To compare the two methods on identical candidate
sets, use ``--bits 1`` for range encoding and keep the matched endpoints.

Python API
----------

``PowerFlowBase`` is the abstract base class for the AC equations, reference
solution, PUBO construction and voltage decoding. Instantiate one of its
two subclasses. The following example runs the range model from the
repository root.

.. code-block:: python

   from engioptiqa.problems.powerflow import (
       PowerFlow, PowerFlowData, PowerFlowIncremental,
   )
   from engioptiqa.solvers import AnnealingSolverOpenJij

   data = PowerFlowData("examples/powerflow/data/2-bus")
   problem = PowerFlow(data)
   problem.generate_discretization(
       n_qubits_per_var=2,
       binary_representation="adaptive_range_binary",
       lower_lim_mu=0.96, upper_lim_mu=1.04,
       lower_lim_omega=-0.06, upper_lim_omega=0.06,
   )
   problem.generate_problem_formulation()

   solver = AnnealingSolverOpenJij()
   solver.setup_solver()
   solver.solve_problem(problem, num_reads=200, seed=0)
   best = problem.get_best_solution()
   if best is not None:
       print(best["mu"], best["omega"], best["residual"])

Use ``binary_representation_mu`` or ``binary_representation_omega`` to override
``binary_representation`` for either component. Supply ``weight_upper_bound``
when at least one component uses bounded coefficient encoding.

For incremental encoding, replace the construction of ``problem`` and
the call to ``generate_discretization()`` with the following lines.
Keep the formulation and solver calls unchanged.

.. code-block:: python

   problem = PowerFlowIncremental(data)
   problem.generate_discretization(
       mu_center=1.0, omega_center=0.0,
       delta_mu=0.04, delta_omega=0.06,
   )

Interpreting the results
------------------------

The **grid optimum** is the smallest MSE among the voltages that the
encoding can represent. The **physical tolerance** tests whether the MSE
is at most ``--tolerance`` (default ``1e-4``). The example also reports the
largest absolute entry in the residual vector separately.

In a 2-bus run with the default settings for each formulation, both found
:math:`V_1 = 0.96 - \mathrm{j}0.06` p.u. Both attained the grid minimum,
but neither grid contained a voltage that met the physical tolerance.

.. list-table:: Two-bus example with 200 OpenJij reads per encoding
   :header-rows: 1
   :widths: 42 29 29

   * - Metric
     - Range
     - Incremental
   * - Logical binary variables
     - 4
     - 2
   * - Candidate voltages at bus 1
     - 16
     - 4
   * - Minimum MSE
     - 0.01053077
     - 0.01053077
   * - Maximum absolute mismatch at the minimum
     - 0.14384615
     - 0.14384615
   * - Reads attaining the grid minimum
     - 200/200 (100%)
     - 195/200 (97.5%)
   * - Reads meeting the MSE tolerance
     - 0/200
     - 0/200

Read counts can vary between runs. Matching endpoints alone does not
guarantee equal minima because the grids can contain different voltages.

Reference and verification
~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, ``compute_reference_solution()`` uses SciPy's ``least_squares``
with a flat start to solve the continuous residual equations. The reference
uses the same slack voltage and PV setpoints. It is independent of the
binary grid. Use ``--no-reference`` to skip this comparison.

By default, the example enumerates all binary assignments after the solver
call for models with up to eight logical bits. Set ``--verify-max-bits`` to
change this limit (0 to 16). Zero disables enumeration. The check never
replaces an OpenJij sample. Above the limit, the grid optimum and its
sampling fraction are unavailable.

Output files
~~~~~~~~~~~~

Each command writes its results to a separate timestamped directory.

.. code-block:: text

   examples/powerflow/results/powerflow_<bus>bus_openjij_<encoding>/<timestamp>/

* ``voltages.csv`` contains the best sampled voltage components, magnitude
  (p.u.) and angle (degrees) for each bus.
* ``samples.csv`` groups reads by logical bitstring and reports the count,
  fraction, MSE, maximum mismatch and verification results for each state.
* ``summary.csv`` records the chosen representations, timings, best solution
  metrics, reference errors and sampling fractions.

The summary distinguishes three sampling fractions.

* ``best_observed_fraction`` is the fraction of reads tied for the lowest
  MSE observed in this run.
* ``grid_optimum_fraction`` is the fraction of reads attaining the
  independently verified grid minimum.
* ``mse_pass_fraction`` is the fraction of reads meeting the physical
  tolerance.

The example withholds fractions if the sample counts do not account for
all requested reads. Unavailable values appear as ``N/A`` in the console
and as empty fields in the CSV files.

``solve_problem_s`` measures the elapsed time of the OpenJij solver call.
``pipeline_s`` adds discretization, formulation, solver setup and analysis.
The reference solve and exact grid check are timed separately.

Source files
------------

* ``engioptiqa/problems/powerflow/powerflow_data.py`` defines ``PowerFlowData``.
* ``engioptiqa/problems/powerflow/powerflow_base.py`` defines the shared
  ``PowerFlowBase`` class.
* ``engioptiqa/problems/powerflow/powerflow.py`` defines ``PowerFlow``.
* ``engioptiqa/problems/powerflow/powerflow_incremental.py`` defines
  ``PowerFlowIncremental``.
* ``examples/powerflow/powerflow_openjij.py`` runs the single step example.
* ``engioptiqa/solvers/annealing_solvers/annealing_solver_openjij.py``
  implements the OpenJij solver.

Related research
----------------

* `Scientific Reports, DOI 10.1038/s41598-024-73512-7 <https://doi.org/10.1038/s41598-024-73512-7>`_