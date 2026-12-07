AC Power Flow Analysis
======================

**Contributors:**

* Zeynab Kaseb (z.kaseb@tudelft.nl)
* Matthias Moller (m.moller@tudelft.nl)

The EngiOptiQA power flow module formulates AC power flow in rectangular
voltage coordinates and converts the squared power flow mismatch into a
polynomial unconstrained binary optimization (PUBO) problem.

Two voltage discretization methods are supported:

* Adaptive range binary encoding using EngiOptiQA's ``RealNumber``
  implementation.
* increment-decrement encoding for adaptive quantum power
  flow (AQPF) based on spin decision variables.

The examples documented here solve the resulting PUBO using simulated 
annealing or the Quantum Approximate Optimization Algorithm (QAOA).

The implementation supports the 2-, 4-, 9-, and 14-bus datasets.

Paper references:

* https://doi.org/10.1038/s41598-024-73512-7
* https://arxiv.org/abs/2510.13378


Background
----------

For a network with :math:`n` buses, let the complex bus admittance matrix be
:math:`Y = G + \mathrm{j}B`. Bus voltages are expressed as

.. math::

   V_i = \mu_i + \mathrm{j}\omega_i.

The complex nodal power injection is

.. math::

   P_i + \mathrm{j}Q_i
   = V_i \overline{\sum_{j=1}^{n} Y_{ij}V_j}.

The supported bus type convention is:

.. list-table:: Bus types
   :header-rows: 1
   :widths: 15 35 50

   * - Type
     - Specified quantities
     - Unknown quantities
   * - Slack (0)
     - Voltage magnitude and phase angle
     - Active and reactive injections
   * - PV (1)
     - Active power injection and voltage magnitude setpoint
     - Reactive power injection and voltage angle
   * - PQ (2)
     - Active and reactive power injections
     - Real and imaginary voltage components

Writing the injection equations in rectangular coordinates gives

.. math::

   P_i &= \sum_{j=1}^{n}
      \left[G_{ij}(\mu_i\mu_j+\omega_i\omega_j)
      +B_{ij}(\omega_i\mu_j-\mu_i\omega_j)\right], \\
   Q_i &= \sum_{j=1}^{n}
      \left[G_{ij}(\omega_i\mu_j-\mu_i\omega_j)
      -B_{ij}(\mu_i\mu_j+\omega_i\omega_j)\right].

Rectangular coordinates keep these expressions polynomial in the voltage
components.

For computational efficiency, the implementation first constructs the
real and imaginary components of the nodal currents,

.. math::

   I_i^{\mathrm{Re}} &=
      \sum_{j=1}^{n}(G_{ij}\mu_j-B_{ij}\omega_j), \\
   I_i^{\mathrm{Im}} &=
      \sum_{j=1}^{n}(B_{ij}\mu_j+G_{ij}\omega_j),

and evaluates the power injections as

.. math::

   P_i &= \mu_i I_i^{\mathrm{Re}}
          +\omega_i I_i^{\mathrm{Im}}, \\
   Q_i &= \omega_i I_i^{\mathrm{Re}}
          -\mu_i I_i^{\mathrm{Im}}.

Only nonzero admittance entries are included in the polynomial
construction.


Objective
---------

The implementation minimizes the normalized squared mismatch

.. math::

   \mathcal{L}(\mu,\omega)
   = \frac{1}{2(n-1)}
   \left[
      \sum_{i\in\mathrm{PQ}\cup\mathrm{PV}}
        (P_i+P_{d,i}-P_{g,i})^2
      +\sum_{i\in\mathrm{PQ}}
        (Q_i+Q_{d,i}-Q_{g,i})^2
      +\sum_{i\in\mathrm{PV}}
        \left(\mu_i^2+\omega_i^2
        -(V_i^{\mathrm{spec}})^2\right)^2
   \right].

The slack bus voltage is fixed at
:math:`V_{\mathrm{slack}}=1+\mathrm{j}0` p.u.

The objective includes:

* Active power mismatch at PV and PQ buses.
* Reactive power mismatch at PQ buses.
* Squared voltage magnitude mismatch at PV buses.

A zero objective means that all enforced power flow equations are
satisfied.

PV voltage magnitude setpoints must be provided through the ``v_set``
argument of ``PowerFlowData``, a ``vset.txt`` file, or equal minimum and
maximum voltage limits at the corresponding PV buses.

Power injections and admittance matrices must use consistent per unit
quantities.


Binary discretization
---------------------

Each non-slack bus has two unknown rectangular voltage components:
:math:`\mu_i` and :math:`\omega_i`.

The slack bus is excluded from the binary representation because its
voltage is fixed.

The two supported discretization methods generate linear binary
polynomials for the voltage components. Both methods use the same power
flow objective, voltage decoding and residual evaluation.


Adaptive range binary encoding
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``adaptive_range_binary`` encoding uses EngiOptiQA's
``RealNumber`` implementation.

For a binary representation with :math:`N` bits over the interval
:math:`[x_{\min},x_{\max}]`, the voltage levels can be written as

.. math::

   x = x_{\min}
       +\frac{x_{\max}-x_{\min}}{2^N-1}
       \sum_{\ell=0}^{N-1}2^{\ell}q_{\ell},
   \qquad q_{\ell}\in\{0,1\}.

The real and imaginary voltage components use independent encoding
objects and bus specific lower and upper bounds.

The default initial ranges used by the examples are:

* Real voltage :math:`\mu`: ``[0.8, 1.2]`` p.u.
* Imaginary voltage :math:`\omega`: ``[-0.2, 0.2]`` p.u.

With :math:`N` bits per component, the number of original binary
decision variables is

.. math::

   n_{\mathrm{binary}}=2(n-1)N.

For example, a 4-bus network with 6 bits per voltage component uses
:math:`2\times3\times6=36` binary decision variables.

The voltage discretization is initialized as follows:

.. code-block:: python

   problem.generate_discretization(
       n_qubits_per_var=2,
       binary_representation="adaptive_range_binary",
       lower_lim_mu=0.8,
       upper_lim_mu=1.2,
       lower_lim_omega=-0.2,
       upper_lim_omega=0.2,
   )

   problem.generate_problem_formulation()

The implementation supports EngiOptiQA's adaptive range update
interface, allowing the bounds of individual voltage components to be
adjusted between successive iterations.


increment-decrement encoding
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``increment_decrement`` encoding represents each voltage component
as a perturbation around its current value.

At iteration :math:`t`, the voltage components are represented as

.. math::

   \mu_i^{(t+1)}
      &= \mu_i^{(t)}+\Delta\mu_i^{(t)}s_i^\mu, \\
   \omega_i^{(t+1)}
      &= \omega_i^{(t)}+\Delta\omega_i^{(t)}s_i^\omega,

where

.. math::

   s_i^\mu,s_i^\omega\in\{-1,+1\}.

To remain compatible with EngiOptiQA's binary polynomial formulation,
the spin variables are expressed as

.. math::

   s=2q-1,\qquad q\in\{0,1\}.

Consequently, the binary voltage representation becomes

.. math::

   \mu_i^{(t+1)}
      &= \mu_i^{(t)}
         +\Delta\mu_i^{(t)}(2q_i^\mu-1), \\
   \omega_i^{(t+1)}
      &= \omega_i^{(t)}
         +\Delta\omega_i^{(t)}(2q_i^\omega-1).

This encoding requires exactly one binary variable per voltage
component, giving

.. math::

   n_{\mathrm{binary}}=2(n-1).

The initial voltage centers default to a flat start,

.. math::

   \mu_i^{(0)}=1,\qquad \omega_i^{(0)}=0.

The voltage centers and step sizes may be specified as scalars or
bus indexed arrays.

For example:

.. code-block:: python

   problem.generate_discretization(
       n_qubits_per_var=1,
       binary_representation="increment_decrement",
       mu_center=1.0,
       omega_center=0.0,
       delta_mu=0.04,
       delta_omega=0.06,
   )

   problem.generate_problem_formulation()

The decoded voltage components and updated step sizes can be 
supplied through

.. code-block:: python

   problem.update_aqpf_solution(
       mu_sol,
       omega_sol,
       delta_mu_new,
       delta_omega_new,
   )

This updates the voltage centers and step sizes and rebuilds the
polynomial formulation. The iterative step size adjustment and
convergence strategy are controlled externally.


PUBO formulation
----------------

The power injections are quadratic in rectangular voltage coordinates.
Since both discretization methods express voltage components as linear
binary polynomials, squaring the mismatch terms produces a PUBO with
polynomial degree up to four.

EngiOptiQA constructs the polynomial objective and its binary
optimization model through

.. code-block:: python

   problem.generate_problem_formulation()

The same PUBO formulation is used independently of the selected
discretization method and solver.

Sampled binary solutions are decoded by evaluating the corresponding
voltage polynomials. The physical power flow residual is then evaluated
from the decoded continuous voltage components.


OpenJij simulated annealing
---------------------------

The PUBO can be solved using EngiOptiQA's
``AnnealingSolverOpenJij`` implementation.

.. code-block:: python

   solver = AnnealingSolverOpenJij()
   solver.setup_solver()
   solver.solve_problem(problem, num_reads=200, seed=0)

The example passes the native PUBO formulation to the solver without
explicitly introducing QUBO quadratization variables.

Running the OpenJij example
~~~~~~~~~~~~~~~~~~~~~~~~~~

Run the following commands from the EngiOptiQA repository root.

Adaptive range binary encoding for a 2-bus network:

.. code-block:: bash

   python -u examples/powerflow/powerflow_openjij.py \
       --bus 2 \
       --encoding adaptive_range_binary \
       --bits 2 \
       --mu-lower 0.8 --mu-upper 1.2 \
       --omega-lower -0.2 --omega-upper 0.2 \
       --num-reads 200 --seed 0

increment-decrement encoding for the same network:

.. code-block:: bash

   python -u examples/powerflow/powerflow_openjij.py \
       --bus 2 \
       --encoding increment_decrement \
       --bits 1 \
       --mu-center 1.0 --omega-center 0.0 \
       --delta-mu 0.04 --delta-omega 0.06 \
       --num-reads 200 --seed 0

A 4-bus case with finer adaptive range discretization:

.. code-block:: bash

   python -u examples/powerflow/powerflow_openjij.py \
       --bus 4 \
       --encoding adaptive_range_binary \
       --bits 6 \
       --num-reads 200 --seed 0


Quantum Inspire
---------------

The PUBO can also be solved using QAOA through EngiOptiQA's
``QAOASolverQuantumInspire`` implementation, which inherits the
general Qiskit QAOA solver.

The solver handles circuit construction, OpenQASM conversion,
transpilation, backend execution and measurement processing.

By default, the Quantum Inspire solver selects the ``QX emulator``
backend.

The required optional dependencies can be installed from the repository
root using

.. code-block:: bash

   python -m pip install -e ".[qi]"

A valid Quantum Inspire account and authentication credentials are
required to access the remote backend.

The QAOA solver is initialized and executed as follows:

.. code-block:: python

   solver = QAOASolverQuantumInspire(
       optimization_level=3,
   )

   solver.solve_problem(
       problem,
       num_layers=1,
       mode="fixed",
       shots=200,
       timeout=3600,
   )

The current Qiskit implementation supports fixed QAOA
parameters.

Running the Quantum Inspire example
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Adaptive range binary encoding:

.. code-block:: bash

   python -u examples/powerflow/powerflow_quantuminspire.py \
       --bus 2 \
       --encoding adaptive_range_binary \
       --bits 2 \
       --mu-lower 0.8 --mu-upper 1.2 \
       --omega-lower -0.2 --omega-upper 0.2 \
       --shots 200 --layers 1

increment-decrement encoding:

.. code-block:: bash

   python -u examples/powerflow/powerflow_quantuminspire.py \
       --bus 2 \
       --encoding increment_decrement \
       --bits 1 \
       --mu-center 1.0 --omega-center 0.0 \
       --delta-mu 0.04 --delta-omega 0.06 \
       --shots 200 --layers 1


Iterative power flow
--------------------

The OpenJij and Quantum Inspire examples described above solve a single
discretized power flow problem.

For adaptive range binary encoding, the initial voltage bounds remain
fixed during a single experiment.

For increment-decrement encoding, the voltage centers and step sizes
remain fixed during a single experiment.

The power flow class supports iterative refinement through its
adaptive range interface and AQPF update method.

The default number of bits per voltage component is:

* ``adaptive_range_binary``: 2 bits.
* ``increment_decrement``: 1 bit.

The number of bits for adaptive range binary encoding can be changed
using ``--bits``. Increment-decrement encoding requires exactly one bit
per voltage component.


Reference solution and output
-----------------------------

By default, the examples call
``PowerFlow.compute_reference_solution()`` to compute a continuous
numerical reference using SciPy's nonlinear least-squares solver.

The reference solution uses the same physical residual equations as
the binary optimization problem, without discretizing the voltage
components.

It provides a baseline for comparing voltage magnitudes, phase angles
and the power flow residual.

Successful termination of the least-squares solver does not necessarily
imply that all residual equations are satisfied. The resulting mismatch
must also be checked.

To skip the reference calculation, add ``--no-reference``. This does
not change the PUBO formulation or solver configuration.

The examples report:

* Decoded real and imaginary voltage components.
* Voltage magnitudes in per unit.
* Voltage phase angles in degrees.
* Physical power flow residual.
* Sample frequencies, when available.
* Voltage magnitude and phase angle errors relative to the reference.

Sampled solutions are ranked according to their evaluated physical
power flow residual. The best sampled solution is written to
``voltages.csv`` in a timestamped results directory.

OpenJij output directory:

.. code-block:: text

   examples/powerflow/results/
       powerflow_<bus>bus_openjij_oneshot/<timestamp>/

Quantum Inspire output directory:

.. code-block:: text

   examples/powerflow/results/
       powerflow_<bus>bus_qi_<encoding>/<timestamp>/


Known limitations
-----------------

* The slack bus voltage is fixed at 1 p.u. and zero phase angle.
* Generator reactivebpower limits and PV to PQ bus switching are not
  enforced.
* Voltage magnitude limits at PQ buses are not explicitly enforced by
  the objective.
* Accuracy depends on the selected voltage bounds, binary resolution,
  voltage centers and step sizes.
* Annealing and QAOA are sampling based methods and do not guarantee
  that the global PUBO minimum is obtained.
* The current Qiskit QAOA solver supports fixed parameters.
* Quantum Inspire execution requires valid authentication, network
  access and an available backend.
* Increasing the number of buses or bits increases the binary
  optimization problem size and may significantly increase
  computational cost.


Relevant files
--------------

* ``engioptiqa/problems/powerflow/powerflow_analysis.py`` — power flow
  data, equations, discretization, PUBO generation, adaptive updates,
  voltage decoding and residual evaluation.
* ``examples/powerflow/powerflow_openjij.py`` — OpenJij
  example.
* ``examples/powerflow/powerflow_quantuminspire.py`` — QAOA
  example using Quantum Inspire.
* ``examples/powerflow/data/`` — example input datasets.
* ``engioptiqa/solvers/annealing_solvers/annealing_solver_openjij.py``
  — OpenJij solver implementation.
* ``engioptiqa/solvers/vqa_solvers/qaoa/solver_qiskit.py`` —
  general Qiskit-based QAOA solver implementation.
* ``engioptiqa/solvers/vqa_solvers/qaoa/solver_quantum_inspire.py`` —
  Quantum Inspire QAOA solver implementation.
