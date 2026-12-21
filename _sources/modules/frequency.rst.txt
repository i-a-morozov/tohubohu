Fundamental frequencies
=======================

Store the state as all positions followed by all momenta, as in the
:doc:`shared 4D example <../indicators>`. Each pair defines a phase
:math:`\phi_i=\operatorname{atan2}(q_i,p_i)`. The estimator uses the
initial phase and N mapped states to obtain N phase advances per pair.

.. math::

   \nu = \frac{1}{2\pi}\sum_{i=0}^{N-1} w_i
       \left[(\phi_{i+1}-\phi_i)\bmod 2\pi\right].

Supply an array of weights summing to one for frequencies in cycles
per turn. The estimator uses the array directly. The exponential
window already sums to one. Normalize a cosine window explicitly.

.. code-block:: python

   from tohubohu import cosine, frequency

   weights = cosine(2048, degree=1)
   estimate = frequency(weights / weights.sum(), mapping, final=True)
   last_state, tunes = estimate(x, *args)

.. list-table:: Return values for a state of length 2d
   :header-rows: 1

   * - Option
     - Result
   * - Default
     - Vector of d frequencies
   * - ``final=True``
     - Final state and frequency vector
   * - ``orbit=True``
     - N observed states and frequency vector, even if ``final=True``

For consecutive records, see :doc:`fma`. For an existing orbit with N
states, :func:`tohubohu.harmonic.frequencies` uses the N − 1 advances
between those states and normalizes its own window.

.. automodule:: tohubohu.frequency
   :members:
