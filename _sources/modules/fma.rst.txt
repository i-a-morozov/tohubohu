Frequency map analysis
======================

Frequency map analysis (FMA) compares the phase advances of a trajectory
over separate intervals. Use a normalized :doc:`frequency` window of
length N. Each interval starts at the preceding interval's final state.

.. list-table:: Tracking budgets
   :header-rows: 1

   * - Factory
     - Map evaluations
     - Result
   * - ``fma(length, weights, mapping)``
     - length × N forward
     - One frequency vector per interval, in time order
   * - ``fma_fb(weights, mapping, inverse)``
     - N forward and N inverse
     - Recovered state, forward frequencies and inverse frequencies

For the :doc:`shared 4D example <../indicators>`, the following call
returns two rows of two frequencies. Wrap each difference into
:math:`[-1/2,1/2)` before taking its norm so that a crossing of the
frequency boundary registers as a small change.

.. code-block:: python

   import jax.numpy as jnp
   from tohubohu import exponential, fma, fma_fb

   weights = exponential(1024)
   first, second = fma(2, weights, mapping)(x, *args)
   drift = jnp.linalg.norm((second - first + 0.5) % 1.0 - 0.5)

   check = fma_fb(weights, mapping, inverse)
   recovered, forward_tunes, inverse_tunes = check(x, *args)
   mismatch = jnp.linalg.norm((forward_tunes + inverse_tunes + 0.5) % 1.0 - 0.5)

Small drift means the two records give similar frequencies. For the
round trip, the inverse map reverses the phase advance, so compare
the sum modulo one. The inverse pass starts at the forward endpoint
plus ``epsilon``. For noisy forward observations, pass the random key
immediately after the initial state to the callable returned by ``fma``.

.. automodule:: tohubohu.fma
   :members:
