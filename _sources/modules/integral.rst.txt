Weighted trajectory integrals
=============================

A trajectory integral sums an observable over successive transitions.
The observable receives the states before and after each step and
returns a scalar. For N weights the result for one interval is

.. math::

   I = \sum_{i=0}^{N-1} w_i f(x_i,x_{i+1}).

Use weights summing to one to compare weighted means across different
interval lengths. With the step length as the observable, the forward
integral equals the forward :doc:`Lagrangian descriptor <ld>` computed
with the same weights.

.. list-table:: Tracking budgets
   :header-rows: 1

   * - Factory
     - Map evaluations
     - Result
   * - ``integral``
     - N forward
     - Final state and weighted sum
   * - ``integrate``
     - length × N forward
     - Weighted sums for consecutive intervals
   * - ``integrate_fb``
     - N forward and N inverse
     - Recovered state and both sums

.. code-block:: python

   import jax.numpy as jnp
   from tohubohu import exponential
   from tohubohu.integral import integrate

   def step_length(previous, current):
       return jnp.linalg.norm(current - previous)

   measure = integrate(2, exponential(1024), step_length, mapping)
   first, second = measure(x, *args)
   change = jnp.abs(second - first)

In the :doc:`shared 4D example <../indicators>`, this compares mean
step lengths over 2048 turns. For ``integrate_fb``, the inverse pass
starts at the forward endpoint plus ``epsilon``.

.. automodule:: tohubohu.integral
   :members:
