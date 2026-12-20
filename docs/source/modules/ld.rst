Lagrangian descriptors
======================

The two trajectories start at the same initial state. One follows the
forward map and the other follows its inverse. Each accumulates the
weighted Euclidean distance between consecutive states.

.. math::

   L_\pm(x) = \sum_{i=0}^{N-1} w_i
      \left\|M^{\pm(i+1)}(x)-M^{\pm i}(x)\right\|_2.

An array of N weights gives N forward and N inverse steps. Unit weights
give total path lengths. Weights summing to one give weighted mean step
lengths. The factory uses the weights as supplied.

.. code-block:: python

   import jax.numpy as jnp
   from tohubohu import ld

   descriptor = ld(jnp.ones(1024), mapping, inverse)
   forward_length, backward_length = descriptor(x, *args)
   total_length = forward_length + backward_length

Use the :doc:`shared 4D example <../indicators>` to compare the two
directions separately or plot their sum over a grid. Changes in path
length across nearby initial conditions can reveal boundaries between
regions with different motion.

.. automodule:: tohubohu.ld
   :members:
