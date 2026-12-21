Generalized alignment index
===========================

GALI measures the volume spanned by k tangent vectors after propagation
by the map's Jacobian. Supply the vectors as the rows of an array of
shape ``(k, x.size)``. By default each row is normalized after every
step. The product of the singular values of this matrix is the index.

For unit vectors the volume is one for an orthogonal set and approaches
zero as the vectors become linearly dependent. The choice of k matters.
For example, three directions confined to a two-dimensional tangent
space cannot sustain a nonzero volume.

.. list-table:: Measurements over n iterations
   :header-rows: 1

   * - Call
     - Result
   * - ``gali(n, mapping)``
     - Volume after the final step
   * - ``gali(n, mapping, minimum=True)``
     - Smallest volume, including the initial vectors
   * - ``counter(n, value, mapping)``
     - First step with volume at or below the threshold, or n if never reached

.. code-block:: python

   import jax.numpy as jnp
   from tohubohu import gali
   from tohubohu.gali import counter

   vectors = jnp.eye(x.size, dtype=x.dtype)[:2]
   volume = gali(2048, mapping)(x, vectors, *args)
   first_crossing = counter(2048, 1.e-8, mapping)(x, vectors, *args)

In the :doc:`shared 4D example <../indicators>` these two vectors
measure area. Use ``full=True`` with ``gali`` to also receive the final
state and tangent vectors. With ``normalize=False``, changes in vector
length also affect the volume.

.. automodule:: tohubohu.gali
   :members:
