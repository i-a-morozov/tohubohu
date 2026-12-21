Hankel SVD entropy
==================

The factory tracks n turns and applies the observable to the n mapped
states. A delay embedding arranges the resulting scalar sequence into
a matrix with D rows and L columns. For delay d, entry :math:`(i,j)`
uses sample :math:`d(i+j)`, counting from zero. Choose dimensions
satisfying :math:`d(D+L-2)<n` so every sample lies within the record.

The entropy uses singular values with a small background b added to
each value. For :math:`D\leq L` and :math:`D>1`, the default normalized
entropy is

.. math::

   p_i = \frac{\sigma_i+b}{\sum_j(\sigma_j+b)}, \qquad
   H = -\frac{\sum_i p_i\log_2 p_i}{\log_2 D}.

A few dominant singular values give low entropy. More even contributions
give higher entropy. Keep the embedding dimensions fixed across the grid.

.. code-block:: python

   from tohubohu import hsvd
   from tohubohu.hsvd import svd_entropy

   estimate = hsvd(2048, mapping, observable, dimension=32, length=2017)
   value = estimate(x, *args)

For an existing sequence, use
``svd_entropy(sequence, dimension=32, length=2017)`` with the same
2048 samples. Set ``normalize=False`` for entropy in bits. With
nonzero ``sigma``, call the factory result as ``estimate(x, key, *args)``.
See the :doc:`shared 4D example <../indicators>` and :doc:`embedding`.

.. automodule:: tohubohu.hsvd
   :members:
