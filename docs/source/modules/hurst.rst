Hurst exponent
==============

The rescaled range estimator measures how fluctuations in a scalar
observable grow with block length. For each scale s, partition the
record into complete, nonoverlapping blocks of s samples. Subtract
each block mean, accumulate the deviations and divide the range of
that cumulative sum by the block's standard deviation.

The fitted exponent H is the slope of the log of the mean rescaled
range against the log of s. Larger slopes indicate faster growth over
the selected scales. Compare trajectories using the same observable,
record length and scales.

.. list-table:: Two ways to compute the slope
   :header-rows: 1

   * - Function
     - Input
     - Tracking
   * - ``hurst``
     - Map and observable
     - n forward steps
   * - ``hexp``
     - Existing one-dimensional sequence
     - No additional steps

.. code-block:: python

   from tohubohu import hexp, hurst, nest_list

   scales = (8, 16, 32, 64, 128, 256, 512)
   estimate = hurst(2048, mapping, observable, scales=scales)
   value = estimate(x, *args)

   orbit = nest_list(2048, mapping)(x, *args)
   same_value = hexp(observable(orbit), scales=scales)

The default scales are powers of two from 8 through the largest one
that fits the record. Constant blocks are skipped. A nonfinite sequence
or fewer than two usable scales gives NaN. With nonzero ``sigma``, call
``estimate(x, key, *args)``. See the :doc:`shared 4D example <../indicators>`.

.. automodule:: tohubohu.hurst
   :members:
