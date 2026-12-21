FFT indicators
==============

The factory argument ``n`` counts samples per segment. Each indicator
starts with the first mapped state and passes an orbit segment to the
observable. The observable returns one scalar per turn. Standardization
and the optional window are applied independently to each record.

.. list-table:: Tracking budgets
   :header-rows: 1

   * - Factory
     - Iterations
     - Measurement
   * - ``fft``
     - n
     - Shannon, Wiener or Rényi entropy
   * - ``fft_distance``
     - 2n
     - Change between power distributions
   * - ``fft_coherence``
     - 3n
     - Phase and amplitude predictability
   * - ``fft_participation``
     - n, or 2n with scaling
     - Effective number of bins or its growth exponent
   * - ``fft_autocorrelation``
     - n, including with scaling
     - Wiener average or its decay exponent

For real signals, ``fft_entropy`` uses the nonnegative frequency bins.
The segment comparisons and participation counts use the full FFT,
including both signs. The Wiener average uses linear autocorrelation.
It measures persistent correlations, whereas Wiener entropy measures
spectral flatness.

The :doc:`shared 4D example <../indicators>` supplies the map and initial conditions.

.. code-block:: python

   from functools import partial
   from tohubohu import cosine, fft_distance, wasserstein_distance

   drift = fft_distance(2048, mapping, observable,
                        weights=partial(cosine, degree=1),
                        distance=partial(wasserstein_distance, circular=True))
   value = drift(x, *args)

.. automodule:: tohubohu.fft
   :members:
