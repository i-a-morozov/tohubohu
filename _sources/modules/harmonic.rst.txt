Harmonic spectrum and entropy
=============================

The harmonic indicator estimates the fundamental frequencies separately
for every orbit. Each row of the integer table selects a combination of
these frequencies. In the :doc:`shared 4D example <../indicators>`, the
row :math:`(i,j)` selects :math:`i\nu_x+j\nu_y`, wrapped into
:math:`[-1/2,1/2)` cycles per turn.

.. list-table:: Computation for n mapped states
   :header-rows: 1

   * - Function
     - Data used
     - Result
   * - ``frequencies``
     - n − 1 phase advances
     - One fundamental frequency per coordinate pair
   * - ``spectrum``
     - n states and n observable samples
     - Basis, wrapped frequencies and one cosine/sine pair per table row
   * - ``indicator``
     - Existing orbit
     - Entropy of the selected harmonic powers
   * - ``harmonic``
     - n forward iterations
     - Callable that tracks the orbit and returns the entropy

Use the keys of ``harmonics`` to build the table once. The placeholder
basis below fixes its dimension. The factory recomputes the frequencies
from each trajectory. Order 8 includes DC and both signs of every index
with :math:`|i|+|j|\leq 8`.

.. code-block:: python

   from functools import partial
   import jax.numpy as jnp
   from tohubohu import cosine, harmonic, harmonics, nest_list
   from tohubohu.harmonic import spectrum

   table = jnp.array(list(harmonics(8, jnp.zeros(2))))
   window = partial(cosine, degree=1)
   windows = dict(frequency_weights=window, parameter_weights=window)
   estimate = harmonic(2048, mapping, observable, table, **windows)
   entropy = estimate(x, *args)

   orbit = nest_list(2048, mapping)(x, *args)
   basis, tunes, coefficients = spectrum(orbit, observable, table, **windows)
   amplitudes = jnp.linalg.norm(coefficients, axis=1)

Both window arguments are callables. The frequency window receives
n − 1 and the coefficient window receives n. The default indicator
standardizes the observable and computes normalized Shannon entropy
from :math:`c^2+s^2` plus a background. Pass ``entropy=wiener_entropy``
for spectral flatness. A real observable gives equal amplitudes for
opposite indices. Keep the table and window choices fixed when
comparing initial conditions.

.. automodule:: tohubohu.harmonic
   :members:
