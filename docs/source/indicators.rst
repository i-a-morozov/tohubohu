Choosing a chaos indicator
==========================

Start with the quantity you want to measure. A trajectory can have many
spectral lines and still repeat the same pattern from one interval to
the next. Compare spectral concentration with a measure of change if
you want to distinguish those cases.

.. list-table:: Measurements and inputs
   :header-rows: 1
   :widths: 32 36 32

   * - Question
     - Indicator
     - Additional input
   * - Does the trajectory remain bounded?
     - :doc:`Survival and dynamic aperture <modules/scan>`
     - Radius and tracking time
   * - How closely does backward tracking recover the initial state?
     - :doc:`Reversibility error <modules/rem>`
     - Inverse map
   * - How far does the state travel in either direction?
     - :doc:`Lagrangian descriptors <modules/ld>`
     - Inverse map and weights
   * - How quickly does a perturbation grow?
     - :doc:`FLI and FTLE <modules/fli>`
     - One tangent vector
   * - Do tangent vectors align?
     - :doc:`GALI <modules/gali>`
     - Independent tangent vectors
   * - Do the fundamental frequencies drift?
     - :doc:`Frequency map analysis <modules/fma>`
     - Canonical coordinate pairs and weights
   * - Does a weighted observable change across intervals?
     - :doc:`Trajectory integrals <modules/integral>`
     - A function of two consecutive states
   * - How concentrated or reproducible is the spectrum?
     - :doc:`FFT indicators <modules/fft>`
     - A scalar time series
   * - How is power distributed among selected harmonics?
     - :doc:`Harmonic entropy <modules/harmonic>`
     - A scalar time series and harmonic indices
   * - How many singular directions contribute to a delay embedding?
     - :doc:`Hankel SVD entropy <modules/hsvd>`
     - A scalar time series and embedding dimensions
   * - How does the rescaled range grow with observation time?
     - :doc:`Hurst exponent <modules/hurst>`
     - A scalar time series and block sizes

Shared 4D example
-----------------

Run this setup before the snippets on the indicator pages. The state
contains positions followed by momenta. The tuple ``args`` supplies the
map parameters to each call. The observable takes the full record and
returns one scalar per turn.

.. code-block:: python

   import jax
   import jax.numpy as jnp
   from tohubohu.util import forward4D, inverse4D

   jax.config.update("jax_enable_x64", True)
   mapping, inverse = forward4D, inverse4D
   mux, muy = 2*jnp.pi*jnp.array([0.168, 0.201])
   k = jnp.array([jnp.cos(mux), jnp.sin(mux), jnp.cos(muy), jnp.sin(muy), 0.0])
   args = (k,)
   x = jnp.array([0.25, 0.25, 1.e-12, 1.e-12])
   v = jnp.array([1., 0., 0., 0.])
   n = 2048

   def observable(orbit):
       return orbit[:, 0] + orbit[:, 1]

Compare indicators at the same total number of map evaluations. For
example, two frequency intervals of 1024 turns and a single 2048-turn
entropy estimate use the same forward tracking time. Check survival
through the longest record before comparing a grid of initial conditions.
