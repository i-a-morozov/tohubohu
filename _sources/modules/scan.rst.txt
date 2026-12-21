Survival and dynamic aperture
=============================

Check survival over the entire tracking interval before comparing
indicators. The bounded iteration factories test the initial state and
each successive state against a Euclidean radius. A trajectory that
leaves the radius fails the test even if it later returns.

.. list-table:: Results over n turns
   :header-rows: 1

   * - Factory
     - Result
   * - ``iterate(n, radius, mapping)``
     - True if the trajectory stays within the radius
   * - ``count(n, radius, mapping)``
     - Number of successful steps before the first failure
   * - ``orbit(n, radius, mapping)``
     - Mapped states through the first failing step, followed by NaNs

Import the survival test from ``tohubohu.scan``. In the
:doc:`shared 4D example <../indicators>`, the following scan checks
the initial point and a second point twice as far from the origin.

.. code-block:: python

   import jax.numpy as jnp
   from tohubohu.scan import iterate, scan

   survives = iterate(2048, 5.0, mapping)
   grid = jnp.stack([x, 2*x])
   mask = scan(grid, survives, *args)

Dynamic aperture along rays
---------------------------

Use the same survival test as a Boolean objective. The example samples
32 rays in the position plane, then bisects the interval beyond the
last accepted radius on each ray. The search radius of 0.8 limits the
initial positions. The survival radius of 5.0 bounds the tracked states.

.. code-block:: python

   from tohubohu import da, directions, refine

   origin = jnp.zeros_like(x)
   rays = directions(x.size, 32, random=False, ij=(0, 1))
   radii, points = da(0.05, 0.8, origin, rays, survives, *args)
   refined, boundary = refine(0.05, 0.8, origin, rays, 6, radii, survives, *args)

The scan follows the connected sequence of accepted samples starting
at the origin. A detached stable island beyond a failed sample does
not extend that boundary. A result at the search limit means that
the scan did not resolve an outer boundary on that ray.

.. automodule:: tohubohu.scan
   :members:

.. automodule:: tohubohu.da
   :members:
