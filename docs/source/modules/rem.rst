Reversibility error
===================

The reverse error method (REM) takes ``n`` forward steps, adds
``epsilon`` to every coordinate at the turning point, then takes
``n`` inverse steps. The result is the Euclidean distance between the
recovered state and the initial state.

.. math::

   E_n(x) = \left\|x - M^{-n}\left(M^n(x) + \epsilon\mathbf{1}\right)\right\|_2.

A large error indicates amplification of the perturbation or numerical
roundoff during the round trip. Use matching forward and inverse maps
and the same precision when comparing initial conditions. Setting
``epsilon=0`` isolates the error from numerical tracking.

.. code-block:: python

   from tohubohu import rem

   error = rem(1024, mapping, inverse, epsilon=1.e-12)
   value = error(x, *args)

The :doc:`shared 4D example <../indicators>` supplies both maps. This
call uses 2048 map evaluations. For path lengths measured from the
same initial point in both directions, see :doc:`ld`.

.. automodule:: tohubohu.rem
   :members:
