Fast Lyapunov indicators
========================

For a map :math:`M` and a unit direction :math:`u_i`, define

.. math::

   z_i = DM(x_i) u_i, \qquad s_i = \ln \|z_i\|, \qquad
   u_{i+1} = z_i / \|z_i\|.

Both factories normalize the supplied nonzero direction before the first
step and propagate it with a Jacobian-vector product. They use natural logs.

The :doc:`shared 4D example <../indicators>` supplies the map and initial conditions.

.. code-block:: python

   from tohubohu import exponential, fli, ftle

   peak = fli(n, mapping)(x, v, *args)
   rate = ftle(n, mapping)(x, v, *args)
   weighted_rate = fli(n, mapping, weights=exponential)(x, v, *args)

The three results are

.. math::

   \mathrm{FLI}_n &= \max_{0\leq k\leq n} \sum_{i=0}^{k-1} s_i, \\
   \mathrm{FTLE}_n &= \frac{1}{n}\sum_{i=0}^{n-1} s_i, \\
   \mathrm{FLI}^{\mathrm{WB}}_n &=
       \frac{\sum_{i=0}^{n-1} w_i s_i}{\sum_{i=0}^{n-1} w_i}.

The peak includes zero at the initial state. The two rates can be negative.
Uniform weights recover the directional FTLE. The exponential window samples
:math:`w(t)=\exp[-1/(t(1-t))]` at :math:`t=i/n` for interior points and
sets the endpoint weight to zero. Use at least two iterations for this window.

The running maximum follows `Froeschlé’s FLI convention <https://adg.univie.ac.at/Conferences/hcm8/talks/froeschle.pdf#page=3>`_.
The weighted variant follows `Bazzani et al., section 2.3 <https://arxiv.org/pdf/2304.08340#page=5>`_
with `normalized Birkhoff weights <https://arxiv.org/pdf/1512.07286#page=2>`_.

For older calls, ``fli(n, mapping, normalize=True)`` selects ``ftle``.
Supplying ``window`` or ``weights`` always selects the weighted rate,
including when ``normalize=False``.

.. automodule:: tohubohu.fli
    :members:
