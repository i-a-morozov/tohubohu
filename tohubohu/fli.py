"""
FLI
---

Fast Lyapunov indicators and finite-time directional Lyapunov exponents

"""
from typing import Any
from typing import Callable
from typing import Optional

import jax
import jax.numpy as jnp
from jax import Array

Window = Array | Callable[[int], Array]

def advance(mapping:Callable[..., Array], jacobian:Optional[Callable]) -> Callable:
    if jacobian is not None:
        def wrapper(x, *args):
            y = mapping(x, *args)
            return y, y
        auxiliary = jacobian(wrapper, has_aux=True)
    def step(x, v, *args):
        if jacobian is None:
            x, v = jax.jvp(lambda state: mapping(state, *args), (x,), (v,))
        else:
            matrix, x = auxiliary(x, *args)
            v = matrix @ v
        size = jnp.linalg.norm(v)
        return x, v/jnp.where(size == 0, 1, size), jnp.log(size)
    return step


def direction(x:Array, v:Array) -> Array:
    v = jnp.asarray(v, dtype=x.dtype)
    v = v/jnp.max(jnp.abs(v))
    return v/jnp.linalg.norm(v)


def fli(n:int,
        mapping:Callable[..., Array], *,
        weights:Optional[Window]=None,
        window:Optional[Window]=None,
        normalize:bool=False,
        jacobian:Optional[Callable]=None) -> Callable[..., Array]:
    """
    Build a Fast Lyapunov Indicator for a discrete map

    Parameters
    ----------
    n: int
        Number of iterations
    mapping: Callable
        State transformation called as ``mapping(x, *args)``
    weights: Array or Callable, optional
        Supplying weights selects the Birkhoff-weighted FLI
        Pass an array of length n or a generator such as tohubohu.exponential
    window: Array or Callable, optional
        Alias for weights
    normalize: bool, default=False
        True selects the FTLE even when no weights are supplied
    jacobian: Callable, optional
        Explicit Jacobian transform, e.g. jax.jacfwd or jax.jacrev

    Returns
    -------
    Callable
        ``indicator(x, v, *args)`` for a nonzero initial direction v

    Notes
    -----
    Plain FLI is the maximum cumulative log stretch over steps 0 through n, starting from a unit vector
    Weighted FLI is the normalized weighted mean of local log stretches, in natural log units per iteration
    Uniform weights therefore give the FTLE

    """
    if normalize or weights is not None or window is not None:
        return ftle(n, mapping, weights=weights, window=window, jacobian=jacobian)
    step = advance(mapping, jacobian)
    def indicator(x:Array, v:Array, *args:Any) -> Array:
        def scan_body(carry, _):
            x, v, growth, peak = carry
            x, v, stretch = step(x, v, *args)
            growth = growth + stretch
            return (x, v, growth, jnp.maximum(peak, growth)), None
        v = direction(x, v)
        zero = jnp.zeros((), dtype=v.real.dtype)
        (_, _, _, peak), _ = jax.lax.scan(scan_body, (x, v, zero, zero), None, length=n)
        return peak
    return indicator


def ftle(n:int,
         mapping:Callable[..., Array], *,
         weights:Optional[Window]=None,
         window:Optional[Window]=None,
         jacobian:Optional[Callable]=None) -> Callable[..., Array]:
    """
    Build a finite-time Lyapunov exponent estimate along a given direction

    Parameters
    ----------
    n: int
        Positive number of iterations
    mapping: Callable
        State transformation called as ``mapping(x, *args)``
    weights: Array or Callable, optional
        Nonnegative weights of length n with a positive sum, or a generator called as weights(n)
    window: Array or Callable, optional
        Alias for weights
    jacobian: Callable, optional
        jax.jacfwd or jax.jacrev. The default uses jax.jvp

    Returns
    -------
    Callable
        ``indicator(x, v, *args)`` returns the mean local log stretch per iteration, starting along the nonzero direction v
        This is a directional estimate, without maximization over initial directions
    """
    weights = window if weights is None else weights
    if weights is not None:
        weights = jnp.asarray(weights(n) if callable(weights) else weights)
        weights = weights/jnp.sum(weights)
    step = advance(mapping, jacobian)
    def indicator(x:Array, v:Array, *args:Any) -> Array:
        def scan_body(carry, _):
            x, v, stretch = step(*carry, *args)
            return (x, v), stretch
        v = direction(x, v)
        _, stretches = jax.lax.scan(scan_body, (x, v), None, length=n)
        if weights is None:
            return jnp.mean(stretches)
        return weights @ jnp.where(weights == 0, 0, stretches)
    return indicator
