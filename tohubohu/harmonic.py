"""
Harmonic
--------

Harmonic spectrum computation and entropy

"""
from itertools import product
from typing import Any
from typing import Callable
from typing import Optional

import jax
from jax import Array

from tohubohu.fft import shannon_entropy
from tohubohu.functional import nest_list


def harmonics(order:int,
              basis:Array, *,
              limit:float=1.0,
              offset:float=-0.5) -> dict[tuple[int, ...], Array]:
    """
    Generate harmonics up to the given maximum total order

    Parameters
    ----------
    order: int
        order
    basis: Array
        fundamental frequencies
    limit: float, default=1.0
        frequency aliasing period
    offset: float, default=-0.5
        lower endpoint of the wrapped frequency interval

    Returns
    -------
    dict[tuple[int, ...], Array]

    """
    basis = jax.numpy.asarray(basis)
    keys = [combo for combo in product(range(-order, order + 1), repeat=len(basis)) if sum(map(abs, combo)) <= order]
    keys.sort(key=lambda combo: (sum(map(abs, combo)), tuple(-abs(value) for value in combo), tuple(value < 0 for value in combo)))
    return {combo: (jax.numpy.dot(jax.numpy.asarray(combo), basis) - offset) % limit + offset for combo in keys}


def parameters(frequency:Array,
               sequence:Array,
               weights:Optional[Array]=None) -> tuple[Array, Array]:
    """
    Compute cosine and sine coefficients for a single given frequency

    Parameters
    ----------
    frequency: Array
        frequency
    sequence: Array
        real scalar observable sampled along a trajectory
    weights: Optional[Array], default=None
        window array of the same length as sequence

    Returns
    -------
    tuple[Array, Array]

    """
    if weights is None:
        weights = jax.numpy.ones_like(sequence)
    time = jax.numpy.arange(len(sequence), dtype=sequence.dtype)
    phase = 2.0*jax.numpy.pi*frequency*time
    signal = weights*sequence
    factor = 2.0/jax.numpy.sum(weights)
    c = factor*jax.numpy.sum(jax.numpy.cos(phase)*signal)
    s = factor*jax.numpy.sum(jax.numpy.sin(phase)*signal)
    return c, s


def frequencies(orbit:Array,
                weights:Optional[Callable[[int], Array]]=None) -> Array:
    """
    Estimate fundamental frequencies from weighted phase advances

    Parameters
    ----------
    orbit: Array
        (q_1, q_2, ..., p_1, p_2, ...)
    weights: Optional[Callable[[int], Array]], default=None
        window generator

    Returns
    -------
    Array

    """
    q, p = jax.numpy.split(orbit, 1 + 1, axis=1)
    phase = jax.numpy.arctan2(q, p)
    advances = jax.numpy.diff(phase, axis=0) % (2.0*jax.numpy.pi)
    window = (jax.numpy.ones(len(orbit) - 1, dtype=orbit.dtype)
              if weights is None else weights(len(orbit) - 1))
    basis = jax.numpy.sum(window[:, None]*advances, axis=0)
    return basis/(2.0*jax.numpy.pi*jax.numpy.sum(window))


def spectrum(orbit:Array,
             observable:Callable[[Array], Array],
             table:Array, *,
             frequency_weights:Optional[Callable[[int], Array]]=None,
             parameter_weights:Optional[Callable[[int], Array]]=None,
             standardize:bool=True) -> tuple[Array, Array, Array]:
    """
    Compute a harmonic spectrum using fundamental basis estimated from the given orbit

    Parameters
    ----------
    orbit: Array
        (q_1, q_2, ..., , p_1, p_2, ...)
    observable: Callable[[Array], Array]
        function applied once to the full orbit
    table: Array
        integer harmonic indices
    frequency_weights: Optional[Callable[[int], Array]], default=None
        window generator for frequency
    parameter_weights: Optional[Callable[[int], Array]], default=None
        window generator for parameters
    standardize: bool, default=True
        subtract the observable mean and divide by its standard deviation

    Returns
    -------
    tuple[Array, Array, Array]


    """
    basis = frequencies(orbit, weights=frequency_weights)
    harmonics = (jax.numpy.asarray(table) @ basis + 0.5) % 1.0 - 0.5
    sequence = observable(orbit)
    if standardize:
        sequence = (sequence - jax.numpy.mean(sequence))/jax.numpy.std(sequence)
    weights = None if parameter_weights is None else parameter_weights(len(sequence))
    def scan_body(carry: None, frequency: Array) -> tuple[None, Array]:
        c, s = parameters(frequency, sequence, weights)
        return carry, jax.numpy.stack([c, s])
    _, coefficients = jax.lax.scan(scan_body, None, harmonics)
    return basis, harmonics, coefficients


def indicator(orbit:Array,
              observable:Callable[[Array], Array],
              table:Array, *,
              frequency_weights:Optional[Callable[[int], Array]]=None,
              parameter_weights:Optional[Callable[[int], Array]]=None,
              entropy:Optional[Callable[[Array], Array]]=None,
              standardize:bool=True,
              background:float=1.0E-16,
              power:float=2.0) -> Array:
    """
    Compute entropy of a harmonic spectrum from an existing orbit

    Parameters
    ----------
    orbit: Array
        consecutive states, shape (N, 2*d)
    observable: Callable[[Array], Array]
        scalar observable applied to the full orbit
    table: Array
        integer harmonic indices
    frequency_weights: Optional[Callable[[int], Array]], default=None
        phase-advance window generator
    parameter_weights: Optional[Callable[[int], Array]], default=None
        coefficient window generator
    entropy: Optional[Callable[[Array], Array]], default=None
        entropy function
    standardize: bool, default=True
        standardize the observable before computing coefficients
    background: float, default=1.0E-16
        background added to each harmonic power
    power: float, default=2.0
        amplitude exponent, applied as (c*c + s*s)**(power/2)

    Returns
    -------
    Array
 
    """
    if entropy is None:
        entropy = shannon_entropy
    _, _, coefficients = spectrum(
        orbit,
        observable,
        table,
        frequency_weights=frequency_weights,
        parameter_weights=parameter_weights,
        standardize=standardize
    )
    values = background + jax.numpy.sum(coefficients**2, axis=1)**(power/2.0)
    return entropy(values)


def harmonic(n:int,
             mapping:Callable[..., Array],
             observable:Callable[[Array], Array],
             table:Array, *,
             frequency_weights:Optional[Callable[[int], Array]]=None,
             parameter_weights:Optional[Callable[[int], Array]]=None,
             entropy:Optional[Callable[[Array], Array]]=None,
             standardize:bool=True,
             background:float=1.0E-16,
             power:float=2.0) -> Callable[..., Array]:
    """
    Harmonic spectral entropy indicator factory

    Parameters
    ----------
    n: int
        number of orbit samples, excluding the initial state
    mapping: Callable[..., Array]
        state transformation mapping
    observable: Callable[[Array], Array]
        scalar observable applied to the full orbit
    table: Array
        integer harmonic indices, shape (H, d)
    frequency_weights: Optional[Callable[[int], Array]], default=None
        phase-advance window generator
    parameter_weights: Optional[Callable[[int], Array]], default=None
        coefficient window generator
    entropy: Optional[Callable[[Array], Array]], default=None
        entropy function
    standardize: bool, default=True
        standardize the observable before computing coefficients
    background: float, default=1.0E-16
        background added to each harmonic power
    power: float, default=2.0
        spectral amplitude exponent

    Returns
    -------
    Callable[..., Array]

    """
    track = nest_list(n, mapping)
    def closure(x: Array, *args: Any) -> Array:
        return indicator(
            track(x, *args),
            observable,
            table,
            frequency_weights=frequency_weights,
            parameter_weights=parameter_weights,
            entropy=entropy,
            standardize=standardize,
            background=background,
            power=power
        )
    return closure
