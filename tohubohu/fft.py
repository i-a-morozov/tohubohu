"""
F-FFT
-----

FFT spectral entropy indicator factory.
Predefined are Shannon entropy (spectral broadness), Wiener entropy (spectral flatness) and Renyi entropy

"""
from typing import Optional
from typing import Any
from typing import Callable

import jax
from jax import Array

from tohubohu.functional import nest_list


def shannon_entropy(values:Array, *, normalize:bool=True) -> Array:
    """
    Compute Shannon entropy (spectral broadness) of spectral powers

    Parameters
    ----------
    values: Array
        nonnegative spectral powers with a positive sum
    normalize: bool, default=True
        divide by log2(nbins)

    Returns
    -------
    Array
        entropy

    """
    values = values/jax.numpy.sum(values)
    entropy = -jax.numpy.sum(jax.scipy.special.xlogy(values, values))/jax.numpy.log(2.0)
    if normalize:
        return entropy/jax.numpy.log2(values.size)
    return entropy


def wiener_entropy(values:Array) -> Array:
    """
    Compute Wiener entropy (spectral flatness) of spectral powers

    Parameters
    ----------
    values: Array
        nonnegative spectral powers with a positive sum

    Returns
    -------
    Array
        entropy

    """
    return jax.numpy.exp(jax.numpy.mean(jax.numpy.log(values)) - jax.numpy.log(jax.numpy.mean(values)))


def renyi_entropy(values:Array, *, order:float=2.0, normalize:bool=True) -> Array:
    """
    Compute Renyi entropy of spectral powers

    Parameters
    ----------
    values: Array
        nonnegative spectral powers with a positive sum
    order: float, default=2.0
        positive finite entropy order; order=1 uses Shannon entropy
    normalize: bool, default=True
        divide by log2(nbins)

    Returns
    -------
    Array
        entropy, in bits when normalize=False

    """
    if order == 1.0:
        return shannon_entropy(values, normalize=normalize)
    values = values/jax.numpy.sum(values)
    entropy = jax.numpy.log2(jax.numpy.sum(values**order))/(1.0 - order)
    if normalize:
        return entropy/jax.numpy.log2(values.size)
    return entropy


def fft_entropy(sequence:Array,
                weights:Optional[Callable[[int], Array]]=None, *,
                entropy:Optional[Callable[[Array], Array]]=None,
                standardize:bool=True,
                background:float=1.0E-16,
                power:float=2.0,
                accumulate:bool=False,
                start:Optional[int]=None,
                step:Optional[int]=None) -> Array:
    """
    Compute FFT spectral entropy of a given sequence

    Parameters
    ----------
    sequence: Array
        input real sequence
    weights: Optional[Callable[[int], Array]], default=None
        window function
    entropy: Optional[Callable[[Array], Array]], default=None
        function called as entropy(spectral_powers); None selects Shannon
        entropy. Bind entropy options with functools.partial.
    standardize: bool, default=True
        standardize each prefix independently before applying the window
    background: float, default=1.0E-16
        background added to each spectral power
    power: float, default=2.0
        spectral power exponent
    accumulate: bool, default=False
        return entropy for successive prefixes instead of the full signal
    start: Optional[int]
        first prefix length (at least 2), required when accumulate=True
    step: Optional[int]
        positive prefix length increment, required when accumulate=True

    Notes
    -----
    Accumulation uses lengths ``range(start, len(sequence) + 1, step)``.
    The final length is included only if it lies on this grid. The window is
    generated separately for each prefix with ``weights(length)``.
    Under jit, weights, entropy, accumulate, start and step must be static.

    Returns
    -------
    Array
        scalar entropy by default, or a vector ordered by prefix length

    """
    if entropy is None:
        entropy = shannon_entropy
    def compute(sequence: Array) -> Array:
        if standardize:
            sequence = (sequence - jax.numpy.mean(sequence))/jax.numpy.std(sequence)
        if weights is not None:
            sequence = weights(len(sequence))*sequence
        values = jax.numpy.abs(jax.numpy.fft.rfft(sequence))
        values = background + values**power
        return entropy(values)
    if not accumulate:
        return compute(sequence)
    lengths = range(start, len(sequence) + 1, step)
    return jax.numpy.stack([compute(sequence[:size]) for size in lengths])


def fft(n:int,
        mapping:Callable[..., Array],
        observable:Callable[..., Array], *,
        weights:Optional[Callable[[int], Array]]=None,
        entropy:Optional[Callable[[Array], Array]]=None,
        standardize:bool=True,
        background:float=1.0E-16,
        power:float=2.0,
        sigma:float=0.0,
        accumulate:bool=False,
        start:Optional[int]=None,
        step:Optional[int]=None) -> Callable[..., Array]:
    """
    FFT spectral entropy indicator factory

    Parameters
    ----------
    n: int
        number of iterations
    mapping: Callable[[Array, *Any], Array]
        state transformation mapping
    observable: Callable[[Array, *Any], Array]
        function applied once to the full orbit
    weights: Optional[Callable[[int], Array]], default=None
        window function
    entropy: Callable[[Array], Array], default=shannon_entropy
        entropy function
    standardize: bool, default=True
        standardize each signal prefix independently
    background: float, default=1.0E-16
        background added to each spectral power
    power: float, default=2.0
        spectral power exponent
    sigma: float, default=0.0
        noise standard deviation
    accumulate: bool, default=False
        compute entropy for progressively longer signal prefixes
    start: Optional[int]
        first prefix length
    step: Optional[int]
        positive prefix length increment

    Returns
    -------
    Callable[..., Array]
        scalar entropy by default, or a vector ordered by prefix length

    """
    fixed = nest_list(n, mapping)
    def indicator(x: Array, key: Optional[Array], *args: Any) -> Array:
        orbit = fixed(x, *args)
        sequence = observable(orbit)
        if sigma != 0.0:
            sequence = sequence + sigma*jax.random.normal(key, sequence.shape, dtype=sequence.dtype)
        return fft_entropy(sequence,
                           weights,
                           entropy=entropy,
                           standardize=standardize,
                           background=background,
                           power=power,
                           accumulate=accumulate,
                           start=start,
                           step=step)
    if sigma == 0.0:
        def closure(x: Array, *args: Any) -> Array:
            return indicator(x, None, *args)
        return closure
    def closure(x: Array, key: Array, *args: Any) -> Array:
        return indicator(x, key, *args)
    return closure
