"""
F-FFT
-----

FFT indicators for spectral concentration, stationarity and phase coherence

"""
from typing import Optional
from typing import Any
from typing import Callable

import jax
import jax.numpy as jnp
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
    Compute Rényi entropy of spectral powers

    Parameters
    ----------
    values: Array
        nonnegative spectral powers with a positive sum
    order: float, default=2.0
        positive finite entropy order. Order 1 uses Shannon entropy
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


def windowed(sequence:Array, weights:Optional[Callable], standardize:bool) -> Array:
    if standardize:
        sequence = (sequence - jnp.mean(sequence))/jnp.std(sequence)
    if weights is not None:
        sequence = weights(len(sequence))*sequence
    return sequence


def fft_spectrum(sequence:Array,
                 weights:Optional[Callable[[int], Array]]=None, *,
                 standardize:bool=True) -> Array:
    """
    Return the full complex Fourier coefficients of a scalar time series

    For N real or complex samples, bin k is the sum of w[j] z[j] times exp(-2 pi i k j/N)
    Both frequency signs are kept in native FFT order
    If standardize is true, center and divide by the standard deviation before applying weights(N)
    None gives a rectangular window

    Use ``abs(coefficients)**2`` for the power distribution
    Keep the complex coefficients for the three-segment coherence residual
    A constant sequence has undefined standardized values

    """
    return jnp.fft.fft(windowed(sequence, weights, standardize))


def fft_entropy(sequence:Array,
                weights:Optional[Callable[[int], Array]]=None, *,
                entropy:Optional[Callable[[Array], Array]]=None,
                length:Optional[int]=None,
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
        real sequence (one-sided spectrum) or complex sequence (full spectrum)
    weights: Optional[Callable[[int], Array]], default=None
        window function
    entropy: Optional[Callable[[Array], Array]], default=None
        entropy function
    length: Optional[int], default=None
        pad sequence with zeros to obtain the specified value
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

    Returns
    -------
    Array
        scalar entropy by default, or a vector ordered by prefix length

    """
    if entropy is None:
        entropy = shannon_entropy
    def compute(sequence: Array) -> Array:
        sequence = windowed(sequence, weights, standardize)
        transform = jnp.fft.fft if jnp.iscomplexobj(sequence) else jnp.fft.rfft
        values = jnp.abs(transform(sequence, n=length))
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
        length:Optional[int]=None,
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
    mapping: Callable[..., Array]
        state transformation mapping
    observable: Callable[[Array], Array]
        function applied once to the full orbit
    weights: Optional[Callable[[int], Array]], default=None
        window function
    entropy: Callable[[Array], Array], default=shannon_entropy
        entropy function
    length: Optional[int], default=None
        pad sequence with zeros to obtain the specified value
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
                           length=length,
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


def distribution(values:Array) -> Array:
    """ Normalize nonnegative spectral powers with a positive sum """
    return values/jnp.sum(values)


def hellinger_distance(first:Array, second:Array) -> Array:
    """
    Measure the change in normalized Fourier amplitudes between two spectra

    Supply equal-length arrays of nonnegative powers with positive sums
    For their normalized distributions p and q, the squared distance is 1 - sum(sqrt(p*q))
    Computing the norm of the amplitude difference preserves precision when the spectra nearly coincide
    Identical distributions give zero and disjoint supports give one
    Even stationary broadband motion can give a substantial distance because individual periodogram bins fluctuate between segments

    """
    p, q = distribution(first), distribution(second)
    return jnp.linalg.norm(jnp.sqrt(p) - jnp.sqrt(q))/jnp.sqrt(2.0)


def jensen_shannon_divergence(first:Array, second:Array) -> Array:
    """
    Return the Jensen-Shannon divergence of two power spectra in bits

    Normalize equal-length nonnegative powers of positive total mass to distributions p and q
    With Shannon entropy H in bits, the divergence is H((p+q)/2) - (H(p)+H(q))/2
    It measures how much the frequency bin reveals about the segment that generated it
    The result ranges from zero for equal distributions to one for disjoint supports, even when both spectra have the same entropy

    """
    p, q = distribution(first), distribution(second)
    total = p + q
    total = jnp.where(total == 0, 1.0, total)
    xlogy = jax.scipy.special.xlogy
    terms = xlogy(p, 2*p/total) + xlogy(q, 2*q/total)
    return jnp.maximum(jnp.sum(terms)/(2*jnp.log(2.0)), 0.0)


def wasserstein_distance(first:Array, second:Array, *, circular:bool=False) -> Array:
    """
    Return the minimum cost of transporting power between two spectra

    Normalize the two arrays of N powers to distributions p and q on equally spaced bins
    The linear distance is the mean absolute value of cumsum(p-q), with bin spacing 1/N
    For a full FFT, circular=True permits transport across the frequency boundary by subtracting the median cumulative difference before taking absolute values
    A single line displaced by one bin costs 1/N cycles per sample
    This makes the statistic sensitive to spectral drift and distinguishes small frequency shifts from distant jumps

    """
    delta = jnp.cumsum(distribution(first) - distribution(second))
    if circular:
        delta = delta - jnp.median(delta)
    return jnp.mean(jnp.abs(delta))


def phase_coherence(a:Array, b:Array, c:Array) -> Array:
    """
    Compute the three-segment spectral phase coherence residual

    Supply complex FFT coefficients A, B and C from consecutive segments of the same length and window
    The residual lies between zero and one when the denominator is positive
    ``D_C = {sum_k |A_k C_k - B_k^2|} / {sum_k (|A_k C_k| + |B_k|^2)}``
    A single complex harmonic advances by the same phase each segment, so AC = B^2 even for a frequency between FFT bins
    Larger residuals indicate less predictable amplitude or phase evolution
    Interference between unresolved harmonics can also raise D_C for regular motion
    """
    ac, bb = a*c, b*b
    return jnp.sum(jnp.abs(ac - bb))/jnp.sum(jnp.abs(ac) + jnp.abs(bb))


def participation_ratio(values:Array, *, order:float=2.0) -> Array:
    """
    Estimate the effective number of occupied bins from spectral powers

    For normalized powers p, the default participation ratio is 1/sum(p^2)
    It equals one for a single line and N for uniform power across N bins
    The generalized ratio of positive finite order q is the exponential of Rényi entropy in natural units
    Order one gives the Shannon effective count, and order one half emphasizes weak harmonics
    """
    if order == 2.0:
        return 1.0/jnp.sum(distribution(values)**2)
    return jnp.exp2(renyi_entropy(values, order=order, normalize=False))


def participation_scaling(first:Array, double:Array, *, order:float=2.0) -> Array:
    """
    Estimate spectral dimension from powers at lengths N and 2N

    Use the same observable and window family on two nested prefixes
    The exponent log2(P(2N)/P(N)) approaches zero for resolved discrete lines and one for a smooth broadband density
    Finite records can give values outside this interval
    Positive finite order q selects the generalized participation ratio P_q at both lengths

    """
    return jnp.log2(participation_ratio(double, order=order)/participation_ratio(first, order=order))


def spectral_autocorrelation(sequence:Array,
                             weights:Optional[Callable[[int], Array]]=None, *,
                             standardize:bool=True) -> Array:
    """
    Return normalized linear autocorrelation at lags 0 through N-1

    For a real or complex sequence z, R(tau) averages z[j+tau] times conj(z[j]) over the N-tau overlapping pairs and divides by ``mean(|z|^2)``
    Optional standardization and weights(N) precede zero padding to 2N
    Inverting the power spectrum then gives linear correlation sums without wraparound. Zero energy gives undefined correlations
    R(0) is one. Large lags use few samples, so use shorter lag ranges for Wiener averages
    The squared magnitude of circular autocorrelation averaged over all lags would reproduce the inverse participation ratio by Parseval's identity

    """
    z = windowed(sequence, weights, standardize)
    n = len(z)
    power = jnp.abs(jnp.fft.fft(z, n=2*n))**2
    sums = jnp.fft.ifft(power)[:n]
    if not jnp.iscomplexobj(z):
        sums = sums.real
    return (sums/sums[0].real)*(n/jnp.arange(n, 0, -1, dtype=sums.real.dtype))


def wiener_average(correlation:Array, lags:int) -> Array:
    """
    Estimate the atomic spectral contribution using Wiener's theorem

    For T = lags, W(T) is the mean of ``|R(tau)|^2`` over lags 0 through T-1 of a normalized autocorrelation
    In the infinite-record limit this average tends to the sum of squared spectral line masses
    It vanishes for a purely continuous spectrum
    This statistic is distinct from Wiener entropy, which measures spectral flatness

    """
    return jnp.mean(jnp.abs(correlation[:lags])**2)


def wiener_scaling(correlation:Array, lags:int) -> Array:
    """
    Measure decay of the Wiener average as the lag range doubles

    Return -log2(W(2T)/W(T)) for T = lags using one correlation record with at least 2T entries
    A plateau from discrete lines gives an exponent near zero
    Square-summable correlations give an exponent approaching one
    Finite records can depart from these limits

    """
    return -jnp.log2(wiener_average(correlation, 2*lags)/wiener_average(correlation, lags))


def fft_distance(n:int,
                 mapping:Callable[..., Array],
                 observable:Callable[..., Array], *,
                 distance:Callable[[Array, Array], Array]=hellinger_distance,
                 weights:Optional[Callable[[int], Array]]=None,
                 standardize:bool=True,
                 power:float=2.0) -> Callable[..., Array]:
    """
    Build a two-segment spectral stationarity indicator

    The returned ``indicator(x, *args)`` tracks 2n iterations of mapping
    Each consecutive n-sample orbit segment is passed to observable, optionally standardized, and tapered with weights(n)
    The callable distance receives two arrays of full FFT magnitudes raised to power
    The built-in distances normalize each array independently

    Hellinger distance measures amplitude reproducibility
    Pass jensen_shannon_divergence for information in bits or a partial of wasserstein_distance with circular=True for periodic spectral drift
    Lower powers give more weight to weak harmonics

    """
    track = nest_list(2*n, mapping)
    def spectrum(orbit:Array) -> Array:
        return jnp.abs(fft_spectrum(observable(orbit), weights, standardize=standardize))**power
    def indicator(x:Array, *args:Any) -> Array:
        orbit = track(x, *args)
        return distance(spectrum(orbit[:n]), spectrum(orbit[n:]))
    return indicator


def fft_coherence(n:int,
                  mapping:Callable[..., Array],
                  observable:Callable[..., Array], *,
                  weights:Optional[Callable[[int], Array]]=None,
                  standardize:bool=True) -> Callable[..., Array]:
    """
    Build the spectral phase coherence residual indicator D_C

    The returned ``indicator(x, *args)`` tracks 3n iterations of mapping
    Apply observable to each consecutive n-sample segment, optionally standardize it and use the same weights(n) for all three FFTs
    Set standardize=False to preserve absolute amplitude changes
    The residual compares the first and third coefficient product with the squared middle coefficient in every bin
    Small values indicate predictable evolution without estimating fundamental frequencies

    """
    track = nest_list(3*n, mapping)
    def spectrum(orbit:Array) -> Array:
        return fft_spectrum(observable(orbit), weights, standardize=standardize)
    def indicator(x:Array, *args:Any) -> Array:
        orbit = track(x, *args)
        return phase_coherence(spectrum(orbit[:n]), spectrum(orbit[n:2*n]), spectrum(orbit[2*n:]))
    return indicator


def fft_participation(n:int,
                      mapping:Callable[..., Array],
                      observable:Callable[..., Array], *,
                      weights:Optional[Callable[[int], Array]]=None,
                      standardize:bool=True,
                      order:float=2.0,
                      scaling:bool=False) -> Callable[..., Array]:
    """
    Build a spectral participation or participation scaling indicator

    The returned ``indicator(x, *args)`` tracks n iterations of mapping for the effective spectral bin count P_q(n) at the specified order
    With scaling=True it tracks 2n iterations and returns the exponent log2(P_q(2n)/P_q(n))
    Each prefix uses its own observable values, optional standardization and window generated for its length
    Both frequency signs contribute to the power distribution

    """
    track = nest_list(2*n if scaling else n, mapping)
    def spectrum(orbit:Array) -> Array:
        return jnp.abs(fft_spectrum(observable(orbit), weights, standardize=standardize))**2
    def indicator(x:Array, *args:Any) -> Array:
        orbit = track(x, *args)
        first = spectrum(orbit[:n])
        if scaling:
            return participation_scaling(first, spectrum(orbit), order=order)
        return participation_ratio(first, order=order)
    return indicator


def fft_autocorrelation(n:int,
                        mapping:Callable[..., Array],
                        observable:Callable[..., Array], *,
                        weights:Optional[Callable[[int], Array]]=None,
                        standardize:bool=True,
                        lags:Optional[int]=None,
                        scaling:bool=False) -> Callable[..., Array]:
    """
    Build a Wiener average or decay exponent from n iterations

    The returned ``indicator(x, *args)`` applies observable to the tracked orbit, optionally standardizes it and applies weights(n) if supplied
    It computes linear autocorrelation and averages its squared magnitude over the first T lags, including zero
    With scaling=True, return -log2(W(2T)/W(T)) from the same n samples
    Choose 2T no larger than n and allow enough overlapping pairs at the longest lag
    A persistent average indicates discrete spectral lines

    """
    track = nest_list(n, mapping)
    if lags is None:
        lags = max(1, n//4)
    statistic = wiener_scaling if scaling else wiener_average
    def indicator(x:Array, *args:Any) -> Array:
        sequence = observable(track(x, *args))
        correlation = spectral_autocorrelation(sequence, weights, standardize=standardize)
        return statistic(correlation, lags)
    return indicator
