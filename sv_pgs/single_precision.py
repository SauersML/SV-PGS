"""Exponentials and logarithms of many numbers at once in single precision, right to the last digits. They have no branches, so a processor takes as many at a time as it has lanes."""
from __future__ import annotations

import numpy as np

from sv_pgs.compiled import compiled

_LOWEST = np.float32(np.ceil(np.log(np.finfo(np.float32).tiny)))
"""Below this an exponential counts as this one's, for beside a law's largest weight, near 1, it is nothing."""

_ROUNDS = np.float32(1.5 * 2.0**23)
"""Added to a small number it leaves the nearest whole one in the lowest bits."""

_PER_LN2, _LN2_HIGH, _LN2_LOW = np.float32(1.0 / np.log(2.0)), np.float32(0.693359375), np.float32(np.log(2.0) - 0.693359375)
"""log 2 in two parts: the first has 9 bits, so its product with an exponent is exact."""

_SERIES = tuple(np.float32(1.0 / factorial) for factorial in (2, 6, 24, 120, 720, 5040))
"""The terms of the exponential series from x^2 to x^7: the next is below the last digit where |x| is at most log 2 / 2."""

WIDEST = np.float32(80.0)
"""e to this power, and its inverse, are numbers of single precision."""

_ROOT_HALF = np.int32(0x3F3504F3)
"""The bits of 1 / sqrt(2), rounded down."""

_LOGARITHM = tuple(np.float32(value) for value in (
    7.0376836292e-2, -1.1514610310e-1, 1.1676998740e-1, -1.2420140846e-1, 1.4249322787e-1, -1.6668057665e-1, 2.0000714765e-1, -2.4999993993e-1, 3.3333331174e-1,
))
"""P in log(1 + x) = x - x^2 / 2 + x^3 P(x) from 1 / sqrt(2) to sqrt(2)."""


@compiled(nogil=True, fastmath={"contract"})
def _exponentials(values, powers):
    """values = e^values for values of at most 0, in single precision, as ``piece_sweeps._exponentials`` in double."""
    second, third, fourth, fifth, sixth, seventh = _SERIES
    one, bias = np.float32(1.0), np.int32(127)
    bits = powers.view(np.int32)
    for i in range(values.shape[0]):
        value = _LOWEST if values[i] < _LOWEST else values[i]
        powers[i] = value * _PER_LN2 + _ROUNDS
        whole = powers[i] - _ROUNDS
        x = (value - whole * _LN2_HIGH) - whole * _LN2_LOW
        values[i] = one + x * (one + x * (second + x * (third + x * (fourth + x * (fifth + x * (sixth + x * seventh))))))
    for i in range(values.shape[0]):
        bits[i] = np.int32((bits[i] + bias) << 23)
    for i in range(values.shape[0]):
        values[i] *= powers[i]


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _growths(values, powers):
    """values = e^values - 1 for values of at most ``WIDEST``, also where that is far below 1."""
    second, third, fourth, fifth, sixth, seventh = _SERIES
    one, bias, bits = np.float32(1.0), np.int32(127), powers.view(np.int32)
    for i in range(values.shape[0]):
        value = -WIDEST if values[i] < -WIDEST else values[i]
        powers[i] = value * _PER_LN2 + _ROUNDS
        whole = powers[i] - _ROUNDS
        x = (value - whole * _LN2_HIGH) - whole * _LN2_LOW
        values[i] = x * (one + x * (second + x * (third + x * (fourth + x * (fifth + x * (sixth + x * seventh))))))
    for i in range(values.shape[0]):
        bits[i] = np.int32((bits[i] + bias) << 23)
    for i in range(values.shape[0]):
        values[i] = values[i] * powers[i] + (powers[i] - one)


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def _logarithms(values, powers, exponents):
    """values = log(1 + values) for values of at least -1/2, also where that is far below 1."""
    a, b, c, d, e, f, g, h, k = _LOGARITHM
    one, half, bits = np.float32(1.0), np.float32(0.5), powers.view(np.int32)
    for i in range(values.shape[0]):
        powers[i] = one + values[i]
        values[i] = (values[i] - (powers[i] - one)) / powers[i]  # what the sum has rounded away
    for i in range(values.shape[0]):
        exponents[i] = np.int32((bits[i] - _ROOT_HALF) >> 23)
    for i in range(values.shape[0]):
        bits[i] = np.int32(bits[i] - np.int32(exponents[i] << 23))
    for i in range(values.shape[0]):
        x, whole = (powers[i] - one) + values[i] * powers[i], np.float32(exponents[i])
        series = (((((((a * x + b) * x + c) * x + d) * x + e) * x + f) * x + g) * x + h) * x + k
        values[i] = (x + (x * x * (x * series) - half * x * x)) + whole * _LN2_LOW + whole * _LN2_HIGH
