"""Exponentials and logarithms in single precision, right to the last digits. They have no branches, so a loop that takes them of many numbers does as many at once as the processor has lanes: it stays one
loop, with what comes before and after them. A loop of eight numbers costs little more than its start, and in several loops one after the other the starts are most of it."""
from __future__ import annotations

from typing import Any

import numpy as np
from numba.core.typing import signature
from numba.extending import intrinsic

from sv_pgs.compiled import compiled
from sv_pgs.lanes import BITS, NUMBER, NUMBERS, WORDS, constant, larger, size_of, square_root

_LOWEST = np.float32(np.ceil(np.log(np.finfo(np.float32).tiny)))
"""Below this an exponential counts as this one's, for beside a law's largest weight, near 1, it is nothing."""

# The bits of a single-precision number after its first (IEEE 754): from 2^23 on they are whole numbers.
_ROUNDS = np.float32(1.5 * 2.0**23)
"""Added to a small number it leaves the nearest whole one in the lowest bits."""

# 355/512, log 2 to 9 bits (Cephes, expf.c).
_PER_LN2, _LN2_HIGH, _LN2_LOW = np.float32(1.0 / np.log(2.0)), np.float32(0.693359375), np.float32(np.log(2.0) - 0.693359375)
"""log 2 in two parts: the first has 9 bits, so its product with an exponent is exact."""

_SERIES = tuple(np.float32(1.0 / factorial) for factorial in (2, 6, 24, 120, 720, 5040))
"""The terms of the exponential series from x^2 to x^7: the next is below the last digit where |x| is at most log 2 / 2."""

# Below log 2^127 = 88 with room for a factor. Beyond it log(1 + q (e^y - 1)) is y + log q to single precision for every q from 1e-6 on.
WIDEST = np.float32(80.0)
"""e to this power, and its inverse, are numbers of single precision."""

# The logarithm from 1 / sqrt(2) to sqrt(2) (Cephes, logf.c).
_LOGARITHM = tuple(np.float32(value) for value in (
    7.0376836292e-2, -1.1514610310e-1, 1.1676998740e-1, -1.2420140846e-1, 1.4249322787e-1, -1.6668057665e-1, 2.0000714765e-1, -2.4999993993e-1, 3.3333331174e-1,
))
"""P in log(1 + x) = x - x^2 / 2 + x^3 P(x) from 1 / sqrt(2) to sqrt(2)."""

# A single-precision number has its exponent, 127 more than it is, above 23 bits of mantissa (IEEE 754).
_BIAS, _MANTISSA = 127, 23

# 0x3F3504F3: the bits of 1 / sqrt(2), rounded down.
_ROOT_HALF = 0x3F3504F3

def _kinds_of(value: Any) -> tuple[Any, Any]:
    """The LLVM kinds of a ``value``, one number or eight, and of its bits."""
    return (NUMBER, BITS) if value.type == NUMBER else (NUMBERS, WORDS)


@intrinsic
def _power(_context, rounded):
    """2 to the whole number that ``_ROUNDS`` was added to."""

    def code(_context, builder, _kinds, values):
        number, bits = _kinds_of(values[0])
        whole = builder.add(builder.bitcast(values[0], bits), constant(bits, _BIAS))
        return builder.bitcast(builder.shl(whole, constant(bits, _MANTISSA)), number)

    return signature(rounded, rounded), code


@intrinsic
def _halvings(_context, value):
    """The whole number n for which a positive ``value`` is 2^n times one from 1 / sqrt(2) to sqrt(2)."""

    def code(_context, builder, _kinds, values):
        number, bits = _kinds_of(values[0])
        above = builder.sub(builder.bitcast(values[0], bits), constant(bits, _ROOT_HALF))
        return builder.sitofp(builder.ashr(above, constant(bits, _MANTISSA)), number)

    return signature(value, value), code


@intrinsic
def _halved(_context, value):
    """The ``value`` over 2^n, n its ``_halvings``."""

    def code(_context, builder, _kinds, values):
        number, bits = _kinds_of(values[0])
        own, mantissa = builder.bitcast(values[0], bits), constant(bits, _MANTISSA)
        exponent = builder.shl(builder.ashr(builder.sub(own, constant(bits, _ROOT_HALF)), mantissa), mantissa)
        return builder.bitcast(builder.sub(own, exponent), number)

    return signature(value, value), code


@compiled(nogil=True, fastmath={"contract"})
def exponential(value):
    """e^value for a value of at most 0."""
    second, third, fourth, fifth, sixth, seventh = _SERIES
    one, value = np.float32(1.0), larger(value, _LOWEST)
    rounded = value * _PER_LN2 + _ROUNDS
    whole = rounded - _ROUNDS
    x = (value - whole * _LN2_HIGH) - whole * _LN2_LOW
    return (one + x * (one + x * (second + x * (third + x * (fourth + x * (fifth + x * (sixth + x * seventh))))))) * _power(rounded)


@compiled(nogil=True, fastmath={"contract"})
def growth(value):
    """e^value - 1 for a value of at most ``WIDEST``, also where that is far below 1."""
    second, third, fourth, fifth, sixth, seventh = _SERIES
    one, value = np.float32(1.0), larger(value, -WIDEST)
    rounded = value * _PER_LN2 + _ROUNDS
    whole = rounded - _ROUNDS
    x = (value - whole * _LN2_HIGH) - whole * _LN2_LOW
    power = _power(rounded)
    return x * (one + x * (second + x * (third + x * (fourth + x * (fifth + x * (sixth + x * seventh)))))) * power + (power - one)


@compiled(nogil=True, error_model="numpy", fastmath={"contract"})
def logarithm(value):
    """log(1 + value) for a value above -1, also where that is far below 1. Below -1/2 the sum is exact, so near -1 only the rounding of the ``value`` itself counts, and minus a uniform random number has none."""
    a, b, c, d, e, f, g, h, k = _LOGARITHM
    one, half = np.float32(1.0), np.float32(0.5)
    whole = one + value
    lost = (value - (whole - one)) / whole  # what the sum has rounded away
    halvings, rest = _halvings(whole), _halved(whole)
    x = (rest - one) + lost * rest
    series = (((((((a * x + b) * x + c) * x + d) * x + e) * x + f) * x + g) * x + h) * x + k
    return (x + (x * x * (x * series) - half * x * x)) + halvings * _LN2_LOW + halvings * _LN2_HIGH


# The sine up to a quarter turn: the terms of its series up to x^11 leave 6e-8 there.
_SINE = tuple(np.float32(sign / factorial) for sign, factorial in ((1, 1), (-1, 6), (1, 120), (-1, 5040), (1, 362880), (-1, 39916800)))


@compiled(nogil=True, error_model="numpy")
def normal(first, second):
    """Normal random numbers in eight lanes from two uniform ones each (Box and Muller 1958): the root of -2.0 times the first one's logarithm, times the cosine of the second one's part of a turn, which is the sine of what is left of
    0.25 turns."""
    a, b, c, d, e, f = _SINE
    x = np.float32(2.0 * np.pi) * (np.float32(0.25) - size_of(second - np.float32(0.5)))
    square = x * x
    return square_root(np.float32(-2.0) * logarithm(np.float32(0.0) - first)) * (x * (a + square * (b + square * (c + square * (d + square * (e + square * f))))))
