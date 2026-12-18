"""Eight numbers of single precision in one register, for compiled loops that take eight chains one step at a time. A loop writes them as if they were one number: the four operations take ``Eight`` with
``Eight`` or with a plain number, which then stands in every lane. The compiler can't be relied on for this: a loop of eight steps inside another one stays eight steps wherever it can't rule out that two arrays
overlap.

A kernel that has such numbers calls at least one function from here, so this file's text is part of what a compiled kernel is kept under (``compiled``)."""
from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Any

import numpy as np
from llvmlite import ir
from numba.core import cgutils, types
from numba.core.typing import signature
from numba.extending import intrinsic, models, overload, register_model
from numba.np import arrayobj

from sv_pgs.compiled import compiled

LANES = 8
"""The single-precision numbers in a 256-bit register of AVX2, which a processor takes at once."""

NUMBER, BITS = ir.FloatType(), ir.IntType(np.finfo(np.float32).bits)
NUMBERS, WORDS = ir.VectorType(NUMBER, LANES), ir.VectorType(BITS, LANES)
_HALVES = ir.VectorType(ir.IntType(np.iinfo(np.int16).bits), 2 * LANES)
"""The whole numbers of 16 bits that take as much room."""

# One operation where a sum takes a product, as the package's other kernels have it.
_FUSED = ("contract",)


class Eight(types.Type):
    """Eight numbers of single precision."""

    def __init__(self) -> None:
        super().__init__(name="Eight")


EIGHT = Eight()


@register_model(Eight)
class _Model(models.PrimitiveModel):
    def __init__(self, manager: Any, kind: Any) -> None:
        super().__init__(manager, kind, NUMBERS)


def constant(kind: Any, number: float) -> Any:
    """The ``number`` as an LLVM constant of this ``kind``, in every lane where it has lanes."""
    return ir.Constant(kind, [number] * kind.count if isinstance(kind, ir.VectorType) else number)


@intrinsic
def every(_context, number):
    """The ``number`` in every lane."""

    def code(_context, builder, _kinds, values):
        nothing = ir.Constant(NUMBERS, ir.Undefined)
        return builder.shuffle_vector(builder.insert_element(nothing, values[0], constant(BITS, 0)), nothing, constant(WORDS, 0))

    return signature(EIGHT, types.float32), code


def _moved(builder: Any, values: Any, places: list[int]) -> Any:
    """``values`` in the order of ``places``, 0 where one is ``LANES``."""
    return builder.shuffle_vector(values, constant(NUMBERS, 0.0), ir.Constant(WORDS, places))


@intrinsic
def total(_context, a):
    """The sum of the eight: of neighbours, which are 1 place apart, of pairs, 2 apart, and of both halves, 4 apart."""

    def code(_context, builder, _kinds, values):
        found = values[0]
        for apart in (1, 2, 4):
            found = builder.fadd(found, _moved(builder, found, [place ^ apart for place in range(LANES)]))
        return builder.extract_element(found, constant(BITS, 0))

    return signature(types.float32, EIGHT), code


@intrinsic
def upwards(_context, a):
    """In each lane the sum of the numbers up to it: each takes what stands 1 place before it, then 2 and then 4, twice as many numbers each time."""

    def code(_context, builder, _kinds, values):
        found = values[0]
        for apart in (1, 2, 4):
            found = builder.fadd(found, _moved(builder, found, [place - apart if place >= apart else LANES for place in range(LANES)]))
        return found

    return signature(EIGHT, EIGHT), code


@intrinsic
def last(_context, a):
    """The number in the last lane."""

    def code(_context, builder, _kinds, values):
        return builder.extract_element(values[0], constant(BITS, LANES - 1))

    return signature(types.float32, EIGHT), code


@intrinsic
def reached(_context, own, sums, target):
    """The first lane whose number in ``sums``, those of its ``own`` numbers and the ones before (``upwards``), is above the ``target``, else the last that counts. A lane whose own rounding hides in the sum of all
    doesn't count: it has no share, though rounding may lift the sum there."""

    def code(_context, builder, _kinds, values):
        own, sums, target = values
        whole, bits = _moved(builder, sums, [LANES - 1] * LANES), ir.IntType(LANES)
        counts = builder.fcmp_ordered(">", builder.fadd(whole, own), whole)
        above = builder.and_(builder.fcmp_ordered(">", sums, target), counts)
        above, counts = (builder.zext(builder.bitcast(lanes, bits), BITS) for lanes in (above, counts))
        # The first by the zeros below it, the last by those above it in 32 bits. A lane is there also where none counts.
        first = builder.cttz(builder.or_(above, constant(BITS, 1 << LANES)), ir.Constant(ir.IntType(1), 0))
        highest = builder.sub(constant(BITS, BITS.width - 1), builder.ctlz(builder.or_(counts, constant(BITS, 1)), ir.Constant(ir.IntType(1), 0)))
        return builder.zext(builder.select(builder.icmp_unsigned("==", above, constant(BITS, 0)), highest, first), ir.IntType(types.intp.bitwidth))

    return signature(types.intp, EIGHT, EIGHT, EIGHT), code


def _of_two(build: Callable[[Any, Any, Any], Any]) -> Any:
    @intrinsic
    def lanes(_context, a, b):
        def code(_context, builder, _kinds, values):
            return build(builder, *values)

        return signature(EIGHT, EIGHT, EIGHT), code

    return lanes


def _also_for(operation: Any, lanes: Any) -> None:
    """``operation`` takes ``Eight`` by ``lanes``."""

    @overload(operation)
    def either(a, b):
        if isinstance(a, Eight) and isinstance(b, Eight):
            return lambda a, b: lanes(a, b)
        if isinstance(a, Eight) and isinstance(b, types.Number):
            return lambda a, b: lanes(a, every(np.float32(b)))
        if isinstance(a, types.Number) and isinstance(b, Eight):
            return lambda a, b: lanes(every(np.float32(a)), b)
        return None


_also_for(operator.add, _of_two(lambda builder, a, b: builder.fadd(a, b, flags=_FUSED)))
_also_for(operator.sub, _of_two(lambda builder, a, b: builder.fsub(a, b, flags=_FUSED)))
_also_for(operator.mul, _of_two(lambda builder, a, b: builder.fmul(a, b, flags=_FUSED)))
_also_for(operator.truediv, _of_two(lambda builder, a, b: builder.fdiv(a, b, flags=_FUSED)))


def larger(a, b):
    """The larger of two, in each lane where one has lanes."""


def smaller(a, b):
    """The smaller of two, likewise."""


@overload(larger)
def _larger_number(a, b):
    return (lambda a, b: a if a > b else b) if isinstance(a, types.Number) and isinstance(b, types.Number) else None


@overload(smaller)
def _smaller_number(a, b):
    return (lambda a, b: a if a < b else b) if isinstance(a, types.Number) and isinstance(b, types.Number) else None


_also_for(larger, _of_two(lambda builder, a, b: builder.select(builder.fcmp_ordered(">", a, b), a, b)))
_also_for(smaller, _of_two(lambda builder, a, b: builder.select(builder.fcmp_ordered("<", a, b), a, b)))

at_most = _of_two(lambda builder, a, b: builder.select(builder.fcmp_ordered("<=", a, b), constant(NUMBERS, 1.0), constant(NUMBERS, 0.0)))
"""1 in the lanes where a <= b, 0 in the others."""


@intrinsic
def where(_context, a, b, then, otherwise):
    """``then`` in the lanes where a > b, ``otherwise`` in the others."""

    def code(_context, builder, _kinds, values):
        return builder.select(builder.fcmp_ordered(">", values[0], values[1]), values[2], values[3])

    return signature(EIGHT, EIGHT, EIGHT, EIGHT, EIGHT), code


@intrinsic
def square_root(_context, a):
    """The square root of each."""

    def code(_context, builder, _kinds, values):
        return builder.call(cgutils.get_or_insert_function(builder.module, ir.FunctionType(NUMBERS, [NUMBERS]), f"llvm.sqrt.v{LANES}f32"), values)

    return signature(EIGHT, EIGHT), code


@intrinsic
def size_of(_context, a):
    """Each without its sign."""

    def code(_context, builder, _kinds, values):
        return builder.bitcast(builder.and_(builder.bitcast(values[0], WORDS), constant(WORDS, np.iinfo(np.int32).max)), NUMBERS)

    return signature(EIGHT, EIGHT), code


@intrinsic
def largest(_context, a):
    """The largest of the eight."""

    def code(_context, builder, _kinds, values):
        return builder.call(cgutils.get_or_insert_function(builder.module, ir.FunctionType(NUMBER, [NUMBERS]), f"llvm.vector.reduce.fmax.v{LANES}f32"), values)

    return signature(types.float32, EIGHT), code


def _place(context: Any, builder: Any, kind: Any, array: Any, at: Any, of: Any = NUMBERS) -> Any:
    """Where eight numbers begin in an array without gaps, ``at`` counted over all its axes."""
    return builder.bitcast(builder.gep(arrayobj.make_array(kind)(context, builder, array).data, [at]), of.as_pointer())


@intrinsic
def read(_context, array, at):
    """array[at : at + 8] of single precision. In an array of several axes, which has to be without gaps, ``at`` counts over all of them."""

    def code(context, builder, kinds, values):
        return builder.load(_place(context, builder, kinds.args[0], *values), align=np.dtype(np.float32).itemsize)

    return signature(EIGHT, array, types.int64), code


_AVX2 = ("x86-64-v3", "x86-64-v4")
"""The levels of x86-64 that have it, by the names that compilers give them."""

PAIRS = 4
"""As many sums of two products of whole numbers are added up in 32 bits, at most, before they become numbers of single precision."""


def _in_pairs(context: Any, builder: Any, a: Any, b: Any) -> Any:
    """The products of 16 whole numbers of 16 bits with 16 others, each added to its neighbour's: 8 of 32 bits. AVX2 has one instruction for it, which the compiler doesn't find by itself behind every order of the numbers."""
    machine, processor, features = context.codegen().magic_tuple()
    if machine.startswith("x86_64") and ("+avx2" in features or processor in _AVX2):
        return builder.call(cgutils.get_or_insert_function(builder.module, ir.FunctionType(WORDS, [_HALVES, _HALVES]), "llvm.x86.avx2.pmadd.wd"), [a, b])
    products = []
    for first in range(2):
        places = ir.Constant(WORDS, list(range(first, 2 * LANES, 2)))
        products.append(builder.mul(*(builder.sext(builder.shuffle_vector(each, ir.Constant(_HALVES, ir.Undefined), places), WORDS) for each in (a, b))))
    return builder.add(*products)


def _halves(context: Any, builder: Any, kind: Any, array: Any, at: Any) -> Any:
    return builder.load(_place(context, builder, kind, array, at, _HALVES), align=np.dtype(np.int16).itemsize)


@intrinsic
def along(_context, a, at, b, to):
    """The 32 products of a[at :] with b[to :], whole numbers of 16 bits, summed into eight parts. A part has four of them and has to fit into 32 bits (``PAIRS``)."""

    def code(context, builder, kinds, values):
        (one, other), (first, second) = (kinds.args[0], kinds.args[2]), (values[0], values[2])
        found = []
        for start in (0, 2 * LANES):
            here, there = (builder.add(place, context.get_constant(types.int64, start)) for place in (values[1], values[3]))
            found.append(_in_pairs(context, builder, _halves(context, builder, one, first, here), _halves(context, builder, other, second, there)))
        return builder.sitofp(builder.add(*found), NUMBERS)

    return signature(EIGHT, a, types.int64, b, types.int64), code


def _across(context: Any, builder: Any, kinds: Any, values: Any, upper: int) -> Any:
    """What ``lower_across`` and ``upper_across`` give. Two rows' numbers of a column come side by side, in either half of the register by themselves."""
    table, first, width, steps, to = values
    # The places of a row's numbers, and 16 further on those of the next one's, within each half of a register.
    places = ir.Constant(ir.VectorType(BITS, 2 * LANES), [half + LANES // 2 * upper + at + row for half in (0, LANES) for at in range(LANES // 2) for row in (0, 2 * LANES)])
    found = None
    for pair in range(PAIRS):
        rows = [_halves(context, builder, kinds.args[0], table, builder.add(first, builder.mul(width, context.get_constant(types.int64, 2 * pair + row)))) for row in range(2)]
        two = builder.load(_place(context, builder, kinds.args[3], steps, builder.add(to, context.get_constant(types.int64, 2 * pair)), BITS), align=np.dtype(np.int16).itemsize)
        nothing = ir.Constant(WORDS, ir.Undefined)
        both = builder.bitcast(builder.shuffle_vector(builder.insert_element(nothing, two, constant(BITS, 0)), nothing, constant(WORDS, 0)), _HALVES)
        product = _in_pairs(context, builder, builder.shuffle_vector(*rows, places), both)
        found = product if found is None else builder.add(found, product)
    return builder.sitofp(found, NUMBERS)


@intrinsic
def lower_across(_context, table, at, width, steps, to):
    """For 16 columns of a table of whole numbers of 16 bits, whose rows are ``width`` long: the sum over eight rows, the first from ``at`` on, times their steps[to : to + 8], in the columns 0 to 3 and 8 to 11. Each
    is the sum of ``PAIRS`` pairs of products and has to fit into 32 bits."""

    def code(context, builder, kinds, values):
        return _across(context, builder, kinds, values, 0)

    return signature(EIGHT, table, types.int64, types.int64, steps, types.int64), code


@intrinsic
def upper_across(_context, table, at, width, steps, to):
    """``lower_across`` for the columns 4 to 7 and 12 to 15."""

    def code(context, builder, kinds, values):
        return _across(context, builder, kinds, values, 1)

    return signature(EIGHT, table, types.int64, types.int64, steps, types.int64), code


@intrinsic
def first_halves(_context, a, b):
    """The first four of ``a`` and then of ``b``."""

    def code(_context, builder, _kinds, values):
        half = LANES // 2
        return builder.shuffle_vector(*values, ir.Constant(WORDS, [start + place for start in (0, LANES) for place in range(half)]))

    return signature(EIGHT, EIGHT, EIGHT), code


@intrinsic
def last_halves(_context, a, b):
    """The last four of ``a`` and then of ``b``."""

    def code(_context, builder, _kinds, values):
        half = LANES // 2
        return builder.shuffle_vector(*values, ir.Constant(WORDS, [start + half + place for start in (0, LANES) for place in range(half)]))

    return signature(EIGHT, EIGHT, EIGHT), code


@intrinsic
def ahead(_context, array, at):
    """Tells the processor that the number ``at`` of an array (``read``) is needed soon. It may lie behind the end."""

    def code(context, builder, kinds, values):
        byte = ir.IntType(8)  # its 8 bits
        fetch = cgutils.get_or_insert_function(builder.module, ir.FunctionType(ir.VoidType(), [byte.as_pointer(), BITS, BITS, BITS]), "llvm.prefetch.p0")
        # To read, into the nearest cache, a line of data (LLVM's language reference).
        builder.call(fetch, [_place(context, builder, kinds.args[0], *values, byte), *(constant(BITS, number) for number in (0, 3, 1))])
        return context.get_dummy_value()

    return signature(types.none, array, types.int64), code


@intrinsic
def write(_context, array, at, value):
    """array[at : at + 8] = value, with ``at`` as in ``read``."""

    def code(context, builder, kinds, values):
        builder.store(values[2], _place(context, builder, kinds.args[0], *values[:2]), align=np.dtype(np.float32).itemsize)
        return context.get_dummy_value()

    return signature(types.none, array, types.int64, EIGHT), code


# Blackman and Vigna's xoshiro128+, whose upper bits are its good ones: its shifts and its rotation.
_SHIFT, _TURN = 9, 11

STATE = 4 * LANES
"""The words of 32 bits that xoshiro128+ keeps for all lanes: 4 for each."""


@intrinsic
def uniform(_context, state):
    """The next random number of each lane, from 0 up to the last of 24 bits before 1. ``state`` [``STATE``] is each lane's own, so what a lane draws goes by its own beginning (``begin``)."""

    def code(context, builder, kinds, values):
        places = [_place(context, builder, kinds.args[0], values[0], context.get_constant(types.intp, LANES * part), WORDS) for part in range(STATE // LANES)]
        size = np.dtype(np.uint32).itemsize
        a, b, c, d = (builder.load(place, align=size) for place in places)
        digits = np.finfo(np.float32).nmant + 1
        number = builder.uitofp(builder.lshr(builder.add(a, d), constant(WORDS, BITS.width - digits)), NUMBERS)
        shifted = builder.shl(b, constant(WORDS, _SHIFT))
        c, d = builder.xor(c, a), builder.xor(d, b)
        b, a = builder.xor(b, c), builder.xor(a, d)
        c, d = builder.xor(c, shifted), builder.or_(builder.shl(d, constant(WORDS, _TURN)), builder.lshr(d, constant(WORDS, BITS.width - _TURN)))
        for place, word in zip(places, (a, b, c, d)):
            builder.store(word, place, align=size)
        return builder.fmul(number, constant(NUMBERS, 2.0**-digits))

    return signature(EIGHT, state), code


@compiled(nogil=True)
def begin(keys, state):
    """The ``state`` [``STATE``] of each lane's random numbers (``uniform``), from its key alone, by SplitMix64 (Steele, Lea and Flood 2014), as xoshiro's authors have it. The three odd numbers and the shifts by
    30, 27 and 31 bits are that generator's own: 0x9e3779b97f4a7c15, 0xbf58476d1ce4e5b9 and 0x94d049bb133111eb. Each number of 64 bits gives two words of 32."""
    for lane in range(LANES):
        word = np.uint64(keys[lane])
        for half in range(2):
            word += np.uint64(0x9E3779B97F4A7C15)
            mixed = (word ^ (word >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            mixed = (mixed ^ (mixed >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            mixed ^= mixed >> np.uint64(31)
            state[2 * half * LANES + lane], state[(2 * half + 1) * LANES + lane] = np.uint32(mixed), np.uint32(mixed >> np.uint64(32))
