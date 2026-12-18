"""Eight single-precision numbers as one value of a compiled loop, which a processor calculates with at once.

A loop over a few numbers that is left to the compiler costs more to begin than to run, and one over fewer numbers than it takes in a stride runs one by one. With these a loop says itself what goes
together: ``+``, ``-`` and ``*`` between two, and the functions below. What they give has the same bits on every processor, for no order of a sum is left open."""
from __future__ import annotations

import operator
from typing import Any

import numpy as np
from llvmlite import ir
from numba.core import types
from numba.core.datamodel import models
from numba.core.datamodel.registry import register_default
from numba.core.imputils import lower_builtin
from numba.core.typing import signature
from numba.core.typing.templates import ConcreteTemplate, infer_global
from numba.extending import intrinsic

from sv_pgs.compiled import compiled
from sv_pgs.exponentials import _PER_LN2, _ROUNDS, _SERIES

# The single-precision numbers in the 256-bit registers of AVX2: another number changes the time, and which of equal nodes a random number picks.
LANES = 8
"""How many numbers go together."""

_MANTISSA = 23
"""The bits of a single-precision number below its exponent (IEEE 754)."""

NOTHING = np.float32(-86.0)
"""``exponentials`` of less than this are 0: from e^-87 on a number of single precision loses digits."""

_LOG_2 = np.float32(np.log(2.0))


class _Kind(types.Type):
    """The type of such a value in a compiled loop."""

    def __init__(self) -> None:
        super().__init__(name="Lanes")


EIGHT = _Kind()

_NUMBER, _HALF, _WHOLE, _PLACE = ir.FloatType(), ir.IntType(16), ir.IntType(32), ir.IntType(64)
_NUMBERS, _HALVES, _WHOLES = (ir.VectorType(kind, LANES) for kind in (_NUMBER, _HALF, _WHOLE))


@register_default(_Kind)
class _Model(models.PrimitiveModel):
    def __init__(self, manager: Any, kind: Any) -> None:
        super().__init__(manager, kind, _NUMBERS)


def _operator(sign: Any, instruction: str) -> None:
    @infer_global(sign)
    class _Between(ConcreteTemplate):
        cases = [signature(EIGHT, EIGHT, EIGHT)]

    @lower_builtin(sign, EIGHT, EIGHT)
    def _code(_context: Any, builder: Any, _kinds: Any, values: Any) -> Any:
        return getattr(builder, instruction)(*values)


for _sign, _instruction in ((operator.add, "fadd"), (operator.sub, "fsub"), (operator.mul, "fmul")):
    _operator(_sign, _instruction)


def _repeated(kind: Any, number: Any) -> Any:
    return ir.Constant(ir.VectorType(kind, LANES), [ir.Constant(kind, number)] * LANES)


def _shuffled(builder: Any, values: Any, places: list[int], other: Any = None) -> Any:
    """``values`` in the order of ``places``; those from ``LANES`` on are the ``other`` one's, zeros where there is none."""
    return builder.shuffle_vector(values, _repeated(_NUMBER, 0.0) if other is None else other, ir.Constant(ir.VectorType(_WHOLE, len(places)), [ir.Constant(_WHOLE, place) for place in places]))


def _pointer(context: Any, builder: Any, kind: Any, array: Any, at: Any, numbers: Any) -> Any:
    """Where eight ``numbers`` begin in an array without gaps, ``at`` counted over all its axes."""
    data = context.make_array(kind)(context, builder, array).data
    return builder.bitcast(builder.gep(data, [at]), numbers.as_pointer())


@intrinsic
def every(_context, _number):
    """The same ``number`` in every lane."""

    def code(_context, builder, _kinds, values):
        first = builder.insert_element(ir.Constant(_NUMBERS, ir.Undefined), values[0], ir.Constant(_WHOLE, 0))
        return builder.shuffle_vector(first, ir.Constant(_NUMBERS, ir.Undefined), ir.Constant(_WHOLES, [ir.Constant(_WHOLE, 0)] * LANES))

    return signature(EIGHT, types.float32), code


@intrinsic
def read(_context, array, _at):
    """The numbers of ``array`` from ``at`` on."""

    def code(context, builder, kinds, values):
        return builder.load(_pointer(context, builder, kinds.args[0], *values, _NUMBERS), align=array.dtype.bitwidth // 8)

    return signature(EIGHT, array, types.intp), code


@intrinsic
def read_whole(_context, array, _at):
    """The whole numbers of 16 bits of ``array`` from ``at`` on."""

    def code(context, builder, kinds, values):
        found = builder.load(_pointer(context, builder, kinds.args[0], *values, _HALVES), align=array.dtype.bitwidth // 8)
        return builder.sitofp(builder.sext(found, _WHOLES), _NUMBERS)

    return signature(EIGHT, array, types.intp), code


@intrinsic
def write(_context, array, _at, _numbers):
    """Puts the ``numbers`` into ``array`` from ``at`` on."""

    def code(context, builder, kinds, values):
        builder.store(values[2], _pointer(context, builder, kinds.args[0], values[0], values[1], _NUMBERS), align=array.dtype.bitwidth // 8)
        return context.get_dummy_value()

    return signature(types.void, array, types.intp, EIGHT), code


@intrinsic
def ahead(_context, array, _at):
    """Tells the processor that the line of ``array`` with the number ``at`` is needed soon. It may lie behind the end."""

    def code(context, builder, kinds, values):
        byte = ir.IntType(8).as_pointer()
        data = context.make_array(kinds.args[0])(context, builder, values[0]).data
        fetch = builder.module.declare_intrinsic("llvm.prefetch.p0", (), ir.FunctionType(ir.VoidType(), [byte, _WHOLE, _WHOLE, _WHOLE]))
        # To read, for all levels of the cache, a line of data (LLVM's language reference).
        builder.call(fetch, [builder.bitcast(builder.gep(data, [values[1]]), byte), *(ir.Constant(_WHOLE, number) for number in (0, 3, 1))])
        return context.get_dummy_value()

    return signature(types.void, array, types.intp), code


def _of_eight(builder: Any, name: str, *values: Any) -> Any:
    kind = ir.FunctionType(_NUMBERS, [value.type for value in values])
    return builder.call(builder.module.declare_intrinsic(f"llvm.{name}.v{LANES}f32", (), kind), values)


@intrinsic
def fused(_context, _a, _b, _c):
    """a b + c, rounded once."""

    def code(_context, builder, _kinds, values):
        return _of_eight(builder, "fma", *values)

    return signature(EIGHT, EIGHT, EIGHT, EIGHT), code


@intrinsic
def over(_context, _a, _b):
    """a / b."""

    def code(_context, builder, _kinds, values):
        return builder.fdiv(*values)

    return signature(EIGHT, EIGHT, EIGHT), code


@intrinsic
def where(_context, _a, _b, _then, _otherwise):
    """``then`` in the lanes where a > b, and ``otherwise`` in the others."""

    def code(_context, builder, _kinds, values):
        return builder.select(builder.fcmp_ordered(">", values[0], values[1]), values[2], values[3])

    return signature(EIGHT, EIGHT, EIGHT, EIGHT, EIGHT), code


@intrinsic
def _powered(_context, _values, _rounded):
    """The ``values`` times 2 to the whole numbers that ``_ROUNDS`` was added to."""

    def code(_context, builder, _kinds, values):
        power = builder.shl(builder.bitcast(values[1], _WHOLES), _repeated(_WHOLE, _MANTISSA))
        return builder.bitcast(builder.add(builder.bitcast(values[0], _WHOLES), power), _NUMBERS)

    return signature(EIGHT, EIGHT, EIGHT), code


@intrinsic
def total(_context, _values):
    """The sum of the eight: of neighbours, of pairs and of both halves."""

    def code(_context, builder, _kinds, values):
        found = values[0]
        for apart in (1, 2, 4):
            found = builder.fadd(found, _shuffled(builder, found, [place ^ apart for place in range(LANES)], found))
        return builder.extract_element(found, ir.Constant(_WHOLE, 0))

    return signature(types.float32, EIGHT), code


@intrinsic
def largest(_context, _values):
    def code(_context, builder, _kinds, values):
        found = values[0]
        for apart in (1, 2, 4):
            other = _shuffled(builder, found, [place ^ apart for place in range(LANES)], found)
            found = builder.select(builder.fcmp_ordered(">", other, found), other, found)
        return builder.extract_element(found, ir.Constant(_WHOLE, 0))

    return signature(types.float32, EIGHT), code


@intrinsic
def upwards(_context, _values):
    """In each lane the sum of the numbers up to it, the last one's in the last."""

    def code(_context, builder, _kinds, values):
        found = values[0]
        for apart in (1, 2, 4):
            found = builder.fadd(found, _shuffled(builder, found, [place - apart if place >= apart else LANES + place for place in range(LANES)]))
        return found

    return signature(EIGHT, EIGHT), code


@intrinsic
def last(_context, _values):
    def code(_context, builder, _kinds, values):
        return builder.extract_element(values[0], ir.Constant(_WHOLE, LANES - 1))

    return signature(types.float32, EIGHT), code


@intrinsic
def reached(_context, _values, _upwards, _target):
    """The first lane whose sum ``upwards`` is above the ``target``. One whose own of the ``values`` rounding hides in the sum of all doesn't count: it has no share, though rounding may lift the sum there.
    Where none is above it, the last that counts."""

    def code(_context, builder, _kinds, values):
        own, upwards, target = values
        whole = _shuffled(builder, upwards, [LANES - 1] * LANES)
        counts = builder.fcmp_ordered(">", builder.fadd(whole, own), whole)
        above = builder.and_(builder.fcmp_ordered(">", upwards, target), counts)
        bits = ir.IntType(LANES)
        above, counts = (builder.zext(builder.bitcast(lanes, bits), _WHOLE) for lanes in (above, counts))
        # The highest lane that counts, by the zeros above it in 32 bits.
        highest = builder.sub(ir.Constant(_WHOLE, _WHOLE.width - 1), builder.ctlz(builder.or_(counts, ir.Constant(_WHOLE, 1)), ir.Constant(ir.IntType(1), 0)))
        lowest = builder.cttz(builder.or_(above, ir.Constant(_WHOLE, 1 << LANES)), ir.Constant(ir.IntType(1), 0))
        none = builder.icmp_unsigned("==", above, ir.Constant(_WHOLE, 0))
        return builder.zext(builder.select(none, highest, lowest), _PLACE)

    return signature(types.intp, EIGHT, EIGHT, EIGHT), code


@compiled(nogil=True, forceinline=True)
def exponentials(values):
    """e to the ``values``, none of them above 80, to 2 parts in a million; 0 below ``NOTHING``."""
    second, third, fourth, fifth, sixth, _seventh = _SERIES
    rounded = fused(values, every(_PER_LN2), every(_ROUNDS))
    x = fused(rounded - every(_ROUNDS), every(-_LOG_2), values)
    square = x * x
    # The series by pairs of its terms, which don't wait for each other.
    low, middle, high = x + every(np.float32(1.0)), fused(x, every(third), every(second)), fused(x, every(fifth), every(fourth))
    series = fused(fused(fused(square, every(sixth), high), square, middle), square, low)
    return where(values, every(NOTHING), _powered(series, rounded), every(np.float32(0.0)))
