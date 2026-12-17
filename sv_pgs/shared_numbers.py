"""Whole numbers that the threads of a kernel change while others read them, and arrays by their addresses, for kernels compiled with
Numba, which has neither. Whatever a thread wrote before ``store``, ``add`` or ``swap`` is there for a thread that has read their number."""
from __future__ import annotations

from llvmlite import ir
from numba.core import cgutils, types
from numba.core.typing import signature
from numba.extending import intrinsic
from numba.np.arrayobj import make_array

_BYTES = types.int64.bitwidth // types.int8.bitwidth


def _place(context, builder, kind, numbers, at):
    return cgutils.get_item_pointer(context, builder, kind, make_array(kind)(context, builder, numbers), [at])


@intrinsic
def load(_context, numbers, at):
    """numbers[at]."""

    def code(context, builder, kinds, values):
        return builder.load_atomic(_place(context, builder, kinds.args[0], values[0], values[1]), "acquire", _BYTES)

    return signature(types.int64, numbers, types.int64), code


@intrinsic
def store(_context, numbers, at, number):
    """numbers[at] = number."""

    def code(context, builder, kinds, values):
        builder.store_atomic(values[2], _place(context, builder, kinds.args[0], values[0], values[1]), "release", _BYTES)
        return context.get_dummy_value()

    return signature(types.none, numbers, types.int64, types.int64), code


@intrinsic
def add(_context, numbers, at, number):
    """numbers[at] += number, and what it was before."""

    def code(context, builder, kinds, values):
        return builder.atomic_rmw("add", _place(context, builder, kinds.args[0], values[0], values[1]), values[2], "acq_rel")

    return signature(types.int64, numbers, types.int64, types.int64), code


@intrinsic
def swap(_context, numbers, at, before, after):
    """numbers[at] = after if it is ``before``, and whether it was."""

    def code(context, builder, kinds, values):
        found = builder.cmpxchg(_place(context, builder, kinds.args[0], values[0], values[1]), values[2], values[3], "acq_rel", "acquire")
        return builder.extract_value(found, 1)

    return signature(types.boolean, numbers, types.int64, types.int64, types.int64), code


@intrinsic
def give_way(_context):
    """Lets another thread have the processor."""

    def code(context, builder, _kinds, _values):
        builder.call(cgutils.get_or_insert_function(builder.module, ir.FunctionType(context.get_value_type(types.intc), []), "sched_yield"), [])
        return context.get_dummy_value()

    return signature(types.none), code


def _pointer(kind):
    def code(context, builder, kinds, values):
        return builder.inttoptr(values[0], context.get_value_type(kinds.return_type))

    return signature(types.CPointer(kind), types.int64), code


@intrinsic
def floats_at(_context, address):
    """The float64 numbers from ``address`` on (``numba.carray``)."""
    return _pointer(types.float64)


@intrinsic
def integers_at(_context, address):
    """The int64 numbers from ``address`` on (``numba.carray``)."""
    return _pointer(types.int64)
