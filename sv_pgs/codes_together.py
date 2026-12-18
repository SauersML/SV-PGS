"""Many people's codes of a byte compared at once, for compiled loops that look for the few who differ. The answer is a word with a bit for each person, so
a loop goes from one of them to the next (``lowest``, and ``word & (word - 1)`` without them) and passes over all others. The compiler doesn't make this of a
loop over people: whatever it does for those who differ keeps the whole loop at one person a step."""
from __future__ import annotations

from typing import Any

import numpy as np
from llvmlite import ir
from numba.core import cgutils, types
from numba.core.typing import signature
from numba.extending import intrinsic
from numba.np import arrayobj

from sv_pgs.compiled import compiled

TOGETHER = np.iinfo(np.uint64).bits
"""The people of a word."""

_CODE, _WORD, _PLACE = ir.IntType(np.iinfo(np.uint8).bits), ir.IntType(TOGETHER), ir.IntType(np.iinfo(np.int32).bits)
_CODES, _PLACES = ir.VectorType(_CODE, TOGETHER), ir.VectorType(_PLACE, TOGETHER)


@intrinsic
def _unlike_of_all(_context, codes, at, code):
    """``unlike`` where all ``TOGETHER`` people are there."""

    def compare(context, builder, kinds, values):
        held = arrayobj.make_array(kinds.args[0])(context, builder, values[0])
        place = builder.bitcast(cgutils.get_item_pointer(context, builder, kinds.args[0], held, [values[1]]), _CODES.as_pointer())
        nothing = ir.Constant(_CODES, ir.Undefined)
        alike = builder.shuffle_vector(builder.insert_element(nothing, values[2], ir.Constant(_PLACE, 0)), nothing, ir.Constant(_PLACES, [0] * TOGETHER))
        return builder.bitcast(builder.icmp_unsigned("!=", builder.load(place, align=1), alike), _WORD)

    return signature(types.uint64, codes, types.int64, types.uint8), compare


@intrinsic
def ones(_context, word):
    """How many bits of the ``word`` are set."""

    def count(_context: Any, builder: Any, _kinds: Any, values: Any) -> Any:
        return builder.ctpop(values[0])

    return signature(types.int64, types.uint64), count


@intrinsic
def lowest(_context, word):
    """The place of the lowest bit that is set in a ``word`` that has one."""

    def look(_context: Any, builder: Any, _kinds: Any, values: Any) -> Any:
        return builder.cttz(values[0], ir.Constant(ir.IntType(1), 1))

    return signature(types.int64, types.uint64), look


@compiled(nogil=True, forceinline=True)
def unlike(codes, at, code):
    """Bit i is set where person at + i is there and has another code than ``code``, for the next ``TOGETHER``."""
    if at + TOGETHER <= codes.shape[0]:
        return _unlike_of_all(codes, at, np.uint8(code))
    word = np.uint64(0)
    for i in range(at, codes.shape[0]):
        if codes[i] != code:
            word |= np.uint64(1) << np.uint64(i - at)
    return word
