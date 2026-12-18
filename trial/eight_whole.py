"""``read_whole`` as the loops before the registers of sixteen had it."""
import numpy as np
from llvmlite import ir
from numba.core import types
from numba.core.typing import signature
from numba.extending import intrinsic

from sv_pgs.lanes import EIGHT, LANES, NUMBERS, WORDS, _place


@intrinsic
def read_whole(_context, array, at):
    def code(context, builder, kinds, values):
        halves = ir.VectorType(ir.IntType(16), LANES)
        found = builder.load(_place(context, builder, kinds.args[0], *values, halves), align=np.dtype(np.int16).itemsize)
        return builder.sitofp(builder.sext(found, WORDS), NUMBERS)

    return signature(EIGHT, array, types.int64), code
