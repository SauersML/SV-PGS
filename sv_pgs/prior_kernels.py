"""The prior's sums over the records on a card, for many tasks at once (``cuda/prior.cu``).

A task is one point x of one disease's prior. Everything a task reads stays on the card for a whole plan (``Records``); a launch
takes the tasks' densities and scale coefficients, which are on the card too, and leaves their sums there."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from sv_pgs.cuda import kernel

PIECE = 1024
"""Records in one piece: 100,000 records are pieces enough for every processor of a card, and a wave's sums stay small."""
WAVE_BYTES = 128 << 20
TRACE_TYPE = "float"
"""The type of ``trace``'s product M w. It enters V's slopes in the penalty weights and the bound on x's own error, never V."""
_SHARED_BYTES = 48_000


@dataclass(frozen=True)
class Shape:
    """How ``cuda/prior.cu`` divides its work among a block's threads, for a number of nodes and of design columns."""

    nodes: int
    scales: int

    @property
    def side(self) -> int:
        """The nodes go in groups of four, an odd number of groups: the pairs (g, g + s mod side), s <= side / 2, are then every pair once."""
        return -(-self.nodes // 4) | 1

    @property
    def steps(self) -> int:
        return 2

    @property
    def threads(self) -> int:
        return -(-max(self.side * -(-(self.side // 2 + 1) // self.steps), self.nodes, 96) // 32) * 32

    @property
    def groups(self) -> int:
        return self.threads // self.side

    @property
    def columns(self) -> int:
        return max(1, -(-self.scales // self.groups))

    @property
    def squares(self) -> int:
        design_side = self.scales | 1
        return -(-design_side * (design_side // 2 + 1) // self.threads)

    @property
    def rows(self) -> int:
        """The most records at a time whose D, G and design rows fit a block's shared memory."""
        for rows in (32, 16, 8):
            held = 4 * self.side * (2 if self.scales else 1) + ((self.scales | 1) if self.scales else 0)
            if 8 * (rows * (held + 7) + 3 * self.threads) + 8 <= _SHARED_BYTES:
                return rows
        raise ValueError(f"{self.nodes} nodes are too many for a card's shared memory")

    @property
    def out(self) -> int:
        """Numbers a thread leaves per piece."""
        return 16 * self.steps + 2 + (1 + 4 * self.columns + self.squares if self.scales else 0)

    def constants(self) -> dict[str, int | str]:
        return {"NODES": self.nodes, "SCALES": self.scales, "ROWS": self.rows, "THREADS": self.threads, "SIDE": self.side,
                "STEPS": self.steps, "COLUMNS": self.columns, "SQUARES": self.squares, "TRACE_ROWS": 16 if TRACE_TYPE == "float" else 8, "REAL": TRACE_TYPE}


class Records:
    """The records of D diseases on the card, in the order of their classes, and the sums of any list of tasks over them.

    ``class_rows`` are the classes' rows, the same for every disease; ``precision`` and ``shift`` are [disease][record], ``offset`` too
    (log u without the annotations' part), ``design`` [record][column]. ``weight`` [disease][record] are the records' weights, none for one each."""

    def __init__(self, cupy: Any, class_rows: Sequence[np.ndarray], offset: Any, precision: Any, shift: Any, design: Any, nodes: Any, weight: Any = None) -> None:
        self.cupy = cupy
        order = cupy.asarray(np.concatenate(class_rows))
        self.starts = np.cumsum([0] + [rows.shape[0] for rows in class_rows])
        self.offset, self.precision, shifts = (cupy.ascontiguousarray(cupy.asarray(values, dtype=cupy.float64)[:, order]) for values in (offset, precision, shift))
        self.shift_square = cupy.square(shifts)
        self.weight = None if weight is None else cupy.ascontiguousarray(cupy.asarray(weight, dtype=cupy.float64)[:, order])
        self.design = cupy.ascontiguousarray(cupy.asarray(design, dtype=cupy.float64)[order])
        self.nodes = cupy.asarray(nodes, dtype=cupy.float64)
        self.node_exp = cupy.exp(self.nodes)
        self.shape = Shape(int(self.nodes.shape[0]), int(self.design.shape[1]))
        self._parts = cupy.empty((max(1, WAVE_BYTES // (8 * self.shape.out * self.shape.threads)), self.shape.out, self.shape.threads))

    @property
    def classes(self) -> int:
        return len(self.starts) - 1

    def waves(self, diseases: Sequence[int]) -> list[tuple[Any, ...]]:
        """The pieces of a list of tasks, given by their diseases, and the runs ``fold`` adds, on the card: the same for every launch of that list."""
        pieces = np.array([
            (task, disease, c, start, min(PIECE, self.starts[c + 1] - start))
            for task, disease in enumerate(diseases) for c in range(self.classes) for start in range(self.starts[c], self.starts[c + 1], PIECE)
        ], dtype=np.int32)
        waves = []
        for begin in range(0, len(pieces), len(self._parts)):
            wave = pieces[begin : begin + len(self._parts)]
            target = wave[:, 0] * self.classes + wave[:, 2]
            first = np.flatnonzero(np.diff(target, prepend=-1)).astype(np.int32)
            end = np.append(first[1:], len(wave)).astype(np.int32)
            waves.append((len(wave), self.cupy.asarray(wave), len(first), *(self.cupy.asarray(values) for values in (target[first], first, end))))
        return waves

    def sums(self, waves: list[tuple[Any, ...]], density: Any, log_density: Any, theta: Any) -> Any:
        """[task][class][out][threads]: every task's sums, class by class, where ``cuda/prior.cu`` puts them. ``density`` and its logarithm are
        [task][class][node], ``theta`` [task][column]."""
        return self._added("rows", self.shape.threads, waves, log_density, theta, (self.shape.out, self.shape.threads), (density,))

    def curvature(self, sums: Any, density: Any) -> tuple[Any, Any, Any, Any, Any]:
        """The gradient and Hessian in z from ``sums``' result, balanced: (ends, gradient, within, between, scales) as ``cuda/prior.cu`` says."""
        tasks, nodes, scales = sums.shape[0], self.shape.nodes, self.shape.scales
        ends, gradient = self.cupy.empty((tasks, 3)), self.cupy.empty((tasks, self.classes * nodes + scales))
        within, between = self.cupy.empty((tasks, self.classes, nodes, nodes)), self.cupy.empty((tasks, self.classes, nodes, scales))
        square, heaviest = self.cupy.empty((tasks, scales, scales)), self.cupy.argmax(density, axis=2).astype(self.cupy.int32)
        kernel("prior", "curvature", **self.shape.constants())((tasks,), (self.shape.threads,), (
            np.int32(self.classes), sums, density, heaviest, ends, gradient, within, between, square))
        return ends, gradient, within, between, square

    def values(self, waves: list[tuple[Any, ...]], density: Any, log_density: Any, theta: Any) -> Any:
        """[task][class]: the weighted sums of log Z alone, not a number where some 1 + v P is not positive."""
        return self._added("values", 128, waves, log_density, theta, (1,), (density,))[..., 0]

    def trace(self, waves: list[tuple[Any, ...]], log_density: Any, theta: Any, within: Any, between: Any, scales: Any) -> Any:
        """[task][class][NODES + SCALES]: the records' part of -d tr(W H) / dz. W comes in blocks, ``within`` [task][class][node][node] in
        ``TRACE_TYPE``, ``between`` [task][class][node][column] and ``scales`` [task][column][column]."""
        return self._added("trace", self.shape.threads, waves, log_density, theta, (self.shape.nodes + self.shape.scales,), (), (within, between, scales))

    def _added(self, name: str, threads: int, waves: list[tuple[Any, ...]], log_density: Any, theta: Any, shape: tuple[int, ...], density: tuple[Any, ...], more: tuple[Any, ...] = ()) -> Any:
        whole, entries = self.cupy.zeros((log_density.shape[0], self.classes, *shape)), int(np.prod(shape))
        constants = self.shape.constants()
        for count, pieces, runs, target, first, end in waves:
            kernel("prior", name, **constants)((count,), (threads,), (
                pieces, np.int32(self.offset.shape[1]), self.offset, self.precision, self.shift_square, np.uint64(0) if self.weight is None else self.weight, self.design,
                np.int32(self.classes), *density, log_density, theta, self.nodes, self.node_exp, *more, self._parts))
            kernel("prior", "fold", **constants)((-(-runs * entries // 256),), (256,), (np.int32(runs), target, first, end, np.int64(entries), self._parts, whole))
        return whole
