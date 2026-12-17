"""``solvers.sampler`` on the package's own products: what an average by sampling costs inside a fit.

The chains are those of ``piece_chains.PieceChains``, where the residual is exact whatever the pieces' tables of correlations round away.
A yes/no trait's people have weights, and stay at those of the fit. The records' own squares and x_j'r have them exactly. The table of correlations is that of all people alike: it differs from the
weighted one by about cv / sqrt(people) in each entry, cv the weights' coefficient of variation, and only for the steps inside a piece until its next product."""
from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import numpy as np
from scipy import linalg

from sv_pgs.dual_solve import BlockWork
from sv_pgs.piece_chains import SUMS, PieceChains, chains_of
from sv_pgs.piece_sweeps import _KL, _MEAN, _SIZE, _UNIT, _VARIANCE, PieceSweeps


class Corrected(PieceSweeps):
    """``solvers._corrected`` by pieces: the read of the genotypes that it takes. The model stands at the average of the conditional means."""

    shift: np.ndarray
    spread: np.ndarray
    found: np.ndarray

    def _sweep_piece(self, number: int, here: slice, genotypes: Any) -> None:
        state, noise, signs = self._models, float(self._noise[0]), self._signs[here]
        squares, mean = state.squares[0][here], state.held[0][_MEAN, here]
        omega, root = squares / noise, signs * np.sqrt(squares)
        gap = signs * genotypes.codes.back(self._carried, self._sums)[genotypes.record, 0] / noise - self.shift[here] + omega * mean
        widest = np.exp(-state.log_scale[0][here] - state.grid[0][state.classes[0][here]].max(axis=1))
        matrix = genotypes.table * (_UNIT / noise) * root[:, None] * root[None, :]
        matrix[np.diag_indices(mean.size)] = omega + np.maximum(1.0 / self.spread[here] - omega, widest)
        self.found[here] = mean + linalg.solve(matrix, gap, assume_a="pos", overwrite_a=True, check_finite=False)


def _one_read(source: Any, wanted: list[tuple[PieceSweeps, np.ndarray]]) -> BlockWork:
    for sweeps, noise in wanted:
        sweeps.begin(noise)

    def block(start: int, _stop: int, tile: Any, _shared: dict, _rows: dict) -> None:
        for sweeps, _noise in wanted:
            sweeps.step(start, tile)

    return BlockWork(block=block, answers=lambda: [sweeps.end() for sweeps, _noise in wanted], in_order=True)


def sampled(main: Any, hyperparameters: Any, chains: int, inner: int, burn: int, kept: int, seed: int) -> dict:
    """The corrected average of ``chains`` chains from ``main``'s fixed point, its only model's: ``mean`` [members] and what it took."""
    began, source, noise = time.perf_counter(), main.gaussian.source, np.asarray(main.noise[:1], dtype=np.float64)
    part = main._part({0: hyperparameters})
    moving = PieceChains(
        source, main.ties.group, main.sign, main.gaussian.adjusted.values, [chains_of(part, chains)], sets=np.zeros(chains, dtype=np.int64), passes=inner, seed=seed,
    )
    for turn in range(burn + kept):
        if turn == burn:
            moving.restart()
        source.together(_one_read, (moving, np.repeat(noise, chains)))
    swept = time.perf_counter()
    found = dict(zip(SUMS, moving.sums[0] / moving.visits[0]))
    mean, shift, spread = found["mean"], found["shift"], found["variance"]
    members = np.empty(mean.size)
    members[main.pieces.members] = mean
    held = part.held[0].copy()
    held[_MEAN], held[[_KL, _SIZE, _VARIANCE]] = mean, 0.0
    residual = main.projected_targets[0] - main._image(members[:, None], 0)[:, 0]
    last = Corrected(source, main.ties.group, main.sign, main.gaussian.adjusted.values, [replace(part, held=(held,), residuals=residual[None, :])])
    last.shift, last.spread, last.found = shift, spread, np.empty(mean.size)
    source.together(_one_read, (last, noise))
    corrected = np.empty(mean.size)
    corrected[main.pieces.members] = last.found
    ended = time.perf_counter()
    return {"mean": corrected, "uncorrected": members, "seconds": ended - began, "reads": burn + kept, "sampling": swept - began, "correction": ended - swept}
