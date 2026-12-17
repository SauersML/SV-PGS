"""Trials of the sampler inside the package (``sv_pgs.posterior_chains``): a last correction of its average, and what every read of it gives by itself."""
from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import numpy as np
from scipy import linalg

from sv_pgs.piece_sweeps import _KL, _MEAN, _SIZE, _UNIT, _VARIANCE, Part, PieceSweeps
from sv_pgs.posterior_chains import Chains, one_read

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


def _corrected(main: Any, part: Part, noise: np.ndarray, mean: np.ndarray, shift: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """[members], from the averages of the chains' conditional means, shifts and conditional variances in the pieces' order."""
    source, members = main.gaussian.source, np.empty(mean.size)
    members[main.pieces.members] = mean
    held = part.held[0].copy()
    held[_MEAN], held[[_KL, _SIZE, _VARIANCE]] = mean, 0.0
    residual = main.projected_targets[0] - main._image(members[:, None], 0)[:, 0]
    last = Corrected(source, main.ties.group, main.sign, main.gaussian.adjusted.values, [replace(part, held=(held,), residuals=residual[None, :])])
    last.shift, last.spread, last.found = shift, spread, np.empty(mean.size)
    source.together(one_read, (last, noise))
    corrected = np.empty(mean.size)
    corrected[main.pieces.members] = last.found
    return corrected


def sampled(main: Any, hyperparameters: Any, chains: int, inner: int, burn: int, kept: int, seed: int) -> dict:
    """The corrected average of ``chains`` chains from ``main``'s fixed point, its only model's: ``mean`` [members] and what it took."""
    began, noise = time.perf_counter(), np.asarray(main.noise[:1], dtype=np.float64)
    part = main._part({0: hyperparameters})
    moving = Chains(main.gaussian.source, main, part, chains, 1, inner, seed)
    for turn in range(burn + kept):
        if turn == burn:
            moving.restart()
        main.gaussian.source.together(one_read, (moving, np.repeat(noise, chains)))
    swept = time.perf_counter()
    mean, shift, spread = moving.sums[0] / moving.sweeps
    members = np.empty(mean.size)
    members[main.pieces.members] = mean
    corrected, ended = _corrected(main, part, noise, mean, shift, spread), time.perf_counter()
    return {"mean": corrected, "uncorrected": members, "seconds": ended - began, "reads": burn + kept, "sampling": swept - began, "correction": ended - swept}


class Trace:
    """Every read of ``chains`` chains by itself, summed over ``groups`` groups of them: which chains and which reads are enough can be asked afterwards."""

    def __init__(self, main: Any, hyperparameters: Any, chains: int, groups: int, inner: int, reads: int, seed: int) -> None:
        self._main, self._part, self._noise = main, main._part({0: hyperparameters}), np.asarray(main.noise[:1], dtype=np.float64)
        moving = Chains(main.gaussian.source, main, self._part, chains, groups, inner, seed)
        self.sums, self.seconds = np.empty((reads, *moving.sums.shape), dtype=np.float32), []
        for read in range(reads):
            began = time.perf_counter()
            moving.restart()
            main.gaussian.source.together(one_read, (moving, np.repeat(self._noise, chains)))
            self.seconds.append(time.perf_counter() - began)
            self.sums[read] = moving.sums / moving.sweeps

    def means(self, groups: slice, reads: slice) -> np.ndarray:
        """[members], the average of those groups over those reads."""
        members = np.empty(self.sums.shape[-1])
        members[self._main.pieces.members] = self.sums[reads, groups, 0].mean(axis=(0, 1), dtype=np.float64)
        return members

    def corrected(self, groups: slice, reads: slice) -> tuple[np.ndarray, float]:
        """The same with the correction, and its seconds."""
        began = time.perf_counter()
        return _corrected(self._main, self._part, self._noise, *self.sums[reads, groups].mean(axis=(0, 1), dtype=np.float64)), time.perf_counter() - began
