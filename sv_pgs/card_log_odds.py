"""What yes/no traits' likelihoods are written about, for many traits at once on a card (``cuda/log_odds.cu``): ``yes_no_terms.about`` there, and the residuals that chains keep about it."""
from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from typing import Any

import numpy as np

from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE, _trapezoid_rule, training_prevalence
from sv_pgs.card_genotypes import Covariates
from sv_pgs.card_shares import Share, alone
from sv_pgs.cuda import kernel
from sv_pgs.memory_broker import to_host

# A launch's threads: eight warps of 32, as everywhere; no result depends on it.
_THREADS = 256
KEPT = "predictor", "weights", "pull"
"""What ``LogOdds`` has of each person."""


class LogOdds:
    """The log odds that each trait's likelihood is written about, at first the covariates' and what is known from ``outside`` [trait][person]. ``predictor``, ``weights`` and the likelihood's slope ``pull``, all [trait][person] on the
    card in float32, are ``yes_no_terms.Reference``'s, 0 for people who don't count; the root of a weight is a float16 number. ``variance`` [trait], on the host, says how far the chains still moved a person's log odds from there.

    ``labels`` [trait][person]: zeros and ones, NaN for who doesn't count. ``covariates`` are each trait's, with the intercept in their span. With a ``share`` the arrays on the card have its people."""

    def __init__(self, cupy: Any, covariates: Sequence[Covariates], labels: np.ndarray, share: Share | None = None, outside: np.ndarray | None = None) -> None:
        self._cupy, self._share, counted = cupy, share or alone(labels.shape[1]), [own[~np.isnan(own)] for own in labels]
        prevalence, self._sizes = np.array([training_prevalence(own) for own in counted]), np.array([float(own.size) for own in counted])
        levels = np.log(prevalence) - np.log1p(-prevalence)
        self._signs = self._share.placed(cupy, np.nan_to_num(2.0 * labels - 1.0))
        self._wide, self._people = max(own.count for own in covariates), self._signs.shape[1]
        # Held here too: the kernels go by the places.
        self._covariates = [own.among(self._wide) for own in covariates]
        self._places = cupy.asarray([own.data.ptr for own in self._covariates], dtype=np.uint64)
        self._levels, self._weaks = cupy.asarray(levels), cupy.asarray(1.0 / (self._sizes * LOGISTIC_VARIANCE))
        self.predictor, self.weights, self.pull = (cupy.empty_like(self._signs) for _name in KEPT)
        self.variance = np.zeros(len(labels))
        score = cupy.empty_like(self._signs)
        score[...] = self._levels[:, None]
        if outside is not None:
            score += self._share.placed(cupy, outside)
        self.write_about(score)

    def only(self, traits: slice) -> LogOdds:
        """Some of the traits by themselves, in the same places."""
        other = copy(self)
        for name in ("_sizes", "_signs", "_places", "_levels", "_weaks", "variance", *KEPT):
            setattr(other, name, getattr(self, name)[traits])
        return other

    def held(self) -> np.ndarray:
        """[``KEPT``][trait][person], on the host: this card's people."""
        return np.stack([to_host(getattr(self, name)[:, : len(self._share.people)]) for name in KEPT])

    def go_on(self, held: np.ndarray, variance: np.ndarray) -> None:
        """From what others ``held``, of everybody, at this ``variance``."""
        self.variance[:] = variance
        for name, values in zip(KEPT, held, strict=True):
            getattr(self, name)[...] = self._share.placed(self._cupy, values)

    def write_about(self, score: Any) -> np.ndarray:
        """The likelihoods are written about the ``score`` [trait][person], on the card in float32, with the best coefficients of the covariates beside it, as means over the
        ``variance``. Returns (C'WC)^+ [trait][.][.] there."""
        (traits, _people), rounding = score.shape, np.finfo(np.float64).eps * self._sizes
        at, step = np.zeros((2, traits, self._wide))
        spread, height, inverses, moving = self._spread(), np.full(traits, -np.inf), np.empty((traits, self._wide, self._wide)), np.ones(traits, dtype=bool)
        while moving.any():
            now, slopes, grams = self._at(score, at + step, spread)
            if not np.isfinite(now).all():
                raise FloatingPointError(f"the log likelihood of yes/no trait {np.flatnonzero(~np.isfinite(now))[0]} beside its covariates is no number")
            better = moving & (now >= height * (1.0 + rounding))
            step[moving & ~better] *= 0.5
            at[better] += step[better]
            height[better] = now[better]
            inverses[better] = np.linalg.pinv(grams[better], rcond=self._share.everybody * np.finfo(np.float64).eps, hermitian=True)
            step[better] = np.einsum("tij,tj->ti", inverses[better], slopes[better])
            # Twice what a whole step gains, in nats.
            ended = better & (np.einsum("ti,ti->t", step, slopes) <= rounding)
            step[ended], moving[ended] = 0.0, False
        return inverses

    def _at(self, score: Any, coefficients: np.ndarray, spread: tuple[Any, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Everything here is written at ``score`` + C ``coefficients``. Returns each trait's log likelihood there, C'pull and C'WC."""
        cupy, traits, entries = self._cupy, len(coefficients), 1 + self._wide + self._wide * (self._wide + 1) // 2
        given = score, cupy.asarray(coefficients), self._signs, self._places, self._levels, self._weaks, *spread
        self._launch("about")((-(-self._people // _THREADS), traits), (_THREADS,), (*given, np.int32(self._people), self.predictor, self.weights, self.pull))
        sums = cupy.empty((self._chunks, traits, entries))
        self._launch("sums")((-(-entries // _THREADS), traits, self._chunks), (_THREADS,), (*given, self.weights, self.pull, np.int32(self._people), np.int32(traits), sums))
        found, (one, other) = to_host(self._share.sum_of_chunks(cupy, sums)), np.triu_indices(self._wide)
        grams = np.empty((traits, self._wide, self._wide))
        grams[:, one, other] = grams[:, other, one] = found[:, 1 + self._wide :]
        return found[:, 0], found[:, 1 : 1 + self._wide], grams

    def _spread(self) -> tuple[Any, Any, Any]:
        """The variances and their rules, as ``cuda/averages.h`` takes them."""
        return self._cupy.asarray(self.variance), *map(self._cupy.asarray, (own.astype(kind) for own, kind in zip(_trapezoid_rule(self.variance), (np.float64, np.int32), strict=True)))

    def bends(self) -> Any:
        """The third and the fourth derivative of each person's log(1 + e^eta) [2][trait][person], on the card in float32: means like the weights."""
        found, blocks = self._cupy.empty((2, *self.predictor.shape), dtype=np.float32), (-(-self._people // _THREADS), len(self.predictor))
        self._launch("bends")(blocks, (_THREADS,), (self.predictor, self._signs, *self._spread(), np.int32(self._people), np.int32(len(self.predictor)), found))
        return found

    def turn(self, residuals: Any) -> None:
        """The likelihoods are written anew, each about the mean log odds of its trait's chains and their variance, a person's on average. Their ``residuals`` [trait x chain][person], on the card in float32, say where these stand, and are
        those about the new log odds afterwards: W (z - eta - C g) of a chain's log odds eta, with the covariates' best coefficients g beside them. The effects stay as they are."""
        cupy, columns, score, apart = self._cupy, len(residuals), self._cupy.empty_like(self._signs), self._cupy.empty_like(self._signs)
        blocks, sizes = -(-self._people // _THREADS), (np.int32(self._people), np.int32(columns // len(score)))
        self._launch("odds")((blocks, len(score)), (_THREADS,), (self.predictor, self.weights, self.pull, *sizes, residuals, score, apart))
        moved = cupy.empty((self._chunks, len(score)))
        self._launch("moved")((-(-len(score) // _THREADS), self._chunks), (_THREADS,), (apart, np.int32(self._people), np.int32(len(score)), moved))
        self.variance[:] = to_host(self._share.sum_of_chunks(cupy, moved)) / self._sizes
        inverses = self.write_about(score)
        self._launch("slopes")((blocks, columns), (_THREADS,), (self.predictor, self.weights, self.pull, *sizes, residuals))
        sums = cupy.empty((self._chunks, columns, self._wide))
        self._launch("covered")((-(-self._wide // _THREADS), columns, self._chunks), (_THREADS,), (residuals, self._places, *sizes, np.int32(columns), sums))
        covered = to_host(self._share.sum_of_chunks(cupy, sums)).reshape(len(score), -1, self._wide)
        self._launch("take_out")((blocks, columns), (_THREADS,), (
            cupy.asarray(np.ascontiguousarray(covered @ inverses)), self._places, self.weights, *sizes, residuals,
        ))

    @property
    def _chunks(self) -> int:
        own = self._share.chunks[self._share.number]
        return own.stop - own.start

    def _launch(self, name: str) -> Any:
        return kernel("log_odds", name, COVARIATES=self._wide)
