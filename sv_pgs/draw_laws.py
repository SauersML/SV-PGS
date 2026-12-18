"""The K posterior draws of a scoring model, as numbers (``SampledDraws``): the states that a trait's chains left (``posterior_chains``).

The weights of ``random_weights`` come from Philox4x32-10 (Salmon, Moraes, Dror and Shaw 2011), a fixed function of the model's seed and the counter (row, draw, stream), so the
one of row j in draw k is the same number whatever tile or thread count produced it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from sv_pgs._typing import F32Array, F64Array, I64Array
from sv_pgs.compiled import compiled

_FLOAT64_BYTES = np.dtype(np.float64).itemsize

# Philox4x32-10 (Salmon et al. 2011, Random123's philox.h): the round multipliers, the Weyl key increments and the
# round count; outputs are 32-bit words.
_PHILOX_MULTIPLIERS = (0xD2511F53, 0xCD9E8D57)
# Philox4x32 Weyl key increments (Salmon et al. 2011; Random123 philox.h).
_PHILOX_WEYL = (0x9E3779B9, 0xBB67AE85)
# Philox4x32-10: the ten rounds Salmon et al. 2011 recommend (Crush-resistant with margin).
_PHILOX_ROUNDS = 10
# Philox4x32 words are 32 bits.
_WORD_BITS = 32
# The low 32 bits of a uint64.
_WORD_MASK = np.uint64(0xFFFFFFFF)
# A 53-bit uniform from two 32-bit words (genrand_res53, Matsumoto and Nishimura's MT19937 reference): the top 27 bits
# of the first word and the top 26 of the second, (a 2^26 + b) / 2^53, the full float64 mantissa.
_HIGH_SHIFT = 5
# 6, 26: genrand_res53 (Matsumoto and Nishimura, MT19937 reference): (a >> 5) 2^26 + (b >> 6), over 2^53.
_LOW_SHIFT = 6
_LOW_BITS = 26
# The float64 significand is 53 bits.
_MANTISSA_BITS = 53

# How often a range is to hold the truth; no fit reads it.
LEVEL = 0.9
"""The level of every range."""

_WEIGHT_STREAM = 2
"""The number of the random stream of ``random_weights``; models that are saved have their weights from it."""


def range_of(draws: F64Array) -> F64Array:
    """The two ends [2, ...] of the range that holds the true value with the chance LEVEL, from ``draws`` [..., K] of whatever is asked: a person's score, an effect, a type's share.

    If the posterior is right, the truth is one more draw of it, so its rank among K independent draws is as likely 0 as any other up to K. The ends are therefore the draws of rank p (K + 1),
    whatever the law's form. The plain quantiles of 64 draws would hold it in 87% only, and a mean and 1.64 standard deviations need a normal law that is known without error."""
    return np.quantile(draws, [0.5 * (1.0 - LEVEL), 0.5 * (1.0 + LEVEL)], axis=-1, method="weibull")


@compiled(nogil=True)
def _uniforms(ids: np.ndarray, draws: np.ndarray, stream: int, key: tuple[int, int]) -> np.ndarray:
    """A uniform on [0, 1) per (id, draw) of a stream, from Philox4x32-10's output words 0 and 1. No parallel pool: the scorer already owns its CPU workers."""
    found = np.empty((ids.size, draws.size), dtype=np.float64)
    first, second = np.uint64(_PHILOX_MULTIPLIERS[0]), np.uint64(_PHILOX_MULTIPLIERS[1])
    for row in range(ids.size):
        for column in range(draws.size):
            c0, c1 = ids[row] & _WORD_MASK, ids[row] >> np.uint64(_WORD_BITS)
            c2, c3 = draws[column] & _WORD_MASK, np.uint64(stream)
            k0, k1 = np.uint64(key[0]) & _WORD_MASK, np.uint64(key[1]) & _WORD_MASK
            for round_index in range(_PHILOX_ROUNDS):
                if round_index:
                    k0 = (k0 + np.uint64(_PHILOX_WEYL[0])) & _WORD_MASK
                    k1 = (k1 + np.uint64(_PHILOX_WEYL[1])) & _WORD_MASK
                product0, product1 = first * c0, second * c2
                c0, c1, c2, c3 = (
                    (product1 >> np.uint64(_WORD_BITS)) ^ c1 ^ k0,
                    product1 & _WORD_MASK,
                    (product0 >> np.uint64(_WORD_BITS)) ^ c3 ^ k1,
                    product0 & _WORD_MASK,
                )
            mantissa = (c0 >> np.uint64(_HIGH_SHIFT)) * np.uint64(1 << _LOW_BITS) + (c1 >> np.uint64(_LOW_SHIFT))
            found[row, column] = np.float64(mantissa) / float(1 << _MANTISSA_BITS)
    return found


def seed_key(*keys: int) -> tuple[int, int]:
    """A Philox key (two 32-bit words) from integers, by ``SeedSequence``."""
    words = np.random.SeedSequence([int(key) for key in keys]).generate_state(2, dtype=np.uint32)
    return int(words[0]), int(words[1])


@dataclass(frozen=True)
class ProductMixtureDraws:
    """The mean-field mixture's law (module docstring). Per member j: ``class_index`` and ``log_scale`` log u_j; per
    class the lattice's ``log_density`` (classes x nodes) on ``log_variance_grid``; per component c: ``shift`` h_c and
    ``omega`` omega_c = ||x_j||^2 / sigma_c^2 in the component's own metric (components x members: a binary model's
    components each have their own sites; both in the precision they came in, and read in double precision), ``weights`` w_cb (components x places) and
    each member's ``place`` b; ``key`` the Philox key
    and ``draw_count`` K. Row j of the law is member j.

    A posterior over several priors is one such mixture under each, and a draw takes one prior for all its members. Then ``log_scale``,
    ``log_density`` and ``place`` hold the priors' one after another along a first axis, ``prior`` says which prior each component has,
    ``shares`` how likely each is, and no two priors have a place in common."""

    class_index: I64Array
    log_scale: F64Array
    log_density: F64Array
    log_variance_grid: F64Array
    shift: F32Array | F64Array
    omega: F32Array | F64Array
    weights: F64Array
    place: I64Array
    key: tuple[int, int]
    draw_count: int
    prior: I64Array | None = None
    shares: F64Array | None = None

    def __post_init__(self) -> None:
        members = int(np.asarray(self.class_index).shape[0])
        weights = np.asarray(self.weights, dtype=np.float64)
        if weights.ndim != 2 or weights.shape[0] == 0:
            raise ValueError("the weights must be components x places, with a component.")
        components, places = weights.shape
        if (self.prior is None) != (self.shares is None):
            raise ValueError("several priors need a share each, and each component its prior.")
        priors = () if self.shares is None else (len(self.shares),)
        if self.prior is not None and not (np.shape(self.prior) == (components,) and np.all((0 <= np.asarray(self.prior)) & (np.asarray(self.prior) < priors[0]))):
            raise ValueError("prior needs one of the priors' numbers per component.")
        if self.shares is not None and (np.any(np.asarray(self.shares) < 0.0) or not np.isclose(np.sum(self.shares), 1.0, rtol=priors[0] * np.finfo(np.float64).eps, atol=0.0)):
            raise ValueError("the priors' shares must be a probability vector.")
        if np.shape(self.log_scale) != (*priors, members) or np.shape(self.place) != (*priors, members):
            raise ValueError("log_scale and place need one entry per member, for each prior.")
        if members and not 0 <= int(np.min(self.place)) <= int(np.max(self.place)) < places:
            raise ValueError("every member's place must be one the weights have.")
        if np.shape(self.shift) != (components, members) or np.shape(self.omega) != (components, members):
            raise ValueError("shift and omega must be components x members.")
        if np.any(weights < 0.0) or not np.allclose(weights.sum(axis=0), 1.0, rtol=components * np.finfo(np.float64).eps, atol=0.0):
            raise ValueError("each place's component weights must be a probability vector.")
        if self.prior is not None and any(np.any(weights[np.asarray(self.prior) != number][:, np.unique(own)]) for number, own in enumerate(np.asarray(self.place))):
            raise ValueError("a place's components must all have the prior it belongs to.")
        density = np.asarray(self.log_density)
        if (
            density.ndim != 2 + len(priors) or density.shape[:-2] != priors or density.shape[-1] != np.shape(self.log_variance_grid)[0]
            or int(np.max(self.class_index, initial=-1)) >= density.shape[-2]
        ):
            raise ValueError("log_density must be classes x nodes on log_variance_grid, for each prior, with a row for every member's class.")
        if not (np.all(np.isfinite(self.shift)) and np.all(np.isfinite(self.omega)) and np.all(np.asarray(self.omega) >= 0.0)):
            raise ValueError("component shifts must be finite and precisions non-negative.")
        if int(self.draw_count) < 0:
            raise ValueError("draw_count must be non-negative.")


@dataclass(frozen=True)
class SampledDraws:
    """K draws of a posterior: ``effects`` [members, K], each draw all members together, and over the whole posterior each member's ``mean``, ``variance`` and how often it is
    ``positive``. ``prior_variance`` is what the learned prior expects of its square. ``key`` makes the weights of ``random_weights``."""

    effects: F32Array
    mean: F64Array
    variance: F64Array
    positive: F64Array
    prior_variance: F64Array
    key: tuple[int, int]
    # Each row's member number for its weights (None: row j is member j), so a subset of the rows has the weights they have among all (``subset``).
    row_ids: I64Array | None = None

    def __post_init__(self) -> None:
        if np.ndim(self.effects) != 2 or not np.all(np.isfinite(self.effects)):
            raise ValueError("the effects drawn must be finite [members, draws].")
        if any(np.shape(getattr(self, name)) != (self.shape[0],) for name in _BY_MEMBER[1:]):
            raise ValueError(f"{', '.join(_BY_MEMBER[1:])} need one entry per member.")

    @property
    def shape(self) -> tuple[int, int]:
        members, draws = np.shape(self.effects)
        return int(members), int(draws)

    @property
    def draw_count(self) -> int:
        return self.shape[1]

    def tile(self, start: int, stop: int) -> F64Array:
        """Rows start..stop-1 of every draw."""
        return np.asarray(self.effects[int(start) : int(stop)], dtype=np.float64)

    def random_weights(self, start: int, stop: int) -> F64Array:
        """A weight for each of the rows start..stop-1 in every draw, exponential with mean 1 and independent of the effects: a Bayesian
        bootstrap over the rows (Rubin 1981)."""
        rows = np.arange(int(start), int(stop), dtype=np.int64)
        ids = (rows if self.row_ids is None else np.asarray(self.row_ids, dtype=np.int64)[rows]).astype(np.uint64)
        return -np.log1p(-_uniforms(ids, np.arange(self.draw_count, dtype=np.uint64), _WEIGHT_STREAM, self.key))

    def arrays(self) -> dict[str, np.ndarray]:
        """All of it by name (``artifact``)."""
        return {name: np.asarray(getattr(self, name)) for name in _BY_MEMBER} | {
            "key": np.asarray(self.key, dtype=np.uint64), "row_ids": np.arange(self.shape[0], dtype=np.int64) if self.row_ids is None else np.asarray(self.row_ids, dtype=np.int64),
        }

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> SampledDraws:
        """The draws whose ``arrays`` these are."""
        first, second = arrays["key"]
        return cls(**(dict(arrays) | {"key": (int(first), int(second))}))

    def subset(self, rows: np.ndarray) -> SampledDraws:
        """The draws of ``rows`` (indices or a mask), each with the weights it has among all."""
        selected = np.arange(self.shape[0], dtype=np.int64)[rows]
        return replace(
            self, **{name: np.asarray(getattr(self, name))[selected] for name in _BY_MEMBER}, row_ids=selected if self.row_ids is None else np.asarray(self.row_ids, dtype=np.int64)[selected],
        )


_BY_MEMBER = ("effects", "mean", "variance", "positive", "prior_variance")
"""What ``SampledDraws`` has an entry of for each member."""


def tile_rows(draws: SampledDraws, working_bytes: int) -> int:
    """Rows per tile whose draws fit ``working_bytes`` (at least one)."""
    return max(1, int(working_bytes) // max(_FLOAT64_BYTES * draws.draw_count, 1))
