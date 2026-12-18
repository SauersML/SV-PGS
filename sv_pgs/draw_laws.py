"""The K posterior draws of a scoring model, as numbers (``SampledDraws``): the states that a trait's chains left (``posterior_chains``).

The weights of ``random_weights`` come from Philox4x32-10 (Salmon, Moraes, Dror and Shaw 2011), a fixed function of the model's seed and the counter (row, draw, stream), so the
one of row j in draw k is the same number whatever tile or thread count produced it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace

import numpy as np
from scipy import sparse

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
class ThroughGenes:
    """The part of some members' effects that each shares with all that change the same genes (``gene_records``): the sum of its genes' effects, each times a ``weight``. An entry of ``member``, ascending,
    ``gene`` and ``weight`` for each pair; ``effects`` [genes, K] in every draw, and the genes' ``mean``s over the whole posterior."""

    member: I64Array
    gene: I64Array
    weight: F64Array
    effects: F32Array
    mean: F64Array

    def means(self, count: int) -> F64Array:
        """The part of each of ``count`` members on average, 0 for one that changes no gene."""
        return np.bincount(self.member, weights=self.weight * self.mean[self.gene], minlength=count)

    def tile(self, start: int, stop: int) -> tuple[I64Array, F64Array]:
        """Which of the members start..stop-1 have such a part, counted from ``start``, and it in every draw."""
        here = slice(*np.searchsorted(self.member, (start, stop)).tolist())
        (found, line), (genes, column) = (np.unique(values[here], return_inverse=True) for values in (self.member, self.gene))
        return found - start, sparse.csr_matrix((self.weight[here], (line, column)), shape=(found.size, genes.size)) @ np.asarray(self.effects[genes], dtype=np.float64)

    def subset(self, selected: I64Array) -> ThroughGenes:
        """That of the members ``selected``, in their order."""
        place = np.full(max(int(self.member.max(initial=-1)), int(selected.max(initial=-1))) + 1, -1)
        place[selected] = np.arange(selected.size)
        kept = np.flatnonzero(place[self.member] >= 0)
        kept = kept[np.argsort(place[self.member[kept]], kind="stable")]
        return replace(self, member=place[self.member[kept]], gene=self.gene[kept], weight=self.weight[kept])


@dataclass(frozen=True)
class SampledDraws:
    """K draws of a posterior: ``effects`` [members, K], each draw all members together, and over the whole posterior each member's ``mean``, ``variance`` and how often it is
    ``positive``. ``prior_variance`` is what the learned prior expects of its square. ``key`` makes the weights of ``random_weights``. ``genes`` is what of the effects comes through genes, None in a
    fit without them."""

    effects: F32Array
    mean: F64Array
    variance: F64Array
    positive: F64Array
    prior_variance: F64Array
    key: tuple[int, int]
    # Each row's member number for its weights (None: row j is member j), so a subset of the rows has the weights they have among all (``subset``).
    row_ids: I64Array | None = None
    genes: ThroughGenes | None = None

    def __post_init__(self) -> None:
        if np.ndim(self.effects) != 2 or not np.all(np.isfinite(self.effects)):
            raise ValueError("the effects drawn must be finite [members, draws].")
        if any(np.shape(values) != (self.shape[0],) for name, values in self._by_member().items() if name != "effects"):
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

    @property
    def through_genes(self) -> F64Array | None:
        """What of each member's ``mean`` it shares with all that change the same genes."""
        return None if self.genes is None else self.genes.means(self.shape[0])

    def random_weights(self, start: int, stop: int) -> F64Array:
        """A weight for each of the rows start..stop-1 in every draw, exponential with mean 1 and independent of the effects: a Bayesian
        bootstrap over the rows (Rubin 1981)."""
        rows = np.arange(int(start), int(stop), dtype=np.int64)
        ids = (rows if self.row_ids is None else np.asarray(self.row_ids, dtype=np.int64)[rows]).astype(np.uint64)
        return -np.log1p(-_uniforms(ids, np.arange(self.draw_count, dtype=np.uint64), _WEIGHT_STREAM, self.key))

    def _by_member(self) -> dict[str, np.ndarray]:
        return {name: np.asarray(values) for name in _BY_MEMBER if (values := getattr(self, name)) is not None}

    def arrays(self) -> dict[str, np.ndarray]:
        """All of it by name (``artifact``)."""
        return self._by_member() | ({} if self.genes is None else {f"{_OF_GENES}{name}": values for name, values in vars(self.genes).items()}) | {
            "key": np.asarray(self.key, dtype=np.uint64), "row_ids": np.arange(self.shape[0], dtype=np.int64) if self.row_ids is None else np.asarray(self.row_ids, dtype=np.int64),
        }

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> SampledDraws:
        """The draws whose ``arrays`` these are."""
        first, second = arrays["key"]
        genes = {name.removeprefix(_OF_GENES): values for name, values in arrays.items() if name.startswith(_OF_GENES)}
        own = {name: values for name, values in arrays.items() if not name.startswith(_OF_GENES)}
        return cls(**(own | {"key": (int(first), int(second)), "genes": ThroughGenes(**genes) if genes else None}))

    def subset(self, rows: np.ndarray) -> SampledDraws:
        """The draws of ``rows`` (indices or a mask), each with the weights it has among all."""
        selected = np.arange(self.shape[0], dtype=np.int64)[rows]
        return replace(
            self, **{name: values[selected] for name, values in self._by_member().items()}, row_ids=selected if self.row_ids is None else np.asarray(self.row_ids, dtype=np.int64)[selected],
            genes=None if self.genes is None else self.genes.subset(selected),
        )


_BY_MEMBER = ("effects", "mean", "variance", "positive", "prior_variance")
"""What ``SampledDraws`` has an entry of for each member."""
_OF_GENES = "genes_"
"""Before the names of the arrays of ``SampledDraws.genes``."""
STORED = (*_BY_MEMBER, "key", "row_ids", *(f"{_OF_GENES}{field.name}" for field in fields(ThroughGenes)))
"""The names that ``SampledDraws.arrays`` can have."""


def tile_rows(draws: SampledDraws, working_bytes: int) -> int:
    """Rows per tile whose draws fit ``working_bytes`` (at least one)."""
    return max(1, int(working_bytes) // max(_FLOAT64_BYTES * draws.draw_count, 1))
