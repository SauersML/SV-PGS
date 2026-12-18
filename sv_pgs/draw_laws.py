"""The K posterior draws of a scoring model, and the mixture that a yes/no trait's come from.

A model keeps its draws as numbers (``SampledDraws``): the states that a measured trait's chains left (``posterior_chains``), or draws of the
mixture that a yes/no trait's posterior is (``ProductMixtureDraws``), made once at the end of its fit. That law is prod_b sum_c w_cb prod_{j in b} q_cj
over the genome's places b, q_cj the prior's scale mixture tilted by the pseudo-likelihood (omega_cj, h_cj). Draw k takes
a component for each place from its weights, then every member's lattice node by its responsibilities and N(h c_node, c_node),
c_node the node's conditional variance.

Every uniform comes from Philox4x32-10 (Salmon, Moraes, Dror and Shaw 2011), a fixed function of the model's seed and the
counter (row, draw, stream), so draw k of row j is the same number whatever tile, device or thread count produced it. A
place's counter is (b mod 2^32, b div 2^32, k, COMPONENT_STREAM), a member's (j mod 2^32, j div 2^32, k, MEMBER_STREAM), two words of output
for the node and two for the normal by its inverse CDF."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace

import numpy as np
from scipy import sparse
from scipy.special import ndtr, ndtri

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
_OPEN_UNIFORM_UPPER = float(np.nextafter(1.0, 0.0))

# How often a range is to hold the truth; no fit reads it.
LEVEL = 0.9
"""The level of every range."""

MEMBER_STREAM = 0
COMPONENT_STREAM = 1
WEIGHT_STREAM = 2
# The number of the random stream a draw's prior comes from, after those of the members, the components and the weights.
PRIOR_STREAM = 3


def range_of(draws: F64Array) -> F64Array:
    """The two ends [2, ...] of the range that holds the true value with the chance LEVEL, from ``draws`` [..., K] of whatever is asked: a person's score, an effect, a type's share.

    If the posterior is right, the truth is one more draw of it, so its rank among K independent draws is as likely 0 as any other up to K. The ends are therefore the draws of rank p (K + 1),
    whatever the law's form. The plain quantiles of 64 draws would hold it in 87% only, and a mean and 1.64 standard deviations need a normal law that is known without error."""
    return np.quantile(draws, [0.5 * (1.0 - LEVEL), 0.5 * (1.0 + LEVEL)], axis=-1, method="weibull")


@compiled(nogil=True)
def _uniforms(ids: np.ndarray, draws: np.ndarray, stream: int, key: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Two uniforms per (id, draw) of a stream, from Philox4x32-10's output words 0 and 1, on [0, 1), and 2 and 3, on
    (0, 1): shifted by half their spacing, and below 1 where the largest midpoint rounds up to it (ndtri(1) is infinite).
    No parallel pool: the scorer already owns its CPU workers."""
    node = np.empty((ids.size, draws.size), dtype=np.float64)
    normal = np.empty_like(node)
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
            node_mantissa = (c0 >> np.uint64(_HIGH_SHIFT)) * np.uint64(1 << _LOW_BITS) + (c1 >> np.uint64(_LOW_SHIFT))
            normal_mantissa = (c2 >> np.uint64(_HIGH_SHIFT)) * np.uint64(1 << _LOW_BITS) + (c3 >> np.uint64(_LOW_SHIFT))
            node[row, column] = np.float64(node_mantissa) / float(1 << _MANTISSA_BITS)
            normal[row, column] = min((np.float64(normal_mantissa) + 0.5) / float(1 << _MANTISSA_BITS), _OPEN_UNIFORM_UPPER)
    return node, normal


def _by_weight(weights: F64Array, uniform: F64Array) -> I64Array:
    """The inverse CDF of these ``weights`` at each ``uniform``. The last of them that adds to their sum takes what rounding leaves over."""
    reached = np.cumsum(weights)
    return np.minimum(np.searchsorted(reached, uniform, side="right"), np.searchsorted(reached, reached[-1])).astype(np.int64)


def seed_key(*keys: int) -> tuple[int, int]:
    """A Philox key (two 32-bit words) from integers, by ``SeedSequence``."""
    words = np.random.SeedSequence([int(key) for key in keys]).generate_state(2, dtype=np.uint32)
    return int(words[0]), int(words[1])


# The draw-wide arrays of 8-byte values that live at once in ``ProductMixtureDraws.tile``.
_DRAW_INTERMEDIATES = ("word0", "word1", "word2", "word3", "product0", "product1", "node_uniform", "normal", "node", "conditional", "values")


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

    @property
    def shape(self) -> tuple[int, int]:
        return (int(np.asarray(self.class_index).shape[0]), int(self.draw_count))

    def prior_of(self, component: int) -> tuple[F64Array, F64Array]:
        """A component's (log u_j per member, log density per class and node)."""
        scales, density = np.asarray(self.log_scale, dtype=np.float64), np.asarray(self.log_density, dtype=np.float64)
        return (scales, density) if self.prior is None else (scales[self.prior[component]], density[self.prior[component]])

    def priors(self) -> list[tuple[float, I64Array]]:
        """Each prior's share and the members' places under it."""
        place = np.asarray(self.place, dtype=np.int64)
        return [(1.0, place)] if self.shares is None else list(zip(np.asarray(self.shares, dtype=np.float64).tolist(), place))

    def priors_of_draws(self) -> I64Array:
        """The prior of each draw, by inverse CDF of its counter's uniform."""
        if self.shares is None:
            return np.zeros(int(self.draw_count), dtype=np.int64)
        uniform = _uniforms(np.zeros(1, dtype=np.uint64), np.arange(int(self.draw_count), dtype=np.uint64), PRIOR_STREAM, self.key)[0][0]
        return _by_weight(np.asarray(self.shares, dtype=np.float64), uniform)

    def components_of_draws(self, places: I64Array) -> I64Array:
        """c_bk ~ Categorical(w_b) for each of ``places`` and each draw k (places x draws), by inverse CDF of its counter's uniform."""
        draws = np.arange(int(self.draw_count), dtype=np.uint64)
        uniform = _uniforms(np.asarray(places, dtype=np.uint64), draws, COMPONENT_STREAM, self.key)[0]
        return np.stack([_by_weight(weights, own) for weights, own in zip(np.asarray(self.weights, dtype=np.float64)[:, places].T, uniform, strict=True)])

    def _law(self, component: int, members: I64Array) -> tuple[F64Array, F64Array]:
        """The shift and omega of these members at ``component``."""
        return np.asarray(self.shift[component, members], dtype=np.float64), np.asarray(self.omega[component, members], dtype=np.float64)

    def tile_row_bytes(self) -> int:
        """A tile row's working bytes: the kernel rows' node-wide intermediates (``tilted_laws._ROW_INTERMEDIATES``
        over the lattice) and the draw-wide ones (``_DRAW_INTERMEDIATES`` over K)."""
        from sv_pgs.tilted_laws import _ROW_INTERMEDIATES

        grid = int(np.shape(self.log_variance_grid)[0])
        return _FLOAT64_BYTES * (_ROW_INTERMEDIATES * grid + len(_DRAW_INTERMEDIATES) * int(self.draw_count))

    def marginals(self, start: int, stop: int, center: F64Array) -> tuple[F64Array, F64Array]:
        """E[(beta - center)^2] and P(beta > 0) of the law itself, over every component and node."""
        from sv_pgs.tilted_laws import _components

        rows, center = np.arange(start, stop, dtype=np.int64), np.asarray(center, dtype=np.float64)
        variance, positive, classes = np.zeros(rows.size), np.zeros(rows.size), np.asarray(self.class_index)[rows]
        for component, own in enumerate(sum(share * np.asarray(self.weights)[:, place[rows]] for share, place in self.priors())):
            scales, density = self.prior_of(component)
            for cls in np.unique(classes[own > 0.0]):
                local = np.flatnonzero((classes == cls) & (own > 0.0))
                members, weight = rows[local], own[local]
                shift, omega = self._law(component, members)
                terms = _components(density[cls], scales[members], np.asarray(self.log_variance_grid), omega, shift)
                means = shift[:, None] * terms.conditional_variance
                variance[local] += weight * np.sum(terms.responsibility * (terms.conditional_variance + (means - center[local, None]) ** 2), axis=1)
                positive[local] += weight * np.sum(terms.responsibility * ndtr(shift[:, None] * np.sqrt(terms.conditional_variance)), axis=1)
        return variance, positive

    def tile(self, start: int, stop: int) -> F64Array:
        """Rows start..stop-1 of every draw: per place, component present among its draws and class present in its rows,
        the kernel rows' responsibilities and conditional variances, then each (row, draw)'s node and normal from its
        own counter."""
        from sv_pgs.mean_field import sample_nodes
        from sv_pgs.tilted_laws import _components

        rows = np.arange(int(start), int(stop), dtype=np.int64)
        count = int(self.draw_count)
        out = np.empty((rows.shape[0], count))
        if not rows.size or not count:
            return out
        ids = rows.astype(np.uint64)
        grid = np.asarray(self.log_variance_grid, dtype=np.float64)
        classes = np.asarray(self.class_index)[rows]
        chosen = self.priors_of_draws()
        parts = [
            (own, np.flatnonzero(where == index), components)
            for number, (_share, place) in enumerate(self.priors()) if (own := np.flatnonzero(chosen == number)).size
            for places, where in (np.unique(place[rows], return_inverse=True),)
            for index, components in enumerate(self.components_of_draws(places)[:, own])
        ]
        for own, here, components in parts:
            for component in np.unique(components):
                draws = own[components == component]
                scales, density = self.prior_of(component)
                node_uniform, normal = _uniforms(ids[here], draws.astype(np.uint64), MEMBER_STREAM, self.key)
                ndtri(normal, out=normal)
                shift, omega = self._law(component, rows[here])
                for class_position in np.unique(classes[here]):
                    members = np.flatnonzero(classes[here] == class_position)
                    terms = _components(
                        density[class_position], scales[rows[here[members]]], grid, omega[members], shift[members]
                    )
                    nodes = np.empty((members.shape[0], draws.shape[0]), dtype=np.int64)
                    sample_nodes(np.ascontiguousarray(terms.responsibility), np.ascontiguousarray(node_uniform[members]), nodes)
                    conditional = np.take_along_axis(terms.conditional_variance, nodes, axis=1)
                    out[np.ix_(here[members], draws)] = shift[members][:, None] * conditional + np.sqrt(conditional) * normal[members]
        return out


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
        return -np.log1p(-_uniforms(ids, np.arange(self.draw_count, dtype=np.uint64), WEIGHT_STREAM, self.key)[0])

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
