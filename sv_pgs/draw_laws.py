"""The law a scoring model's K posterior draws come from, read a tile of rows at a time.

A model's draws would be its largest array as a rows x K matrix, and the scorer needs one block's rows at a time. So they
are held as the law itself (``ProductMixtureDraws``): prod_b sum_c w_cb prod_{j in b} q_cj over the genome's places b, q_cj the
prior's scale mixture tilted by the pseudo-likelihood (omega_cj, h_cj), and a tile's draws are generated when asked. Draw k takes
a component for each place from its weights, then every member's lattice node by its responsibilities and N(h c_node, c_node),
c_node the node's conditional variance.

Every uniform comes from Philox4x32-10 (Salmon, Moraes, Dror and Shaw 2011), a fixed function of the model's seed and the
counter (row, draw, stream), so draw k of row j is the same number whatever tile, device or thread count produced it. A
place's counter is (b mod 2^32, b div 2^32, k, COMPONENT_STREAM), a member's (j mod 2^32, j div 2^32, k, MEMBER_STREAM), two words of output
for the node and two for the normal by its inverse CDF."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.compiled import compiled

_FLOAT64_BYTES = np.dtype(np.float64).itemsize

# Philox4x32-10 (Salmon et al. 2011, Random123's philox.h): the round multipliers, the Weyl key increments and the
# round count; outputs are 32-bit words.
_PHILOX_MULTIPLIERS = (0xD2511F53, 0xCD9E8D57)
_PHILOX_WEYL = (0x9E3779B9, 0xBB67AE85)
_PHILOX_ROUNDS = 10
_WORD_BITS = 32
_WORD_MASK = np.uint64(0xFFFFFFFF)
# A 53-bit uniform from two 32-bit words (genrand_res53, Matsumoto and Nishimura's MT19937 reference): the top 27 bits
# of the first word and the top 26 of the second, (a 2^26 + b) / 2^53, the full float64 mantissa.
_HIGH_SHIFT = 5
_LOW_SHIFT = 6
_LOW_BITS = 26
_MANTISSA_BITS = 53
_OPEN_UNIFORM_UPPER = float(np.nextafter(1.0, 0.0))

MEMBER_STREAM = 0
COMPONENT_STREAM = 1
WEIGHT_STREAM = 2
LEVEL_STREAM = 3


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
    components each have their own sites), ``level`` the log of what multiplies every prior variance in it, ``weights`` w_cb (components x
    places) and each member's ``place`` b; ``key`` the Philox key and ``draw_count`` K. Row j of the law is member j. The components of a level
    have one weight together, the same at every place, and a draw has one level everywhere."""

    class_index: I64Array
    log_scale: F64Array
    log_density: F64Array
    log_variance_grid: F64Array
    shift: F64Array
    omega: F64Array
    level: F64Array
    weights: F64Array
    place: I64Array
    key: tuple[int, int]
    draw_count: int
    # Each row's member number for its counters (None: row j is member j), so a subset of the rows draws the very
    # numbers the whole law draws for them (``subset``).
    row_ids: I64Array | None = None

    def __post_init__(self) -> None:
        members = int(np.asarray(self.class_index).shape[0])
        weights = np.asarray(self.weights, dtype=np.float64)
        if weights.ndim != 2 or weights.shape[0] == 0:
            raise ValueError("the weights must be components x places, with a component.")
        components, places = weights.shape
        if np.shape(self.log_scale) != (members,) or np.shape(self.place) != (members,):
            raise ValueError("log_scale and place need one entry per member.")
        if members and not 0 <= int(np.min(self.place)) <= int(np.max(self.place)) < places:
            raise ValueError("every member's place must be one the weights have.")
        if np.shape(self.shift) != (components, members) or np.shape(self.omega) != (components, members):
            raise ValueError("shift and omega must be components x members.")
        if np.shape(self.level) != (components,) or not np.all(np.isfinite(self.level)):
            raise ValueError("level needs one finite entry per component.")
        if np.any(weights < 0.0) or not np.allclose(weights.sum(axis=0), 1.0, rtol=components * np.finfo(np.float64).eps, atol=0.0):
            raise ValueError("each place's component weights must be a probability vector.")
        shares = self._level_weights(weights)
        if np.any(np.abs(shares - shares[:, :1]) > components * np.finfo(np.float64).eps):
            raise ValueError("a level must have the same weight at every place.")
        density = np.asarray(self.log_density)
        if density.ndim != 2 or density.shape[1] != np.shape(self.log_variance_grid)[0] or int(np.max(self.class_index, initial=-1)) >= density.shape[0]:
            raise ValueError("log_density must be classes x nodes on log_variance_grid, with a row for every member's class.")
        if not (np.all(np.isfinite(self.shift)) and np.all(np.isfinite(self.omega)) and np.all(np.asarray(self.omega) >= 0.0)):
            raise ValueError("component shifts must be finite and precisions non-negative.")
        if int(self.draw_count) < 0:
            raise ValueError("draw_count must be non-negative.")

    @property
    def shape(self) -> tuple[int, int]:
        return (int(np.asarray(self.class_index).shape[0]), int(self.draw_count))

    def components_of_draws(self, places: I64Array) -> I64Array:
        """c_bk for each of ``places`` and each draw k (places x draws): the draw's level, and at every place a component of that level by the
        weights there, each by inverse CDF of a uniform of its own counter."""
        draws, weights = np.arange(int(self.draw_count), dtype=np.uint64), np.asarray(self.weights, dtype=np.float64)
        level = _drawn(self._level_weights(weights)[:, :1], _uniforms(np.zeros(1, dtype=np.uint64), draws, LEVEL_STREAM, self.key)[0])[0]
        uniform, components = _uniforms(np.asarray(places, dtype=np.uint64), draws, COMPONENT_STREAM, self.key)[0], np.empty((len(places), draws.size), dtype=np.int64)
        for one in np.unique(level):
            own, here = np.flatnonzero(self.level == np.unique(self.level)[one]), level == one
            components[:, here] = own[_drawn(weights[np.ix_(own, places)], uniform[:, here])]
        return components

    def _level_weights(self, weights: F64Array) -> F64Array:
        """Each level's weight at each place (levels, by size, x places)."""
        return np.stack([weights[self.level == value].sum(axis=0) for value in np.unique(self.level)])

    def tile_row_bytes(self) -> int:
        """A tile row's working bytes: the kernel rows' node-wide intermediates (``scale_mixture_ep._ROW_INTERMEDIATES``
        over the lattice) and the draw-wide ones (``_DRAW_INTERMEDIATES`` over K)."""
        from sv_pgs.scale_mixture_ep import _ROW_INTERMEDIATES

        grid = int(np.shape(self.log_variance_grid)[0])
        return _FLOAT64_BYTES * (_ROW_INTERMEDIATES * grid + len(_DRAW_INTERMEDIATES) * int(self.draw_count))

    def marginal_summary(self, start: int, stop: int, center: F64Array) -> tuple[F64Array, F64Array, F64Array]:
        """E[(beta - center)^2], P(beta > 0) and P(beta < 0) of the law itself, over every component and node."""
        from scipy.special import ndtr
        from sv_pgs.scale_mixture_ep import _components

        rows = np.arange(start, stop, dtype=np.int64)
        center = np.asarray(center, dtype=np.float64)
        if center.shape != rows.shape:
            raise ValueError("center must have one value per requested row")
        variance, positive, negative = np.zeros(rows.size), np.zeros(rows.size), np.zeros(rows.size)
        classes = np.asarray(self.class_index)[rows]
        weights = np.asarray(self.weights)[:, np.asarray(self.place)[rows]]
        for component, own in enumerate(weights):
            for cls in np.unique(classes[own > 0.0]):
                local = np.flatnonzero((classes == cls) & (own > 0.0))
                members, weight = rows[local], own[local]
                shift = np.asarray(self.shift)[component, members]
                terms = _components(np.asarray(self.log_density)[cls], np.asarray(self.log_scale)[members] + self.level[component],
                                    np.asarray(self.log_variance_grid), np.asarray(self.omega)[component, members], shift)
                conditional = terms.conditional_variance
                means = shift[:, None] * conditional
                variance[local] += weight * np.sum(terms.responsibility * (conditional + (means - center[local, None]) ** 2), axis=1)
                probability = np.where(conditional > 0, ndtr(shift[:, None] * np.sqrt(conditional)), 0.0)
                positive[local] += weight * np.sum(terms.responsibility * probability, axis=1)
                probability_negative = np.where(conditional > 0, ndtr(-shift[:, None] * np.sqrt(conditional)), 0.0)
                negative[local] += weight * np.sum(terms.responsibility * probability_negative, axis=1)
        return variance, positive, negative

    def tile(self, start: int, stop: int) -> F64Array:
        """Rows start..stop-1 of every draw: per place, component present among its draws and class present in its rows,
        the kernel rows' responsibilities and conditional variances, then each (row, draw)'s node and normal from its
        own counter."""
        from sv_pgs.mean_field import sample_nodes
        from sv_pgs.scale_mixture_ep import _components

        rows = np.arange(int(start), int(stop), dtype=np.int64)
        count = int(self.draw_count)
        out = np.empty((rows.shape[0], count))
        if not rows.size or not count:
            return out
        ids = (rows if self.row_ids is None else np.asarray(self.row_ids, dtype=np.int64)[rows]).astype(np.uint64)
        grid = np.asarray(self.log_variance_grid, dtype=np.float64)
        classes = np.asarray(self.class_index)[rows]
        places, where = np.unique(np.asarray(self.place)[rows], return_inverse=True)
        for index, components in enumerate(self.components_of_draws(places)):
            here = np.flatnonzero(where == index)
            for component in np.unique(components):
                draws = np.flatnonzero(components == component)
                node_uniform, normal = _uniforms(ids[here], draws.astype(np.uint64), MEMBER_STREAM, self.key)
                ndtri(normal, out=normal)
                omega = np.asarray(self.omega)[component, rows[here]]
                shift = np.asarray(self.shift)[component, rows[here]]
                for class_position in np.unique(classes[here]):
                    members = np.flatnonzero(classes[here] == class_position)
                    terms = _components(
                        np.asarray(self.log_density)[class_position], np.asarray(self.log_scale)[rows[here[members]]] + self.level[component], grid, omega[members], shift[members]
                    )
                    nodes = np.empty((members.shape[0], draws.shape[0]), dtype=np.int64)
                    sample_nodes(np.ascontiguousarray(terms.responsibility), np.ascontiguousarray(node_uniform[members]), nodes)
                    conditional = np.take_along_axis(terms.conditional_variance, nodes, axis=1)
                    out[np.ix_(here[members], draws)] = shift[members][:, None] * conditional + np.sqrt(conditional) * normal[members]
        return out

    def random_weights(self, start: int, stop: int) -> F64Array:
        """A weight for each of the rows start..stop-1 in every draw, exponential with mean 1 and independent of the effects: a Bayesian
        bootstrap over the rows (Rubin 1981)."""
        rows = np.arange(int(start), int(stop), dtype=np.int64)
        ids = (rows if self.row_ids is None else np.asarray(self.row_ids, dtype=np.int64)[rows]).astype(np.uint64)
        return -np.log1p(-_uniforms(ids, np.arange(int(self.draw_count), dtype=np.uint64), WEIGHT_STREAM, self.key)[0])

    def arrays(self) -> dict[str, np.ndarray]:
        """The law's parameters, by name (``artifact``)."""
        return {
            "class_index": np.asarray(self.class_index, dtype=np.int64), "log_scale": np.asarray(self.log_scale, dtype=np.float64),
            "omega": np.asarray(self.omega, dtype=np.float64), "log_density": np.asarray(self.log_density, dtype=np.float64),
            "log_variance_grid": np.asarray(self.log_variance_grid, dtype=np.float64), "shift": np.asarray(self.shift, dtype=np.float64),
            "level": np.asarray(self.level, dtype=np.float64), "weights": np.asarray(self.weights, dtype=np.float64), "place": np.asarray(self.place, dtype=np.int64),
            "key": np.asarray(self.key, dtype=np.uint64), "draw_count": np.asarray(int(self.draw_count), dtype=np.int64),
            "row_ids": np.arange(self.shape[0], dtype=np.int64) if self.row_ids is None else np.asarray(self.row_ids, dtype=np.int64),
        }

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> "ProductMixtureDraws":
        """The law whose ``arrays`` these are."""
        first, second = arrays["key"]
        return cls(**(dict(arrays) | {"key": (int(first), int(second)), "draw_count": int(arrays["draw_count"])}))

    def subset(self, rows: np.ndarray) -> "ProductMixtureDraws":
        """The law of ``rows`` (indices or a mask), drawing for each the numbers the whole law draws for it."""
        selected = np.arange(self.shape[0], dtype=np.int64)[rows]
        ids = selected if self.row_ids is None else np.asarray(self.row_ids, dtype=np.int64)[selected]
        return ProductMixtureDraws(
            class_index=np.asarray(self.class_index)[selected], log_scale=np.asarray(self.log_scale)[selected],
            omega=np.asarray(self.omega)[:, selected], log_density=self.log_density, log_variance_grid=self.log_variance_grid,
            shift=np.asarray(self.shift)[:, selected], level=self.level, weights=self.weights, place=np.asarray(self.place)[selected], key=self.key, draw_count=self.draw_count, row_ids=ids,
        )


def _drawn(weights: F64Array, uniform: F64Array) -> I64Array:
    """Categories by inverse CDF: ``weights`` are categories x rows, of any sum, and ``uniform`` rows x draws."""
    cumulative = np.cumsum(weights, axis=0)
    return np.stack([
        np.minimum(np.searchsorted(own, values * own[-1], side="right"), np.flatnonzero(share)[-1]) for own, share, values in zip(cumulative.T, weights.T, uniform)
    ]).astype(np.int64)


def tile_rows(law: ProductMixtureDraws, working_bytes: int) -> int:
    """Rows per tile whose draws and working intermediates fit ``working_bytes`` (at least one)."""
    per_row = law.tile_row_bytes() + _FLOAT64_BYTES * law.shape[1]
    return max(1, int(working_bytes) // max(per_row, 1))
