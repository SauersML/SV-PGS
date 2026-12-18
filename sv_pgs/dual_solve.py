"""Every model's Gaussian likelihood, and the ridge solve in dual form: every model and fold rides one pass.

A model is a trait on a sample mask. It has likelihood weights w (n,), zero off the mask (1/sigma^2
for a quantitative trait; the logistic curvature or a bound's site precision, positive because
the logistic likelihood is log-concave, for a binary one), Gaussian site variances D = 1/Pi (p,)
>= 0, and the covariates C profiled out in its own weighted metric:

    H  = W^1/2 C (C'WC)^+ C' W^1/2,   Xt = (I - H) W^1/2 X,
    A  = Xt'Xt + diag(1/D)            (the posterior precision)
    S  = I + Xt D Xt'                 (n x n, every eigenvalue >= 1)

The mean is mu = m + D Xt' z with S z = b, b = (I - H) W^1/2 (y~ - X m), by the push-through
identity A^-1 Xt' = D Xt' S^-1. For any iterate with residual r = b - S z_hat,

    ||mu_hat - mu||_A^2 = r'(I - S^-1) r <= ||r||^2

(e = -D Xt' S^-1 r and Xt (D A D) Xt' = G S with G = S - I), so a column's exact residual norm is
its certificate against the target ||e||_A^2 <= p_eff / K. Rows outside the training metric
(held-out folds, target people) satisfy ||X_out e||^2 <= lambda_max(X_out D X_out') ||r||^2 / 4.
H is the projector onto the column space of W^1/2 C, which can lose rank on a model's rows while C
has full rank on the cohort (`covariate_whitener`).

One pass reads each tile once and serves every column of every model:

    T = W^1/2 (I - H) V;  per tile: U = X_b' T;  U *= D_b[:, model];  Y += X_b U;  S V = V + (I - H) W^1/2 Y.

Nothing is p x columns except per-tile products. A binary model is a per-column weight, and a
fold is a mask, so neither needs a Gram or a factor.

Tiles are code_products.CodeBlockTile: a read prepares its sample operand once, to float64's rounding.
"""

from __future__ import annotations

import contextlib
import copy
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Protocol, Sequence

import numpy as np

from sv_pgs import host_kernels
from sv_pgs._typing import F64Array
from sv_pgs.column_space import column_space
from sv_pgs.memory_broker import HOST, current_broker, to_host
from sv_pgs.shared_codes import HeldRecords
from sv_pgs.shared_covariates import Adjusted

_SAMPLE_ARRAYS = ("training", "targets", "sample weights")
"""``DualGaussian``'s samples x models arrays for its lifetime."""


class DualTile(Protocol):
    """One LD block's standardized genotype columns X_b (n x p_b): code_products.CodeBlockTile's interface.

    `sample_operand(left, relative_error)` prepares a read's sample-side operand once for every
    block (relative_error > 0); `rmatmat` takes that operand or a plain array (exact);
    `accumulate_matmat(right, image, relative_error)` adds X_b R~ into the read's image; `matmat` is
    exact. The error budget is normwise per column: ||L~_k - L_k||_2 <= relative_error ||L_k||_2.
    """

    @property
    def means(self) -> Any:
        """The mean of each record's codes, below 0 where the allele it counts is the rarer one: (p_b,)."""
        ...

    def sample_operand(self, left: Any, relative_error: float) -> Any:
        ...

    def rmatmat(self, left: Any) -> Any:
        """X_b' left for left (n, K) or its prepared operand: (p_b, K)."""
        ...

    def matmat(self, right: Any) -> Any:
        """X_b right for right (p_b, K): (n, K), exact."""
        ...

    def accumulate_matmat(self, right: Any, image: Any, relative_error: float) -> None:
        """image += X_b R~ with ||R~_k - right_k||_2 <= relative_error ||right_k||_2."""
        ...

    def weighted_column_squares(self, weights: Any) -> Any:
        """(X_b * X_b)' weights for weights (n, M): (p_b, M)."""
        ...

    def weighted_row_squares(self, weights: Any) -> Any:
        """(X_b * X_b) weights for weights (p_b,): (n,)."""
        ...

    def columns(self, local: Any) -> Any:
        """X_b[:, local] as dense float64: (n, len(local))."""
        ...

    def part(self, start: int, stop: int) -> DualTile:
        """The tile of its columns ``start`` to ``stop``."""
        ...


@dataclass(frozen=True)
class BlockWork:
    """What one kind of work does in a read of the genotypes, for the requests of one fit or of several.

    ``block(start, stop, tile, shared, rows, *images)`` runs for every block: ``shared`` are the arrays that every block uses, in which it
    may keep what it prepares once, ``rows`` the block's rows of variant-side arrays, and ``images`` arrays of n rows and these numbers of
    columns, zero at first, into which it adds. A source over several devices runs its blocks on all of them at once, each with
    its own copies and images, and sums the images in a fixed order; what is no such sum a block writes into arrays on the host. Work
    ``in_order`` has no images, and there each block, on its own device, waits for the one before.

    ``answers(*images)`` are the requests' answers, in their order, once every block has run. Work without a ``block`` needs none read for it.

    ``looks_at(number)`` says which of that block's columns it looks at, None for all: the others needn't come from the disk before they are asked for."""

    answers: Callable[..., Sequence[Any]]
    block: Callable[..., None] | None = None
    shared: Mapping[str, Any] = field(default_factory=dict)
    rows: Mapping[Any, Any] = field(default_factory=dict)
    images: tuple[int, ...] = ()
    in_order: bool = False
    looks_at: Callable[[int], np.ndarray | None] = lambda _number: None


def looking(readers: Sequence[Callable[[int], np.ndarray | None]]) -> Callable[[int], np.ndarray | None]:
    """What ``readers``, each a ``BlockWork.looks_at``, look at in a block together."""

    def looks_at(number: int) -> np.ndarray | None:
        found = [reader(number) for reader in readers]
        return None if not found or any(columns is None for columns in found) else np.concatenate(found)

    return looks_at


Work = Callable[[Any, list[Any]], BlockWork]
"""work(source, requests): what answers each of ``requests`` as it is answered alone, to the bit on the host and elsewhere but for rounding."""


class DualTileSource(Protocol):
    """The genotypes in blocks. An implementation derives from this class for ``read`` and ``together``."""

    array_module: Any
    sample_count: int
    variant_count: int
    block_bounds: list[tuple[int, int]]
    alone: bool = True
    """Whether no other fit was beside this one when it began (``side_by_side``): then what it finds no room for has none here."""

    def kept(self) -> dict[Any, Any]:
        """What its readers keep for as long as it lives, whichever fit they read for."""
        return vars(self).setdefault("_kept", {})

    def held_records(self) -> HeldRecords:
        """The genotypes behind the blocks, for work that has a place of its own for them on the cards."""
        ...

    def apart(self) -> contextlib.AbstractContextManager[None]:
        """Within it a fit may work for long between two reads, and fits beside it don't wait for it (``side_by_side``). Here nobody waits."""
        return contextlib.nullcontext()

    def in_step(self) -> contextlib.AbstractContextManager[None]:
        """The opposite within ``apart``: it reads again and again, with little between, so the others do wait for it."""
        return contextlib.nullcontext()

    def elsewhere(self, function: Callable[..., Any], *arguments: Any) -> Any:
        """``function(*arguments)``, a fit's long work by itself, which uses this source only through what the ``arguments`` do when it calls
        them. Beside others it has a process of its own (``side_by_side``). Here it runs as any call does."""
        return function(*arguments)

    def turn(self, nbytes: int = 0, on_card: bool = False) -> contextlib.AbstractContextManager[Any]:
        """Within it a fit does, ``apart``, what takes more memory than several can have at once: of fits side by side one at a time or, where
        it says how many ``nbytes`` of the host's that are, as many as have room there. ``on_card`` there are as many turns as ``side_by_side`` was told,
        also within one on the host. Here it is alone, and MemoryError says that it has none."""
        broker = current_broker()
        return contextlib.nullcontext() if broker is None or not nbytes else broker.reserve(HOST, nbytes, "what a fit holds in its turn")

    def blocks(self) -> Iterator[tuple[int, int, DualTile]]:
        """(start, stop, tile) for every block, in variant order, covering 0..p-1."""
        ...

    def read(self, works: Sequence[BlockWork]) -> list[Any]:
        """All of ``works`` in one read, each block's one after the other: each one's images, or the exception that ended it alone."""
        return run_blocks(self.array_module, self.sample_count, works, self.blocks(), self.array_module.asarray)

    def together(self, work: Work, request: Any, last: bool = False) -> Any:
        """``work``'s answer to ``request``, which other fits' requests may share (``side_by_side``): here none does. ``last``: it gains so much from being shared that it waits until no fit
        beside asks for anything else. MemoryError where the process has taken more than the ledger has: not every array has a lease, and a fit is to end here and not in the kernel's hands."""
        if (broker := current_broker()) is not None:
            broker.make_room(HOST, 0, "the next read of the genotypes")
        outcome, = one_read(self, [(work, [request])])
        if isinstance(outcome, Exception):
            raise outcome
        return outcome[0]


def _tried(function: Callable[..., Any], *arguments: Any) -> Any:
    """``function(*arguments)``, or the exception it raised, which no longer holds the arrays it was raised over."""
    try:
        return function(*arguments)
    except Exception as error:
        traceback.clear_frames(error.__traceback__)
        return error.with_traceback(error.__traceback__.tb_next)


def run_blocks(
    array_module: Any, sample_count: int, works: Sequence[BlockWork], blocks: Iterator[tuple[int, int, Any]], placed: Callable[[Any], Any],
) -> list[Any]:
    """``DualTileSource.read`` of these ``blocks`` on one device, on which ``placed`` puts an array."""

    def begun(work: BlockWork) -> tuple[dict, list[Any]]:
        return {name: placed(values) for name, values in work.shared.items()}, [array_module.zeros((sample_count, columns)) for columns in work.images]

    def step(work: BlockWork, start: int, stop: int, tile: Any, shared: dict, images: list[Any]) -> None:
        work.block(start, stop, tile, shared, {name: placed(values[start:stop]) for name, values in work.rows.items()}, *images)

    states = [_tried(begun, work) for work in works]
    with contextlib.closing(blocks):
        for start, stop, tile in blocks:
            for number, work in enumerate(works):
                if not isinstance(states[number], Exception):
                    states[number] = _tried(step, work, start, stop, tile, *states[number]) or states[number]
            if all(isinstance(state, Exception) for state in states):
                break
    return [state if isinstance(state, Exception) else state[1] for state in states]


def one_read(source: DualTileSource, asked: Sequence[tuple[Work, list[Any]]]) -> list[Any]:
    """Every (work, requests) of ``asked`` in one read of the genotypes: its answers, or the exception that ended it alone."""
    works = [_tried(work, source, requests) for work, requests in asked]
    reading = [work for work in works if isinstance(work, BlockWork) and work.block is not None]
    images = iter(source.read(reading) if reading else ())

    def answers(work: Any) -> Any:
        own = work if isinstance(work, Exception) else next(images) if work.block is not None else ()
        return own if isinstance(own, Exception) else _tried(work.answers, *own)

    return [answers(work) for work in works]


def joined(array_module: Any, columns: Sequence[Any], axis: int = 1) -> Any:
    """What several fits ask for side by side as one array; one fit's own as it is."""
    return columns[0] if len(columns) == 1 else array_module.concatenate(columns, axis=axis)


def shares(columns: Any, wanted: Sequence[Any]) -> list[Any]:
    """Each of ``wanted``'s own of the ``columns`` made for them side by side."""
    ends = np.cumsum([values.shape[1] for values in wanted]).tolist()
    return [columns[:, end - values.shape[1] : end] for values, end in zip(wanted, ends, strict=True)]


def _checked_bounds(block_bounds: list[tuple[int, int]], variant_count: int) -> list[tuple[int, int]]:
    bounds = [(int(start), int(stop)) for start, stop in block_bounds]
    if not bounds or bounds[0][0] != 0 or bounds[-1][1] != variant_count or any(
        previous[1] != following[0] or following[1] <= following[0] for previous, following in zip(bounds, bounds[1:])
    ):
        raise ValueError("blocks must cover every variant once, in order.")
    return bounds


class StreamedDualSource(DualTileSource):
    """A streamed block source (store_block_source.StoreGenotypeBlockSource) as a DualTileSource.

    Its tiles are code_products.CodeBlockTile, which already has the DualTile interface; the blocks
    must be contiguous runs of the model's variant axis, in order.
    """

    def __init__(self, source: Any) -> None:
        self.source = source
        self.array_module = source.array_module
        self.sample_count = int(source.sample_count)
        indices = [np.asarray(block, dtype=np.int64) for block in source.block_variant_indices]
        if any(not np.array_equal(block, np.arange(block[0], block[-1] + 1)) for block in indices):
            raise ValueError("every block must be a contiguous run of variants.")
        self.variant_count = int(indices[-1][-1] + 1)
        self.block_bounds = _checked_bounds([(int(block[0]), int(block[-1]) + 1) for block in indices], self.variant_count)

    def blocks(self, works: Sequence[BlockWork] = ()) -> Iterator[tuple[int, int, DualTile]]:
        for block_index, tile in self.source.iter_tiles(looking([work.looks_at for work in works])):
            start, stop = self.block_bounds[block_index]
            yield start, stop, tile

    def read(self, works: Sequence[BlockWork]) -> list[Any]:
        return run_blocks(self.array_module, self.sample_count, works, self.blocks(works), self.array_module.asarray)

    def held_records(self) -> HeldRecords:
        return self.source.held_records()


def covariate_whitener(array_module: Any, weighted_covariates: Any) -> Any:
    """F (k x k) with F F' = (A'A)^+ on the numerical column space of A = W^1/2 C (n x k, ``column_space``), and zero columns for
    the directions a model's rows have lost. A F has orthonormal (or zero) columns, so H = A F F' A' is the projector onto A's
    column space and F F' A'y the minimum-norm coefficients. The SVD is R's, A = QR, so A's n x k left vectors are never formed."""
    rows, columns = weighted_covariates.shape
    _, singular, right = column_space(array_module.linalg.qr(weighted_covariates, mode="r"), rows, array_module)
    factor = array_module.zeros((columns, columns))
    factor[:, : singular.shape[0]] = right * (1.0 / singular)
    return factor


class DualModels:
    """Weights (n, M), site variances (p, M) and shared covariates (n, k) of every model.

    `covariate_factor` (M, k, k) holds each model's `covariate_whitener`: F_m F_m' = (C'W_m C)^+.
    """

    def __init__(self, weights: Any, variances: Any, covariates: Any, array_module: Any = np) -> None:
        self.array_module = array_module
        self.weights = array_module.asarray(weights, dtype=array_module.float64)
        self.variances = array_module.asarray(variances, dtype=array_module.float64)
        self.covariates = array_module.asarray(covariates, dtype=array_module.float64)
        if bool(array_module.any(self.variances < 0.0)):
            raise ValueError("site variances must be non-negative.")
        self.root_weights = array_module.sqrt(self.weights)
        self.covariate_factor = array_module.stack(
            [covariate_whitener(array_module, self.root_weights[:, model : model + 1] * self.covariates) for model in range(self.model_count)]
        )

    @classmethod
    def projectors(cls, weights: Any, variant_count: int, covariates: Any, array_module: Any = np) -> DualModels:
        """Every model without a site variance, for what only takes its covariates out. The zeros are one number."""
        return cls(weights, array_module.broadcast_to(array_module.zeros(()), (variant_count, weights.shape[1])), covariates, array_module)

    @property
    def model_count(self) -> int:
        return int(self.weights.shape[1])

    def covariate_solve(self, right: Any, column_models: Any) -> Any:
        """(C'W_m C)^+ r for each column r of `right` (k x columns), with m the column's model."""
        factor = self.covariate_factor[column_models]
        whitened = self.array_module.einsum("cab,ac->cb", factor, right)
        return self.array_module.einsum("cab,cb->ac", factor, whitened)

    def _complement(self, values: Any, column_models: Any, before: bool, after: bool) -> Any:
        """[W^1/2] (I - H) [W^1/2] v for every column, each factor where asked, in one new array.

        On the host the package's own threads form it. On a device neighbouring columns of one model go together: with A = W^1/2 C
        its weighted covariates, (I - H) w = w - A F F' A' w is two thin products and one pass over the columns, formed in place,
        so beside the result only the correction is held."""
        xp = self.array_module
        if xp is np:
            return host_kernels.complement(values, self.root_weights, column_models, self.covariates, self.covariate_factor, before, after)
        models = to_host(column_models)
        result = xp.empty_like(values, dtype=xp.float64)
        firsts = np.flatnonzero(np.diff(models, prepend=-1))
        for first, last in zip(firsts, np.append(firsts[1:], models.size)):
            model = int(models[first])
            root, factor = self.root_weights[:, model : model + 1], self.covariate_factor[model]
            covariates = root * self.covariates
            block = result[:, first:last]
            weighted = xp.multiply(root, values[:, first:last], out=block) if before else values[:, first:last]
            thin = factor @ (factor.T @ (covariates.T @ weighted))
            xp.subtract(weighted, covariates @ thin, out=block)
            if after:
                block *= root
        return result

    def complement(self, values: Any, column_models: Any) -> Any:
        """(I - H_m) v per column, with H_m the weighted covariate projector of the column's model."""
        return self._complement(values, column_models, False, False)

    def sample_to_design(self, values: Any, column_models: Any) -> Any:
        """The sample-side operand of X_b': Xt'v = X' [W^1/2 (I - H) v]."""
        return self._complement(values, column_models, False, True)

    def design_to_sample(self, image: Any, column_models: Any) -> Any:
        """Xt u = (I - H) W^1/2 [X u]."""
        return self._complement(image, column_models, True, False)


@dataclass
class PassCount:
    """Reads of the store, and the columns each carried. Several threads may note theirs."""

    records: list = field(default_factory=list)

    @property
    def passes(self) -> int:
        return len(self.records)

    def note(self, columns: int, label: str) -> None:
        self.records.append((label, columns))


def _operator_block(_start: int, _stop: int, tile: DualTile, shared: dict, rows: dict, image: Any) -> None:
    """One block of S V's read: X_b' L, scaled by D_b per column, back through X_b into the image. The sample operand is prepared
    once per device."""
    if "operand" not in shared:
        shared["operand"] = tile.sample_operand(shared["left"], np.finfo(np.float64).eps / 2)
    scaled = rows["variances"][:, shared["column_models"]] * tile.rmatmat(shared["operand"])
    image += tile.matmat(scaled if scaled.flags.c_contiguous else scaled.copy(order="C"))


def apply_operator(source: DualTileSource, models: DualModels, values: Any, column_models: Any, count: PassCount, label: str) -> Any:
    """S V for every column, one read over every device of the source."""
    image = source.together(_operator_images, (models.sample_to_design(values, column_models), column_models, models.variances))
    count.note(int(values.shape[1]), label)
    image = models.design_to_sample(image, column_models)
    image += values
    return image


def _operator_images(source: DualTileSource, wanted: list[tuple[Any, Any, Any]]) -> BlockWork:
    """X D_m X' L for each (L, its columns' models m, the models' D)."""
    xp = source.array_module
    lefts, column_models, variances = zip(*wanted)
    firsts = np.cumsum([0, *(values.shape[1] for values in variances[:-1])]).tolist()
    left = joined(xp, lefts)
    return BlockWork(
        block=_operator_block, images=(int(left.shape[1]),), rows={"variances": joined(xp, variances)},
        shared={"left": left, "column_models": joined(xp, [models + first for models, first in zip(column_models, firsts, strict=True)], axis=0)},
        answers=lambda image: shares(image, lefts),
    )


def mean_right_hand_side(models: DualModels, working_response: Any, prior_image: Any) -> Any:
    """b_m = (I - H_m) W_m^1/2 (y~_m - X m_m); prior_image is X m per model (n, M)."""
    model_columns = models.array_module.arange(models.model_count)
    return models.complement(models.root_weights * (working_response - prior_image), model_columns)


def _cross(array_module: Any, left: Any, right: Any) -> Any:
    """left' right for two blocks of sample-side columns, on the host by the package's own threads."""
    return host_kernels.cross(left, right) if array_module is np else left.T @ right


def _add_product(array_module: Any, left: Any, right: Any, out: Any, columns: Any) -> None:
    """out[:, columns] += left right for a block of sample-side columns, likewise."""
    if array_module is np:
        host_kernels.add_product(left, right, out, columns)
    else:
        out[:, columns] += left @ right


def _column_norms(array_module: Any, values: Any) -> Any:
    """Each column's 2-norm. ``linalg.norm`` holds a copy of the columns and their squares beside them, two of the arrays a solve counts."""
    return array_module.sqrt(array_module.einsum("ij,ij->j", values, values))


def _orthonormal_block(array_module: Any, values: Any) -> Any:
    """An orthonormal basis of a model's columns (SVQB: Stathopoulos and Wu 2002), dropping directions below float64
    resolution. The columns are scaled to unit norm first: a block's columns are solved to different bounds, and one
    whose residual is the square root of that resolution below the largest is still a direction of its own."""
    gram = _cross(array_module, values, values)
    norms = array_module.sqrt(array_module.diag(gram))
    scale = array_module.where(norms > 0.0, 1.0 / array_module.where(norms > 0.0, norms, 1.0), 0.0)
    eigenvalues, eigenvectors = array_module.linalg.eigh(0.5 * scale[:, None] * (gram + gram.T) * scale)
    resolvable = eigenvalues > eigenvalues[-1:] * values.shape[0] * np.finfo(np.float64).eps
    if not bool(array_module.any(resolvable)):
        return values[:, :0]
    whitener = scale[:, None] * eigenvectors[:, resolvable] / array_module.sqrt(eigenvalues[resolvable])
    basis = array_module.zeros((values.shape[0], whitener.shape[1]))
    _add_product(array_module, values, whitener, basis, slice(None))
    return basis


def column_squares(source: DualTileSource, models: DualModels, count: PassCount, regressions: F64Array | None = None) -> Any:
    """||xt_k||^2 for every variant and model, one read: x_k'W x_k - ||b_k||^2, b_k = F'(C'W x_k), F F' = (C'WC)^+; the b_k go into
    the host's ``regressions`` (variants, models, covariates) where it is given. A variant that the covariates span on a model's
    rows, as one that nobody there carries, has none: where the two terms differ by no more than their rounding, it is 0."""
    squares = source.together(_column_squares, (models, regressions))
    count.note(models.model_count * (1 + int(models.covariates.shape[1])), "column-squares")
    return squares


def whitened_regressions(array_module: Any, tile: DualTile, weighted_covariates: Any, factors: Sequence[Any]) -> list[Any]:
    """Each model's b_k = F'(C'W x_k) of a block's variants (variants, its covariates), from the models' W C side by side and their F."""
    crosses = shares(tile.rmatmat(weighted_covariates), factors)
    return [array_module.ascontiguousarray(own) @ factor for own, factor in zip(crosses, factors, strict=True)]


def _column_squares(source: DualTileSource, wanted: list[tuple[DualModels, F64Array | None]]) -> BlockWork:
    xp = source.array_module
    own_weights = [models.weights for models, _regressions in wanted]
    weights, factors = joined(xp, own_weights), [factor for models, _regressions in wanted for factor in models.covariate_factor]
    weighted_covariates = joined(xp, [models.weights[:, model : model + 1] * models.covariates for models, _regressions in wanted for model in range(models.model_count)])
    squares = np.empty((source.variant_count, int(weights.shape[1])))
    rounding = [(source.sample_count + int(factor.shape[1])) * np.finfo(np.float64).eps for factor in factors]

    def block(start: int, stop: int, tile: DualTile, shared: dict, _rows: dict) -> None:
        whitened = whitened_regressions(xp, tile, shared["weighted_covariates"], [shared["factor", model] for model in range(len(factors))])
        lengths = tile.weighted_column_squares(shared["weights"])
        for model, own in enumerate(whitened):
            whole = lengths[:, model]
            left = whole - xp.sum(own * own, axis=1)
            squares[start:stop, model] = to_host(xp.where(left > rounding[model] * whole, left, 0.0))
        following = iter(whitened)
        for models, regressions in wanted:
            for model, own in zip(range(models.model_count), following):
                if regressions is not None:
                    regressions[start:stop, model] = to_host(own)

    shared = {"weights": weights, "weighted_covariates": weighted_covariates, **{("factor", model): factor for model, factor in enumerate(factors)}}
    return BlockWork(block=block, shared=shared, answers=lambda: shares(xp.asarray(squares), own_weights))


def certified_block_cg(
    source: DualTileSource, models: DualModels, right_hand_side: Any, column_models: Any, residual_bound: Any, count: PassCount, label: str,
) -> tuple[Any, Any]:
    """(z, ||b - S z|| per column) for S_m z = b in every column; each model's columns share one block Krylov space.

    A column is done when its exact residual meets ||b - S z|| <= residual_bound. float64 cannot resolve a residual below the
    rounding of forming it, eps (||b|| + (n + p) lambda ||z||) with lambda the largest Ritz value seen, so a bound below that is
    raised to it at each restart, and a column whose exact residual did not fall across a restart stops at that residual. That
    progress bounds the restarts. Each iteration rounds that much off again, so a cycle also ends once n iterations in a row
    brought no new lowest residual and every column's is within its bound plus the sum over the iterations: what is left can be
    rounding alone, and with a site far above the others in S it stays for good. Above that a cycle goes on: on a widely spread
    spectrum the residual can rise for more than n iterations before it falls. A residual that is not finite raises: NaN is below
    no bound and above none, so it would pass as certified.
    """
    array_module = source.array_module
    host_models = to_host(column_models)
    solution = array_module.zeros_like(right_hand_side)
    requested = array_module.array(residual_bound, dtype=array_module.float64)
    right_norms = _column_norms(array_module, right_hand_side)
    operator_scale, iterations, previous_norms = 1.0, 0, None

    def rounding() -> Any:
        """What forming b - S z rounds off in each column."""
        size = source.sample_count + source.variant_count
        return np.finfo(np.float64).eps * (right_norms + size * operator_scale * _column_norms(array_module, solution))

    while True:
        if previous_norms is None:
            residual = right_hand_side.copy()
        else:
            residual = apply_operator(source, models, solution, column_models, count, f"{label}:exact")
            array_module.subtract(right_hand_side, residual, out=residual)
        norms = _column_norms(array_module, residual)
        if not bool(array_module.all(array_module.isfinite(norms))):
            raise FloatingPointError("an exact residual is not finite: the right-hand side or the operator holds NaN or inf.")
        bound = array_module.maximum(requested, rounding())
        open_mask = to_host(norms > bound)
        if previous_norms is not None:
            open_mask = open_mask & ~to_host(norms >= previous_norms)
        if not open_mask.any():
            return solution, norms
        requested = array_module.where(array_module.asarray(open_mask), requested, array_module.maximum(requested, norms))
        bound = array_module.maximum(bound, requested)
        previous_norms = norms
        open_columns = array_module.asarray(np.flatnonzero(open_mask))
        directions: dict[int, tuple[np.ndarray, Any]] = {}
        for model in np.unique(host_models[open_mask]):
            columns = np.flatnonzero((host_models == model) & open_mask)
            block = _orthonormal_block(array_module, residual[:, columns])
            if block.shape[1]:
                directions[int(model)] = (columns, block)
        cycle_iterations, lowest, lowest_at = 0, float(array_module.max(norms[open_columns] / bound[open_columns])), 0
        gathered, residual_norms = bound.copy(), norms.copy()
        while directions:
            order = sorted(directions)
            columns_of, widths = [directions[model][0] for model in order], [int(directions[model][1].shape[1]) for model in order]
            block_models = array_module.asarray(np.repeat(order, widths))
            stacked = array_module.concatenate([directions.pop(model)[1] for model in order], axis=1)
            image = apply_operator(source, models, stacked, block_models, count, f"{label}:{iterations}")
            iterations += 1
            cycle_iterations += 1
            gathered += rounding()
            # Each model's part in one piece, as the compiled products read it; with one model no copy.
            blocks, images = (
                [array_module.ascontiguousarray(part) for part in array_module.split(values, np.cumsum(widths)[:-1].tolist(), axis=1)]
                for values in (stacked, image)
            )
            del stacked, image
            for model, columns, block, applied in zip(order, columns_of, blocks, images):
                curvature = _cross(array_module, block, applied)
                curvature = 0.5 * (curvature + curvature.T)
                operator_scale = max(operator_scale, float(array_module.linalg.eigvalsh(curvature)[-1]))
                live = columns[to_host(residual_norms[array_module.asarray(columns)] > bound[array_module.asarray(columns)])]
                if live.size == 0:
                    continue
                step = array_module.linalg.solve(curvature, _cross(array_module, block, array_module.take(residual, live, axis=1)))
                _add_product(array_module, block, step, solution, live)
                _add_product(array_module, applied, -step, residual, live)
                live_device = array_module.asarray(live)
                candidate = array_module.take(residual, live, axis=1)
                residual_norms[live_device] = _column_norms(array_module, candidate)
                still = live[to_host(residual_norms[live_device] > bound[live_device])]
                if still.size == 0:
                    continue
                if still.size < live.size:
                    candidate = array_module.take(residual, still, axis=1)
                conjugation = -array_module.linalg.solve(curvature, _cross(array_module, applied, candidate))
                _add_product(array_module, block, conjugation, candidate, slice(None))
                orthonormal = _orthonormal_block(array_module, candidate)
                if orthonormal.shape[1]:
                    directions[model] = (still, orthonormal)
            blocks = images = block = applied = candidate = orthonormal = None  # the next read needs their memory
            worst = float(array_module.max(residual_norms[open_columns] / bound[open_columns]))
            if worst < lowest:
                lowest, lowest_at = worst, cycle_iterations
            elif cycle_iterations - lowest_at >= source.sample_count and bool(array_module.all(residual_norms[open_columns] <= gathered[open_columns])):
                break


def likelihood_bytes(sample_count: int, variant_count: int) -> int:
    """What ``DualGaussian`` keeps for one model on the host."""
    return np.dtype(np.float64).itemsize * (len(_SAMPLE_ARRAYS) * sample_count + variant_count)


class DualGaussian:
    """Every model's Gaussian likelihood on the store: its rows, targets, weights and covariates, and the squares of its columns.

    A model is a quantitative trait on a training set: `training` (n, M) is 1 on its training rows, `targets` is
    (n, M) (a target off its model's rows is never read, so it may be missing: NaN, as in cohort.Cohort.targets), and
    the covariates are profiled out in its metric W = training / sigma^2. They are (n, k), or a model's own among those of others that
    are fitted beside it (``shared_covariates.Adjusted``).

    ``sample_weights`` (n, M), zero off the training rows, are the likelihood's weights per unit noise, so that
    W = sample_weights / sigma^2: the training mask itself (the default) for a quantitative model, and a binary model's
    site weights omega with its working response z = b / omega as its targets and sigma^2 = 1
    (``binary_likelihood``), moved by ``reweight``.
    """

    def __init__(self, *, source: DualTileSource, training: Any, targets: Any, covariates: Any, sample_weights: Any = None) -> None:
        array_module = source.array_module
        self.adjusted = covariates if isinstance(covariates, Adjusted) else Adjusted.alone(covariates)
        broker = current_broker()
        if broker is not None and array_module is np:
            # Its own host arrays for its lifetime, charged to the shared ledger before they are formed (on a device the
            # ledger's allocator meters them): over the samples (``_SAMPLE_ARRAYS``), and the column squares.
            sample_count, model_count = np.shape(training)
            broker.reserve(HOST, model_count * likelihood_bytes(sample_count, source.variant_count), "the likelihood's arrays").release_with(self)
        self.source = source
        self.array_module = array_module
        self.training = array_module.asarray(training, dtype=array_module.float64)
        targets = array_module.asarray(targets, dtype=array_module.float64)
        if not bool(array_module.all(array_module.isfinite(targets) | (self.training == 0.0))):
            raise ValueError("every target on a model's training rows must be finite.")
        # Zero weight times a missing target is NaN, not zero: the rows off the mask take target 0.
        self.targets = array_module.where(self.training == 0.0, 0.0, targets)
        self.covariates = array_module.asarray(self.adjusted.own, dtype=array_module.float64)
        self.model_count = int(self.training.shape[1])
        self.training_counts = to_host(self.training.sum(axis=0))
        self.count = PassCount()
        self.sample_weights = self.training if sample_weights is None else array_module.asarray(sample_weights, dtype=array_module.float64)
        if bool(array_module.any((self.sample_weights != 0.0) & (self.training == 0.0))) or bool(array_module.any(self.sample_weights < 0.0)):
            raise ValueError("sample weights must be non-negative and zero off a model's training rows.")
        unweighted = DualModels.projectors(self.sample_weights, source.variant_count, self.covariates, array_module)
        # A quantitative model's metric is this one for good, so its columns' regressions, which a card's sweeps read, are held with it (variants x
        # models x covariates, on the host), and their whitener.
        held = sample_weights is None and array_module is not np
        self.unit_regressions = np.empty((source.variant_count, self.model_count, int(self.covariates.shape[1]))) if held else None
        self.unit_factor = unweighted.covariate_factor
        self.unit_squares = column_squares(source, unweighted, self.count, self.unit_regressions)
        self.metric_key: Any = None
        # Whether a device sweep of each model has had its products checked in every panel (``device_sweep.PanelSweeps``).
        self.panels_checked = np.zeros(self.model_count, dtype=bool)

    def on(self, source: DualTileSource) -> DualGaussian:
        """This likelihood read from ``source``; the arrays are the same ones."""
        own = copy.copy(self)
        own.source = source
        return own

    def reweight(self, *, sample_weights: Any, targets: Any, unit_squares: Any, key: Any) -> None:
        """A binary model's metric moved (``binary_likelihood``): its weights and working response, and the column
        squares ||xt_k||^2 in the new metric (the caller's, formed once per metric and keyed by ``key``)."""
        array_module = self.array_module
        self.sample_weights = array_module.asarray(sample_weights, dtype=array_module.float64)
        self.targets = array_module.where(self.training == 0.0, 0.0, array_module.asarray(targets, dtype=array_module.float64))
        self.unit_squares = array_module.asarray(unit_squares, dtype=array_module.float64)
        self.metric_key = key
