"""The ridge solve in dual form, which only the search for a yes/no trait's prior needs: every model and fold rides one pass.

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
has full rank on the cohort (`covariates.covariate_whitener`).

One pass reads each tile once and serves every column of every model:

    T = W^1/2 (I - H) V;  per tile: U = X_b' T;  U *= D_b[:, model];  Y += X_b U;  S V = V + (I - H) W^1/2 Y.

Nothing is p x columns except per-tile products. A binary model is a per-column weight, and a
fold is a mask, so neither needs a Gram or a factor.

Tiles are code_products.CodeBlockTile: a read prepares its sample operand once, to float64's rounding.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sv_pgs import host_kernels
from sv_pgs.covariates import DualModels
from sv_pgs.memory_broker import to_host
from sv_pgs.side_by_side import BlockWork, DualTile, DualTileSource, PassCount, joined, shares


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
