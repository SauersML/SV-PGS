"""The batched mean-field sweep of a card (``device_sweep.PanelSweeps``) without one, on kernels in NumPy that stand in for a card's
(``panel_kernels``): each model's sweep is the dense sweep (``dense_sweep.sweep``) on its own projected design, to
rounding; a model's sweep is the same to the bit whichever models share it; wrong kernels are found; and the oracle's side-by-side solves
(``trait_fit._FullDataMeanField._solve_models``) reach, bit for bit, the states its one-model solves reach. The host's own sweep is test_piece_sweeps'.

numpy stands in for CuPy (``compute_budget._cupy_device_context`` needs no device there), so a layout over two device
ids runs its blocks, hand-offs and per-device sums as on two GPUs; the CUDA kernels are checked against the same
dense sweep and these in test_sweep_models_cuda."""
from __future__ import annotations


import numpy as np

from sv_pgs.code_products import CodeBlockTile
from sv_pgs.dual_solve import covariate_whitener

# Three blocks of 70, 45 and 90 columns, every fifth column of each also a second (signed) tie member; pieces of 100
# members and Grams decoded 64 columns at a time, so pieces end in partial panels and Gram chunks end mid-piece.
_BLOCKS = (70, 45, 90)
_SAMPLES = 300
_NODES = 37


def sweep_problem(
    xp, seed: int, devices: tuple[int, ...] = (0, 1, 0), samples: int = _SAMPLES, blocks: tuple[int, ...] = _BLOCKS, collinear: float = 0.0,
    nodes: int = _NODES, everybody: bool = False,
):
    """Codes, members and three models' metrics, priors and starting residuals; the tiles on ``xp``'s devices
    (``devices`` per block) and each model's dense projected design (host) for the reference. ``collinear`` (if not
    0) makes the second covariate the first block's first column to within that fraction of its scale. ``everybody``: all
    samples have weight 1 in the first two models, and the constant is the only covariate."""
    rng = np.random.default_rng(seed)
    tiles, bounds, member_blocks, groups, signs, dense_columns = [], [], [], [], [], []
    start = member = 0
    for index, size in enumerate(blocks):
        codes = rng.integers(-60, 61, size=(size, samples)).astype(np.int8)
        # correlated neighbours: the within-panel Gram terms carry real weight
        codes[1::2] = np.where(rng.random((size // 2, samples)) < 0.8, codes[0::2][: size // 2], codes[1::2])
        means = codes.mean(axis=1) + rng.normal(0.0, 0.1, size)
        scales = codes.std(axis=1) * rng.uniform(0.8, 1.2, size)
        dense_columns.append((codes.T - means) / scales)
        device = devices[index]
        if xp is np:
            tiles.append(CodeBlockTile(codes, means, scales, np, 1 << 24))
        else:
            with xp.cuda.Device(device):
                tiles.append(CodeBlockTile(xp.asarray(codes), xp.asarray(means), xp.asarray(scales), xp, 1 << 24))
        block_groups = np.concatenate([np.arange(size), np.arange(0, size, 5)]) + start
        block_signs = np.concatenate([np.ones(size), np.where(rng.random(-(-size // 5)) < 0.5, -1.0, 1.0)])
        count = block_groups.shape[0]
        groups.append(block_groups)
        signs.append(block_signs)
        member_blocks.append(rng.permutation(np.arange(member, member + count)))
        bounds.append((start, start + size))
        start += size
        member += count
    group, sign = np.concatenate(groups), np.concatenate(signs)
    design = np.concatenate(dense_columns, axis=1)[:, group] * sign
    members = group.shape[0]
    classes = rng.integers(0, 2, members).astype(np.int64)
    covariates = np.column_stack([np.ones(samples), rng.normal(size=(samples, 0 if everybody else 2))])
    if collinear:
        covariates[:, 1] = dense_columns[0][:, 0] + collinear * rng.normal(size=samples)
    training = rng.random((samples, 2)) < (1.0 if everybody else 0.85)
    # Two quantitative models' training masks and a binary model's root weights sqrt(omega) on its training rows.
    masks = np.stack([training[:, 0], training[:, 1], np.where(training[:, 0], rng.uniform(0.2, 0.5, samples), 0.0)]).astype(np.float64)
    models = masks.shape[0]
    columns, factors, regressions, projected, residuals = np.concatenate(dense_columns, axis=1), [], [], [], []
    for model in range(models):
        masked_covariates = covariates * masks[model][:, None]
        factor = covariate_whitener(np, masked_covariates)
        factors.append(factor)
        regressions.append((columns * masks[model][:, None]).T @ masked_covariates @ factor)

        def project(values, masked_covariates=masked_covariates, factor=factor, mask=masks[model]):
            masked = values * mask.reshape((-1,) + (1,) * (values.ndim - 1))
            return masked - masked_covariates @ (factor @ (factor.T @ (masked_covariates.T @ masked)))

        projected.append(project(design))
        residuals.append(project(design @ np.where(rng.random(members) < 0.1, rng.normal(0.0, 0.3, members), 0.0) + rng.normal(size=samples)))
    # Each model's own lattice.
    grid = np.linspace(np.log(1e-5), np.log(0.5), nodes) + 0.1 * np.arange(models)[:, None, None] * np.ones((1, 2, 1))
    log_density = rng.normal(size=(models, 2, nodes))
    log_density -= np.log(np.exp(log_density).sum(axis=2, keepdims=True))
    return dict(
        tiles=tiles, bounds=bounds, devices=devices, member_blocks=member_blocks, group=group, sign=sign, classes=classes,
        covariates=covariates, masks=masks, factors=factors, regressions=regressions, projected=projected, residuals=np.stack(residuals), grid=grid,
        log_density=log_density, log_scale=rng.normal(0.0, 0.3, (members, models)),
        squares=np.column_stack([np.sum(values * values, axis=0) for values in projected]), noise=np.array([0.9, 1.1, 1.0]),
    )
