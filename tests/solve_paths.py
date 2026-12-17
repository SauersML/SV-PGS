"""Whole paths of single solves to their real end: a measurement, not a test. Its result is what it prints."""
import base64, json, tempfile, time, zlib
from pathlib import Path
import numpy as np
import tests.test_binary_streamed as yes
import tests.test_full_data_fit as numbers
from sv_pgs.full_data_fit import _FullDataMeanField, moment_starts, noise_gain
from sv_pgs.scale_mixture_ep import initial_hyperparameters
from tests import stores
from tests.stores import DRAWS
tol = 0.5 / DRAWS
def store_of(root, counts, seed): return stores.trait_store(root, seed, counts=counts)
def yes_no(seed, counts):
    yes.trait_store = lambda root, _seed, **_: store_of(root, counts, seed)
    *_rest, sites, statistics, prior, gaussian, _x, _covariates = yes._problem(Path(tempfile.mkdtemp()), seed)
    first = moment_starts(statistics, prior)[0].mean_variance
    yield _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[sites]), [initial_hyperparameters(prior, first * share) for share in (1.0, 0.5, 0.7)]
def quantitative(seed, counts):
    numbers.trait_store = lambda root, _seed, **_: store_of(root, counts, seed)
    oracle_of, _starts, statistics, prior = numbers._two_trait_oracle(Path(tempfile.mkdtemp())); first = moment_starts(statistics, prior)
    for model in (0, 1): yield oracle_of([model]), [initial_hyperparameters(prior, first[model].mean_variance * share) for share in (1.0, 0.5, 0.7)]
def noise_row(one, live, inverse, omega):
    """The log noise as one more direction: (the ELBO's slope along it, its own curvature, what ties it to the means less the fields); nothing where the noise is known."""
    noise, variance, third, fourth, residual = float(one.noise[0]), one.variance[:, 0], one.third[:, 0], one.fourth[:, 0], one.residual[0]
    spread = float(residual @ residual) / noise + float(omega @ variance)
    own = 0.5 * (spread - 0.5 * float(np.sum(np.square(omega) * (fourth - np.square(variance) - np.square(third) * inverse))))
    return 0.5 * (spread - float(one.residual_dimension[0])), own, np.where(live, -0.5 * omega * third * inverse, 0.0)
def stepped(form, pull, size):
    """(what is left, the least curvature, Newton's step) in the span whose Gram in the laws' metric is ``size``."""
    root = np.sqrt(np.maximum(np.diag(size), 1e-300)); lengths, axes = np.linalg.eigh(size / np.outer(root, root)); seen = lengths > 1e-9 * lengths[-1]
    basis = (axes[:, seen] / np.sqrt(lengths[seen])) / root[:, None]
    values, vectors = np.linalg.eigh(basis.T @ form @ basis); parts = vectors.T @ (basis.T @ pull); magnitude = np.maximum(np.abs(values), 1e-6)
    return 0.5 * float(np.sum(parts**2 / magnitude)), float(values[0]), basis @ (vectors @ (parts / magnitude))
def span(one, points, most):
    """(what is left within the span of the last moves and the noise, the least curvature there, the step there, its residual's move, the log noise's)."""
    noise = float(one.noise[0]); omega, tau, live = one._sites(0); mean, variance, residual = one.mean[:, 0], one.variance[:, 0], one.residual[0]
    moves = [(b[0] - a[0], a[1] - b[1]) for a, b in zip(points, points[1:])][-most:]
    d, f = (np.stack(part, axis=1) for part in zip(*moves)); d = np.where(live[:, None], d, 0.0); inverse = np.where(live, 1.0 / np.where(live, variance, 1.0), 0.0)
    pull = f.T @ residual / noise + d.T @ np.where(live, omega * mean - one.shift[:, 0], 0.0)
    form = f.T @ f / noise + d.T @ ((inverse - np.where(live, omega, 0.0))[:, None] * d); size = d.T @ (inverse[:, None] * d)
    if one.sites[0] is None:
        slope, own, tie = noise_row(one, live, inverse, omega); across = f.T @ residual / noise + d.T @ tie
        form = np.block([[form, across[:, None]], [across[None, :], np.array([[own]])]]); pull = np.append(pull, slope)
        size = np.block([[size, np.zeros((size.shape[0], 1))], [np.zeros((1, size.shape[0])), np.array([[0.5 * float(one.residual_dimension[0])]])]])
    if not np.isfinite(size).all(): return 0.0, 1.0, np.zeros_like(mean), np.zeros_like(residual), 0.0
    left, least, c = stepped(form, pull, size); k = d.shape[1]; return left, least, d @ c[:k], f @ c[:k], float(np.clip(c[k], -0.7, 0.7)) if c.size > k else 0.0
def matrix(one, image, gram=None):
    """(what is left by the whole matrix, its least curvature, that direction in the means, in the log noise)."""
    noise = float(one.noise[0]); omega, _tau, live = one._sites(0); root = np.sqrt(np.where(live, one.variance[:, 0], 0.0)); inverse = np.where(live, 1.0 / np.where(live, one.variance[:, 0], 1.0), 0.0)
    fields = np.where(live, image.T @ one.residual[0] / noise, 0.0); gradient = fields + np.where(live, omega * one.mean[:, 0] - one.shift[:, 0], 0.0)
    scaled = root[:, None] * ((image.T @ image if gram is None else gram) / noise) * root[None, :]; scaled[np.diag_indices_from(scaled)] += 1.0 - omega * root**2; pull = root * gradient; unit = 0.0
    if one.sites[0] is None:
        slope, own, tie = noise_row(one, live, inverse, omega); unit = np.sqrt(0.5 * float(one.residual_dimension[0])); across = root * (fields + tie) / unit
        scaled = np.block([[scaled, across[:, None]], [across[None, :], np.array([[own / unit**2]])]]); pull = np.append(pull, slope / unit)
    values, vectors = np.linalg.eigh(scaled); parts = vectors.T @ pull; k = root.shape[0]
    return 0.5 * float(np.sum(parts**2 / np.maximum(np.abs(values), 1e-9))), float(values[0]), root * vectors[:k, 0], float(vectors[k, 0] / unit) if unit else 0.0
def whole(one, image, gram):
    left, least, *_ = matrix(one, image, gram); return left / tol if least > 0 else -1.0
def path(one, start, most, limit=3000):
    """Every sweep's (value, gain, left in the span, least curvature in the span), a step in the span before each next sweep where ``most`` is negative."""
    taken, most = most < 0, abs(most); rows, elbo, back, lost, pushed = [], None, None, 0, 0; points = [(one.mean[:, 0].copy(), one.residual[0].copy())]; image = one._image(np.eye(one.mean.shape[0]), 0); gram = image.T @ image if most <= 2 else None
    while len(rows) < limit:
        divergence, weighted, square, sizes = one._sweeps({0: start})[0]; value, rounding = one._elbo(0, divergence, weighted, square, sizes); one._fetch_moments()
        if back is not None and value < elbo - rounding:
            lost += 1; rows.append((elbo, 0.0, np.inf, 0.0, np.nan)); one._swept = None; one._rewind(back, 0); back = None; points = [(one.mean[:, 0].copy(), one.residual[0].copy())]; continue
        gain = np.nan if elbo is None else value - elbo; back = None
        points = (points + [(one.mean[:, 0].copy(), one.residual[0].copy())])[-(most + 1):]
        left, least, step, image_step, louder = span(one, points, most); rows.append((value, gain, left, least, whole(one, image, gram) if most == 2 and len(rows) < (150 if one.mean.shape[0] < 500 else 12) else np.nan)); elbo = value
        if len(rows) > 4 and sum(row[1] for row in rows[-4:]) < 1e-6 * tol:
            _left, lowest, direction, noisier = matrix(one, image)
            if lowest > 0 or pushed > 5: break
            # A saddle: on along the direction in which the ELBO curves up.
            pushed += 1; length = np.sqrt(2 * tol / max(-lowest, 1e-9)); step = length * direction; image_step = image @ step; saved = one._state(0)
            one.mean[:, 0] += step; one.residual[0] -= image_step; one.noise[0] *= np.exp(length * noisier); one._swept = None; back = saved; continue
        if taken:
            back = one._state(0); one.mean[:, 0] += step; one.residual[0] -= image_step; one.noise[0] *= np.exp(louder); one._swept = None
        elif one.sites[0] is None:
            noise = (square + weighted) / float(one.residual_dimension[0]); elbo += noise_gain(noise, float(one.noise[0]), int(one.training_counts[0]), int(one.covariate_rank[0])); one.noise[0] = noise
    return np.array(rows), lost, pushed, matrix(one, image)[:2]

def measure(seeds, minutes=13.0):
    """Every path as one line: what it is, and per sweep the ELBO still missing, the gain, what is left in the span, its least curvature, what is left by the matrix."""
    out, stop = [], time.time() + 60 * minutes
    for counts in ((180, 140), (900, 700)):
        for seed in seeds:
            for name, made in (("yes/no", yes_no), ("quantitative", quantitative)):
                for trait, (one, starts) in enumerate(made(seed, counts)):
                    one._last_pass[:] = 10**9
                    for number, start in enumerate(starts, 1):
                        if time.time() > stop: return out + ["PATHS stopped for time"]
                        entry = one._state(0)
                        for most in (2, -1, -2, -4):
                            one._fetch_moments(); one._swept = None; one._rewind(entry, 0); began = time.time()
                            try: rows, lost, pushed, (_left, lowest) = path(one, start, most)
                            except Exception as error: out.append(f"FAILED {name} {sum(counts)} {seed} {number} {most} {type(error).__name__}: {str(error)[:300]}"); continue
                            columns = [((rows[-1, 0] - rows[:, 0]) / tol).tolist(), (rows[:, 1] / tol).tolist(), (rows[:, 2] / tol).tolist(), rows[:, 3].tolist(), rows[:, 4].tolist()]
                            told = dict(kind=name, records=sum(counts), seed=seed, trait=trait, solve=number, most=most, end=float(rows[-1, 0]), lost=lost, pushed=pushed, lowest=lowest, seconds=round(time.time() - began, 2),
                                        columns=[[float(f"{value:.4g}") for value in column] for column in columns])
                            out.append("PATHS " + base64.b64encode(zlib.compress(json.dumps(told).encode(), 9)).decode())
                        one._fetch_moments(); one._swept = None; one._rewind(entry, 0); one._solve_models([0], [start], [None])
    return out
