"""Other methods' polygenic scores and SV-PGS's on one cohort (``benchmarks/simulate.py``), for ``benchmarks/contest.py``.

Every method sees the same people, covariates and dosages, and is scored on the same held-out people. The methods run as
their authors run them:

- ``svpgs``: ``sv-pgs fit`` of a commit on every record.
- ``ldpred2``: LDpred2-auto of bigsnpr with its tutorial's settings: 3 cM windows, 30 chains, the chain filter, on the
  records with a minor allele frequency of 1% or more.
- ``sbayesrc``: SBayesRC of its own R package with the same annotations SV-PGS reads, on the same records as LDpred2,
  with 4 cM blocks, at its defaults but for the starting shares of its mixture (CONTEST.md). Where its tuning stops, it
  runs again as its message advises: without tuning, or with lower thresholds. ``sbayesrc_plain`` is the same without
  annotations.
- ``lasso``: bigstatsr's penalized regression on the individuals (linear or logistic), on every record.
- ``ridge``: ridge regression on the individuals with its heritability by restricted maximum likelihood, one prior
  variance per dosage, on every record (GBLUP with the relationship matrix of VanRaden 2008).
- ``logistic_ridge``: the same prior for the log odds of a yes/no trait, its variance by Laplace's approximation of the
  restricted likelihood. For yes/no traits only.
- ``gblup``: the same with one prior variance per standard deviation, on the records with a minor allele frequency of 1%
  or more (the relationship matrix of GCTA, Yang et al. 2011).

LDpred2 and SBayesRC take the training people's own summary statistics and linkage disequilibrium, both with the
covariates projected out, which is the best case for them: no reference panel mismatch. A binary trait is fitted as 0 and
1, but LDpred2 gets it as its authors advise, with effects on the log odds and the effective number of people. For such a
trait every method but MegaPRS also gets a probability for each person: the covariates' own logistic regression, and
the score on the log odds. ``benchmarks/r_environment.sh FOLDER`` installs R and the packages; put FOLDER/bin on the PATH. The methods of
``benchmarks/rivals.py`` run by name only and have an installer of their own.

Time is the wall time of the whole fit and scoring from the dosages, summary statistics and linkage disequilibrium
included. Memory is the peak of all the method's processes together.
"""
from __future__ import annotations

import os
import pathlib
import socket
import subprocess
import sys
import tempfile
from collections.abc import Callable

import numpy as np

from benchmarks import compare_commits, profile_log

WINDOW_CM = 3.0  # LDpred2's tutorial
BLOCK_CM = 4.0  # SBayesRC's default blocks
MINOR_ALLELE_FLOOR = 0.01
METHODS = ("svpgs", "ldpred2", "sbayesrc", "sbayesrc_plain", "lasso", "ridge", "logistic_ridge", "gblup")
YES_NO_ONLY = ("logistic_ridge",)
WITHOUT_SCALE = ("megaprs", "megaprs_annotated")  # LDAK scales a score to variance one, so its calibration has no meaning
CHUNK = 4096
CHROMOSOME_SPACING_CM = 1e4  # keeps every window inside its chromosome
SCRIPT = pathlib.Path(__file__).with_name("methods.R")
THREADS = "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"


def run_r(method: str, folder: pathlib.Path, cores: int, threads: int) -> None:
    """Run one method of methods.R on ``cores`` processes, or on ``threads`` threads of one."""
    environment = {**os.environ, **dict.fromkeys(THREADS, str(threads))}
    with socket.socket() as free:  # R draws the port of its processes from the seed, so two fits at a time would take the same one
        free.bind(("", 0))
        environment["R_PARALLEL_PORT"] = str(free.getsockname()[1])
    subprocess.run(["Rscript", str(SCRIPT), method, str(folder), str(cores)], check=True, env=environment)


def covariate_basis(covariates: np.ndarray) -> np.ndarray:
    """An orthonormal basis of the intercept and the covariates, allowing redundant ones."""
    design = np.column_stack([np.ones(covariates.shape[0]), covariates])
    left, singular, _ = np.linalg.svd(design, full_matrices=False)
    basis = left[:, singular > max(design.shape) * np.finfo(np.float64).eps * singular[0]]
    if basis.shape[0] - basis.shape[1] - 1 <= 0:
        raise ValueError("the marginal regressions have no residual degrees of freedom")
    return basis


class Marginal:
    """The marginal regression of the outcome on each record with the covariates: by Frisch, Waugh and Lovell, that of
    the projected outcome on the projected dosages. The linkage disequilibrium that belongs to these statistics is the
    correlation of the same projected dosages. A record that is the same for everybody has no effect and no error (NaN)."""

    def __init__(self, codes, covariates: np.ndarray, outcome: np.ndarray) -> None:
        basis = covariate_basis(covariates)
        self.codes, self.basis = codes, basis.astype(np.float32)
        self.outcome = outcome - basis @ (basis.T @ outcome)
        self.degrees = outcome.size - basis.shape[1] - 1

    def __call__(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The mean dosages, effects, standard errors and unit-norm projected dosages of ``rows``."""
        dosages = np.asarray(self.codes(rows), dtype=np.float32) / np.float32(127)
        means = dosages.mean(axis=1, dtype=np.float64)
        same = dosages.min(axis=1) == dosages.max(axis=1)
        dosages -= (dosages @ self.basis) @ self.basis.T
        dosages[same] = np.nan  # what rounding left of them would get an effect in the millions
        squares = np.einsum("ij,ij->i", dosages, dosages, dtype=np.float64)
        cross = dosages @ self.outcome
        effects = cross / squares
        errors = np.sqrt((self.outcome @ self.outcome - effects * cross) / (self.degrees * squares))
        dosages /= np.sqrt(squares).astype(np.float32)[:, None]
        return means, effects, errors, dosages


def genetic_blocks(records: dict[str, np.ndarray]) -> np.ndarray:
    """The number of each record's block of ``BLOCK_CM``, counted along the genome."""
    return np.unique(np.column_stack([records["chromosome"], records["centimorgans"] // BLOCK_CM]), axis=0, return_inverse=True)[1].ravel()


def annotation_table(records: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The annotations SV-PGS reads, as columns of numbers; a constant one says nothing and some methods refuse it."""
    table = {"log_length": np.log10(records["sv_length"]), **{str(name): records[str(name)].astype(float) for name in records.get("annotation_names", ("log_tss_distance", "in_gene", "in_exon"))}}
    table |= {str(name): (records["kind"] == kind).astype(float) for kind, name in enumerate(records["class_names"]) if name != "snv"}
    return {name: values for name, values in table.items() if np.ptp(values) > 0}


def windows(centimorgans: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows lo .. hi - 1 within ``WINDOW_CM`` of each record."""
    return np.searchsorted(centimorgans, centimorgans - WINDOW_CM, side="left"), np.searchsorted(centimorgans, centimorgans + WINDOW_CM, side="right")


def write_band(marginal, centimorgans: np.ndarray, folder: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mean dosages, effects and standard errors that ``marginal`` (a ``Marginal``) gives for records in genetic order.
    Their correlations in ``windows`` and their LD scores go to ``folder``, a block of columns at a time. A record that is
    the same for everybody correlates with nothing."""
    count, (lo, hi) = centimorgans.size, windows(centimorgans)
    means, effects, errors, scores = (np.empty(count) for _ in range(4))
    cache: dict[int, np.ndarray] = {}
    with open(folder / "ld_values.bin", "wb") as handle:
        for start in range(0, count, CHUNK):
            stop = min(start + CHUNK, count)
            first, last = int(lo[start]), int(hi[stop - 1])
            for block in range(first // CHUNK, (last - 1) // CHUNK + 1):
                if block not in cache:
                    part = np.arange(block * CHUNK, min((block + 1) * CHUNK, count))
                    means[part], effects[part], errors[part], cache[block] = marginal(part)
                    cache[block][~np.isfinite(errors[part])] = 0.0
            cache = {block: values for block, values in cache.items() if (block + 1) * CHUNK > first}
            products = np.hstack([cache[start // CHUNK] @ cache[block][max(first - block * CHUNK, 0) : last - block * CHUNK].T for block in sorted(cache) if block * CHUNK < last])
            products[np.arange(stop - start), np.arange(start, stop) - first] = 1.0
            position = np.arange(first, last)
            inside = (position >= lo[start:stop, None]) & (position < hi[start:stop, None])
            products[inside].astype("<f4").tofile(handle)
            scores[start:stop] = np.where(inside, products.astype(np.float64) ** 2, 0.0).sum(axis=1)
    scores.astype("<f8").tofile(folder / "ld_scores.bin")
    for name, values in {"ld_lo": lo, "ld_hi": hi}.items():
        values.astype("<i4").tofile(folder / f"{name}.bin")
    return means, effects, errors


def fit_band(method: str, folder: pathlib.Path, effects: np.ndarray, errors: np.ndarray, people: float, cores: int) -> np.ndarray:
    """What a method of methods.R makes of marginal effects from ``people`` people and the band in ``folder``: a column of
    effects for each of its parameters. A record without a standard error has the effect 0."""
    usable = np.isfinite(errors)
    np.column_stack([np.where(usable, effects, 0.0), np.where(usable, errors, 1.0)]).astype("<f8").tofile(folder / "sumstats.bin")
    (folder / "meta.txt").write_text(f"{effects.size} {people} {CHUNK}\n")
    run_r(method, folder, cores, 1)
    return np.fromfile(folder / "beta.bin", dtype="<f8").reshape(-1, effects.size).T


def ldpred2(codes, centimorgans: np.ndarray, covariates: np.ndarray, outcome: np.ndarray, cores: int) -> tuple[np.ndarray, np.ndarray]:
    """The mean dosages and LDpred2-auto's effects of records in genetic order. ``codes(rows)`` gives their codes
    (dosage x 127) for the training people."""
    with tempfile.TemporaryDirectory(prefix="ldpred2.", ignore_cleanup_errors=True) as directory:
        folder, people = pathlib.Path(directory), outcome.size
        means, effects, errors = write_band(Marginal(codes, covariates, outcome), centimorgans, folder)
        if compare_commits.kind_of(outcome) == "binary":  # bigsnpr's tutorial: logistic effects with 4 / (1 / cases + 1 / controls) people
            spread = outcome.mean() * (1 - outcome.mean())
            effects, errors, people = effects / spread, errors / spread, 4 * people * spread
        return means, fit_band("ldpred2", folder, effects, errors, people, cores)[:, 0]


def sbayesrc(codes, records: dict[str, np.ndarray], covariates: np.ndarray, outcome: np.ndarray, cores: int, annotated: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The mean dosages and SBayesRC's effects of records in genetic order, from the files its package reads."""
    count, centimorgans, marginal = records["centimorgans"].size, records["centimorgans"], Marginal(codes, covariates, outcome)
    blocks = genetic_blocks(records)
    names = np.array([f"v{row}" for row in range(count)])
    means = np.empty(count)
    with tempfile.TemporaryDirectory(prefix="sbayesrc.", ignore_cleanup_errors=True) as directory:
        folder = pathlib.Path(directory)
        ld = folder / "ld"
        ld.mkdir()
        with open(folder / "gwas.ma", "w") as gwas, open(ld / "ldm.info", "w") as index:
            gwas.write("SNP\tA1\tA2\tfreq\tb\tse\tp\tN\n")
            index.write("Block\tChrom\tStartSnpIdx\tStartSnpID\tEndSnpIdx\tEndSnpID\tNumSnps\n")
            for block in range(int(blocks[-1]) + 1):
                rows = np.flatnonzero(blocks == block)
                means[rows], effects, errors, unit = marginal(rows)
                correlation = unit @ unit.T
                np.fill_diagonal(correlation, 1.0)
                correlation.astype("<f4").tofile(ld / f"b{block + 1}.ldm.full.bin")
                chromosome = records["chromosome"][rows[0]]
                with open(ld / f"b{block + 1}.ldm.full.info", "w") as info:
                    info.write("Chrom\tID\tGenPos\tPhysPos\tA1\tA2\tA1Freq\tN\n")
                    for row, effect, error in zip(rows, effects, errors):
                        info.write(f"{chromosome}\t{names[row]}\t{centimorgans[row]:.6f}\t{records['position'][row]}\tA\tC\t{means[row] / 2:.8f}\t{outcome.size}\n")
                        gwas.write(f"{names[row]}\tA\tC\t{means[row] / 2:.8f}\t{effect:.10g}\t{error:.10g}\tNA\t{outcome.size}\n")
                index.write(f"{block + 1}\t{chromosome}\t{rows[0]}\t{names[rows[0]]}\t{rows[-1]}\t{names[rows[-1]]}\t{rows.size}\n")
        if annotated:
            annotations = annotation_table(records)
            with open(folder / "annotations.txt", "w") as handle:
                handle.write("\t".join(["SNP", "Intercept", *annotations]) + "\n")
                handle.writelines(f"{name}\t1\t" + "\t".join(f"{value:.6g}" for value in values) + "\n" for name, values in zip(names, np.column_stack(list(annotations.values()))))
        run_r("sbayesrc", folder, 1, cores)
        return means, np.fromfile(folder / "beta.bin", dtype="<f8")


def lasso(codes: np.ndarray, covariates: np.ndarray, outcome: np.ndarray, binary: bool, cores: int) -> tuple[np.ndarray, np.ndarray]:
    """The penalized regression's effects of every record, and its intercept with the covariates' effects."""
    with tempfile.TemporaryDirectory(prefix="lasso.", ignore_cleanup_errors=True) as directory:
        folder = pathlib.Path(directory)
        with open(folder / "codes.bk", "wb") as handle:  # row by row, which R reads as [people, records] column by column
            handle.writelines(np.ascontiguousarray(codes[start : start + CHUNK]).tobytes() for start in range(0, codes.shape[0], CHUNK))
        covariates.T.astype("<f8").tofile(folder / "covariates.bin")
        outcome.astype("<f8").tofile(folder / "outcome.bin")
        (folder / "meta.txt").write_text(f"{codes.shape[1]} {codes.shape[0]} {int(binary)}\n")
        run_r("lasso", folder, cores, 1)
        return np.fromfile(folder / "beta.bin", dtype="<f8"), np.fromfile(folder / "intercept.bin", dtype="<f8")


def relationship(kernel: np.ndarray, basis: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """What scales ``kernel``, the people's cross product of projected dosages, to a mean diagonal of one, and its
    eigenvalues and eigenvectors beyond the covariates' ``basis``."""
    scale = kernel.shape[0] / float(np.trace(kernel, dtype=np.float64))
    values, vectors = np.linalg.eigh(kernel.astype(np.float64) * scale - basis @ basis.T)  # the covariates' directions get -1 and come first
    return scale, np.maximum(values[basis.shape[1] :], 0.0), vectors[:, basis.shape[1] :]


def restricted_heritability(values: np.ndarray, rotated: np.ndarray, others: int = 0, rest: float = 0.0) -> float:
    """The heritability by restricted maximum likelihood, from ``relationship``'s eigenvalues and the outcome along its eigenvectors.
    ``others`` more eigenvalues are zero, and ``rest`` is the outcome's sum of squares along theirs."""
    from scipy.optimize import minimize_scalar

    def likelihood(heritability: float) -> float:
        variance = heritability * values + 1 - heritability
        squares = np.sum(rotated**2 / variance) + rest / (1 - heritability)
        return 0.5 * ((values.size + others) * np.log(squares) + np.log(variance).sum() + others * np.log(1 - heritability))

    return float(minimize_scalar(likelihood, bounds=(0.0, 1.0), method="bounded").x)


def ridge(codes: np.ndarray, covariates: np.ndarray, outcome: np.ndarray, standardized: bool) -> tuple[np.ndarray, np.ndarray]:
    """The mean dosages and the effects of every record with one prior variance for all, per dosage or per standard
    deviation, and the heritability by restricted maximum likelihood. From the smaller of two matrices with the same answer."""
    return (ridge_by_record if codes.shape[1] > codes.shape[0] else ridge_by_person)(codes, covariates, outcome, standardized)


def ridge_by_record(codes: np.ndarray, covariates: np.ndarray, outcome: np.ndarray, standardized: bool) -> tuple[np.ndarray, np.ndarray]:
    """``ridge`` from the records' cross products."""
    count, people = codes.shape
    basis, means = covariate_basis(covariates), codes.mean(axis=1) / 127.0
    products, onto, against = np.zeros((count, count)), np.zeros((count, basis.shape[1])), np.zeros(count)
    for start in range(0, people, CHUNK):
        part = slice(start, start + CHUNK)
        dosages = codes[:, part] / 127.0 - means[:, None]
        products += dosages @ dosages.T
        onto += dosages @ basis[part]
        against += dosages @ outcome[part]
    products -= onto @ onto.T
    against -= onto @ (basis.T @ outcome)
    weights = 1 / np.diagonal(products) if standardized else np.ones(count)
    products *= np.sqrt(weights) * np.sqrt(weights)[:, None]
    scale = people / float(np.trace(products))
    values, vectors = np.linalg.eigh(products)
    along, reached = vectors.T @ (np.sqrt(weights) * against), values > count * np.finfo(np.float64).eps * values[-1]
    rotated = along[reached] / np.sqrt(values[reached])
    total = np.sum((outcome - basis @ (basis.T @ outcome)) ** 2)
    heritability = restricted_heritability(scale * values[reached], rotated, people - basis.shape[1] - rotated.size, total - np.sum(rotated**2))
    print(f"ridge: h2 {heritability:.4f}", flush=True)
    shrunk = along / (heritability * scale * np.maximum(values, 0.0) + 1 - heritability)
    return means, np.sqrt(weights) * (vectors @ shrunk) * heritability * scale


def ridge_by_person(codes: np.ndarray, covariates: np.ndarray, outcome: np.ndarray, standardized: bool) -> tuple[np.ndarray, np.ndarray]:
    """``ridge`` from the people's cross products."""
    count, people = codes.shape
    basis, means, weights = covariate_basis(covariates).astype(np.float32), np.empty(count), np.empty(count)
    kernel = np.zeros((people, people), dtype=np.float32)
    parts = [slice(start, start + CHUNK) for start in range(0, count, CHUNK)]

    def projected(part: slice) -> np.ndarray:
        dosages = np.asarray(codes[part], dtype=np.float32) / np.float32(127)
        means[part] = dosages.mean(axis=1, dtype=np.float64)
        return dosages - (dosages @ basis) @ basis.T

    for part in parts:
        dosages = projected(part)
        squares = np.einsum("ij,ij->i", dosages, dosages, dtype=np.float64)
        weights[part] = 1 / squares if standardized else 1.0
        dosages *= np.sqrt(weights[part]).astype(np.float32)[:, None]
        kernel += dosages.T @ dosages
    scale, values, vectors = relationship(kernel, basis)
    rotated = vectors.T @ outcome
    heritability = restricted_heritability(values, rotated)
    print(f"ridge: h2 {heritability:.4f}", flush=True)
    dual = vectors @ (rotated / (heritability * values + 1 - heritability)) * heritability * scale
    return means, np.concatenate([projected(part) @ dual for part in parts]) * weights


class ByPerson:
    """The covariance of the people's genetic values, held as itself."""

    def __init__(self, kernel: np.ndarray):
        self.kernel = kernel

    def times(self, dual: np.ndarray) -> np.ndarray:
        return self.kernel @ dual

    def inverse(self, variance: float, root: np.ndarray) -> tuple[Callable[[np.ndarray], np.ndarray], float]:
        """What multiplies by the inverse of 1 + ``variance`` * ``root`` * covariance * ``root``, and half its log determinant."""
        from scipy.linalg import cho_solve, cholesky

        system = self.kernel * root
        system *= variance * root[:, None]
        system[np.diag_indices_from(system)] += 1
        factor = cholesky(system, lower=True, overwrite_a=True, check_finite=False)
        return lambda within: cho_solve((factor, True), within, check_finite=False), np.log(np.diagonal(factor)).sum()


class ByRecord:
    """The same covariance as ``dosages @ dosages.T``, [people, records]: with more people than records the smaller systems."""

    def __init__(self, dosages: np.ndarray):
        self.dosages = dosages

    def times(self, dual: np.ndarray) -> np.ndarray:
        return self.dosages @ (self.dosages.T @ dual)

    def inverse(self, variance: float, root: np.ndarray) -> tuple[Callable[[np.ndarray], np.ndarray], float]:
        from scipy.linalg import cho_solve, cholesky

        size, system = root * np.sqrt(variance), np.eye(self.dosages.shape[1])
        for start in range(0, root.size, CHUNK):
            part = self.dosages[start : start + CHUNK] * size[start : start + CHUNK, None]
            system += part.T @ part
        factor = cholesky(system, lower=True, overwrite_a=True, check_finite=False)

        def solve(within: np.ndarray) -> np.ndarray:
            return within - (size * (self.dosages @ cho_solve((factor, True), self.dosages.T @ (size * within.T).T, check_finite=False)).T).T

        return solve, np.log(np.diagonal(factor)).sum()


def logistic_mode(design: np.ndarray, outcome: np.ndarray, kernel: ByPerson | ByRecord | None, variance: float, free: np.ndarray, dual: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """The most likely log odds ``design @ free + variance * kernel @ dual`` of a yes/no outcome, where ``free`` has a flat
    prior and the rest is normal with covariance ``variance * kernel``; and Laplace's log evidence, up to a constant.
    Newton's method from the given state; a step is halved while it would lower the penalized likelihood."""

    def state(free: np.ndarray, dual: np.ndarray) -> tuple[np.ndarray, float]:
        genetic = 0.0 if kernel is None else variance * kernel.times(dual)
        log_odds = design @ free + genetic
        return log_odds, float(outcome @ log_odds - np.logaddexp(0, log_odds).sum() - 0.5 * np.sum(dual * genetic))

    def solved(values: np.ndarray, root: np.ndarray, solve: Callable[[np.ndarray], np.ndarray] | None) -> np.ndarray:
        """The inverse covariance of the working outcome times ``values``."""
        within = (root * values.T).T
        return (root * (within if solve is None else solve(within)).T).T

    log_odds, height = state(free, dual)
    while True:
        mean, solve, volume = 1 / (1 + np.exp(-log_odds)), None, 0.0
        root = np.sqrt(mean * (1 - mean))
        if kernel is not None:
            solve, volume = kernel.inverse(variance, root)
        working, against = log_odds + (outcome - mean) / root**2, solved(design, root, solve)
        precision = design.T @ against
        new_free = np.linalg.solve(precision, against.T @ working)
        new_dual = dual if kernel is None else solved(working - design @ new_free, root, solve)
        step = 1.0
        while (found := state(free + step * (new_free - free), dual + step * (new_dual - dual)))[1] < height and step > 1e-6:
            step /= 2
        free, dual, gained = free + step * (new_free - free), dual + step * (new_dual - dual), found[1] - height
        log_odds, height = found
        if not gained >= 1e-6:
            return free, dual, height - volume - 0.5 * np.linalg.slogdet(precision)[1]


def logistic_ridge(codes: np.ndarray, covariates: np.ndarray, outcome: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mean dosages, the effects of every record on the log odds with one prior variance per dosage, and the intercept
    with the covariates' effects."""
    from scipy.optimize import minimize_scalar

    count, people = codes.shape
    basis, means = covariate_basis(covariates), np.empty(count)
    parts = [slice(start, start + CHUNK) for start in range(0, count, CHUNK)]

    def centred(part: slice) -> np.ndarray:
        dosages = np.asarray(codes[part], dtype=np.float32) / np.float32(127)
        means[part] = dosages.mean(axis=1, dtype=np.float64)
        return dosages - means[part, None].astype(np.float32)

    # Scaled so that the variance is that of the genetic value on the log odds.
    if people > count:
        dosages = np.concatenate([centred(part) for part in parts]).T.astype(np.float64)
        scale = people / float(np.sum(dosages**2))
        dosages *= np.sqrt(scale)
        kernel = ByRecord(dosages)
    else:
        products = np.zeros((people, people), dtype=np.float32)
        for part in parts:
            dosages = centred(part)
            products += dosages.T @ dosages
        scale = people / float(np.trace(products, dtype=np.float64))
        kernel = ByPerson(products.astype(np.float64) * scale)
    free, dual, _ = logistic_mode(basis, outcome, None, 0.0, np.zeros(basis.shape[1]), np.zeros(people))
    fitted = {}

    def evidence(log_variance: float) -> float:
        start = min(fitted, key=lambda known: abs(known - log_variance), default=None)
        fitted[log_variance] = logistic_mode(basis, outcome, kernel, np.exp(log_variance), *((free, dual) if start is None else fitted[start][:2]))
        return -fitted[log_variance][2]

    best = minimize_scalar(evidence, bounds=(np.log(1e-4), np.log(10.0)), method="bounded", options={"xatol": 0.05}).x
    free, dual, _ = fitted[best]
    print(f"logistic_ridge: variance {np.exp(best):.4f} on the log odds", flush=True)
    effects = np.concatenate([centred(part) @ dual for part in parts]) * np.exp(best) * scale
    return means, effects, on_the_covariates(covariates, basis @ free)


def on_the_covariates(covariates: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The intercept and the covariates' effects that come nearest to these values."""
    return np.linalg.lstsq(np.column_stack([np.ones(covariates.shape[0]), covariates]), values, rcond=None)[0]


def covariates_alone(covariates: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    """The intercept and effects of a logistic regression on the covariates and nothing else."""
    basis = covariate_basis(covariates)
    return on_the_covariates(covariates, basis @ logistic_mode(basis, outcome, None, 0.0, np.zeros(basis.shape[1]), np.zeros(outcome.size))[0])


def rivals() -> dict:
    """The methods of benchmarks/rivals.py, which itself builds on this module."""
    from benchmarks.rivals import RIVALS

    return RIVALS


def fit_and_score(method: str, trait: str, cohort: pathlib.Path, cores: int, rare: bool = False) -> dict[str, np.ndarray]:
    """One method's held-out scores: its genetic score, and its prediction of the outcome where it makes one. ``rare``: it also gets the records
    below the frequency from which it is usually given them."""
    records, people = dict(np.load(cohort / "records.npz")), np.load(cohort / "people.npz")
    outcome, training = np.load(cohort / "traits.npz")[trait], people["training"]
    kind = compare_commits.kind_of(outcome)
    fitted = int(training.sum())  # the training people come first
    covariates, test_covariates = people["covariates"][:fitted], people["covariates"][fitted:]
    outside = {"sbayesrc": (sbayesrc, MINOR_ALLELE_FLOOR, False), "sbayesrc_plain": (lambda *data: sbayesrc(*data, annotated=False), MINOR_ALLELE_FLOOR, False), **rivals()}
    outside["ldpred2"] = (lambda codes, records, *rest: ldpred2(codes, records["centimorgans"] + CHROMOSOME_SPACING_CM * records["chromosome"], *rest), MINOR_ALLELE_FLOOR, False)
    outside["gblup"] = (None, MINOR_ALLELE_FLOOR, False)
    fit, floor, hard_calls = outside.get(method, (None, 0.0, False))
    floor = 0.0 if rare else floor
    stored, seen = np.load(cohort / "codes.npy", mmap_mode="r"), np.arange(256, dtype=np.uint8)
    if hard_calls:  # what such a method is fitted on is also what its effects are applied to
        seen = np.rint(seen / 127).astype(np.uint8) * np.uint8(127)
    frequency, varies = np.empty(stored.shape[0]), np.empty(stored.shape[0], dtype=bool)
    for start in range(0, stored.shape[0], CHUNK):
        block = seen[stored[start : start + CHUNK, :fitted]]
        frequency[start : start + CHUNK], varies[start : start + CHUNK] = block.mean(axis=1) / 254, np.ptp(block, axis=1) > 0
    rows = np.flatnonzero(varies & (np.minimum(frequency, 1 - frequency) >= floor))  # a record without variance has no effect to estimate
    intercept = None
    if fit is not None:
        kept = {name: values if name in ("class_names", "annotation_names") else values[rows] for name, values in records.items()}
        means, effects = fit(lambda part: seen[stored[rows[part], :fitted]], kept, covariates, outcome[:fitted], cores)
    elif method == "lasso":
        rows = np.arange(stored.shape[0])  # bigstatsr leaves the constant ones out itself
        effects, intercept = lasso(stored[:, :fitted], covariates, outcome[:fitted], kind == "binary", cores)
        means = np.zeros(rows.size)
    elif method == "logistic_ridge":
        means, effects, intercept = logistic_ridge(stored[rows, :fitted], covariates, outcome[:fitted])
    else:
        means, effects = ridge(stored[rows, :fitted], covariates, outcome[:fitted], standardized=method == "gblup")

    def scores(who: slice) -> np.ndarray:
        parts = (slice(start, start + CHUNK) for start in range(0, rows.size, CHUNK))
        return sum((effects[part] @ (seen[stored[rows[part], who]] / 127.0 - means[part, None]) for part in parts), np.zeros(outcome[who].size))

    score = scores(slice(fitted, None))
    result, steepness = {"genetic_mean": score}, 1.0
    if intercept is None and method not in WITHOUT_SCALE:
        if kind == "binary":
            intercept, share = covariates_alone(covariates, outcome[:fitted]), outcome[:fitted].mean()
            steepness = 1.0 if method == "ldpred2" else 1 / (share * (1 - share))  # what one step in the share of cases is on the log odds
        else:
            intercept = on_the_covariates(covariates, outcome[:fitted] - scores(slice(fitted)))
    if intercept is not None:
        linear = intercept[0] + test_covariates @ intercept[1:] + steepness * score
        result["predictive_mean"] = 1 / (1 + np.exp(-linear)) if kind == "binary" else linear
    return result


def svpgs(commit: compare_commits.Commit, trait: str, cohort: pathlib.Path, root: pathlib.Path, limit: float | None) -> tuple[dict, dict[str, np.ndarray]]:
    """The seconds and peak GB of a commit of SV-PGS from the dosages to the scores, what its saved model says of the fit
    (``profile_log.verdict``), and its scores with the effect of each record on one unit of the cohort's codes."""
    work = pathlib.Path(tempfile.mkdtemp(prefix="work.", dir=root))
    steps = {"store": commit.run("store", cohort, work, limit=limit), **{step: commit.run(step, cohort, work, trait, limit=limit) for step in ("fit", "score")}}
    people = int((~np.load(cohort / "people.npz")["training"]).sum())
    scores = compare_commits.read_scores(work / "scores.npz", people)
    with np.load(work / "scores.npz") as written:
        converged = bool(written["converged"].all())
    scores["effects"] = np.zeros(np.load(cohort / "codes.npy", mmap_mode="r").shape[0])
    with np.load(work / "model" / "arrays.npz") as model:
        scores["effects"][model["scoring/0/store_rows"]] = model["scoring/0/coefficients"] / model["scoring/0/signed_scales"]
    spent = {"seconds": sum(step["seconds"] for step in steps.values()), "peak_gb": max(step["peak_gb"] for step in steps.values())}
    return {**spent, **profile_log.verdict(work / "model"), "converged": converged, "steps": steps}, scores


def run_method(method: str, trait: str, cohort: pathlib.Path, root: pathlib.Path, cores: int, limit: float | None) -> tuple[dict, dict[str, np.ndarray]]:
    """Another method's seconds and peak GB, and its scores, from a process of its own. Its matrix products run on all its
    ``cores``, whatever number the caller's environment sets: that may be SV-PGS's, which needs one."""
    out = root / "scores.npz"
    command = [sys.executable, "-m", "benchmarks.methods", method, trait, str(cohort), str(out), str(cores)]
    environment = {**os.environ, **dict.fromkeys(THREADS, str(cores))}
    measured, text = compare_commits.measured(command, root / "log", compare_commits.REPOSITORY, environment, limit)
    return {**measured, "printed": [line for line in text.splitlines() if line.startswith(f"{method}:")]}, dict(np.load(out))


if __name__ == "__main__":
    method, trait, cohort, out, cores = sys.argv[1:]
    try:
        np.savez(out, **fit_and_score(method, trait, pathlib.Path(cohort), int(cores)))
    except subprocess.CalledProcessError as error:  # its own message is the last thing above
        raise SystemExit(f"{error.cmd[0]} stopped with {error.returncode}") from None
