"""SV-PGS and other methods' polygenic scores on one simulated cohort: accuracy, calibration, time and memory.

    uv run --with msprime python -m benchmarks.methods --size medium --trait both

Every method sees the same people, covariates and dosages (``benchmarks/simulate.py``), and is scored on the same
held-out people. The methods run as their authors run them:

- ``svpgs``: ``sv-pgs fit`` of this checkout on every record.
- ``ldpred2``: LDpred2-auto of bigsnpr with its tutorial's settings: 3 cM windows, 30 chains, the chain filter, on the
  records with a minor allele frequency of 1% or more.
- ``sbayesrc``: SBayesRC of its own R package at its defaults with the same annotations SV-PGS reads, on the same records
  as LDpred2, with 4 cM blocks. ``sbayesrc_plain`` is the same without annotations.
- ``lasso``: bigstatsr's penalized regression on the individuals (linear or logistic), on every record.
- ``ridge``: GBLUP with its heritability by restricted maximum likelihood, on every record.

LDpred2 and SBayesRC take the training people's own summary statistics and linkage disequilibrium, both with the
covariates projected out, which is the best case for them: no reference panel mismatch. They fit a binary trait as 0 and
1. ``benchmarks/r_environment.sh FOLDER`` installs R and the packages; put FOLDER/bin on the PATH. The methods of
``benchmarks/rivals.py`` run by name only and have an installer of their own.

Time is the wall time of the whole fit and scoring from the dosages, summary statistics and linkage disequilibrium
included. Memory is the peak of all the method's processes together.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

from benchmarks import compare_commits
from benchmarks.simulate import SIZES, simulate

WINDOW_CM = 3.0  # LDpred2's tutorial
BLOCK_CM = 4.0  # SBayesRC's default blocks
MINOR_ALLELE_FLOOR = 0.01
METHODS = ("svpgs", "ldpred2", "sbayesrc", "sbayesrc_plain", "lasso", "ridge")
CHUNK = 4096
CHROMOSOME_SPACING_CM = 1e4  # keeps every window inside its chromosome
SCRIPT = pathlib.Path(__file__).with_name("methods.R")


def run_r(method: str, folder: pathlib.Path, cores: int, threads: int) -> None:
    """Run one method of methods.R on ``cores`` processes, or on ``threads`` threads of one."""
    environment = {**os.environ, **dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), str(threads))}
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
    correlation of the same projected dosages."""

    def __init__(self, codes, covariates: np.ndarray, outcome: np.ndarray) -> None:
        basis = covariate_basis(covariates)
        self.codes, self.basis = codes, basis.astype(np.float32)
        self.outcome = outcome - basis @ (basis.T @ outcome)
        self.degrees = outcome.size - basis.shape[1] - 1

    def __call__(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The mean dosages, effects, standard errors and unit-norm projected dosages of ``rows``."""
        dosages = np.asarray(self.codes(rows), dtype=np.float32) / np.float32(127)
        means = dosages.mean(axis=1, dtype=np.float64)
        dosages -= (dosages @ self.basis) @ self.basis.T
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


def ldpred2(codes, centimorgans: np.ndarray, covariates: np.ndarray, outcome: np.ndarray, cores: int) -> tuple[np.ndarray, np.ndarray]:
    """The mean dosages and LDpred2-auto's effects of records in genetic order. ``codes(rows)`` gives their codes
    (dosage x 127) for the training people. The band of correlations goes to disk a block of columns at a time."""
    count = centimorgans.size
    lo = np.searchsorted(centimorgans, centimorgans - WINDOW_CM, side="left")
    hi = np.searchsorted(centimorgans, centimorgans + WINDOW_CM, side="right")
    marginal = Marginal(codes, covariates, outcome)
    means, effects, errors, scores = (np.empty(count) for _ in range(4))
    cache: dict[int, np.ndarray] = {}
    with tempfile.TemporaryDirectory(prefix="ldpred2.", ignore_cleanup_errors=True) as directory:
        folder = pathlib.Path(directory)
        with open(folder / "ld_values.bin", "wb") as handle:
            for start in range(0, count, CHUNK):
                stop = min(start + CHUNK, count)
                first, last = int(lo[start]), int(hi[stop - 1])
                for block in range(first // CHUNK, (last - 1) // CHUNK + 1):
                    if block not in cache:
                        part = np.arange(block * CHUNK, min((block + 1) * CHUNK, count))
                        means[part], effects[part], errors[part], cache[block] = marginal(part)
                cache = {block: values for block, values in cache.items() if (block + 1) * CHUNK > first}
                products = np.hstack([cache[start // CHUNK] @ cache[block][max(first - block * CHUNK, 0) : last - block * CHUNK].T for block in sorted(cache) if block * CHUNK < last])
                products[np.arange(stop - start), np.arange(start, stop) - first] = 1.0
                position = np.arange(first, last)
                inside = (position >= lo[start:stop, None]) & (position < hi[start:stop, None])
                products[inside].astype("<f4").tofile(handle)
                scores[start:stop] = np.where(inside, products.astype(np.float64) ** 2, 0.0).sum(axis=1)
        for name, values in {"sumstats": np.column_stack([effects, errors]), "ld_scores": scores}.items():
            values.astype("<f8").tofile(folder / f"{name}.bin")
        for name, values in {"ld_lo": lo, "ld_hi": hi}.items():
            values.astype("<i4").tofile(folder / f"{name}.bin")
        (folder / "meta.txt").write_text(f"{count} {outcome.size} {CHUNK}\n")
        run_r("ldpred2", folder, cores, 1)
        return means, np.fromfile(folder / "beta.bin", dtype="<f8")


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


def ridge(codes: np.ndarray, covariates: np.ndarray, outcome: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean dosages and GBLUP's effects of every record, each record's variance shrunk alike."""
    from scipy.optimize import minimize_scalar

    count, people = codes.shape
    marginal, means = Marginal(lambda rows: codes[rows], covariates, outcome), np.empty(count)
    kernel = np.zeros((people, people), dtype=np.float32)
    parts = [np.arange(start, min(start + CHUNK, count)) for start in range(0, count, CHUNK)]
    for part in parts:
        means[part], _, _, unit = marginal(part)
        kernel += unit.T @ unit
    values, vectors = np.linalg.eigh(kernel.astype(np.float64) * people / count)
    rank = people - marginal.degrees - 1
    values, vectors = np.maximum(values[rank:], 0.0), vectors[:, rank:]  # the covariates' directions have no variance
    rotated = vectors.T @ marginal.outcome

    def likelihood(heritability: float) -> float:
        variance = heritability * values + 1 - heritability
        return 0.5 * (values.size * np.log(np.sum(rotated**2 / variance)) + np.log(variance).sum())

    heritability = minimize_scalar(likelihood, bounds=(0.0, 1.0), method="bounded").x
    print(f"ridge: h2 {heritability:.4f}", flush=True)
    dual = vectors @ (rotated / (heritability * values + 1 - heritability)) * heritability * people / count
    effects = np.empty(count)
    for part in parts:
        dosages = np.asarray(codes[part], dtype=np.float32) / np.float32(127)
        projected = dosages - (dosages @ marginal.basis) @ marginal.basis.T
        effects[part] = projected @ dual / np.einsum("ij,ij->i", projected, projected, dtype=np.float64)
    return means, effects


def rivals() -> dict:
    """The methods of benchmarks/rivals.py, which itself builds on this module."""
    from benchmarks.rivals import RIVALS

    return RIVALS


def fit_and_score(method: str, trait: str, cohort: pathlib.Path, cores: int) -> dict[str, np.ndarray]:
    """One method's held-out scores: its genetic score, and its prediction of the outcome where it makes one."""
    records, people = dict(np.load(cohort / "records.npz")), np.load(cohort / "people.npz")
    (kind, outcome, _), training = compare_commits.trait_of(cohort, trait), people["training"]
    codes = np.load(cohort / "codes.npy", mmap_mode="r")
    fitted = int(training.sum())  # the training people come first
    covariates, test_covariates = people["covariates"][:fitted], people["covariates"][fitted:]
    varies = np.concatenate([np.ptp(codes[start : start + CHUNK, :fitted], axis=1) > 0 for start in range(0, codes.shape[0], CHUNK)])
    rows = np.flatnonzero(varies)  # a record that is the same in all training people has no effect to estimate
    outside = {"sbayesrc": (sbayesrc, MINOR_ALLELE_FLOOR), "sbayesrc_plain": (lambda *data: sbayesrc(*data, annotated=False), MINOR_ALLELE_FLOOR), **rivals()}
    outside["ldpred2"] = (lambda codes, records, *rest: ldpred2(codes, records["centimorgans"] + CHROMOSOME_SPACING_CM * records["chromosome"], *rest), MINOR_ALLELE_FLOOR)
    if method in outside:
        fit, floor = outside[method]
        frequency = np.concatenate([codes[start : start + CHUNK, :fitted].mean(axis=1) for start in range(0, codes.shape[0], CHUNK)]) / 254
        rows = np.flatnonzero(varies & (np.minimum(frequency, 1 - frequency) >= floor))
        kept = {name: values if name in ("class_names", "annotation_names") else values[rows] for name, values in records.items()}
    intercept = None
    if method in outside:
        means, effects = fit(lambda part: codes[rows[part], :fitted], kept, covariates, outcome[:fitted], cores)
    elif method == "lasso":
        rows = np.arange(codes.shape[0])  # bigstatsr leaves the constant ones out itself
        effects, intercept = lasso(codes[:, :fitted], covariates, outcome[:fitted], kind == "binary", cores)
        means = np.zeros(rows.size)
    else:
        means, effects = ridge(codes[rows, :fitted], covariates, outcome[:fitted])
    score = np.zeros(test_covariates.shape[0])
    for start in range(0, rows.size, CHUNK):
        part = slice(start, start + CHUNK)
        score += effects[part] @ (codes[rows[part], fitted:] / 127.0 - means[part, None])
    result = {"genetic_mean": score}
    if intercept is not None:
        linear = intercept[0] + test_covariates @ intercept[1:] + score
        result["predictive_mean"] = 1 / (1 + np.exp(-linear)) if kind == "binary" else linear
    return result


def run_method(method: str, trait: str, cohort: pathlib.Path, root: pathlib.Path, cores: int) -> tuple[dict, dict[str, np.ndarray]]:
    """One method's seconds and peak GB, and its scores, from a process of its own."""
    if method == "svpgs":
        commit = compare_commits.Commit("HEAD", pathlib.Path(tempfile.mkdtemp(prefix="svpgs.", dir=root)))
        for people in (root / "tiny", cohort):  # the first fit compiles the kernels and is not counted
            work = pathlib.Path(tempfile.mkdtemp(prefix="work.", dir=commit.tree))
            steps = {"store": commit.run("store", people, work), **{step: commit.run(step, people, work, trait) for step in ("fit", "score")}}
        with np.load(work / "scores.npz") as scores:
            return ({"seconds": sum(step["seconds"] for step in steps.values()), "peak_gb": max(step["peak_gb"] for step in steps.values()), "steps": steps},
                    {name: values[:, 0] for name, values in scores.items() if values.ndim == 2})
    out = root / f"{method}.{trait}.npz"
    command = [sys.executable, "-m", "benchmarks.methods", "--worker", method, trait, str(cohort), str(out), str(cores)]
    measured, text = compare_commits.measured(command, root / f"{method}.{trait}.log", compare_commits.REPOSITORY, dict(os.environ))
    print("\n".join(line for line in text.splitlines() if line.startswith(f"{method}:")), flush=True)
    return measured, dict(np.load(out))


def main() -> None:
    if sys.argv[1:2] == ["--worker"]:
        method, trait, cohort, out, cores = sys.argv[2:]
        np.savez(out, **fit_and_score(method, trait, pathlib.Path(cohort), int(cores)))
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("methods", nargs="*", default=list(METHODS), help="a selection of " + ", ".join([*METHODS, *rivals()]))
    parser.add_argument("--size", choices=tuple(SIZES), default="small")
    parser.add_argument("--trait", choices=("quantitative", "binary", "both"), default="both")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=pathlib.Path, help="also write every number to this JSON file")
    arguments = parser.parse_args()
    if unknown := set(arguments.methods) - {*METHODS, *rivals()}:
        parser.error(f"unknown methods {sorted(unknown)}")
    traits, cores = ("quantitative", "binary") if arguments.trait == "both" else (arguments.trait,), len(os.sched_getaffinity(0))
    with tempfile.TemporaryDirectory(prefix="svpgs-bench.", ignore_cleanup_errors=True) as scratch:
        root, results = pathlib.Path(scratch), {}
        cohort = root / "cohort"
        summary = simulate(SIZES[arguments.size], arguments.seed, cohort)
        simulate(SIZES["tiny"], arguments.seed, root / "tiny")
        print(json.dumps(summary), flush=True)
        for trait in traits:
            rows, reference = [], None
            for method in arguments.methods:
                measured, scores = run_method(method, trait, cohort, root, cores)
                reference = scores if reference is None else reference
                row = {"method": method, **{name: value for name, value in measured.items() if isinstance(value, float)}, **compare_commits.evaluate(cohort, trait, scores)}
                errors = {} if scores is reference else compare_commits.difference(cohort, trait, scores, reference)["standard_errors"]
                rows.append({**row, "standard_errors_of_difference_from_first": errors, "steps": measured.get("steps")})
                shown = {name: value for name, value in row.items() if isinstance(value, float)}
                print(f"{trait} {method}: " + ", ".join(f"{name} {value:.4f}" + (f" (difference's se {errors[name]:.4f})" if name in errors else "") for name, value in shown.items()), flush=True)
            results[trait] = rows
        if arguments.out:
            arguments.out.write_text(json.dumps({"cohort": summary, "results": results}, indent=1))


if __name__ == "__main__":
    main()
