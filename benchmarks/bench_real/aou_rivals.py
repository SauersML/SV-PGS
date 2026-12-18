"""Other methods beside an All of Us run's fit: their polygenic scores on the run's own cohort, store and split.

    python -m benchmarks.bench_real.aou_rivals --config CONFIG --out FOLDER [--methods ldpred2 lassosum2 ct] [--arms snv_indel with_sv]

The run decides the training and held-out people, the covariates, the dosages and the records, which are its snv_indel
arm's, or with ``--arms`` those of with_sv too. Each fold's GWAS and linkage disequilibrium are made once for all methods, by
``benchmarks/methods.py``:

- ``ldpred2``: LDpred2-auto, which needs no tuning.
- ``lassosum2``: lassosum2 at bigsnpr's default grid.
- ``ct``: clumping, and a threshold for the p-value (``CLUMP_R2``, ``THRESHOLDS``).

The last two choose their setting by the partial r^2 in a slice of the training families that their GWAS leaves out. No
held-out person enters a fit or a choice. A yes/no trait is fitted as 0 and 1.

Only LDpred2 runs unless ``--methods`` says otherwise, because the others cost more than they look. Seconds for a fold of 20,000
made-up training people and 30,000 records on 16 cores of an EPYC 7763, by the number of records within ``WINDOW_CM`` of each:

==================  =====  =====
records in reach    2,000  9,000
==================  =====  =====
LDpred2 alone          38     82
``ct`` adds             6      9
``lassosum2`` adds     26     48
==================  =====  =====

Not in these numbers: ``ct`` and ``lassosum2`` read the tuning people's dosages from the store once more, one pass for both.

FOLDER gets two files for each method: ``<method>.jsonl``, a line of aggregates per trait, and ``<method>_held_out.npz``, the
held-out people's scores by cohort row (``held_out_scores``). The scores stay in the workspace, and so do the copies in the
run's baseline directory (``--baselines``), which the report compares with both arms, and the folds' fits in ``--units``,
from which a task that was stopped goes on. ``--from-scores`` writes the baselines from FOLDER's scores without a fit. A run
that fits regions has every method fitted on each region's records in turn, and every line names its region.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import stats

from all_of_us.config import ARMS, workspace_bindings
from all_of_us.direct_sv import final_measurement_model, final_store
from all_of_us.fit import arm_log_reliability, fit_filtered
from all_of_us.held_out import write_baseline_scores
from all_of_us.held_out_comparison import partial_r2s, residualized, weighted_sum
from all_of_us.mirror import mirrors
from all_of_us.output_tables import cases_text, values_shown
from all_of_us.people import read_cohort
from all_of_us.small_counts import MINIMUM_REPORTED_PARTICIPANTS
from all_of_us.run import Run, STEP_NAMES, read_config
from benchmarks import methods
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.known_genes import add_gene_columns

BASELINES = {"ldpred2": "ldpred2_auto", "lassosum2": "lassosum2", "ct": "ct"}
"""The methods, and each one's name in the report."""
CLUMP_R2 = 0.1
THRESHOLDS = (5e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.5, 1.0)
TUNING_FRACTION = 0.2
MERGE_GAP = 64
"""Kept records this close in the store are read in one call: a compressed store unpacks a whole inner chunk for any row of it."""
MAX_SPAN = 4096
"""The most store rows one such read spans."""


def read_codes(store: DosageStore, records: np.ndarray, columns: np.ndarray, threads: int) -> np.ndarray:
    """Codes [records, columns] (dosage x 127) of rising ``records`` over rising store ``columns``. Close records share a call
    (``MERGE_GAP``, or the store's inner chunk where that is more), and the calls run on ``threads`` threads."""
    out = np.empty((records.size, columns.size), dtype=np.uint8)
    gap = max([MERGE_GAP, *(array.layout.inner_rows for arrays in getattr(store, "_arrays", ()) for array in arrays)])
    longest, spans, first = max(MAX_SPAN, 4 * gap), [], 0
    for index in range(1, records.size + 1):
        if index == records.size or records[index] - records[index - 1] >= gap or records[index] - records[first] >= longest:
            spans.append((first, index))
            first = index

    def read(span: tuple[int, int]) -> None:
        first, last = span
        start, stop = int(records[first]), int(records[last - 1]) + 1
        if stop - start == last - first:
            store.read_codes(start, stop, columns, out=out[first:last])
        else:
            out[first:last] = store.read_codes(start, stop, columns)[records[first:last] - start]

    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(read, spans))
    return out


class StoreView:
    """A trait's people in a store: row r is store record ``records[r]`` over the rising store columns ``columns``."""

    def __init__(self, store: DosageStore, records: np.ndarray, columns: np.ndarray, covariates: np.ndarray, phenotype: np.ndarray) -> None:
        table = store.variant_table
        self.store, self.records, self.columns = store, records, np.asarray(columns, dtype=np.int64)
        self.centimorgans = np.asarray(table.chromosome, dtype=np.float64)[records] * methods.CHROMOSOME_SPACING_CM + np.asarray(table.genetic_position_cm, dtype=np.float64)[records]
        if not np.all(np.diff(self.centimorgans) >= 0.0):
            raise ValueError("the records' genetic positions do not rise in store order within each chromosome.")
        self.covariates, self.phenotype = covariates, phenotype

    def codes(self, rows: np.ndarray) -> np.ndarray:
        """Codes [rows, columns] of rising ``rows``."""
        return read_codes(self.store, self.records[rows], self.columns, os.cpu_count() or 1)


def cohort_rows(cohort, rows: np.ndarray) -> np.ndarray:
    """The cohort's ``rows`` (a mask) as indices in store column order, the order of their view (``cohort_view``)."""
    rows = np.flatnonzero(rows)
    return rows[np.argsort(cohort.store_columns[rows], kind="stable")]


def cohort_view(store: DosageStore, records: np.ndarray, cohort, rows: np.ndarray, trait: int) -> StoreView:
    """The view of the cohort's ``rows`` (a mask) for ``trait``: its target and own covariates, in store column order."""
    rows = cohort_rows(cohort, rows)
    covariates = np.asarray(cohort.covariates[np.ix_(rows, np.flatnonzero(cohort.covariate_columns[trait]))], dtype=np.float64)
    return StoreView(store, records, cohort.store_columns[rows], covariates, np.asarray(cohort.targets[rows, trait], dtype=np.float64))


def scores_of(view: StoreView, means: np.ndarray, effects: np.ndarray) -> np.ndarray:
    """[people, columns of ``effects``]: the sum over the view's records of (dosage - training mean) x effect."""
    total = np.zeros((view.columns.size, effects.shape[1]))
    for start in range(0, view.records.size, methods.CHUNK):
        rows = np.arange(start, min(start + methods.CHUNK, view.records.size))
        total += (view.codes(rows).astype(np.float64) / 127.0 - means[rows, None]).T @ effects[rows]
    return total


def tuning_slice(families: np.ndarray, seed: Sequence[int]) -> np.ndarray:
    """Whether each person is in the tuning slice: every family is drawn with probability ``TUNING_FRACTION``, so relatives
    are on one side."""
    labels, inverse = np.unique(np.asarray(families), return_inverse=True)
    return np.random.default_rng(seed).random(labels.size)[inverse] < TUNING_FRACTION


def clump(p: np.ndarray, centimorgans: np.ndarray, band: np.ndarray) -> np.ndarray:
    """The index records: in rising p, each one that is left removes the records whose r^2 with it is above ``CLUMP_R2``."""
    lo, hi = methods.windows(centimorgans)
    offsets = np.r_[0, np.cumsum(hi - lo)]
    removed, index = np.zeros((2, p.size), dtype=bool)
    for record in np.argsort(p, kind="stable").tolist():
        if not removed[record]:
            index[record] = True
            correlations = np.asarray(band[offsets[record] : offsets[record + 1]], dtype=np.float64)
            removed[lo[record] : hi[record]] |= correlations**2 > CLUMP_R2
    return index


def fold_effects(train: StoreView, tuning: np.ndarray, wanted: Sequence[str], cores: int) -> tuple[np.ndarray, dict[str, tuple[list[str], np.ndarray]]]:
    """The records' mean dosages, and each method's settings with a column of effects for each. The methods that need
    tuning get the GWAS of the people outside ``tuning``; the linkage disequilibrium is everybody's."""
    read: dict[str, np.ndarray] = {}

    def codes(rows: np.ndarray) -> np.ndarray:
        read["codes"] = train.codes(rows)
        return read["codes"]

    tuned = set(wanted) - {"ldpred2"}
    everybody = methods.Marginal(codes, train.covariates, train.phenotype)
    others = methods.Marginal(lambda rows: np.compress(~tuning, read["codes"], axis=1), train.covariates[~tuning], train.phenotype[~tuning]) if tuned else None
    part_effects, part_errors = np.empty((2, train.records.size))

    def marginal(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        found = everybody(rows)
        if others is not None:
            _, part_effects[rows], part_errors[rows], _ = others(rows)
        return found

    found: dict[str, tuple[list[str], np.ndarray]] = {}
    with tempfile.TemporaryDirectory(prefix="rivals.", ignore_cleanup_errors=True) as directory:
        folder = pathlib.Path(directory)
        means, effects, errors = methods.write_band(marginal, train.centimorgans, folder)
        if "ct" in wanted:  # before R takes the band away
            p = np.where(np.isfinite(part_errors), 2.0 * stats.norm.sf(np.abs(part_effects / part_errors)), 2.0)
            index = clump(p, train.centimorgans, np.memmap(folder / "ld_values.bin", dtype="<f4", mode="r"))
            found["ct"] = [f"p<={threshold:g}" for threshold in THRESHOLDS], np.column_stack([np.where(index & (p <= threshold), part_effects, 0.0) for threshold in THRESHOLDS])
        if "ldpred2" in wanted:
            found["ldpred2"] = ["auto"], methods.fit_band("ldpred2", folder, effects, errors, train.phenotype.size, cores)
        if "lassosum2" in wanted:
            columns = methods.fit_band("lassosum2", folder, part_effects, part_errors, int((~tuning).sum()), cores)
            grid = [line.split("\t") for line in (folder / "grid.tsv").read_text().splitlines()[1:]]
            found["lassosum2"] = [f"delta={delta} lambda={float(penalty):.4g}" for penalty, delta in grid], columns
    return means, found


def best_setting(scores: np.ndarray, target: np.ndarray, covariates: np.ndarray) -> int:
    """The column of ``scores`` with the largest partial r^2, one that runs against the target counted as negative."""
    r2 = np.array([found.estimate for found in partial_r2s(target, scores.T, covariates, np.arange(target.shape[0]))])
    signed = np.sign(residualized(target, covariates) @ np.nan_to_num(scores)) * r2
    return int(np.argmax(np.where(np.isfinite(signed), signed, -np.inf)))


class FoldUnits:
    """Each fold's fit, kept in ``directory`` as it ends, in a file named by the digest of what it was fitted from. A file is
    written aside and renamed into place, so a reader sees a whole one or none; one that cannot be read is fitted again."""

    FILES = ("means", "effects", "settings", "scores")

    def __init__(self, directory: pathlib.Path, identity: Mapping[str, object]) -> None:
        self.directory, self.identity = pathlib.Path(directory), dict(identity)

    def path(self, **fit: object) -> pathlib.Path:
        content = json.dumps({**self.identity, **fit}, sort_keys=True)
        return self.directory / f"{hashlib.sha256(content.encode()).hexdigest()}.npz"

    def read(self, path: pathlib.Path) -> dict[str, np.ndarray] | None:
        try:
            with np.load(path, allow_pickle=False) as arrays:
                return {name: np.array(arrays[name]) for name in self.FILES}
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            return None

    def write(self, path: pathlib.Path, arrays: Mapping[str, np.ndarray]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        aside = path.with_name(f".{path.name}.{os.getpid()}")
        with open(aside, "wb") as handle:
            np.savez(handle, **{name: arrays[name] for name in self.FILES})
        os.replace(aside, path)


def _digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values)).hexdigest()


def run_identity(run: Run) -> dict[str, object]:
    """What every fold's fit reads beyond its own rows: the keys of the run's finished steps through the one whose store it
    reads (direct_sv's), the seed, and the code."""
    steps = STEP_NAMES[: STEP_NAMES.index("direct_sv") + 1]
    keys = {step: record["key"] for step in steps if (record := run.record(step)) is not None}
    code = hashlib.sha256(b"".join(pathlib.Path(source).read_bytes() for source in (__file__, methods.__file__, methods.SCRIPT)))
    return {"format": "aou-rivals-fold-v1", "steps": keys, "seed": int(run.config.seed), "code": code.hexdigest()}


def fold_fit(store: DosageStore, records: np.ndarray, cohort, trait: int, model: int, held: np.ndarray, wanted: Sequence[str], seed: int,
             units: FoldUnits | None) -> dict[str, np.ndarray]:
    """Each method's setting and its scores of the ``held`` people, in the order of their view: from the kept fit of
    ``model``, or fitted now and kept."""
    training = cohort.training[:, model]
    test, train = cohort_view(store, records, cohort, held, trait), cohort_view(store, records, cohort, training, trait)
    path = None if units is None else units.path(
        trait=cohort.trait_names[trait], model=int(model), methods=list(wanted), records=_digest(records), training=_digest(train.columns), held=_digest(test.columns),
    )
    if units is not None and path is not None:
        kept = units.read(path)
        if kept is not None and kept["scores"].shape == (test.columns.size, len(wanted)):
            return kept
    tuned, tuning = [method for method in wanted if method != "ldpred2"], np.zeros(train.columns.size, dtype=bool)
    if tuned:
        name = hashlib.sha256(cohort.trait_names[trait].encode()).digest()[:4]
        tuning = tuning_slice(cohort.families[cohort_rows(cohort, training)], [seed, int.from_bytes(name, "little")])
    means, found = fold_effects(train, tuning, wanted, os.cpu_count() or 1)
    best = dict.fromkeys(wanted, 0)
    if tuned:
        people = np.zeros(training.size, dtype=bool)
        people[cohort_rows(cohort, training)[tuning]] = True
        view = cohort_view(store, records, cohort, people, trait)
        scores = scores_of(view, means, np.hstack([found[method][1] for method in tuned]))
        for method, columns in zip(tuned, np.split(scores, np.cumsum([len(found[method][0]) for method in tuned])[:-1], axis=1)):
            best[method] = best_setting(columns, view.phenotype, view.covariates)
    fit = {"means": means, "effects": np.column_stack([found[method][1][:, best[method]] for method in wanted]),
           "settings": np.array([found[method][0][best[method]] for method in wanted])}
    fit["scores"] = scores_of(test, means, fit["effects"])
    if units is not None and path is not None:
        units.write(path, fit)
    return fit


def trait_scores(store: DosageStore, records: np.ndarray, cohort, trait: int, wanted: Sequence[str] = ("ldpred2",), seed: int = 0,
                 units: FoldUnits | None = None) -> tuple[list[dict[str, object]], np.ndarray, np.ndarray]:
    """Every method on each evaluated model's own training and held-out rows: its aggregate line, and the trait's held-out
    cohort rows with their scores [rows, methods], each person's by the model that left them out. As in the report, the
    folds' partial r^2 are averaged by their row counts; pooling scores of different scales would answer another question.
    Empty and suppressed cells start no fit, and ``cases_text`` decides whether a disease's cases are shown."""
    models = cohort.trait_models(trait) if hasattr(cohort, "trait_models") else (cohort.all_rows_model(trait),)
    evaluated = [(model, np.flatnonzero(cohort.held_out[:, model] & np.isfinite(cohort.targets[:, trait]))) for model in models]
    evaluated = [(model, rows) for model, rows in evaluated if rows.size]
    binary = hasattr(cohort, "trait_types") and cohort.trait_types[trait] == TraitType.BINARY

    def counts() -> tuple[int, int | None]:
        return sum(rows.size for _, rows in evaluated), int(sum(cohort.targets[rows, trait].sum() for _, rows in evaluated)) if binary else None

    count, cases = counts()
    if values_shown(count, cases):
        evaluated = [(model, rows) for model, rows in evaluated if
                     (min(int(cohort.targets[rows, trait].sum()), rows.size - int(cohort.targets[rows, trait].sum())) >= 2
                      if binary else np.ptp(cohort.targets[rows, trait]) > 0.0)]
        count, cases = counts()
    fits, held_rows = [], []
    if values_shown(count, cases):
        for model, rows in evaluated:
            held = np.zeros(cohort.targets.shape[0], dtype=bool)
            held[rows] = True
            fits.append(fold_fit(store, records, cohort, trait, model, held, wanted, seed, units))
            held_rows.append(cohort_rows(cohort, held))
    own = np.flatnonzero(cohort.covariate_columns[trait])
    lines = []
    for index, method in enumerate(wanted):
        folds = [partial_r2s(cohort.targets[rows, trait], fit["scores"][:, [index]].T, cohort.covariates[np.ix_(rows, own)], cohort.families[rows])[0]
                 for rows, fit in zip(held_rows, fits)]
        value = weighted_sum(folds, np.array([rows.size for rows in held_rows]) / sum(rows.size for rows in held_rows)).estimate if folds else np.nan
        line: dict[str, object] = {
            "trait": cohort.trait_names[trait],
            "held_out_rows": count if count == 0 or count >= MINIMUM_REPORTED_PARTICIPANTS else f"<{MINIMUM_REPORTED_PARTICIPANTS}",
            "variants": int(records.size),
            "pgs_partial_r2": value if np.isfinite(value) else None,
        }
        if binary:
            line["cases"] = cases_text(count, cases)
        if method != "ldpred2":
            line["settings"] = [str(fit["settings"][index]) for fit in fits]
        lines.append(line)
    return lines, np.concatenate([np.zeros(0, dtype=np.int64), *held_rows]), np.concatenate([np.zeros((0, len(wanted))), *(fit["scores"] for fit in fits)])


def held_out_scores(path: pathlib.Path, cohort, regions: Sequence[str], scores: np.ndarray, variants: np.ndarray) -> None:
    """Each held-out person's score by one method, [regions, cohort rows, traits] in the run's region order (one region, "",
    for a run without fit_regions) and the cohort's row and trait order (NaN where the person is not held out of the
    trait or its cell was not fitted), with the region names and the cohort's research IDs and trait names to check
    that order by, and each region's variant count."""
    with open(path, "wb") as handle:
        np.savez(
            handle, regions=np.array(regions), research_ids=np.array(cohort.research_ids), trait_names=np.array(cohort.trait_names),
            held_out_score=scores, variants=variants,
        )


def from_scores(path: pathlib.Path, cohort, regions: Sequence[tuple[str, object]]) -> np.ndarray:
    """An earlier run's held-out scores (``held_out_scores``), [regions, cohort rows, traits], refused unless they were
    written for these regions, cohort rows and traits in this order."""
    with np.load(path, allow_pickle=False) as saved:
        if (
            saved["regions"].tolist() != [name for name, _region in regions] or saved["research_ids"].tolist() != list(cohort.research_ids)
            or saved["trait_names"].tolist() != list(cohort.trait_names)
        ):
            raise ValueError(f"{path} holds another run's regions, cohort rows or traits.")
        return np.asarray(saved["held_out_score"], dtype=np.float64)


def write_baselines(name: str, regions: Sequence[tuple[str, object]], cohort, scores: np.ndarray) -> None:
    """Each region's held-out scores as the report reads a baseline (``write_baseline_scores``): ``name``.npz in its
    baseline directory."""
    for index, (_name, region) in enumerate(regions):
        path = region.baselines() / f"{name}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_baseline_scores(path, cohort, {trait_name: scores[index, :, trait] for trait, trait_name in enumerate(cohort.trait_names)})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="the run config the driver ran; its run directory holds the finished steps")
    parser.add_argument("--out", required=True, type=pathlib.Path, help="the folder that gets each method's aggregates and held-out scores")
    parser.add_argument("--methods", nargs="+", choices=BASELINES, default=["ldpred2"], help="the methods to fit (default ldpred2)")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["snv_indel"], help="whose records to fit; with_sv's files have _with_sv in their names (default snv_indel)")
    parser.add_argument("--baselines", type=pathlib.Path, help="the baseline directory the report reads (default the run config's)")
    parser.add_argument("--units", type=pathlib.Path, help="where each fold's fit is kept as it ends, and found again after a restart")
    parser.add_argument("--mirror", help="the run's mirror, gs://<bucket>/<prefix>, from which its finished steps come here where they are read")
    parser.add_argument("--from-scores", action="store_true", help="write the baselines from the held-out scores in --out, with no fit")
    args = parser.parse_args(argv)
    wanted = [method for method in BASELINES if method in args.methods]
    remote, bases = (None, []) if args.mirror is None else mirrors(args.mirror)
    config = read_config(args.config, remote)
    if "with_sv" in args.arms and getattr(config, "direct_sv", None) is not None:
        raise ValueError("the run adds direct SV calls to its store: with_sv would test them beside the imputed SVs.")
    run = Run(config, workspace_bindings(), detect_compute_budget(), {}, mirror=remote, bases=tuple(bases))
    units = None if args.units is None else FoldUnits(args.units, run_identity(run))
    cohort = read_cohort(run)
    if args.baselines is not None:
        config = dataclasses.replace(config, baseline_directory=args.baselines)
    regions = config.region_runs() or (("", config),)
    names = [name for name, _region in regions]
    if args.from_scores:
        for arm, method in ((arm, method) for arm in args.arms for method in wanted):
            suffix = "" if arm == "snv_indel" else f"_{arm}"
            write_baselines(BASELINES[method] + suffix, regions, cohort, from_scores(args.out / f"{method}{suffix}_held_out.npz", cohort, regions))
        return 0
    measurement = run.bindings.load_measurement_model(final_measurement_model(run))
    with final_store(run) as store:
        add_gene_columns(store)  # the fit's limits differ for variants that break a gene
        table = store.variant_table
        for arm in args.arms:
            suffix = "" if arm == "snv_indel" else f"_{arm}"
            lines: dict[str, list[str]] = {method: [] for method in wanted}
            scores = np.full((len(wanted), len(regions), len(cohort.research_ids), len(cohort.trait_names)), np.nan)
            variants = np.zeros(len(regions), dtype=np.int64)
            for index, (name, region) in enumerate(regions):
                kept = fit_filtered(
                    table, store.n_samples, measurement.log_reliability, *config.fit_floors(), config.fit_variant_sites, region.fit_region,
                )
                records = np.flatnonzero(np.isfinite(arm_log_reliability(table, kept, arm)))
                variants[index] = records.size
                for trait in range(len(cohort.trait_names)):
                    found, rows, score = trait_scores(store, records, cohort, trait, wanted, int(config.seed), units)
                    scores[:, index, rows, trait] = score.T
                    for method, line in zip(wanted, found):
                        lines[method].append(json.dumps({"region": name, **line} if name else line))
                        print(f"{method}{suffix}: {lines[method][-1]}", flush=True)
            for method, values in zip(wanted, scores):
                held_out_scores(args.out / f"{method}{suffix}_held_out.npz", cohort, names, values, variants)
                write_baselines(BASELINES[method] + suffix, regions, cohort, values)
                (args.out / f"{method}{suffix}.jsonl").write_text("\n".join(lines[method]) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
