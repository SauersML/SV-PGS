"""bench-sim harness: runs a submitted method on one scenario and scores it.

Submission contract (a Python file passed with --method):

    def fit(train: TrainData) -> model
    model.score(test: ScoreData) -> np.ndarray [n_test]  or  {"total": [n_test], "structural": [n_test]}

"structural" (optional) is the part of the prediction carried by TR+SV columns; the harness uses it for
SV credit. Methods only ever see observed codes, the public variant table, covariates, PCs and the
training phenotype. Truth lives outside their reach.

    python harness.py run --method m.py --cohort <cohort/chr22> --scenario <dev/scenario_003> --out <results/...>
    python harness.py score --cohort ... --scenario ... --prediction <results/.../prediction.npz>

--drop-classes TR,SV runs the method on the same measured records less those classes (the SV ablation: the method's
all-variant fit against its fit on the identical record set without the structural records).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import resource
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata

from benchmarks.bench_sim.records import measured_records

CODES_PER_DOSAGE = 127
# Measurement arms: observed codes and their per-record quality, plus the label every result carries.
ARMS = {
    "glimpse2": ("observed.npy", "imputation.npz", "GLIMPSE2-imputed"),
    "beagle": ("observed_beagle.npy", "imputation_beagle.npz", "Beagle-imputed"),
    # novel-measure's Rao-Blackwellised TR/SV columns built from the Beagle arm's phased simple-site input and
    # the panel only; SNV/INDEL rows are the Beagle arm's. Assembled by bench-sim after an input audit.
    "beagle_rb": ("observed_beagle_rb.npy", "imputation_beagle_rb.npz", "Beagle-imputed + RB structural columns (novel-measure)"),
    # A flagged fifth of the training samples observed at their true genotypes (PREREG amendment 8).
    "beagle_truthhalf": ("observed_beagle_truth.npy", "imputation_beagle.npz", "Beagle-imputed with a true-genotype training half"),
    # The Beagle arm plus a simulated read-depth copy-number channel on DEL/DUP records (PREREG amendment 10).
    "beagle_readcn": ("observed_beagle.npy", "imputation_beagle.npz", "Beagle-imputed + read-depth CN likelihoods"),
    # Every measured record observed at its true genotype (measurement_truth.py): the arm that isolates the
    # method's recovery of a known genetic architecture from the imputation arms' measurement loss.
    "truth": ("observed_truth.npy", "imputation_truth.npz", "true genotypes"),
    # True SNVs and indels; repeats and SVs measured with error or not at all (``prior_truth --measured``).
    "measured": ("observed_measured.npy", "imputation_measured.npz", "SVs and repeats measured with error"),
}
TRUTH_HALF_ARMS = {"beagle_truthhalf": "truth_half.npy"}
READ_ARMS = ("beagle_readcn",)


@dataclass
class ReadEvidence:
    """Read-depth genotype likelihoods on DEL/DUP records. rows index codes()' row space; likelihoods(indices)
    returns phred-scaled PL uint8 [len(indices), samples, 3] for ALT counts 0, 1, 2 (min-normalized)."""
    rows: np.ndarray
    _pl: np.ndarray = field(repr=False)
    _columns: np.ndarray = field(repr=False)

    def likelihoods(self, indices) -> np.ndarray:
        return np.asarray(self._pl[indices])[:, self._columns, :]


def read_evidence(cohort: Path, scenario: Path, arm: str, records: np.ndarray, columns: np.ndarray) -> ReadEvidence:
    """Dev scenarios get the public draw of the read channel; sealed scenarios get the sealed draw."""
    if arm not in READ_ARMS:
        return ReadEvidence(rows=np.zeros(0, dtype=np.int64), _pl=np.zeros((0, 0, 3), dtype=np.uint8), _columns=columns)
    draw = "sealed" if scenario.parent.name.startswith("sealed") else "dev"
    directory = cohort.parent.parent / "sealed" if draw == "sealed" else cohort
    channel = np.load(directory / f"readcn_{draw}.npz")
    return ReadEvidence(rows=np.searchsorted(records, channel["rows"]), _pl=np.load(directory / f"readcn_{draw}_pl.npy", mmap_mode="r"),
                        _columns=columns)
VARIANT_FIELDS = ("pos", "cm", "cls", "len_change", "ref_len", "alt_len")
ANNOTATION_FIELDS = ("in_gene", "in_exon", "log_tss_distance", "in_repeat", "repeat_locus", "log_sv_length")


def _selected_codes(observed: np.ndarray, records: np.ndarray, columns: np.ndarray, rows) -> np.ndarray:
    """Read just the requested records and samples, without copying every sample in those records first."""
    return np.asarray(observed[records[rows][..., None], columns])


@dataclass
class TrainData:
    """Training view. codes(rows) returns observed uint8 codes (dosage = code / 127) for training samples."""
    variants: dict
    covariates: np.ndarray
    covariate_names: tuple
    phenotype: np.ndarray
    trait_type: str
    prevalence: float | None
    cores: int
    truth_half: np.ndarray
    reads: "ReadEvidence"
    _observed: np.ndarray = field(repr=False)
    _columns: np.ndarray = field(repr=False)
    _records: np.ndarray = field(repr=False)

    @property
    def n_variants(self) -> int:
        return int(self._records.size)

    @property
    def n_samples(self) -> int:
        return int(self._columns.size)

    def codes(self, rows) -> np.ndarray:
        return _selected_codes(self._observed, self._records, self._columns, rows)

    def codes_identity(self) -> str:
        """What determines every code ``codes`` returns: the observed file (its resolved path, size and modification time,
        which any rewrite changes) and the records and samples read from it."""
        source = Path(self._observed.filename).resolve()
        status = source.stat()
        digest = hashlib.sha256()
        digest.update(json.dumps([str(source), status.st_size, status.st_mtime_ns]).encode())
        for indices in (self._records, self._columns):
            values = np.ascontiguousarray(indices, dtype=np.int64)
            digest.update(json.dumps(values.shape).encode())
            digest.update(values.tobytes())
        return digest.hexdigest()


@dataclass
class ScoreData:
    variants: dict
    covariates: np.ndarray
    covariate_names: tuple
    reads: "ReadEvidence"
    _observed: np.ndarray = field(repr=False)
    _columns: np.ndarray = field(repr=False)
    _records: np.ndarray = field(repr=False)

    @property
    def n_variants(self) -> int:
        return int(self._records.size)

    @property
    def n_samples(self) -> int:
        return int(self._columns.size)

    def codes(self, rows) -> np.ndarray:
        return _selected_codes(self._observed, self._records, self._columns, rows)


def public_variant_table(cohort: Path, arm: str) -> dict:
    variants = np.load(cohort / "variants.npz")
    annotations = np.load(cohort / "annotations.npz")
    imputation = np.load(cohort / ARMS[arm][1])
    records = np.flatnonzero(measured_records(cohort))
    table = {name: variants[name][records] for name in VARIANT_FIELDS}
    table.update({name: annotations[name][records] for name in ANNOTATION_FIELDS})
    table["imputation_info"] = imputation["info"][records]
    table["class_names"] = np.array(["SNV", "INDEL", "TR", "SV"])
    return table


def drop_classes(records: np.ndarray, table: dict, dropped: tuple) -> tuple[np.ndarray, dict]:
    """The records and public table without the records of the classes named in ``dropped`` (table["class_names"])."""
    codes = [int(np.flatnonzero(table["class_names"] == name)[0]) for name in dropped]
    kept = ~np.isin(table["cls"], codes)
    return records[kept], {name: values if name == "class_names" else values[kept] for name, values in table.items()}


def covariate_matrix(cohort: Path, arm: str) -> tuple[np.ndarray, tuple]:
    samples = np.load(cohort / "samples.npz")
    pcs = np.load(cohort / f"pcs_{arm}.npz")["pcs"]
    age = samples["age"]
    matrix = np.column_stack([samples["sex"], (age - age.mean()) / age.std(), samples["batch"], pcs])
    names = ("sex", "age", "batch", *[f"pc{index + 1}" for index in range(pcs.shape[1])])
    return matrix, names


def load_method(path: Path):
    spec = importlib.util.spec_from_file_location("submission", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(
    method: Path, cohort: Path, scenario: Path, out: Path, cores: int, arm: str, dropped: tuple = (), train_count: int | None = None,
    train_seed: int = 0,
):
    """Fit ``method`` on the scenario's training samples, score the test samples, write the prediction and meta, and
    return the fitted model. ``train_count`` fits on that many training samples, drawn without replacement by
    ``train_seed`` (the power study's sample-size sweep, benchmarks/power/grid.py); None fits on every one."""
    train, test = views(cohort, scenario, cores, arm, dropped, train_count, train_seed)
    module = load_method(method)
    started = time.time()
    model = module.fit(train)
    write_prediction(model, test, out, time.time() - started, method=str(method), scenario=str(scenario), cores=cores,
                     measurement=ARMS[arm][2], dropped_classes=list(dropped), train_count=int(train.n_samples), train_seed=train_seed,
                     **certification(model))
    return model


def certification(model) -> dict:
    """The fit's certification verdict for its meta, where the method records one (``profile["acceptance"]``)."""
    verdict = getattr(model, "profile", {}).get("acceptance")
    return {} if verdict is None else {"certified": bool(verdict["accepted"]),
                                       "certification_issues": sorted({i["code"] for i in verdict["issues"] if i["severity"] == "fatal"})}


def write_prediction(model, test: ScoreData, out: Path, fit_seconds: float, **meta) -> None:
    """Score the test samples with a fitted model and write its prediction and meta (``meta`` plus the fit's and the
    scoring's seconds and the process's peak resident set)."""
    started = time.time()
    prediction = model.score(test)
    if not isinstance(prediction, dict):
        prediction = {"total": prediction}
    if "total" not in prediction:
        raise ValueError("A benchmark prediction must contain the total score")
    prediction = {key: np.asarray(value, dtype=np.float64) for key, value in prediction.items()}
    for name, values in prediction.items():
        if values.shape != (test.n_samples,) or not np.all(np.isfinite(values)):
            raise ValueError(f"Prediction {name!r} must contain one finite score per test sample")
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / "prediction.partial.npz"
    np.savez(temporary, **prediction)
    temporary.replace(out / "prediction.npz")
    meta |= {"fit_seconds": fit_seconds, "score_seconds": time.time() - started,
             "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def views(
    cohort: Path, scenario: Path, cores: int, arm: str, dropped: tuple = (), train_count: int | None = None, train_seed: int = 0,
) -> tuple[TrainData, ScoreData]:
    """The training and test views ``run`` hands a method: the arm's observed codes of the measured records less the
    ``dropped`` classes, the training samples (``train_count`` of them drawn without replacement by ``train_seed``, or
    all), their covariates and the scenario's phenotype."""
    if dropped and arm in READ_ARMS:
        raise ValueError(f"the {arm} arm's read channel is on structural records; it has no class-withheld run")
    samples = np.load(cohort / "samples.npz")
    is_test = samples["is_test"]
    train_columns, test_columns = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    if train_count is not None:
        if not 0 < train_count <= train_columns.size:
            raise ValueError(f"train_count must lie in 1..{train_columns.size}")
        train_columns = np.sort(np.random.default_rng(train_seed).choice(train_columns, size=train_count, replace=False))
    observed = np.load(cohort / ARMS[arm][0], mmap_mode="r")
    records = np.flatnonzero(measured_records(cohort))
    records, table = drop_classes(records, public_variant_table(cohort, arm), dropped)
    covariates, names = covariate_matrix(cohort, arm)
    params = json.loads((scenario / "scenario.json").read_text())["params"]
    phenotype = np.load(scenario / "truth.npz")["phenotype"]
    train = TrainData(
        variants=table, covariates=covariates[train_columns], covariate_names=names, phenotype=phenotype[train_columns].copy(),
        trait_type="binary" if params["binary"] else "quantitative",
        prevalence=params["prevalence"] if params["binary"] else None, cores=cores,
        truth_half=(np.load(cohort / TRUTH_HALF_ARMS[arm])[train_columns] if arm in TRUTH_HALF_ARMS
                    else np.zeros(train_columns.size, dtype=bool)),
        reads=read_evidence(cohort, scenario, arm, records, train_columns),
        _observed=observed, _columns=train_columns, _records=records,
    )
    test = ScoreData(variants=table, covariates=covariates[test_columns], covariate_names=names,
                     reads=read_evidence(cohort, scenario, arm, records, test_columns),
                     _observed=observed, _columns=test_columns, _records=records)
    return train, test


def incremental_r2(outcome: np.ndarray, prediction: np.ndarray, covariates: np.ndarray) -> tuple[float, float]:
    """R2 gain of adding the prediction to an OLS on covariates (test samples), and the prediction's slope."""
    base = np.column_stack([np.ones(outcome.size), covariates])

    def fit(design: np.ndarray) -> tuple[float, np.ndarray]:
        coefficients, *_ = np.linalg.lstsq(design, outcome, rcond=None)
        residual = outcome - design @ coefficients
        centred = outcome - outcome.mean()
        return 1.0 - residual @ residual / (centred @ centred), coefficients

    r2_base, _ = fit(base)
    r2_full, coefficients = fit(np.column_stack([base, prediction]))
    return r2_full - r2_base, float(coefficients[-1])


def auc(outcome: np.ndarray, score: np.ndarray) -> float:
    ranks = rankdata(score, method="average")
    positives = outcome > 0.5
    count_positive = positives.sum()
    count_negative = score.size - count_positive
    if not count_positive or not count_negative:
        raise ValueError("AUC requires both positive and negative outcomes.")
    return float((ranks[positives].sum() - count_positive * (count_positive + 1) / 2) / (count_positive * count_negative))


def score(cohort: Path, scenario: Path, prediction_path: Path, arm: str) -> dict:
    samples = np.load(cohort / "samples.npz")
    is_test = samples["is_test"]
    test_columns = np.flatnonzero(is_test)
    covariates, _ = covariate_matrix(cohort, arm)
    record = json.loads((scenario / "scenario.json").read_text())
    params = record["params"]
    truth = np.load(scenario / "truth.npz")
    outcome = truth["phenotype"][test_columns]
    prediction = np.load(prediction_path)
    total = prediction["total"]
    result: dict = {"scenario": scenario.name, "measurement": ARMS[arm][2]}
    gain, slope = incremental_r2(outcome, total, covariates[test_columns])
    result["incremental_r2"] = gain
    result["calibration_slope"] = slope
    if params["binary"]:
        prevalence = params["prevalence"]
        height = norm.pdf(norm.ppf(1.0 - prevalence))
        result["liability_r2"] = gain * prevalence * (1.0 - prevalence) / height**2
        result["auc"] = auc(outcome, total)
    groups = samples["group"][test_columns]
    names = samples["group_names"]
    for index, name in enumerate(names):
        members = groups == index
        if members.sum() > covariates.shape[1] + 2:
            result[f"r2_{name}"] = incremental_r2(outcome[members], total[members], covariates[test_columns][members])[0]
    if "structural" in prediction.files and np.var(total) > 0:
        result["structural_share_predicted"] = float(np.cov(prediction["structural"], total)[0, 1] / np.var(total, ddof=1))
    result["structural_share_truth"] = record["summary"]["structural_share"]
    result["oracle_r2"] = incremental_r2(outcome, truth["genetic_value"][test_columns], covariates[test_columns])[0]
    result["genetic_r2"], result["genetic_slope"] = genetic_accuracy(truth["genetic_value"][test_columns], total, covariates[test_columns])
    return result


def genetic_accuracy(genetic_value: np.ndarray, prediction: np.ndarray, covariates: np.ndarray) -> tuple[float, float]:
    """The prediction against the simulated genetic value itself, both beyond the covariates: the squared partial
    correlation and the slope of the genetic value on the prediction (1 = calibrated on the genetic scale).

    On the phenotype the test people's non-genetic part enters every method's score: on the polygenic scenario 001
    (h2 0.046, 10,000 test people) 40-45% of each method's covariance with the phenotype was covariance with that
    noise, correlated across methods, so phenotype r2 differences there were mostly the draw. The genetic value has no
    such term; it is the simulation's noise-free measure of what each method learned, and the phenotype r2 stays the
    one comparable with real data."""
    base = np.column_stack([np.ones(genetic_value.size), covariates])

    def residual(values: np.ndarray) -> np.ndarray:
        coefficients, *_ = np.linalg.lstsq(base, values, rcond=None)
        return values - base @ coefficients

    genetic, predicted = residual(np.asarray(genetic_value, dtype=np.float64)), residual(np.asarray(prediction, dtype=np.float64))
    if not np.any(predicted):
        return 0.0, float("nan")
    correlation = float(genetic @ predicted / np.sqrt((genetic @ genetic) * (predicted @ predicted)))
    return correlation * correlation, float(genetic @ predicted / (predicted @ predicted))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--method", required=True)
    run_parser.add_argument("--cohort", required=True)
    run_parser.add_argument("--scenario", required=True)
    run_parser.add_argument("--out", required=True)
    run_parser.add_argument("--cores", type=int, default=16)
    run_parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    run_parser.add_argument("--drop-classes", default="", help="comma-separated classes to withhold, e.g. TR,SV")
    score_parser = sub.add_parser("score")
    score_parser.add_argument("--cohort", required=True)
    score_parser.add_argument("--scenario", required=True)
    score_parser.add_argument("--prediction", required=True)
    score_parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(Path(args.method), Path(args.cohort), Path(args.scenario), Path(args.out), args.cores, args.arm,
            tuple(name for name in args.drop_classes.split(",") if name))
    else:
        print(json.dumps(score(Path(args.cohort), Path(args.scenario), Path(args.prediction), args.arm), indent=1))


if __name__ == "__main__":
    main()
