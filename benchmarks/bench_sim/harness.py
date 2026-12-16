"""Runs a method on one simulated scenario and scores it.

    python -m benchmarks.bench_sim.harness run --method m.py --cohort <cohort/chr22> --scenario <dev/scenario_003> --arm beagle --out <results>
    python -m benchmarks.bench_sim.harness score --cohort ... --scenario ... --arm beagle --prediction <results/prediction.npz>

First run ``cohort``, ``annotations``, the arm's ``measurement*``, ``truth`` and ``principal_components``, in this order. A
method is a file with ``fit(train: TrainData) -> model``, whose ``model.score(test: ScoreData)`` gives each person's
prediction, or {"total", "structural"} with the part that TR and SV records carry. It sees observed codes, the variant
table, covariates, PCs and the training phenotype, never the truth. --drop-classes TR,SV leaves out those classes.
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
from scipy.stats import norm

from benchmarks.bench_sim.records import measured_records
from sv_pgs.held_out_comparison import auc_components, residualized

# Measurement arms: observed codes and their per-record quality, plus the label every result carries.
ARMS = {
    "beagle": ("observed_beagle.npy", "imputation_beagle.npz", "Beagle-imputed"),
    "truth": ("observed_truth.npy", "imputation_truth.npz", "true genotypes"),
}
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
        _observed=observed, _columns=train_columns, _records=records,
    )
    test = ScoreData(variants=table, covariates=covariates[test_columns], covariate_names=names,
                     _observed=observed, _columns=test_columns, _records=records)
    return train, test


def incremental_r2(outcome: np.ndarray, prediction: np.ndarray, covariates: np.ndarray) -> tuple[float, float]:
    """The R2 that the prediction adds to a linear regression on the covariates, and its slope there; 0 for a constant."""
    if np.ptp(prediction) == 0.0:
        return 0.0, 0.0
    base = np.column_stack([np.ones(outcome.size), covariates])
    residual, predicted = residualized(outcome, base), residualized(prediction, base)
    slope = float(residual @ predicted / (predicted @ predicted))
    centred = outcome - outcome.mean()
    return slope * float(residual @ predicted) / float(centred @ centred), slope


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
        result["auc"] = auc_components(outcome, total).auc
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
    """The squared partial correlation of the prediction with the true genetic value, and the value's slope on it (1 when
    calibrated). It leaves out the test people's noise, which on a weak trait is in every method's phenotype r2 alike."""
    if np.ptp(prediction) == 0.0:
        return 0.0, float("nan")
    base = np.column_stack([np.ones(genetic_value.size), covariates])
    genetic, predicted = residualized(genetic_value, base), residualized(prediction, base)
    shared = float(genetic @ predicted)
    return shared**2 / float((genetic @ genetic) * (predicted @ predicted)), shared / float(predicted @ predicted)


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
