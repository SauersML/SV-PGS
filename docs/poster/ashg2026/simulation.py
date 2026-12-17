"""The simulation study's numbers for the poster: every finished task of the power grid (benchmarks/power/grid.py, run on
bench-sim's 1000 Genomes chr22 cohort) collected into simulation_summary.json beside this file, which figures.py
and build_pptx.py read. Nothing here is from All of Us.

    SVPGS_POSTER_REMOTE=HOST:FOLDER uv run python docs/poster/ashg2026/simulation.py fetch     # copy the grid's results, then collect
    uv run python docs/poster/ashg2026/simulation.py collect   # collect the local copy again

The local copy lives outside the repository (LOCAL). Per grid point and training size the summary gives each method's
mean test AUC with its SE over replicates, the SV arm's mean AUC gain with a 95% interval, the share of replicates whose
one-sided paired DeLong test favours the SV arm at 0.05 with its Wilson interval, the truth's realized SV share of the
genetic variance, and the expected AUC of a PGS that captures the whole heritability (Daetwyler et al. 2008 accuracy,
Wray et al. 2010 AUC; benchmarks/power/expected.py). The genotype accuracy section gives the imputed SVs' and SNVs' dosage r^2 against their true genotypes by allele frequency
(benchmarks/power/imputation_accuracy.py) and, for the main scenarios, the SV arm's AUC gain when every variant is fitted
on its true genotype (the same scenarios run with grid.py --measurement truth) beside the gain on imputed genotypes. The
window section gives the same cells for the grid run on one chr22 window (WINDOW_GRID), on imputed and true genotypes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy import stats

from benchmarks.power.expected import Architecture, auc_of, liability_r2
from benchmarks.power.grid import CAUSAL_VARIANTS, HERITABILITY, POINTS, PREVALENCE, TRAIN_COUNTS
from benchmarks.power.uncertainty import rejection_summary

HERE = Path(__file__).resolve().parent
SUMMARY = HERE / "simulation_summary.json"
GRID = "grid2"
"""The cluster grid the poster reads: alpha = -0.38 (benchmarks/power/grid.py, FREQUENCY_ALPHA)."""
TRUTH_GRID = f"{GRID}-truth"
"""The same scenarios and replicates at the largest training size, every variant measured by its true genotype."""
TRUTH_POINTS = ("null", "sv_20pct", "sv_20pct_fold3", "deletion_positive", "multi_feature_positive", "tagged_sv",
                "tagged_sv_fold3", "common_sv")
WINDOW_GRID = "grid-window"
"""The grid on one 60,000-record chr22 window of the same cohort (tools/window_cohort.py on the cluster): the same
people, variants, imputation and truth model, with fits in minutes, so every point runs at every size with more
replicates."""
WINDOW_COHORT = "cohort-window60k"
LOCAL = Path.home() / "svpgs-bench" / f"poster-{GRID}"
TEST_PEOPLE = 10_000
CHR22_MORGANS = 0.839
"""chr22's genetic length in the cohort's map (0 to 83.9 cM)."""
EFFECTIVE_POPULATION = 10_000
"""The human effective population size of Goddard (2009)'s effective-segment count."""
ONE_SIDED = stats.norm.isf(0.05)


def effective_segments() -> float:
    """Independent chromosome segments on chr22, Me = 2 Ne L / ln(4 Ne L) (Goddard 2009): about 1,600. The accuracy
    model uses min(Me, causal variants) (Daetwyler et al. 2010), so at 200 causal variants Me does not enter."""
    product = EFFECTIVE_POPULATION * CHR22_MORGANS
    return 2.0 * product / math.log(4.0 * product)


def setting(point: str) -> dict:
    """The point's heritability, prevalence and expected causal count (grid.py's defaults unless the point sets them)."""
    values = POINTS[point]
    truth = values.get("truth", {})
    return {
        "h2": truth.get("h2", HERITABILITY), "prevalence": truth.get("prevalence", PREVALENCE),
        "causal": values.get("causal_variants", CAUSAL_VARIANTS), "sv_causal_fraction": values["sv_causal_fraction"],
        "sv_effect_fold": values["sv_effect_fold"],
    }


def expected_auc(point: str, train_count: int) -> float:
    """AUC of a PGS from ``train_count`` people capturing the point's whole liability heritability."""
    values = setting(point)
    architecture = Architecture(
        name=point, prevalence=values["prevalence"], heritability=values["h2"], sv_share=0.0, tagged_by_small=0.0,
        sv_imputation_r2=1.0, causal_variants=values["causal"], effective_segments=effective_segments(),
        training_people=train_count, test_people=TEST_PEOPLE,
    )
    return auc_of(liability_r2(values["h2"], architecture), values["prevalence"])


def mean_se(values) -> list[float]:
    values = np.asarray([value for value in values if value is not None and math.isfinite(value)], dtype=float)
    if values.size == 0:
        return [math.nan, math.nan]
    return [float(values.mean()), float(values.std(ddof=1) / math.sqrt(values.size)) if values.size > 1 else math.nan]


def interval(values) -> dict:
    values = [value for value in values if value is not None and math.isfinite(value)]
    mean, se = mean_se(values)
    critical = float(stats.t.ppf(0.975, len(values) - 1)) if len(values) > 1 else math.nan
    return {"mean": mean, "se": se, "lower": mean - critical * se, "upper": mean + critical * se,
            "replicates": len(values)}


def read_grid(folder: Path) -> tuple[list[dict], list[dict]]:
    """A grid copy's finished tasks and each arm's attempt record (grid.py writes one per arm job)."""
    results = [json.loads(path.read_text()) for path in sorted((folder / "tasks").glob("*/n*/replicate*/result.json"))]
    attempts = [json.loads(path.read_text()) for path in sorted((folder / "tasks").glob("*/n*/replicate*/*/attempt.json"))]
    return results, attempts


def collect(local: Path = LOCAL, target: Path = SUMMARY) -> Path:
    results, attempts = read_grid(local / "grid")
    if not results and not attempts:
        raise SystemExit(f"no grid results or attempts under {local / 'grid' / 'tasks'}")
    coverage = {}
    for attempt in attempts:
        cell = coverage.setdefault(attempt["point"], {}).setdefault(str(attempt["train_count"]), {})
        counts = cell.setdefault(attempt["arm"], {"completed": 0, "failed": 0, "running": 0})
        counts[attempt["status"]] += 1
    summary = {
        "source": "benchmarks/power/grid.py on bench-sim v7 chr22 (Beagle arm), on a computing cluster",
        "tasks": len(results),
        "coverage": coverage,
        "mean_interval": "Student t 95% interval across completed simulation replicates",
        "train_counts": list(TRAIN_COUNTS),
        "test_people": TEST_PEOPLE,
        "effective_segments": effective_segments(),
        "points": summarize(results, attempts),
        "genotype_accuracy": genotype_accuracy(local, results),
        "window": window_study(local),
    }
    temporary = target.with_suffix(".partial.json")
    temporary.write_text(json.dumps(summary, indent=1, allow_nan=True) + "\n")
    temporary.replace(target)
    return target


def window_study(local: Path) -> dict:
    """The same grid on one chr22 window (WINDOW_GRID), on imputed and on true genotypes: per point and training
    size the summary's cells, without the whole-chromosome expected AUC."""
    found = {}
    cohort = local / "public" / "window.json"
    if cohort.is_file():
        found["cohort"] = json.loads(cohort.read_text())
    for name, folder in (("imputed", "window"), ("true", "window-truth")):
        results, attempts = read_grid(local / folder)
        if results:
            found[name] = summarize(results, attempts, expected=False)
    return found


def summarize(results: list[dict], attempts: list[dict], expected: bool = True) -> dict:
    """Per grid point and training size: each method's mean AUC, the SV arm's gains and tests, and the truth's draw."""
    points: dict = {}
    for point in POINTS:
        rows = [result for result in results if result["point"] == point]
        if not rows:
            continue
        by_size = {}
        for train_count in sorted({row["train_count"] for row in rows}):
            group = [row for row in rows if row["train_count"] == train_count]
            valid = [row for row in group if math.isfinite(row["delta_auc"]) and math.isfinite(row["z"])]
            power = rejection_summary(sum(row["z"] > ONE_SIDED for row in valid), len(valid))
            valid_ldpred2 = [row for row in group if "z_vs_ldpred2" in row and math.isfinite(row["z_vs_ldpred2"])]
            valid_allvar = [row for row in group if "z_vs_ldpred2_allvar" in row and math.isfinite(row["z_vs_ldpred2_allvar"])]
            failed = {row["replicate"] for row in attempts if row["point"] == point and row["train_count"] == train_count and row["status"] == "failed"}
            by_size[str(train_count)] = {
                "replicates": len(group),
                "failed_replicates": len(failed - {row["replicate"] for row in group}),
                # SV-PGS fits scored without their convergence certificate, of the two SV-PGS fits per replicate
                "uncertified_fits": sum(len(row.get("uncertified_arms", [])) for row in group),
                "snv_indel_auc": mean_se(row["snv_indel_auc"] for row in group),
                "with_sv_auc": mean_se(row["with_sv_auc"] for row in group),
                "ldpred2_auc": mean_se(row.get("ldpred2_auc") for row in group),
                "delta_auc": interval(row["delta_auc"] for row in group),
                "delta_auc_vs_ldpred2": interval(row.get("delta_auc_vs_ldpred2") for row in group),
                "ldpred2_allvar_auc": mean_se(row.get("ldpred2_allvar_auc") for row in group),
                "ldpred2_allvar_replicates": len(valid_allvar),
                "auc_intervals": {key: interval(row.get(key) for row in group)
                                  for key in ("snv_indel_auc", "with_sv_auc", "ldpred2_auc", "ldpred2_allvar_auc")},
                "delta_auc_vs_ldpred2_allvar": interval(row.get("delta_auc_vs_ldpred2_allvar") for row in group),
                "power": power,
                "share_sv_beats_ldpred2": rejection_summary(sum(row["z_vs_ldpred2"] > ONE_SIDED for row in valid_ldpred2), len(valid_ldpred2)),
                "share_sv_beats_ldpred2_allvar": rejection_summary(sum(row["z_vs_ldpred2_allvar"] > ONE_SIDED for row in valid_allvar), len(valid_allvar)),
                "structural_share": mean_se(row["truth"]["structural_share"] for row in group),
                "causal_svs": mean_se(row["truth"]["causal_by_class"][3] for row in group),
                "causal_count": mean_se(row["truth"]["causal_count"] for row in group),
                "length_rho": mean_se(row.get("length_rho") for row in group),
                "deletion_over_insertion": mean_se(row.get("deletion_over_insertion") for row in group),
                "fit_seconds": {arm: mean_se(row["fit_seconds"][arm] for row in group if arm in row.get("fit_seconds", {}))[0]
                                for arm in ("snv_indel", "with_sv", "ldpred2_auto", "ldpred2_allvar")},
            }
            if expected:
                by_size[str(train_count)]["expected_auc"] = expected_auc(point, train_count)
        points[point] = {"setting": setting(point), "sizes": by_size}
        if expected:
            points[point]["expected_auc"] = {str(count): expected_auc(point, count) for count in TRAIN_COUNTS}
            # the AUC of the true genetic value itself, which no training size can pass
            points[point]["true_value_auc"] = auc_of(setting(point)["h2"], setting(point)["prevalence"])
    return points


def genotype_accuracy(local: Path, imputed: list[dict]) -> dict:
    """Dosage r^2 by allele frequency (the figs copy of imputation_accuracy.py's output), and per truth point at the
    largest size the AUC gain from adding SVs on imputed and on true genotypes, each over its completed replicates, with
    the paired difference (true minus imputed) over the replicates both finished."""
    found = {}
    accuracy = local / "public" / "imputation_accuracy.json"
    if accuracy.is_file():
        found["r2_by_frequency"] = json.loads(accuracy.read_text())
    true = [json.loads(path.read_text()) for path in sorted((local / "grid-truth" / "tasks").glob("*/n*/replicate*/result.json"))]
    largest = max(TRAIN_COUNTS)
    gains = {}
    for point in TRUTH_POINTS:
        by_measurement = {
            name: {row["replicate"]: row["delta_auc"] for row in rows
                   if row["point"] == point and row["train_count"] == largest and math.isfinite(row["delta_auc"])}
            for name, rows in (("imputed", imputed), ("true", true))
        }
        if not by_measurement["true"]:
            continue
        both = sorted(set(by_measurement["imputed"]) & set(by_measurement["true"]))
        tests = [row["z"] for row in true if row["point"] == point and row["train_count"] == largest
                 and math.isfinite(row["delta_auc"]) and math.isfinite(row.get("z", math.nan))]
        gains[point] = {
            "true_power": rejection_summary(sum(z > ONE_SIDED for z in tests), len(tests)),
            "imputed": interval(by_measurement["imputed"].values()),
            "true": interval(by_measurement["true"].values()),
            "true_minus_imputed": interval(by_measurement["true"][replicate] - by_measurement["imputed"][replicate] for replicate in both),
        }
    if gains:
        found["train_count"] = largest
        found["delta_auc"] = gains
    return found


def fetch(local: Path = LOCAL) -> None:
    """Copy the grid's and the true-genotype run's results (result.json, attempt.json) from the cluster, over the open
    SSH connection, plus the genotype accuracy by allele frequency. The copy mirrors the cluster: a result
    or attempt no longer there is deleted here (old-code fits moved to the cluster's archive-oldcode/ for refitting on
    current code would otherwise still be collected)."""
    remote = os.environ.get("SVPGS_POSTER_REMOTE", "")
    if not all(remote.partition(":")[::2]):
        raise SystemExit("set SVPGS_POSTER_REMOTE to the HOST:FOLDER that holds the grids' results")
    local.mkdir(parents=True, exist_ok=True)
    rules = ["--include=*/", "--include=result.json", "--include=attempt.json", "--exclude=*"]
    for grid, folder in ((GRID, "grid"), (TRUTH_GRID, "grid-truth"), (WINDOW_GRID, "window"), (f"{WINDOW_GRID}-truth", "window-truth")):
        # exit 24: a source file vanished mid-copy (an attempt.json replaced by its job); the next fetch reads it
        copied = subprocess.run(["rsync", "-a", "--delete", "--prune-empty-dirs", *rules, f"{remote}/{grid}/", str(local / folder)])
        if copied.returncode not in (0, 24):
            raise subprocess.CalledProcessError(copied.returncode, copied.args)
    subprocess.run(["rsync", "-a", f"{remote}/figs/", str(local / "public")], check=True)
    subprocess.run(["rsync", "-a", f"{remote}/{WINDOW_COHORT}/window.json", str(local / "public" / "window.json")], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("fetch", "collect"))
    parser.add_argument("--local", type=Path, default=LOCAL, help="the local copy of the grid's results")
    parser.add_argument("--summary", type=Path, default=SUMMARY, help="where the summary is written")
    arguments = parser.parse_args()
    if arguments.command == "fetch":
        fetch(arguments.local)
    print(collect(arguments.local, arguments.summary))


if __name__ == "__main__":
    main()
