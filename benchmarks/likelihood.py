"""A yes/no trait fitted with its own likelihood and as if its zeros and ones were measurements: which score is better, and which risks?

    python -m benchmarks.likelihood prepare --source COHORT --out FOLDER
    python -m benchmarks.contest fit --cohort FOLDER/complete FOLDER/missing --out RESULTS --traits '*_c5_*' --methods svpgs --commit COMMIT --workers 8 --limit 3600
    python -m benchmarks.likelihood table --cohorts FOLDER --out RESULTS > fits.tsv

``prepare`` takes the people, records and genetic values of a contest cohort with traits of few cases (``contest.prepare``) and draws new
traits: liability = genetic value (variance .05) + covariates + normal noise, and a case is a person above the threshold that gives the share of
cases. Three settings: ``plain``, no covariate says anything; ``predictive``, age, sex and the years somebody was observed explain a third of the
liability; ``missing``, the same with 15 % of the training people left out, more often those observed for few years. A setting's trait has the same
genetic values at every share of cases. Each trait is there twice, ``yesno`` as 0 and 1 and ``numbers`` as 1 and 2, which the package fits as a
measured trait: the same commit, people, records and covariates.

``table`` has a row for each trait with both fits. ``r2`` is that of the true genetic value beyond the covariates, in people neither fit saw, 0 for
a fit that failed or did not end. The risks are those a study reports: the fit's prediction through one logistic calibration on 1,000 of these people,
judged on the others against their true risks. ``saved`` is the log loss that takes off the covariates alone, ``auc_gain`` the AUC it adds to theirs,
``top`` the predicted over the true risk of the 5 % with the highest prediction, ``direct_`` the same for the yes/no fit's own risks."""
import argparse
import csv
import json
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import norm

from all_of_us.probability_calibration import FrozenCalibration
from benchmarks import compare_commits, methods

SHARES = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
SOURCES = tuple(product(("0.5", "1", "2", "5"), (300, 301)))
HERITABILITY, CALIBRATION, MISSING = 0.05, 1_000, 0.15
EFFECTS = {"age": 0.5, "sex": 0.25, "years": 0.3}
"""Of one standard deviation of each on the liability."""
SETTINGS = ("plain", "predictive", "missing")


def prepare(source: Path, out: Path) -> None:
    with np.load(source / "people.npz") as stored:
        covariates, names, training = stored["covariates"], [str(name) for name in stored["covariate_names"]], stored["training"]
    rng = np.random.default_rng(20261217)
    standard = lambda values: (values - values.mean()) / values.std()
    age, sex = (standard(covariates[:, names.index(name)]) for name in ("age", "sex"))
    years = standard(np.exp(0.6 * (0.4 * age + np.sqrt(1 - 0.4**2) * rng.normal(size=age.size))))
    level = brentq(lambda level: expit(level - years[training]).mean() - MISSING, -20, 20)
    seen = training & (rng.random(age.size) >= expit(level - years))
    covariates = np.column_stack([covariates, years])
    explained = EFFECTS["age"] * age + EFFECTS["sex"] * sex + EFFECTS["years"] * years
    traits: dict[str, dict[str, np.ndarray]] = {"complete": {}, "missing": {}}
    with np.load(source / "traits.npz") as stored:
        for (number, setting), (kind, architecture), share, (own, (cases, seed)) in product(enumerate(SETTINGS), enumerate(("sparse", "infinitesimal")), SHARES, enumerate(SOURCES)):
            genetic = stored[f"genetic_{architecture}_binary_{cases}_h0.05_s{seed}"]
            genetic = np.sqrt(HERITABILITY) * standard(genetic)
            known = genetic + (explained if setting != "plain" else 0.0)
            spread = np.sqrt(1 - HERITABILITY)
            threshold = brentq(lambda threshold: norm.sf((threshold - known) / spread).mean() - share, -20, 20)
            noise = np.random.default_rng([20261217, number, kind, round(1000 * share), own]).normal(size=known.size)
            outcome, name = (known + spread * noise > threshold).astype(float), f"{setting}_{architecture}_c{100 * share:g}_s{own}"
            traits["missing" if setting == "missing" else "complete"] |= {
                f"{name}_yesno": outcome, f"{name}_numbers": outcome + 1.0, f"genetic_{name}_yesno": genetic, f"genetic_{name}_numbers": genetic,
                f"genetic_risk_{name}_yesno": norm.sf((threshold - known) / spread),
            }
    for folder, held in (("complete", training), ("missing", seen)):
        (out / folder).mkdir(parents=True)
        for name in ("codes.npy", "records.npz"):
            os.link(source / name, out / folder / name)
        np.savez(out / folder / "people.npz", covariates=covariates, covariate_names=np.array([*names, "years"]), training=held, new=~training)
        np.savez(out / folder / "traits.npz", **traits[folder])
        print(f"{folder}: {held.sum()} people in training, {(~training).sum()} new ones, {len(traits[folder]) // 5} traits, each two ways")


def expected_auc(prediction: np.ndarray, risk: np.ndarray) -> float:
    """The AUC on average over the cases that people with these true risks could have become."""
    values, place = np.unique(prediction, return_inverse=True)
    cases, controls = (np.bincount(place, weights, minlength=values.size) for weights in (risk, 1 - risk))
    return float(cases @ (np.cumsum(controls) - controls / 2) / (cases.sum() * controls.sum()))


def judged(cohort: Path, name: str, way: str, out: Path) -> dict[str, float | str]:
    """One fit's columns, each beginning with its way."""
    result = out / cohort.name / f"{name}_{way}" / "svpgs.json"
    if not result.exists():
        return {f"{way}_ended": "not run"}
    run = json.loads(result.read_text())
    found: dict[str, float | str] = {"seconds": run.get("seconds", ""), "converged": run.get("converged", ""), "processor": run["processor"], "commit": run["commit"][:8]}
    if "failed" in run:
        return {f"{way}_{key}": value for key, value in (found | {"ended": "no", "r2": 0.0, "why": " ".join(run["failed"].split())[-160:]}).items()}
    with np.load(cohort / "people.npz") as people, np.load(cohort / "traits.npz") as traits, np.load(result.with_suffix(".npz")) as scores:
        new, scored = people["new"], ~people["training"]
        outcome, risk, genetic = (traits[f"{kind}{name}_yesno"][new] for kind in ("", "genetic_risk_", "genetic_"))
        covariates, trained = people["covariates"], people["training"]
        alone = methods.covariates_alone(covariates[trained], traits[f"{name}_yesno"][trained])
        score, prediction = (np.ravel(scores[key])[new[scored]] for key in ("genetic_mean", "predictive_mean"))
    covariates = covariates[new]
    plain, beyond, true = alone[0] + covariates @ alone[1:], compare_commits.score_beyond(covariates, score), compare_commits.beyond(covariates, genetic)
    direct = None
    if way == "yesno":
        prediction = direct = logit(np.clip(prediction, 1e-15, 1 - 1e-15))
    fitted, judged_on = np.arange(new.sum()) < CALIBRATION, np.arange(new.sum()) >= CALIBRATION
    loss = lambda log_odds: float((np.logaddexp(0, log_odds) - risk * log_odds)[judged_on].mean())

    def risks(log_odds: np.ndarray) -> dict[str, float]:
        chance = expit(log_odds)[judged_on]
        top = chance >= np.quantile(chance, 0.95)
        return {"saved": loss(plain) - loss(log_odds), "top": float(chance[top].mean() / risk[judged_on][top].mean())}

    found |= {
        "ended": "yes", "r2": float(np.corrcoef(beyond, true)[0, 1] ** 2) if beyond.any() else 0.0, "auc": expected_auc(beyond, risk),
        "auc_gain": expected_auc(prediction[judged_on], risk[judged_on]) - expected_auc(plain[judged_on], risk[judged_on]),
        "scored": str(bool(beyond.std() > 0)), **risks(FrozenCalibration.fit(prediction[fitted], outcome[fitted]).logits(prediction)),
        **({f"direct_{key}": value for key, value in risks(direct).items()} if direct is not None else {}),
    }
    return {f"{way}_{key}": value for key, value in found.items()}


def table(cohorts: Path, out: Path) -> None:
    rows = []
    for folder in ("complete", "missing"):
        with np.load(cohorts / folder / "people.npz") as people, np.load(cohorts / folder / "traits.npz") as traits:
            named = {name.removesuffix("_yesno"): int(traits[name][people["training"]].sum()) for name in traits.files if name.endswith("_yesno") and not name.startswith("genetic")}
        for name, cases in named.items():
            setting, architecture, share, seed = name.split("_")
            row = {"setting": setting, "architecture": architecture, "share": share[1:], "seed": seed[1:], "cases": cases}
            for way in ("yesno", "numbers"):
                row |= judged(cohorts / folder, name, way, out)
            if "not run" not in (row["yesno_ended"], row["numbers_ended"]):
                rows.append(row)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(sys.stdout, columns, delimiter="\t", lineterminator="\n", restval="")
    writer.writeheader()
    writer.writerows({key: f"{value:.5g}" if isinstance(value, float) else value for key, value in row.items()} for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make, show = commands.add_parser("prepare"), commands.add_parser("table")
    make.add_argument("--source", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    show.add_argument("--cohorts", type=Path, required=True)
    show.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        prepare(arguments.source, arguments.out)
    else:
        table(arguments.cohorts, arguments.out)


if __name__ == "__main__":
    main()
