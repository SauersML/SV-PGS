"""The two arms and LDpred2-auto on the same held-out people: partial r^2 and AUC with 95% intervals, and paired differences.

Each person is scored by the model that left their fold out: by both arms (the score step's ``held_out_genetic``) and by
LDpred2 (aou_rivals.py's ldpred2_held_out.npz). Every value is made as the report makes it: partial r^2 given the trait's
covariates, the AUC of the score alone, family-clustered standard errors for given fitted models, folds weighted by their
people, and nothing shown for few people (``values_shown``). The errors leave out that folds share training people, so across
several folds they only describe. A difference is positive where the first-named score is the better.

The three scores must cover the same people wherever values are shown, so no count follows from this table less the
report's. A run that fits regions is compared region by region (the column "region").
"""
from __future__ import annotations

import argparse
import csv

import numpy as np

from all_of_us.config import ARMS, workspace_bindings
from all_of_us.effects import with_interval
from all_of_us.held_out import HeldOutCell, evaluated_counts, scored_folds
from all_of_us.held_out_comparison import Measured, auc, partial_r2s, weighted_sum
from all_of_us.mirror import mirrors
from all_of_us.output_tables import ARMS_AND_BASELINE, cases_text, values_shown
from all_of_us.people import read_cohort
from all_of_us.phenotypes import reportable_count
from all_of_us.pipeline import region_run
from all_of_us.run import Run, read_config
from all_of_us.score import read_scores
from sv_pgs.compute_budget import detect_compute_budget
from sv_pgs.config import TraitType

COLUMNS = ARMS_AND_BASELINE.columns
SCORES = (*ARMS, "ldpred2")
PAIRS = (("with_sv", "snv_indel"), ("snv_indel", "ldpred2"), ("with_sv", "ldpred2"))
"""The paired differences, each the first score's metric less the second's."""


def trait_rows(cohort, genetic: np.ndarray, trait: int) -> list[tuple[str, ...]]:
    """One trait's rows of COLUMNS but the region from ``genetic`` [SCORES, cohort rows], each score's held-out values
    (NaN elsewhere)."""
    name, binary = cohort.trait_names[trait], cohort.trait_types[trait] == TraitType.BINARY
    targets = cohort.targets[:, trait]
    observed = np.isfinite(targets) & np.any(np.isfinite(genetic), axis=0)
    folds = HeldOutCell(tuple(np.flatnonzero(observed & (cohort.folds == fold)) for fold in np.unique(cohort.folds[observed]).tolist()))
    selected = scored_folds(folds, targets, binary)
    count, cases = evaluated_counts(selected, targets, binary)
    counts = (reportable_count(count), cases_text(count, cases))
    shown = values_shown(count, cases)
    if shown and not all(np.all(np.isfinite(genetic[:, rows])) for rows in selected):
        raise ValueError(f"the arms and LDpred2 scored different held-out people of {name}, so their counts would differ by a few.")
    table: list[tuple[str, ...]] = []

    weights = np.array([rows.shape[0] for rows in selected]) / max(count, 1)

    def read(metric: str, rows: np.ndarray) -> list[Measured]:
        if metric == "pgs_partial_r2":
            covariates = cohort.covariates[np.ix_(rows, np.flatnonzero(cohort.covariate_columns[trait]))]
            return partial_r2s(targets[rows], genetic[:, rows], covariates, cohort.families[rows])
        return [auc(targets[rows], score, cohort.families[rows]) for score in genetic[:, rows]]

    for metric in ("pgs_partial_r2", "pgs_auc") if binary else ("pgs_partial_r2",):
        if not shown:
            table.extend((name, score, *counts, metric, "", "", "", "") for score in (*SCORES, *(f"{first} - {second}" for first, second in PAIRS)))
            continue
        found = {score: (metric, weighted_sum(folds, weights)) for score, folds in zip(SCORES, zip(*(read(metric, rows) for rows in selected)))}
        found |= {f"{first} - {second}": (f"delta_{metric}", found[first][1] - found[second][1]) for first, second in PAIRS}
        table.extend((name, score, *counts, shown_metric, *(f"{value:.6g}" for value in with_interval(one.estimate, one.standard_error)))
                     for score, (shown_metric, one) in found.items())
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="The run config the driver ran (its run directory holds the finished steps).")
    parser.add_argument("--scores", required=True, help="aou_rivals.py's ldpred2_held_out.npz of the same run.")
    parser.add_argument("--out", required=True, help="The aggregate table to write (COLUMNS, tab-separated).")
    parser.add_argument("--mirror", help="The run's mirror, gs://<bucket>/<prefix>, from which its finished steps come here where they are read.")
    args = parser.parse_args(argv)
    remote, bases = (None, []) if args.mirror is None else mirrors(args.mirror)
    config = read_config(args.config, remote)
    budget, bindings = detect_compute_budget(), workspace_bindings()
    regions = config.region_runs() or (("", config),)
    whole = Run(config, bindings, budget, {}, mirror=remote, bases=tuple(bases))
    scored = [(index, name, region_run(whole, region) if name else whole) for index, (name, region) in enumerate(regions)]
    scored = [(index, name, run) for index, name, run in scored if run.record("score") is not None]
    if not scored:
        print(f"{config.run_directory} holds no scored arms (its driver stopped before the score step): nothing to compare", flush=True)
        return 0
    cohort = read_cohort(whole)
    with np.load(args.scores, allow_pickle=False) as ldpred2:
        if (
            tuple(ldpred2["regions"].tolist()) != tuple(name for name, _region in regions)
            or tuple(ldpred2["research_ids"].tolist()) != cohort.research_ids or tuple(ldpred2["trait_names"].tolist()) != cohort.trait_names
        ):
            raise ValueError(f"{args.scores} holds another run's regions, cohort rows or traits than {config.run_directory}'s.")
        held_out = ldpred2["held_out_score"]
    table = [COLUMNS]
    for index, name, run in scored:
        scores, quarantined = read_scores(run), run.summary("score")["quarantined"]
        for trait in range(len(cohort.trait_names)):
            if cohort.trait_names[trait] in quarantined:
                # The score step left it out as unscorable (the report's quarantined.tsv): its arms have no held-out scores.
                print(f"{name or config.run_directory}: {cohort.trait_names[trait]} is quarantined: not compared", flush=True)
                continue
            genetic = np.vstack([scores.held_out_genetic[:, :, trait], held_out[index, None, :, trait]])
            table.extend((name, *row) for row in trait_rows(cohort, genetic, trait))
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, delimiter="\t").writerows(table)
    for row in table:
        print("\t".join(row), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
