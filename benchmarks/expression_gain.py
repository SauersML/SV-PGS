"""What structural variants add to SV-PGS on the measured expression of ``expression.py``, by the rules of ``results/expression/README.md``.

    python -m benchmarks.contest fit --cohort $(python -m benchmarks.expression_gain genes FOLDER) --methods svpgs --commit COMMIT \
        --traits 'expression_s*' --limit 2400 --workers 4 --out RESULTS
    python -m benchmarks.expression_gain read FOLDER RESULTS --mage MAGE --vcf <the same panel> --ped <pedigree>

``genes`` names each gene's cohort with and without structural variants, in the study's order; ``--first 100`` takes the
first hundred genes. ``read`` turns the fits into the files of ``results/expression``: ``fits.tsv`` has a row for each fit,
``genes.tsv`` what the fitted SVs are like in the training people, and ``errors.tsv`` the squared errors of each family that
a gene is tested on. ``benchmarks.summarize`` makes ``summary.tsv`` and ``gains.tsv`` from these three alone.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks import contest
from benchmarks.expression import FIFTHS, measured_people
from benchmarks.expression_tagging import STRETCH, beyond_covariates, predicted_r2, to_unit_length, whole_family_folds

ARMS = {"without": ".no_svs", "with": ""}
FINAL = range(10, 20)  # these genes of each fifth, by their Ensembl id, are the contest's last comparison
DRAWS, SWAPS = 2000, 4000
FALSE_DISCOVERY_RATE = 0.10
NOTABLE = 0.01
READ_FIRST = 192
"""So many genes of the study's order were read before the expectation for the others was written."""
RESULTS = Path(__file__).with_name("results") / "expression"


def trait_of(cohort: Path) -> str:
    name, = (name.removesuffix(".npy") for name in zipfile.ZipFile(cohort / "traits.npz").namelist() if name.startswith("expression_s"))
    return name


def genes(folder: Path) -> list[Path]:
    """The study's genes in an order fixed by their names, so that the first ones are a fair sample of all."""
    fifths: dict[str, list[Path]] = {}
    for cohort in sorted(path for path in folder.glob("ENSG*") if path.suffix[1:].isdigit()):
        fifths.setdefault(trait_of(cohort), []).append(cohort)
    return sorted((cohort for cohorts in fifths.values() for place, cohort in enumerate(cohorts) if place not in FINAL),
                  key=lambda cohort: hashlib.sha256(f"sv gain/{cohort.name}".encode()).hexdigest())


def fit_rows(cohort: Path, results: Path) -> pd.DataFrame:
    """The rows of both fits as every experiment has them. The gene is the scenario, and r2 is that of the outcome."""
    text = contest.rows([cohort.with_name(cohort.name + ending) for ending in ARMS.values()], results, ["svpgs"], ["expression_s*"])
    rows = pd.read_csv(io.StringIO(text), sep="\t", dtype=str, keep_default_na=False)
    return rows.assign(scenario=cohort.name, heritability="", r2=rows["trait_r2_of_all"]).drop(columns=["trait_r2_of_all", "auc"])


def read_gene(cohort: Path, results: Path, family: np.ndarray, held_out: np.ndarray) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """A gene's rows of the three files. The last two are empty unless both fits ended."""
    rows, trait = fit_rows(cohort, results), trait_of(cohort)
    fits = {arm: results / f"{cohort.name}{ending}" / trait / "svpgs.npz" for arm, ending in ARMS.items()}
    if not all(path.exists() for path in fits.values()):
        return rows, {}, pd.DataFrame()
    people, records, outcome, fifth = np.load(cohort / "people.npz"), np.load(cohort / "records.npz"), np.load(cohort / "traits.npz")[trait], int(trait[-1])
    training, order = people["training"], np.argsort(held_out == fifth, kind="stable")  # as expression.py arranges a cohort's people
    if not np.array_equal(training, held_out[order] != fifth):
        raise SystemExit(f"{cohort} holds out other people than this pedigree gives")
    scores = {arm: dict(np.load(path)) for arm, path in fits.items()}
    design = np.column_stack([np.ones(outcome.size), people["covariates"]])
    alone = design[~training] @ np.linalg.lstsq(design[training], outcome[training], rcond=None)[0]
    label = np.unique(family[order][~training], return_inverse=True)[1]
    squares = {arm: np.bincount(label, (outcome[~training] - mean) ** 2) for arm, mean in {"covariates": alone, **{arm: score["predictive_mean"] for arm, score in scores.items()}}.items()}
    rows["explained"] = [f"{1 - squares[arm].sum() / squares['covariates'].sum():.6f}" for arm in ARMS]

    codes, effects = np.load(cohort / "codes.npy").astype(np.float64), scores["with"]["effects"]
    difference = effects @ codes[:, ~training] - scores["with"]["genetic_mean"]
    if np.ptp(difference) > 1e-6 * outcome.std():
        raise SystemExit(f"the effects of {cohort.name} do not give its scores")
    kinds = records["class_names"].astype(str)[records["kind"]]
    structural, position = np.char.startswith(kinds, "sv_"), records["position"].astype(np.int64)
    parts = {"": structural, **{f"_{kind}": kinds == kind for kind in np.unique(kinds[structural])}}
    codes, basis = codes[:, training], people["covariates"][training]
    fitted = beyond_covariates(np.array([effects[chosen] @ codes[chosen] for chosen in parts.values()]), basis)
    share = np.sum(fitted**2, axis=1) / np.sum(beyond_covariates(outcome[None, training], basis) ** 2)
    others = to_unit_length(beyond_covariates(codes[~structural], basis))
    r2 = np.minimum(predicted_r2(to_unit_length(fitted), others[others.any(axis=1)], whole_family_folds(family[order][training])), 1.0)
    largest = np.argmax(structural * np.abs(effects) * codes.std(axis=1))
    found = {"gene": cohort.name, "fifth": fifth, "center": (position.min() + position.max()) // 2, "svs": int(structural.sum()), "predicted": share[0] * r2[0],
             **{f"unpredicted{kind}": value for kind, value in zip(parts, share * (1 - r2))}, "largest": kinds[largest], "largest_position": position[largest], "largest_length": records["sv_length"][largest]}
    errors = pd.DataFrame([squares["covariates"], squares["without"] - squares["with"]], columns=[f"family_{number}" for number in range(label.max() + 1)])
    errors.insert(0, "quantity", ["covariates", "gain"])
    errors.insert(0, "gene", cohort.name)
    return rows, found, errors


def write(genes_read: list[tuple[pd.DataFrame, dict, pd.DataFrame]], out: Path) -> None:
    rows, found, errors = zip(*genes_read)
    pd.concat(rows).to_csv(out / "fits.tsv", sep="\t", index=False)
    pd.DataFrame([gene for gene in found if gene]).to_csv(out / "genes.tsv", sep="\t", index=False, float_format="%.5g")
    pd.concat(errors).round(4).to_csv(out / "errors.tsv", sep="\t", index=False, float_format="%.4g")


def discoveries(p: np.ndarray) -> np.ndarray:
    """Which tests pass Benjamini and Hochberg's false discovery rate."""
    order = np.argsort(p)
    passed = np.flatnonzero(p[order] <= FALSE_DISCOVERY_RATE * np.arange(1, p.size + 1) / p.size)
    found = np.zeros(p.size, dtype=bool)
    found[order[: passed.max() + 1 if passed.size else 0]] = True
    return found


def slopes(gain: np.ndarray, columns: np.ndarray, weight: np.ndarray) -> np.ndarray:
    root = np.sqrt(weight)[:, None]
    return np.linalg.lstsq(np.column_stack([np.ones(gain.size), columns]) * root, gain * root[:, 0], rcond=None)[0][1:]


def judged(base: np.ndarray, drop: np.ndarray, stretch: np.ndarray, *designs: np.ndarray) -> dict:
    """The gains of the genes and what is said of them, from the squared errors under the covariates alone and their drop
    once the SVs are there, both [families, genes]. The first row of the means and of each design's slopes is the
    estimate; the others come from families and stretches of the chromosome drawn again, each with replacement."""
    rng, (families, count), stretches = np.random.default_rng(0), base.shape, np.unique(stretch, return_inverse=True)[1]
    gain = drop.sum(axis=0) / base.sum(axis=0)
    drawn = rng.multinomial(families, np.full(families, 1 / families), DRAWS).astype(np.float64)
    gains = np.vstack([gain, (drawn @ drop) / (drawn @ base)])
    number = stretches.max() + 1
    weights = np.vstack([np.ones(count), rng.multinomial(number, np.full(number, 1 / number), DRAWS)[:, stretches]])
    swapped = rng.choice([-1.0, 1.0], (SWAPS, families)) @ drop / base.sum(axis=0)
    return {"gain": gain, "p": (1 + np.sum(np.abs(swapped) >= np.abs(gain) - 1e-15, axis=0)) / (1 + SWAPS), "means": np.average(gains, weights=weights, axis=1),
            "slopes": [np.array([slopes(values, design, weight) for values, weight in zip(gains, weights)]) for design in designs],
            "chance_above": np.mean(swapped > NOTABLE, axis=1), "chance_below": np.mean(swapped < -NOTABLE, axis=1)}


def findings(fits: pd.DataFrame, found: pd.DataFrame, errors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows of ``summary.tsv`` and ``gains.tsv`` on these genes."""
    families = {name: errors[errors["quantity"] == name].drop(columns=["gene", "quantity"]).to_numpy() for name in ("covariates", "gain")}
    # A gene's families are those of its fifth: they are other people in another fifth.
    width = families["gain"].shape[1]
    placed = {name: np.zeros((FIFTHS * width, len(found))) for name in families}
    for name, values in families.items():
        for gene, fifth in enumerate(found["fifth"]):
            placed[name][fifth * width : (fifth + 1) * width, gene] = np.nan_to_num(values[gene])
    used = placed["covariates"].any(axis=1)
    kinds = [name for name in found.columns if name.startswith("unpredicted_")]
    base, drop, stretch = placed["covariates"][used], placed["gain"][used], found["center"].to_numpy() // STRETCH
    said = judged(base, drop, stretch, found[["unpredicted", "predicted"]].to_numpy(), found[kinds].fillna(0.0).to_numpy())
    gain, sure = said["gain"], discoveries(said["p"])
    both = fits[fits["scenario"].isin(found["gene"])]
    of = {arm: both[both["variants"] == contest.RECORDS[ending][0]].set_index("scenario").loc[found["gene"]] for arm, ending in ARMS.items()}

    lines = []

    def say(quantity: str, value: float, draws: np.ndarray | None = None, chance: np.ndarray | None = None) -> None:
        line = {"quantity": quantity, "value": value, "low": np.nan, "high": np.nan, "standard_error": np.nan, "range": ""}
        if draws is not None:
            line |= {"standard_error": np.std(draws, ddof=1), "range": "95% interval, families and stretches drawn again"}
        elif chance is not None:
            line["range"] = "95% of what chance gives, the two fits swapped within families"
        if line["range"]:
            line["low"], line["high"] = np.percentile(chance if draws is None else draws, [2.5, 97.5])
        lines.append(line)

    say("genes with both fits", len(found))
    say("genes left out because a fit failed or took more than its time", fits["scenario"].nunique() - len(found))
    for arm in ARMS:
        say(f"fits {arm} SVs that ended without having converged", int((of[arm]["converged"] != "yes").sum()))
    for arm in ARMS:
        say(f"variance explained {arm} SVs, mean over genes", of[arm]["explained"].mean())
    say("gain from SVs, mean over genes", gain.mean(), said["means"][1:])
    settled = np.all([of[arm]["converged"] == "yes" for arm in ARMS], axis=0)
    if settled.any():
        say("gain from SVs, mean over the genes whose fits both converged", gain[settled].mean(), judged(base[:, settled], drop[:, settled], stretch[settled])["means"][1:])
    say("gain from SVs, median over genes", np.median(gain))
    say("gain from SVs in the contest's r2, mean over genes", (of["with"]["r2"] - of["without"]["r2"]).mean())
    say("genes with a sure gain", int(np.sum(sure & (gain > 0))))
    say("genes with a sure loss", int(np.sum(sure & (gain < 0))))
    say("share of the genes that gain more than 0.01 from SVs", np.mean(gain > NOTABLE), chance=said["chance_above"])
    say("share of the genes that lose more than 0.01 from SVs", np.mean(gain < -NOTABLE), chance=said["chance_below"])
    say("sum of all gains", gain.sum())
    say("sum of the twenty largest gains", np.sort(gain)[-20:].sum())
    say("sum of the twenty largest losses", np.sort(gain)[:20].sum())
    say("genes whose SV part that the other records do not predict passes 0.01", int(np.sum(found["unpredicted"] > NOTABLE)))
    for names, estimates in zip((["the SV part that the other records do not predict", "the SV part that they predict"],
                                 [f"the part of kind {kind.removeprefix('unpredicted_sv_')} that the other records do not predict" for kind in kinds]), said["slopes"]):
        for name, values in zip(names, estimates.T):
            say(f"slope of the gain on {name}", values[0], values[1:])
    by_gene = pd.DataFrame({"gene": found["gene"], "explained_without": of["without"]["explained"].to_numpy(), "explained_with": of["with"]["explained"].to_numpy(), "gain": gain, "p": said["p"], "sure": np.where(sure, "yes", "no")})
    return pd.DataFrame(lines), by_gene.sort_values(["p", "gene"])


NO_GAIN, WORSE_THAN_NOTHING = 0.001, ("ENSG00000093010.15", "ENSG00000184470.21")
"""A gain in r2 of at most this much either way counts as none. The genes of ``other_tools.tsv`` whose SV-PGS scores have a squared error more than a tenth above that of the covariates alone."""


def other_tools(genes: pd.DataFrame) -> pd.DataFrame:
    """For the genes chosen by what SV-PGS gains from the SVs, and again without WORSE_THAN_NOTHING: what each other tool gains there, and in how many in the same direction."""
    rows = []
    for which, kept in (("all", genes), ("without the two worst scores", genes[~genes["gene"].isin(WORSE_THAN_NOTHING)])):
        for group, members in (("gains", kept[kept["chosen_as"] == "gains"]), ("loses", kept[kept["chosen_as"] == "loses"]), ("both", kept)):
            gain = {tool: members[f"{tool}_with"] - members[f"{tool}_without"] for tool in ("sv_pgs", "bayesr", "ldpred2")}
            ways = {tool: np.sign(values.where(values.abs() > NO_GAIN, 0.0)) for tool, values in gain.items()}
            for tool in ("bayesr", "ldpred2"):
                rows.append({
                    "genes": which, "sv_pgs": group, "tool": tool, "count": len(members), "same_direction": int((ways[tool] == ways["sv_pgs"]).sum()), "none": int((ways[tool] == 0).sum()),
                    "opposite": int((ways[tool] * ways["sv_pgs"] < 0).sum()), "mean_gain": gain[tool].mean(), "sv_pgs_mean_gain": gain["sv_pgs"].mean(), "rank_correlation": gain[tool].corr(gain["sv_pgs"], method="spearman"),
                    "mean_r2": members[f"{tool}_with"].mean(), "sv_pgs_mean_r2": members["sv_pgs_with"].mean(),
                })
    return pd.DataFrame(rows)


def tables(folder: Path) -> dict[str, str]:
    """``summary.tsv``, with what was predicted, and ``gains.tsv``, one row for each gene, from the files that ``read`` wrote; and ``other_tools_summary.tsv``."""
    if not (folder / "fits.tsv").exists():
        return {}
    fits, found, errors, predicted = (pd.read_csv(folder / f"{name}.tsv", sep="\t") for name in ("fits", "genes", "errors", "predicted"))
    summary, gains = findings(fits, found, errors)
    others = fits["scenario"].unique()[READ_FIRST:]
    if np.isin(others, found["gene"]).any():
        apart = findings(fits[fits["scenario"].isin(others)], *(table[table["gene"].isin(others)].reset_index(drop=True) for table in (found, errors)))[0]
        summary = pd.concat([summary, apart.assign(quantity=f"the other {others.size} genes: " + apart["quantity"])])
    predicted = predicted.rename(columns={"expected": "predicted", "low": "predicted_low", "high": "predicted_high"})
    summary = summary.merge(predicted, on="quantity", how="left")
    summary = pd.concat([summary, predicted[~predicted["quantity"].isin(summary["quantity"])].assign(range="not measured")])
    made = {"summary.tsv": summary, "gains.tsv": gains}
    if (folder / "other_tools.tsv").exists():
        made["other_tools_summary.tsv"] = other_tools(pd.read_csv(folder / "other_tools.tsv", sep="\t"))
    return {name: table.to_csv(sep="\t", index=False, float_format="%.5g") for name, table in made.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("genes", "read"):
        step = steps.add_parser(name)
        step.add_argument("cohorts", type=Path)
        step.add_argument("--first", type=int)
    step.add_argument("results", type=Path)
    for name in ("mage", "vcf", "ped"):
        step.add_argument(f"--{name}", type=Path, required=True)
    step.add_argument("--out", type=Path, default=RESULTS)
    step.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    chosen = genes(args.cohorts)[: args.first]
    if args.step == "genes":
        print(*(f"{cohort}{ending}" for cohort in chosen for ending in ARMS.values()))
        return
    from cyvcf2 import VCF

    people = measured_people(args.mage, args.ped, VCF(args.vcf).samples)
    tried = [cohort for cohort in chosen if any((args.results / f"{cohort.name}{ending}").exists() for ending in ARMS.values())]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(read_gene, cohort, args.results, people["FamilyID"].to_numpy(str), people["held_out"].to_numpy()) for cohort in tried]
        write([job.result() for job in jobs], args.out)


if __name__ == "__main__":
    main()
