"""The tables of benchmarks/results/ceilings: from the output of ``ceiling`` and, beside it, from fits of the same traits by ``arms``.

    python -m benchmarks.prior_study.ceiling_tables --cohort <cohort/chr22> --ceilings <ceilings.jsonl>... --commit <their commit> \
        --fits <arms' --out> --fits-svs <sv_gain's svs.tsv> --fits-commit <their commit> --out benchmarks/results/ceilings

- ``fits.tsv`` and ``compare.tsv`` in the form of benchmarks/results/README.md. ``exact posterior`` is the best score, with all
  records, without the SVs or with the SVs guessed; it counts as converged where its two chains' r2 differ by less than
  ``SETTLED``. ``sv_share`` is the part of the trait's genetic variance that its causal SVs explain, ``sv_share_beyond_snps`` what
  the other records don't predict of it.
- ``svs.tsv``: a row per causal SV with its own genotype in the score: how much of its part beyond the other records the score
  holds, and what three forms give at its real effect. ``weight`` is that part's variance.
- ``recovered.tsv``: ``svs.tsv`` pooled by strength, by tagging and by near copies, with jackknife errors over the seeds.
- ``fitted.tsv``: the same SVs of the same traits where the package's fits are finished: what the exact posterior, a fit with one
  density for all records and a fit with a density per class of variant recover, pooled by strength and tagging.

``tables`` makes the last two from ``svs.tsv`` alone; `python -m benchmarks.summarize` calls it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.prior_study.arms import Cohort
from benchmarks.prior_study.sv_gain import GROUPS, pooled_ratio
from benchmarks.prior_study.tagging import SV, beyond

SETTLED = 0.005
FITS = ("scenario", "heritability", "seed", "trained", "people", "records", "variants", "method", "scored", "r2", "slope", "converged", "seconds", "peak_gb", "cores", "commit", "tool", "python",
        "processor", "note", "chains_differ_by", "sv_share", "sv_share_beyond_snps", "fitted_together")
EXACT = {"with": "all", "without": "without SVs", "guessed": "SVs guessed"}
METHODS = {("one_density", "truth"): ("one density", "all"), ("one_density", "without_svs"): ("one density", "without SVs"),
           ("full", "truth"): ("full", "all"), ("full", "without_svs"): ("full", "without SVs")}
"""``arms``' arm and measurement: the method's name, and which variants it was given."""
SVS = ("scenario", "seed", "heritability", "trained", "people", "record", "people_x_h2", "r2_from_snps", "near_copies", "others_causal", "weight", "recovered",
       "effect_held", "one_density", "density_per_class", "strength_alone", "one_causal_record", "averaged_neighbours")
FORMS, PACKAGE = SVS[-3:], {"one_density": "recovered_B", "density_per_class": "recovered_C"}
SETTING = "scenario", "heritability", "trained", "people"
SPLIT = 10.0, 4.0
"""The forms part for an SV of at least the first strength, less than the second of it beyond the SNPs, and with a near copy."""


def shown(value) -> str:
    return "" if value is None or value != value else f"{value:.5g}" if isinstance(value, float) else str(value)


def numbers(rows: list[dict[str, str]], name: str) -> np.ndarray:
    return np.array([float(row[name] or "nan") for row in rows])


def text(columns: tuple[str, ...], rows: list[dict]) -> str:
    return "\n".join(["\t".join(columns), *("\t".join(shown(row.get(name)) for name in columns) for row in rows)]) + "\n"


def read(path: Path) -> list[dict[str, str]]:
    header, *lines = path.read_text().splitlines()
    return [dict(zip(header.split("\t"), line.split("\t"))) for line in lines]


def ceilings(paths: list[Path], root: Path, commit: str, missing: dict) -> tuple[list[dict], list[dict]]:
    """The rows of both tables from the ceilings. ``missing``: what older output doesn't say about itself."""
    lines = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    found = [line for line in lines if line["arm"] != "prior"]
    structural = np.load(root / "variants.npz")["cls"] == SV
    fits, svs, shares = [], [], {}
    for line in found:
        if line["arm"] == "with":
            key = line["trait"], line["seed"], line["heritability"], line["people"], line["european"]
            if key in shares:
                raise SystemExit(f"twice: {key}")
            whole, part = sum(sv["explains"] for sv in line["svs"]), sum(sv["explains"] * min(max(sv["beyond"], 0.0), 1.0) for sv in line["svs"])
            genetic = genetic_variance(line, root)
            shares[key] = whole / genetic, part / genetic
    for line in found:
        key = line["trait"], line["seed"], line["heritability"], line["people"], line["european"]
        same = {"scenario": line["trait"], "seed": line["seed"], "heritability": line["heritability"], "trained": "EUR" if line["european"] else "all", "people": line["people"]}
        apart = float(np.ptp(line["chains_r2"]))
        same_fit = {**missing, **{name: line[name] for name in ("seconds", "python", "processor") if name in line}, "commit": commit,
                    "records": structural.size - (int(structural.sum()) if line["arm"] == "without" else 0), "variants": EXACT[line["arm"]], "cores": 1}
        for scored, r2, slope in [("all", line["r2"], line["slope"]), *((name, value, None) for name, value in line["groups"].items())]:
            fits.append({**same, **same_fit, "method": "exact posterior", "scored": scored, "r2": float(r2), "slope": slope, "converged": "yes" if apart < SETTLED else "no",
                         "chains_differ_by": apart, "sv_share": shares[key][0] if key in shares else None, "sv_share_beyond_snps": shares[key][1] if key in shares else None})
        for sv in line["svs"] if line["arm"] == "with" else []:
            own = min(max(sv["beyond"], 0.0), 1.0)
            svs.append({**same, "record": sv["record"], "people_x_h2": line["people"] * sv["explains"], "r2_from_snps": 1.0 - own, "near_copies": sv["tags"], "others_causal": sv["others_causal"],
                        "weight": sv["explains"] * own, "recovered": sv["recovered"], "effect_held": sv.get("effect_held"),
                        "strength_alone": sv["one_untagged"], "one_causal_record": sv["one"][0], "averaged_neighbours": sv["one_by_q1"]})
    return fits, svs


def genetic_variance(line: dict, root: Path) -> float:
    """Of the held-out people, beyond the covariates."""
    if "genetic_variance" in line:
        return line["genetic_variance"]
    folder = next((root / "study").glob(f"{line['trait']}_h*_s{line['seed']}"))
    cohort = Cohort.open(root, "truth", line["people"])
    value = np.load(folder / "truth.npz")["genetic_value"][cohort.test][None]
    return float(beyond(value, cohort.covariates[cohort.test]).var()) * line["heritability"] / float(folder.name.rsplit("_h", 1)[1].rsplit("_s", 1)[0])


def package(results: Path, commit: str, wanted: set[tuple], groups: list[str]) -> list[dict]:
    """The package's own fits of the traits that have a ceiling."""
    rows = []
    for path in sorted(results.glob("*/*/result.json")):
        record = json.loads(path.read_text())
        scenario, seed = record["scenario"].rsplit("_s", 1)
        scenario, heritability = scenario.rsplit("_h", 1)
        kind = record["arm"], record["measurement"]
        key = scenario, int(seed), float(heritability), record["train_group"], record["train_count"]
        if key not in wanted or kind not in METHODS:
            continue
        same = {**dict(zip(("scenario", "seed", "heritability", "trained", "people"), key)), "records": record["records"], **dict(zip(("method", "variants"), METHODS[kind])), "commit": commit,
                "seconds": record.get("fit_seconds"), "peak_gb": record.get("peak_rss_gb"), "cores": record["cores"], "fitted_together": record.get("fitted_together")}
        if record.get("failed"):
            rows += [{**same, "scored": name, "note": "ended without a score"} for name in ("all", *groups)]
            continue
        same["converged"] = "yes" if record["converged"] else "no"
        rows.append({**same, "scored": "all", "r2": float(record["r2"]), "slope": record.get("slope")})
        rows += [{**same, "scored": name, "r2": float(part["r2"]), "slope": float(part["slope"])} for name, part in record.get("ancestry", {}).items()]
    return rows


def package_svs(path: Path, svs: list[dict]) -> None:
    """Add to the SVs what the package's fits recover of them, from ``sv_gain``'s table."""
    found = {}
    for row in read(path):
        if row["scored"] == "all":
            scenario, heritability = row["trait"].rsplit("_h", 1)
            found[scenario, float(heritability), row["trained"], int(row["people"]), int(row["seed"]), int(row["record"])] = row
    for sv in svs:
        row = found.get((*(sv[name] for name in SETTING), sv["seed"], sv["record"]), {})
        sv |= {name: float(row[column]) for name, column in PACKAGE.items() if row.get(column, "nan") != "nan"}


def fitted(svs: list[dict[str, str]]) -> tuple[tuple[str, ...], list[dict]]:
    """Columns and rows of ``fitted.tsv`` from the rows of ``svs.tsv``. Every scenario of a setting counts together."""
    columns = ("heritability", "trained", "people", "fit", "people_x_h2", "r2_from_snps", "svs", "seeds", "exact", "exact_se", "fitted", "fitted_se", "fitted_less_exact", "fitted_less_exact_se")
    rows = []
    for setting in sorted({tuple(sv[name] for name in SETTING[1:]) for sv in svs}):
        for fit in PACKAGE:
            chosen = [sv for sv in svs if tuple(sv[name] for name in SETTING[1:]) == setting and sv[fit]]
            if not chosen:
                continue
            strength, tagged, seed, weight, exact, own = (numbers(chosen, name) for name in ("people_x_h2", "r2_from_snps", "seed", "weight", "recovered", fit))
            counts = (weight > 0) & np.isfinite(exact) & np.isfinite(own)
            by_strength, by_tagging = (np.searchsorted(GROUPS[name], value, side="right") for name, value in (("people_x_h2", strength), ("r2_from_snps", tagged)))
            for at in (None, *range(len(GROUPS["people_x_h2"]) + 1)):
                for near in (None, *range(len(GROUPS["r2_from_snps"]) + 1)):
                    members = counts & (True if at is None else by_strength == at) & (True if near is None else by_tagging == near)
                    if not members.any():
                        continue
                    pairs = [pooled_ratio((weight * value)[members], weight[members], seed[members]) for value in (exact, own, own - exact)]
                    rows.append(dict(zip(columns, (*setting, fit, "all" if at is None else label(GROUPS["people_x_h2"], at), "all" if near is None else label(GROUPS["r2_from_snps"], near),
                                                   int(members.sum()), np.unique(seed[members]).size, *(number for pair in pairs for number in pair)))))
    return columns, rows


def recovered(svs: list[dict[str, str]]) -> tuple[tuple[str, ...], list[dict]]:
    """Columns and rows of ``recovered.tsv`` from the rows of ``svs.tsv``."""
    columns = (*SETTING, "group", "value", "svs", "seeds", "recovered", "se", *(f"{form}{end}" for form in FORMS for end in ("", "_off_by", "_off_by_se")))
    rows = []
    for setting in sorted({tuple(sv[name] for name in SETTING) for sv in svs}):
        chosen = [sv for sv in svs if tuple(sv[name] for name in SETTING) == setting]
        value = {name: numbers(chosen, name) for name in ("seed", "people_x_h2", "r2_from_snps", "near_copies", "others_causal", "weight", "recovered", *FORMS)}
        strength, tagged = value["people_x_h2"] / (1.0 - float(setting[1])), value["r2_from_snps"]
        close, left = value["near_copies"] > 0, strength * (1.0 - tagged)
        split = np.where(strength < SPLIT[0], "", np.where(~close, "none", np.where(left < SPLIT[1], "some, can't be told apart", "some, can be told apart")))
        groups = [("all", "", np.ones(len(chosen), dtype=bool))]
        for name in ("people_x_h2", "r2_from_snps"):
            place = np.searchsorted(GROUPS[name], value[name], side="right")
            groups += [(name, label(GROUPS[name], at), place == at) for at in range(len(GROUPS[name]) + 1)]
        groups += [("near copies of a strong SV", name, (split == name) & (value["others_causal"] == 0)) for name in ("none", "some, can be told apart", "some, can't be told apart")]
        for group, named, members in groups:
            members = members & (value["weight"] > 0) & np.isfinite(value["recovered"])  # an SV may be absent from the held-out people
            if not members.any():
                continue
            weight, seed = value["weight"][members], value["seed"][members]
            row = dict(zip(columns, (*setting, group, named, int(members.sum()), np.unique(seed).size)))
            row["recovered"], row["se"] = pooled_ratio(weight * value["recovered"][members], weight, seed)
            for form in FORMS:
                row[form] = pooled_ratio(weight * value[form][members], weight, seed)[0]
                row[f"{form}_off_by"], row[f"{form}_off_by_se"] = pooled_ratio(weight * (value["recovered"] - value[form])[members], weight, seed)
            rows.append(row)
    return columns, rows


def tables(folder: Path) -> dict[str, str]:
    """Each of the folder's own tables by its file name."""
    svs = read(folder / "svs.tsv")
    return {"recovered.tsv": text(*recovered(svs)), "fitted.tsv": text(*fitted(svs))}


def compared() -> list[dict]:
    """The rows of ``compare.tsv``."""
    with_svs, without, guessed = "exact posterior", "exact posterior, without SVs", "exact posterior, SVs guessed"
    gains = [(with_svs, without), (with_svs, guessed), (guessed, without), ("one density", "one density, without SVs"), ("full", "full, without SVs")]
    short = [("one density", with_svs), ("full", with_svs), ("one density, without SVs", without), ("full, without SVs", without)]
    return [dict(zip(("first", "second", "measure", "per"), (*pair, "r2", per))) for per, pairs in (("", gains + short), ("sv_share", gains)) for pair in pairs]


def label(edges: tuple[float, ...], at: int) -> str:
    return f"below {edges[0]:g}" if at == 0 else f"{edges[-1]:g} and above" if at == len(edges) else f"{edges[at - 1]:g} to {edges[at]:g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("cohort", "fits", "fits-svs"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--ceilings", type=Path, nargs="+", required=True)
    for name in ("commit", "fits-commit"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--said", nargs=2, metavar=("PYTHON", "PROCESSOR"), help="for output of ceiling.py that doesn't say it itself")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fits, svs = ceilings(args.ceilings, args.cohort, args.commit, dict(zip(("python", "processor"), args.said or ())))
    if args.fits:
        fits += package(args.fits, args.fits_commit, {tuple(row[name] for name in ("scenario", "seed", "heritability", "trained", "people")) for row in fits},
                        [str(name) for name in np.load(args.cohort / "samples.npz")["group_names"]])
    if args.fits_svs:
        package_svs(args.fits_svs, svs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "fits.tsv").write_text(text(FITS, fits))
    (args.out / "compare.tsv").write_text(text(("first", "second", "measure", "per"), compared()))
    (args.out / "svs.tsv").write_text(text(SVS, svs))
    for name, content in tables(args.out).items():
        (args.out / name).write_text(content)


if __name__ == "__main__":
    main()
