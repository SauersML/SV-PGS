"""The tables of benchmarks/results/ceilings: from the output of ``ceiling`` and, beside it, the package's fits in ``sv_gain``'s folder.

    python -m benchmarks.prior_study.ceiling_tables --cohort <cohort/chr22> --ceilings <ceilings.jsonl>... --commit <their commit> \
        --fits benchmarks/results/sv_gain --out benchmarks/results/ceilings

- ``fits.tsv`` and ``compare.tsv`` in the form of benchmarks/results/README.md. ``exact`` is the best score, with all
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

from benchmarks.prior_study.sv_gain import GROUPS, pooled_ratio
from benchmarks.prior_study.tagging import SV

SETTLED = 0.005
FITS = ("scenario", "heritability", "seed", "trained", "people", "records", "variants", "method", "scored", "r2", "slope", "converged", "seconds", "peak_gb", "cores", "commit", "tool", "python",
        "processor", "note", "chains_differ_by", "sv_share", "sv_share_beyond_snps")
EXACT = {"with": "all", "without": "without SVs", "guessed": "guessed SVs"}
SVS = ("scenario", "seed", "heritability", "trained", "people", "record", "people_x_h2", "r2_from_snps", "near_copies", "others_causal", "weight", "recovered",
       "effect_held", "one_density", "full", "strength_alone", "one_causal_record", "averaged_neighbours")
FORMS, PACKAGE = SVS[-3:], SVS[-5:-3]
REAL = {f"{form}, {named}": f"{key}_{data}" for named, data in (("own noise", "own_noise"), ("whole trait", "whole_trait"))
        for form, key in (("one_causal_record", "one"), ("averaged_neighbours", "one_by_q1"))}
"""The forms at the score that each SV really had, by their names in ``ceiling``'s lines; only where those have them."""
EDGES = {"people_x_h2": GROUPS["strength"], "r2_from_snps": GROUPS["r2_from_snps"]}
SETTING = "scenario", "heritability", "trained", "people"
POOLED = "all", "all"
"""The scenario and heritability of a row over all of them."""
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


def ceilings(paths: list[Path], root: Path, commit: str, by_group: bool) -> tuple[list[dict], list[dict]]:
    """The rows of both tables from the ceilings, with a row for each ancestry group of the held-out people where ``by_group``."""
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
            shares[key] = whole / line["genetic_variance"], part / line["genetic_variance"]
    for line in found:
        key = line["trait"], line["seed"], line["heritability"], line["people"], line["european"]
        same = {"scenario": line["trait"], "seed": line["seed"], "heritability": line["heritability"], "trained": "EUR" if line["european"] else "all", "people": line["people"]}
        apart = float(np.ptp(line["chains_r2"]))
        same_fit = {"seconds": line["seconds"], "commit": commit,
                    "records": structural.size - (int(structural.sum()) if line["arm"] == "without" else 0), "variants": EXACT[line["arm"]], "cores": 1}
        for scored, r2, slope in [("all", line["r2"], line["slope"]), *((name, value, None) for name, value in line["groups"].items() if by_group)]:
            fits.append({**same, **same_fit, "method": "exact", "scored": scored, "r2": float(r2), "slope": slope, "converged": "yes" if apart < SETTLED else "no",
                         "chains_differ_by": apart, "sv_share": shares[key][0] if key in shares else None, "sv_share_beyond_snps": shares[key][1] if key in shares else None,
                         **({name: line[name] for name in ("python", "processor")} if scored == "all" else {})})
        for sv in line["svs"] if line["arm"] == "with" else []:
            own = min(max(sv["beyond"], 0.0), 1.0)
            svs.append({**same, "record": sv["record"], "people_x_h2": line["people"] * sv["explains"], "r2_from_snps": 1.0 - own, "near_copies": sv["tags"], "others_causal": sv["others_causal"],
                        "weight": sv["explains"] * own, "recovered": sv["recovered"], "effect_held": sv.get("effect_held"),
                        "strength_alone": sv["one_untagged"], "one_causal_record": sv["one"][0], "averaged_neighbours": sv["one_by_q1"],
                        **{form: sv[key] for form, key in REAL.items() if key in sv}})
    return fits, svs


def trait_of(row: dict) -> tuple[str, float, int, str, int]:
    return row["scenario"], float(row["heritability"]), int(row["seed"]), row["trained"], int(row["people"])


def package(folder: Path, fits: list[dict], svs: list[dict]) -> None:
    """Add the package's fits of the same traits, and to each SV what they recover of it, from ``sv_gain``'s folder."""
    traits = {trait_of(fit) for fit in fits}
    fits += [{name: row.get(name) for name in FITS} for row in read(folder / "fits.tsv") if row["method"] in PACKAGE and trait_of(row) in traits]
    found = {(trait_of(row), int(row["record"])): row for row in read(folder / "svs.tsv") if row["scored"] == "all"}
    for sv in svs:
        row = found.get((trait_of(sv), sv["record"]), {})
        sv |= {fit: float(row[f"recovered {fit}, all"]) for fit in PACKAGE if row.get(f"recovered {fit}, all")}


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
            by_strength, by_tagging = (np.searchsorted(EDGES[name], value, side="right") for name, value in (("people_x_h2", strength), ("r2_from_snps", tagged)))
            for at in (None, *range(len(EDGES["people_x_h2"]) + 1)):
                for near in (None, *range(len(EDGES["r2_from_snps"]) + 1)):
                    members = counts & (True if at is None else by_strength == at) & (True if near is None else by_tagging == near)
                    if not members.any():
                        continue
                    pairs = [pooled_ratio((weight * value)[members], weight[members], seed[members]) for value in (exact, own, own - exact)]
                    rows.append(dict(zip(columns, (*setting, fit, "all" if at is None else label(EDGES["people_x_h2"], at), "all" if near is None else label(EDGES["r2_from_snps"], near),
                                                   int(members.sum()), np.unique(seed[members]).size, *(number for pair in pairs for number in pair)))))
    return columns, rows


def recovered(svs: list[dict[str, str]]) -> tuple[tuple[str, ...], list[dict]]:
    """Columns and rows of ``recovered.tsv`` from the rows of ``svs.tsv``."""
    forms = [*FORMS, *(form for form in REAL if svs and form in svs[0])]
    columns = (*SETTING, "group", "value", "svs", "seeds", "recovered", "se", *(f"{form}{end}" for form in forms for end in ("", "_off_by", "_off_by_se")))
    rows = []
    each = sorted({tuple(sv[name] for name in SETTING) for sv in svs})
    for setting in [*each, *sorted({(*POOLED, *setting[2:]) for setting in each})]:
        chosen = [sv for sv in svs if tuple(sv[name] for name in SETTING[2:]) == setting[2:] and setting[:2] in (POOLED, tuple(sv[name] for name in SETTING[:2]))]
        value = {name: numbers(chosen, name) for name in ("seed", "heritability", "people_x_h2", "r2_from_snps", "near_copies", "others_causal", "weight", "recovered", *forms)}
        strength, tagged = value["people_x_h2"] / (1.0 - value["heritability"]), value["r2_from_snps"]
        close, left = value["near_copies"] > 0, strength * (1.0 - tagged)
        split = np.where(strength < SPLIT[0], "", np.where(~close, "none", np.where(left < SPLIT[1], "some, can't be told apart", "some, can be told apart")))
        groups = [("all", "", np.ones(len(chosen), dtype=bool))]
        for name in ("people_x_h2", "r2_from_snps"):
            place = np.searchsorted(EDGES[name], value[name], side="right")
            groups += [(name, label(EDGES[name], at), place == at) for at in range(len(EDGES[name]) + 1)]
        groups += [("near copies of a strong SV", name, (split == name) & (value["others_causal"] == 0)) for name in ("none", "some, can be told apart", "some, can't be told apart")]
        for group, named, members in groups:
            members = members & (value["weight"] > 0) & np.isfinite(value["recovered"])  # an SV may be absent from the held-out people
            if not members.any():
                continue
            weight, seed = value["weight"][members], value["seed"][members]
            row = dict(zip(columns, (*setting, group, named, int(members.sum()), np.unique(seed).size)))
            row["recovered"], row["se"] = pooled_ratio(weight * value["recovered"][members], weight, seed)
            for form in forms:
                row[form] = pooled_ratio(weight * value[form][members], weight, seed)[0]
                row[f"{form}_off_by"], row[f"{form}_off_by_se"] = pooled_ratio(weight * (value["recovered"] - value[form])[members], weight, seed)
            rows.append(row)
    return columns, rows


def tables(folder: Path) -> dict[str, str]:
    """Each of the folder's own tables by its file name."""
    svs = read(folder / "svs.tsv")
    columns, rows = fitted(svs)
    return {"recovered.tsv": text(*recovered(svs))} | ({"fitted.tsv": text(columns, rows)} if rows else {})


def compared(fits: list[dict]) -> list[dict]:
    """The rows of ``compare.tsv``: the pairs of which ``fits`` has both."""
    present = {row["method"] if row["variants"] == "all" else f"{row['method']}, {row['variants']}" for row in fits}
    with_svs, without, guessed = "exact", "exact, without SVs", "exact, guessed SVs"
    gains = [(with_svs, without), (with_svs, guessed), (guessed, without), ("one_density", "one_density, without SVs"), ("full", "full, without SVs")]
    short = [("one_density", with_svs), ("full", with_svs), ("one_density, without SVs", without), ("full, without SVs", without)]
    return [dict(zip(("first", "second", "measure", "per"), (*pair, "r2", per))) for per, pairs in (("sv_share", gains), ("", short)) for pair in pairs if present.issuperset(pair)]


def label(edges: tuple[float, ...], at: int) -> str:
    return f"below {edges[0]:g}" if at == 0 else f"{edges[-1]:g} and above" if at == len(edges) else f"{edges[at - 1]:g} to {edges[at]:g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--ceilings", type=Path, nargs="+", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--fits", type=Path, help="sv_gain's folder")
    parser.add_argument("--all-only", action="store_true", help="no rows for the ancestry groups")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fits, svs = ceilings(args.ceilings, args.cohort, args.commit, not args.all_only)
    if args.fits:
        package(args.fits, fits, svs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "fits.tsv").write_text(text(FITS, fits))
    (args.out / "compare.tsv").write_text(text(("first", "second", "measure", "per"), compared(fits)))
    (args.out / "svs.tsv").write_text(text((*SVS, *(form for form in REAL if svs and form in svs[0])), svs))
    for name, content in tables(args.out).items():
        (args.out / name).write_text(content)


if __name__ == "__main__":
    main()
