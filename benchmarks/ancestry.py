"""How accurate are scores within each population of a study with several populations and mixed people?

    uv run python -m benchmarks.ancestry people FOLDER
    uv run python -m benchmarks.ancestry causes FOLDER
    uv run python -m benchmarks.ancestry traits FOLDER --seeds 0 1 2
    uv run python -m benchmarks.contest fit --cohort FOLDER/mixed30000 --out RESULTS --methods svpgs ridge --traits '*' --limit 14400
    uv run python -m benchmarks.ancestry exact --cohort FOLDER/mixed30000 --out RESULTS --seeds 0 1 2
    uv run python -m benchmarks.ancestry rows --cohort FOLDER/mixed30000 --out RESULTS > fits.tsv

``people`` makes mosaics of the public haplotypes (``prior_study.cohort``, the records of ``wide``) in five populations of unequal size, two of
them mixed, and from the same people three cohorts for ``contest``: ``mixed30000``, ``mixed100000`` and ``europeans30000``, whose training people
are all Europeans. The same people of every population are held out in all three. ``causes`` makes two more from ``mixed30000``, each with one thing taken
away: the ancestry components (``bare30000``), or a third of the records, those that act among them (``hidden30000``), whose effects a score then gets only through LD.
``traits`` draws the traits of every cohort that is there. ``exact`` is the best possible
score of a trait on which every record acts: the posterior mean under the prior and the variances that drew it, with the same effects in
everybody (``exact_same``) and with effects that change with a person's ancestry (``exact_differ``). ``rows`` gives one row for each fit and population.

A variant's effect in a person is ``sqrt(ALIKE) * shared + sqrt(1 - ALIKE) * (the person's ancestry proportions) @ own``, with one ``own`` effect for
each ancestry: between two unmixed populations effects correlate by ``ALIKE``. With ``same`` in a trait's name it is ``shared`` alone. A seed has the same acting records,
shared effects and noise in all its traits. Where a person grew up differs between populations too: every ancestry has a level of its own in every trait.
"""
from __future__ import annotations

import argparse
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import norm

from benchmarks import compare_commits, contest, methods
from benchmarks.fetch import fetch
from benchmarks.prior_study import cohort as mosaic
from benchmarks.prior_study.traits import ANCESTRY_VARIANCE, covariate_part, study_table
from sv_pgs.dosage_store import CODES_PER_DOSAGE

SEED = 20261217
SHARES = {"EUR": 0.60, "AFR_admixed": 0.18, "AMR_admixed": 0.14, "SAS": 0.05, "EAS": 0.03}
"""Of each population among the training people."""
TRAINED = 100_000
TESTED = 3_000
"""People held out of each population: as many of a small one as of a large one, so that r2 is known equally well in all."""
COHORTS = {"mixed30000": (30_000, None), "mixed100000": (TRAINED, None), "europeans30000": (30_000, "EUR")}
"""How many of the training people, and of which population if not of all."""
CAUSES = {"bare30000": ("mixed, no components", "all"), "hidden30000": ("mixed", "two thirds")}
"""What ``trained`` and ``variants`` say of the cohorts of ``causes``."""
ACTING = {"sparse": 0.005, "infinitesimal": 1.0}
"""The share of the records with an effect. Its variance is one for every allele."""
ALIKE = {"same": 1.0, "differ": 0.7, "near": 0.95}
"""The correlation of a variant's effects between two unmixed populations: none differs, the strong end of what real traits show, and the usual."""
HERITABILITIES = (0.05, 0.008)
CASES = 0.05
COMPONENT_ERROR = 0.01
"""Standard deviation of the error with which the ancestry components that every fit gets show a person's proportions."""
COLUMNS = ("scenario", "heritability", "seed", "trained", "people", "records", "variants", "method", "scored", "r2", "slope", "converged", "open_gain", "best_other", "seconds", "peak_gb", "cores", "commit", "tool", "python",
           "processor", "note", "raw_r2")
"""``r2`` and ``slope`` are of the true genetic value on the score, within the people scored and beyond the covariates; ``raw_r2`` leaves the covariates in."""
WITHIN = tuple(f"r2_{name}" for name in SHARES)
"""``fits.tsv`` has one row a fit, of everybody held out, and in these columns its ``r2`` within each population."""
STUDY = ("trained", "people", "variants", "scenario", "heritability")
SEARCHED = "svpgs_searched"
"""What the tables call SV-PGS as it was when it searched for a trait's prior, at 86ca4dd4. ``svpgs`` learns a trait's law of effects from samples."""


def save(path: Path, **arrays: np.ndarray) -> None:
    partial = path.with_name(f"{path.stem}.{os.getpid()}.npz")
    np.savez(partial, **arrays)
    partial.replace(path)


def people(folder: Path, workers: int) -> None:
    """The people and the three cohorts. The training people come first, in an order that carries no population."""
    records, donors, founders = mosaic.recipe_records(fetch(folder / "public", list(mosaic.FILES)), mosaic.COHORTS["wide"], workers)
    haplotypes, names, rng = np.ascontiguousarray(records.pop("haplotypes").T), list(mosaic.GROUPS), np.random.default_rng(SEED)
    sizes = [*(round(TRAINED * SHARES[name]) for name in names), *(TESTED for _ in names)]
    drawn = [mosaic.draw_people(size, np.eye(len(names))[index % len(names)], 0.0, rng) for index, size in enumerate(sizes)]
    table = {name: np.concatenate([part[0][name] for part in drawn]) for name in ("group", "sex", "age")}
    proportions, generations = np.concatenate([part[1] for part in drawn]), np.concatenate([part[2] for part in drawn])
    order = np.concatenate([rng.permutation(TRAINED), np.arange(TRAINED, generations.size)])
    table, proportions, generations = {name: values[order] for name, values in table.items()}, proportions[order], generations[order]
    codes = np.zeros((records["cm"].size, order.size), dtype=np.uint8)
    for start, rows, _realized in mosaic.genotypes(haplotypes, records["cm"], donors, founders, proportions, generations, rng):
        codes[:, start : start + rows.shape[0]] = rows.T * np.uint8(CODES_PER_DOSAGE)
        print(f"people {start + rows.shape[0]} of {order.size}", flush=True)
    components = proportions[:, :-1] + COMPONENT_ERROR * rng.standard_normal((order.size, proportions.shape[1] - 1))
    covariates = np.column_stack([table["sex"], (table["age"] - table["age"].mean()) / table["age"].std(), components])
    training = np.arange(order.size) < TRAINED
    frequency = codes[:, training].mean(axis=1) / (2.0 * CODES_PER_DOSAGE)
    fields = contest.records_of(records, study_table(records, frequency), 22, np.ones(frequency.size))
    for name, (count, only) in COHORTS.items():
        chosen = np.concatenate([np.flatnonzero(training & (only is None or table["group"] == names.index(only)))[:count], np.flatnonzero(~training)])
        contest.write_cohort(folder / name, lambda rows, chosen=chosen: codes[rows][:, chosen], np.arange(frequency.size), fields, records["cls"], covariates[chosen],
                             ["sex", "age", *(f"pc{k + 1}" for k in range(components.shape[1]))], count, {}, [""])
        save(folder / name / "populations.npz", group=table["group"][chosen], names=np.array(names), proportions=proportions[chosen], person=chosen)
    np.save(folder / "codes.npy", codes)
    save(folder / "people.npz", proportions=proportions, **table)
    variance = np.array([codes[:, training & (table["group"] == index)].var(axis=1) for index in range(len(names))]) / CODES_PER_DOSAGE**2
    save(folder / "records.npz", mean=2.0 * frequency, variance=np.array([SHARES[name] for name in names]) @ variance)
    print(f"{frequency.size} records, {dict(zip(('SNV', 'indel', 'repeat', 'SV'), np.bincount(records['cls'], minlength=4).tolist()))}", flush=True)


def causes(folder: Path) -> None:
    source, bare = folder / "mixed30000", folder / "bare30000"
    known, records = dict(np.load(source / "people.npz")), dict(np.load(source / "records.npz"))
    own = np.array([not str(name).startswith("pc") for name in known["covariate_names"]])
    bare.mkdir()
    for name in ("codes.npy", "records.npz", "populations.npz"):
        (bare / name).symlink_to(Path("..") / source.name / name)
    save(bare / "people.npz", **known | {"covariates": known["covariates"][:, own], "covariate_names": known["covariate_names"][own]})
    codes, count = np.load(source / "codes.npy", mmap_mode="r"), records["position"].size
    shown = np.sort(np.random.default_rng([SEED, 1]).choice(count, size=round(2 * count / 3), replace=False))
    contest.write_cohort(folder / "hidden30000", lambda rows: np.asarray(codes[rows]), shown, records, np.zeros(count, dtype=np.int64), known["covariates"],
                         known["covariate_names"].tolist(), int(known["training"].sum()), {}, [""])
    (folder / "hidden30000" / "populations.npz").symlink_to(Path("..") / source.name / "populations.npz")


def effect_variance(scenario: str, heritability: float, variance: np.ndarray) -> float:
    """Of an acting allele: the records then explain ``heritability`` of a trait's variance within the populations, on average over the draws."""
    return heritability / (ACTING[scenario] * float(variance.sum()))


def draw_effects(scenario: str, seed: int, count: int) -> np.ndarray:
    """The shared effects and each ancestry's own [records, 1 + ancestries], for an effect variance of 1."""
    rng = np.random.default_rng([SEED, list(ACTING).index(scenario), seed])
    return (rng.random(count) < ACTING[scenario])[:, None] * rng.standard_normal((count, 1 + len(mosaic.SUPERPOPS)))


def traits(folder: Path, seeds: list[int]) -> None:
    """The traits of these seeds, and no others, in every cohort."""
    known, records = dict(np.load(folder / "people.npz")), np.load(folder / "records.npz")
    codes, proportions, count = np.load(folder / "codes.npy", mmap_mode="r"), known["proportions"], records["mean"].size
    keys = list(product(ACTING, seeds))
    effects = np.concatenate([draw_effects(scenario, seed, count) for scenario, seed in keys], axis=1)
    values = np.zeros((known["age"].size, effects.shape[1]))
    for start in range(0, count, 1024):
        part = slice(start, start + 1024)
        values += (codes[part].astype(np.float32) / np.float32(CODES_PER_DOSAGE) - records["mean"][part, None].astype(np.float32)).T @ effects[part].astype(np.float32)
    values = values.reshape(values.shape[0], len(keys), -1)
    fixed, made = covariate_part(known), {}
    for index, (scenario, seed) in enumerate(keys):
        rng = np.random.default_rng([SEED, len(ACTING) + list(ACTING).index(scenario), seed])
        noise, levels = rng.standard_normal(values.shape[0]), proportions @ rng.standard_normal(proportions.shape[1])
        rest = fixed + np.sqrt(ANCESTRY_VARIANCE) * (levels - levels[:TRAINED].mean()) / levels[:TRAINED].std()
        for heritability, (kind, alike) in product(HERITABILITIES, ALIKE.items()):
            shared, own = values[:, index, 0], np.einsum("ij,ij->i", proportions, values[:, index, 1:])
            genetic = np.sqrt(effect_variance(scenario, heritability, records["variance"])) * (np.sqrt(alike) * shared + np.sqrt(1 - alike) * own)
            liability = rest + genetic + np.sqrt(1 - heritability) * noise
            threshold = np.quantile(liability[:TRAINED], 1 - CASES)
            name, disease = (f"{scenario}_{kind}{what}_h{heritability}_s{seed}" for what in ("", f"_binary_{round(100 * CASES)}"))
            made |= {name: liability, f"genetic_{name}": genetic, disease: (liability > threshold).astype(np.float64), f"genetic_{disease}": genetic,
                     f"genetic_risk_{disease}": norm.cdf((rest + genetic - threshold) / np.sqrt(1 - heritability))}
    for name in (name for name in (*COHORTS, *CAUSES) if (folder / name).exists()):
        person = np.load(folder / name / "populations.npz")["person"]
        save(folder / name / "traits.npz", **{trait: every[person] for trait, every in made.items()})
        print(f"{name}: {sum(not trait.startswith('genetic') for trait in made)} traits of {person.size} people", flush=True)


def exact(cohort: Path, seeds: list[int], out: Path) -> None:
    """The posterior mean of the genetic values of the people held out, for the traits on which every record acts, from the covariance of the people's
    genetic values. Its two versions differ only in the factor that two people's ancestry gives their covariance."""
    from scipy.linalg import cho_solve, cholesky

    known, groups, stored = np.load(cohort / "people.npz"), np.load(cohort / "populations.npz"), np.load(cohort / "codes.npy", mmap_mode="r")
    training, variance = known["training"], np.load(cohort.parent / "records.npz")["variance"]
    trained, proportions = int(training.sum()), groups["proportions"].astype(np.float32)
    fixed = np.column_stack([np.ones(trained), known["covariates"][:trained]])
    products = np.zeros((training.size, trained), dtype=np.float32)
    for start in range(0, stored.shape[0], 1024):
        dosages = stored[start : start + 1024].astype(np.float32) / np.float32(CODES_PER_DOSAGE)
        dosages -= dosages[:, :trained].mean(axis=1, keepdims=True)
        products += dosages.T @ dosages[:, :trained]
    with np.load(cohort / "traits.npz") as stored_traits:
        for heritability, assumed in product(HERITABILITIES, ALIKE):
            names = [f"infinitesimal_{kind}_h{heritability}_s{seed}" for kind, seed in product(ALIKE, seeds)]
            outcomes = np.column_stack([stored_traits[name][:trained] for name in names])
            covariance = products * np.float32(effect_variance("infinitesimal", heritability, variance))
            for start in range(0, training.size, 4096):
                part = slice(start, start + 4096)
                covariance[part] *= np.float32(ALIKE[assumed]) + np.float32(1 - ALIKE[assumed]) * (proportions[part] @ proportions[:trained].T)
            system = covariance[:trained].astype(np.float64)
            system[np.diag_indices(trained)] += 1 - heritability
            factor = cholesky(system, lower=True, overwrite_a=True, check_finite=False)
            solved = cho_solve((factor, True), np.column_stack([fixed, outcomes]), check_finite=False)
            against = solved[:, : fixed.shape[1]]
            free = np.linalg.solve(fixed.T @ against, against.T @ outcomes)
            scores = covariance[trained:] @ (solved[:, fixed.shape[1] :] - against @ free)
            for name, score in zip(names, scores.T):
                target = out / cohort.name / name / f"exact_{assumed}.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                save(target.with_suffix(".npz"), genetic_mean=score)
                target.write_text(json.dumps({"commit": compare_commits.git("rev-parse", "HEAD"), "processor": contest.processor()}))
            print(f"{cohort.name}: exact_{assumed} at heritability {heritability}", flush=True)


def accuracy(genetic: np.ndarray, score: np.ndarray, covariates: np.ndarray) -> dict[str, float]:
    beyond, left = compare_commits.score_beyond(covariates, score), compare_commits.beyond(covariates, genetic)
    if not beyond.any():
        return {"r2": 0.0, "raw_r2": 0.0}
    correlation, raw = np.corrcoef(left, beyond)[0, 1], np.corrcoef(genetic, score)[0, 1]
    return {"r2": float(correlation * abs(correlation)), "slope": float(left @ beyond / (beyond @ beyond)), "raw_r2": float(raw * abs(raw))}


def rows(cohorts: list[Path], out: Path) -> list[dict]:
    """One for each fit and population, and one for all the people held out together. A failed fit has rows without an ``r2``."""
    found = []
    for cohort in cohorts:
        groups, known, traits = np.load(cohort / "populations.npz"), np.load(cohort / "people.npz"), np.load(cohort / "traits.npz")
        test, records = ~known["training"], np.load(cohort / "codes.npy", mmap_mode="r").shape[0]
        group, covariates = groups["group"][test], known["covariates"][test]
        if cohort.name in CAUSES:  # judged as the cohort they come from: the same people, beyond the same covariates
            covariates = np.load(cohort.with_name("mixed30000") / "people.npz")["covariates"][test]
        trained, variants = CAUSES.get(cohort.name) or (COHORTS[cohort.name][1] or "mixed", "all")
        for path in sorted((out / cohort.name).glob("*/*.json")):
            trait, run = path.parent.name, json.loads(path.read_text())
            if trait not in traits:
                continue
            scenario, _, rest = trait.rpartition("_h")
            heritability, _, seed = rest.partition("_s")
            reason = run.get("failed", "").strip()
            row = {name: run.get(name) for name in COLUMNS} | {
                "scenario": scenario, "heritability": heritability, "seed": seed, "trained": trained, "people": int((~test).sum()), "records": records, "variants": variants,
                "method": path.stem, "converged": {True: "yes", False: "no"}.get(run.get("converged")), "tool": contest.TOOLS.get(path.stem, "this repository"),
                "note": None if not reason else "stopped at the time limit" if "did not finish in" in reason else f"failed: {reason.splitlines()[-1]}"}
            score = None if reason else np.load(path.with_suffix(".npz"))["genetic_mean"]
            for scored, members in (("all", np.ones(group.size, dtype=bool)), *((str(name), group == index) for index, name in enumerate(groups["names"]))):
                with compare_commits.said(f"trait {trait} of {cohort.name}, {path.stem}"):
                    own = {} if score is None else accuracy(traits[f"genetic_{trait}"][test][members], score[members], covariates[members])
                if "_binary_" in scenario or path.stem in methods.WITHOUT_SCALE:
                    own.pop("slope", None)
                found.append(row | {"scored": scored} | own)
    return found


def wide(found: list[dict]) -> list[dict]:
    """``rows`` with one row a fit: the one of everybody, and beside it the ``r2`` of each population."""
    fits: list[dict] = []
    for row in found:
        if row["scored"] == "all":
            fits.append(dict(row))
        else:
            fits[-1][f"r2_{row['scored']}"] = row.get("r2")
    return fits


def tables(folder: Path) -> dict[str, str]:
    """``summary.tsv``: for each study and method the mean ``r2`` over the seeds with its standard error, over everybody and within each population, and the
    differences between two methods on the same seeds. A fit without a score counts as 0. ``converged`` counts the seeds on which every fit that says whether it converged
    did, and is empty where none says."""
    from benchmarks.summarize import mean_error, read_table, table_text

    measures, studies = ("r2", *WITHIN), {}
    for row in read_table(folder / "fits.tsv", (*COLUMNS, *WITHIN)):
        methods_of = studies.setdefault(tuple(row[name] for name in STUDY), {})
        methods_of.setdefault(row["method"], {})[row["seed"]] = [float(row[name] or 0) for name in measures], bool(row["note"]), row["converged"]
    named = {(row["scenario"], row["heritability"]): row["method"] for row in read_table(folder.parent / "contest_sizes" / "named.tsv", ("scenario", "heritability", "method"))}
    lines = []
    for study, found in studies.items():
        scenario, heritability = study[-2:]
        kind = next(kind for kind in ALIKE if f"_{kind}" in scenario)
        other = named.get((scenario.replace(f"_{kind}", ""), heritability))
        pairs = [("svpgs", other), ("svpgs", SEARCHED), ("svpgs", "exact_same"), (SEARCHED, other), (f"exact_{kind}", "exact_same"),
                 *((name, fit) for name in found if name.startswith(("own_", "unlinked_")) for fit in ("shared_effects", "svpgs", name.replace("own_", "shared_")))]
        for first, second in [*((name, None) for name in found), *(pair for pair in pairs if set(pair) <= set(found) and pair[0] != pair[1])]:
            seeds = [seed for seed in found[first] if not second or seed in found[second]]
            numbers = [[value - other for value, other in zip(found[first][seed][0], found[second][seed][0] if second else [0.0] * len(measures))] for seed in seeds]
            compared = [name for name in (first, second) if name]
            said = [{found[name][seed][2] for name in compared} - {""} for seed in seeds]
            line = dict(zip(STUDY, study)) | {"what": " - ".join(compared), "seeds": len(seeds), "converged": sum(words == {"yes"} for words in said) if any(said) else None,
                                              "failed": sum(found[name][seed][1] for name in compared for seed in seeds)}
            for name, values in zip(measures, zip(*numbers)):
                line[name], line[f"{name}_se"] = mean_error(values)
            lines.append(line)
    columns = (*STUDY, "what", "seeds", "converged", "failed", *(column for name in measures for column in (name, f"{name}_se")))
    return {"summary.tsv": table_text(columns, lines)} if lines else {}


def main() -> None:
    from benchmarks.summarize import table_text

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("people", "causes", "traits"):
        steps.add_parser(name).add_argument("folder", type=Path)
    steps.choices["people"].add_argument("--workers", type=int, default=8)
    steps.add_parser("exact").add_argument("--out", type=Path, required=True)
    steps.add_parser("rows").add_argument("--out", type=Path, nargs="+", required=True, help="every folder that has results")
    steps.choices["exact"].add_argument("--cohort", type=Path, required=True)
    steps.choices["rows"].add_argument("--cohort", type=Path, nargs="+", required=True)
    for name in ("traits", "exact"):
        steps.choices[name].add_argument("--seeds", type=int, nargs="+", required=True)
    arguments = parser.parse_args()
    if arguments.step == "people":
        people(arguments.folder, arguments.workers)
    elif arguments.step == "causes":
        causes(arguments.folder)
    elif arguments.step == "traits":
        traits(arguments.folder, arguments.seeds)
    elif arguments.step == "exact":
        exact(arguments.cohort, arguments.seeds, arguments.out)
    else:
        print(table_text((*COLUMNS, *WITHIN), wide([row for out in arguments.out for row in rows(arguments.cohort, out)])), end="")


if __name__ == "__main__":
    main()
