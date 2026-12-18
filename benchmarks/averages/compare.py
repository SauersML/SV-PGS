"""Every way of ``solvers`` on the same traits after the same fits, against the exact posterior under the learned prior.

    uv run python -m benchmarks.averages.compare OUT --seeds 0 10 [--settings NAME ...] [--ways small] [--workers 4]

A row: the way, r2 and slope with the true genetic value in new people, ``off`` = root mean square distance of its score from the exact posterior's in
standard deviations of that posterior's score (between the exact run's chains' draws of the mean it is ``exact, half``), seconds. ``people inside``: the share of new people
whose genetic value lies in the package's 90% interval.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
import traceback
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

from benchmarks import correctness, gibbs  # noqa: E402
from benchmarks.averages import problems, solvers  # noqa: E402

LINKED = 0.8


def repaired(problem: solvers.Problem, found: solvers.Solutions, exact: np.ndarray) -> dict:
    """What the orders repair. ``apart``: the weighted squared distance of the solutions from their average, in nats; ``linked``: the share of its
    record by record part in records with a partner above |r| = .8; ``carriers``: over how many records of a linked group the first solution, the
    average and the exact mean spread an effect; ``sums``: how far the group's sum in the first solution and in the average is from the exact one,
    over the exact one's size, for the groups where the average differs from the first solution."""
    kept = solvers._distinct(found.means, found.evidence, problem.precision)
    weight = solvers._weights(found.evidence[kept])
    average = weight @ found.means[kept]
    moves, size = found.means[kept] - average, np.diag(problem.precision)
    apart = float(weight @ np.einsum("ci,ij,cj->c", moves, problem.precision, moves, optimize=True))
    each = size * (weight @ moves**2)
    link = problem.precision / np.sqrt(size[:, None] * size[None, :])
    np.fill_diagonal(link, 0.0)
    partner = np.abs(link).max(axis=1) > LINKED
    group = connected_components(csr_matrix(np.abs(link) > LINKED), directed=False)[1]
    carriers, sums = [], []
    for name in np.unique(group[partner]):
        members = np.flatnonzero(group == name)
        if each[members].sum() < 0.1:
            continue
        lead = members[np.argmax(size[members] * exact[members] ** 2)]
        sign = np.where(members == lead, 1.0, np.sign(link[lead, members]))
        held = [np.sqrt(size[members]) * sign * mean[members] for mean in (found.means[0], average, exact)]
        carriers.append([float(np.abs(part).sum() ** 2 / np.sum(part**2)) if np.any(part) else np.nan for part in held])
        total = [part.sum() for part in held]
        sums.append([abs(total[0] - total[2]) / abs(total[2]), abs(total[1] - total[2]) / abs(total[2])])
    return {
        "solutions": int(kept.size), "worth": float(1.0 / (weight @ weight)), "apart": apart, "linked": float(each[partner].sum() / each.sum()) if each.sum() > 0 else None,
        "groups": len(carriers), "carriers": np.nanmean(carriers, axis=0).tolist() if carriers else None, "sums": np.median(sums, axis=0).tolist() if sums else None,
    }


def ways(problem: solvers.Problem, seed: int, widths: tuple[int, int]):
    """(name, a call that gives the mean and what else is known) for each way."""
    narrow, wide = (solvers.cuts(problem, width) for width in widths)
    yield "sampler, 8 chains, 2 + 8 reads", lambda: (solvers.sampler(problem, wide, 8, 10, 2, 8, seed)[0], {})
    yield "sampler, 8 chains, 2 + 8 reads, no swaps", lambda: (solvers.sampler(problem, wide, 8, 10, 2, 8, seed, swaps=False)[0], {})
    yield "sampler, 8 chains, 4 + 16 reads", lambda: (solvers.sampler(problem, wide, 8, 10, 4, 16, seed)[0], {})
    yield "sampler, 4 chains, 2 + 8 reads", lambda: (solvers.sampler(problem, wide, 4, 10, 2, 8, seed)[0], {})
    for name, options in (
        ("joint draws", {"joint": True}), ("joint draws' means", {"joint": True, "average": "joint"}), ("corrected by pieces", {"average": "pieces"}),
        ("corrected", {"average": "whole"}), ("joint draws, corrected", {"joint": True, "average": "whole"}),
    ):
        yield f"sampler, 8 chains, 2 + 8 reads, {name}", lambda options=options: (solvers.sampler(problem, wide, 8, 10, 2, 8, seed, **options)[0], {})
    yield "sampler, 4 chains, 2 + 8 reads, joint draws, corrected", lambda: (solvers.sampler(problem, wide, 4, 10, 2, 8, seed, joint=True, average="whole")[0], {})
    yield "mixture, narrow pieces, 64 orders", lambda: solvers.mixture(problem, narrow, (32, 16, 16), seed)
    yield "mixture, narrow pieces, 16 orders", lambda: solvers.mixture(problem, narrow, (8, 8), seed)
    yield "mixture, wide pieces, 64 orders", lambda: solvers.mixture(problem, wide, (32, 16, 16), seed)
    yield "matching, wide pieces", lambda: solvers.matching(problem, wide, 4, 0.5, 60)


def one(task: tuple) -> list[dict]:
    out, name, seed, cohort, people, label, arm = task
    rows, means = [], {}
    try:
        began = time.time()
        path = out / "problems" / f"{name}.{seed}.pickle"
        make = (problems.of_correctness, correctness.SETTINGS[name], seed, arm) if cohort is None else (problems.of_cohort, cohort, f"{name}_s{seed}", people, arm)
        problem, rest = make[0](*make[1:], alone=True) if label else problems.saved(path, *make)
        widths = (64, 256) if cohort is None else (512, 1024)
        shared = {"setting": name, "seed": seed, "converged": rest["converged"]}
        scored, genetic, svs, genetic_svs = (rest[part] for part in ("scored", "genetic", "svs", "genetic_svs"))
        fitted = time.time() - began

        def accuracy(mean: np.ndarray) -> dict:
            """The score's r2 with the genetic value, the slope, the same r2 for the SVs' parts of both, and the SVs' share of the score's variance."""
            score, part = mean @ scored, mean[svs] @ scored[svs]
            if np.std(score) == 0.0:
                return {"r2": 0.0, "slope": None, "sv_r2": 0.0 if np.std(genetic_svs) > 0.0 else None, "sv_share": None}
            joint = np.cov(np.stack([genetic, score, part, genetic_svs]))
            sv_r2 = None if joint[3, 3] == 0.0 else 0.0 if joint[2, 2] == 0.0 else float(joint[2, 3] ** 2 / joint[2, 2] / joint[3, 3])
            return {"r2": float(joint[0, 1] ** 2 / joint[0, 0] / joint[1, 1]), "slope": float(joint[0, 1] / joint[1, 1]), "sv_r2": sv_r2, "sv_share": float(joint[1, 2] / joint[1, 1])}

        true_share = float(np.cov(genetic_svs, genetic)[0, 1] / np.var(genetic, ddof=1))
        if label:  # another version of the package, by its own fit: its rows go beside the others'
            rows.append({**shared, "way": label, **accuracy(rest["package"]), "settled": rest["settled"], "starts": {start: accuracy(mean)["r2"] for start, mean in rest["starts"].items()}, "true_sv_share": true_share, "off": None, "seconds": round(fitted, 3), "search": rest["search"], "solutions": rest["solutions"], "people inside": rest["people inside"]})
            return _kept(out / f"rows {label}" / f"{name}.{seed}.jsonl", rows)
        began = time.time()
        narrow, wide = (solvers.cuts(problem, width) for width in widths)
        reads = (60, 600) if cohort is None else (40, 240)
        exact, chains, _last = solvers.sampler(problem, wide, 8, 10, *reads, seed + 10_000)
        best = exact @ scored
        half = (chains[:4].mean(axis=0) @ scored, chains[4:].mean(axis=0) @ scored)
        # the posterior's own spread of a score, from the chains' last states of a further short run
        _mean, _means, single = solvers.sampler(problem, wide, 64, 1, 100, 1, seed + 20_000)
        unit = float(np.sqrt(np.mean((single @ scored - best) ** 2)))

        def judged(way: str, mean: np.ndarray, seconds: float, more: dict) -> None:
            means[way] = mean.astype(np.float32)
            off = float(np.sqrt(np.mean((mean @ scored - best) ** 2))) / unit
            rows.append({**shared, "way": way, **accuracy(mean), "off": off, "seconds": round(seconds, 3), "true_sv_share": true_share, **more})

        judged("exact", exact, time.time() - began, {"halves": float(np.sqrt(np.mean((half[0] - half[1]) ** 2)) / 2.0) / unit})
        judged("package", rest["package"], fitted, {"solutions": rest["solutions"], "package_r2": rest["package_r2"], "squares": rest["squares"], "shifts": rest["shifts"], "search": rest["search"], "people inside": rest["people inside"]})
        if cohort is None:
            began = time.time()
            variance = np.exp(problem.log_scale[:, None] + problem.nodes[None, :])
            other = gibbs.sample(problem.precision, problem.score, 1.0, problem.log_density, problem.class_index, variance, 3000, seed + 30_000)
            judged("exact, by gibbs.sample", other.mean.mean(axis=0), time.time() - began, {})
        judged("first solution", problem.first, 0.0, {})
        began = time.time()
        found = solvers.solutions(problem, 64, seed, np.array([0, problem.count]))
        seconds = time.time() - began
        for orders in (4, 8, 16, 64):
            judged(f"whole, {orders} orders", solvers.whole(problem, found, orders), seconds * (orders + 2) / 66, {"sweeps": float(found.sweeps[2:].mean())})
            for pieces, borders in (("narrow", narrow), ("wide", wide)):
                judged(f"places, {pieces} pieces, {orders} orders", solvers.places(problem, found, orders, borders), 0.0, {})
        rows[0]["repaired"] = repaired(problem, found, exact)
        for way, call in ways(problem, seed, widths):
            began = time.time()
            mean, more = call()
            judged(way, mean, time.time() - began, more)
        began = time.time()
        again = solvers.relearned(problem, wide, 60, seed + 40_000)
        judged("exact, prior learned again", solvers.sampler(again, wide, 8, 10, *reads, seed + 50_000)[0], time.time() - began, {})
        if cohort is not None:
            began = time.time()
            true, _rest = problems.saved(out / "problems_true" / path.name, problems.of_cohort, cohort, f"{name}_s{seed}", people, "oracle")
            judged("exact, true prior", solvers.sampler(true, wide, 8, 10, *reads, seed + 60_000)[0], time.time() - began, {})
    except Exception:  # noqa: BLE001 - whatever ends a trait is its row, and the next ones go on
        rows.append({"setting": name, "seed": seed, "way": "failed", "why": traceback.format_exc()[-1500:]})
    if means:
        np.savez(out / "means" / f"{name}.{seed}.npz", **means)
    return _kept(out / (f"rows {label}" if label else "rows") / f"{name}.{seed}.jsonl", rows)


def _kept(path: Path, rows: list[dict]) -> list[dict]:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


MISSED = {
    "strong_ld_0.05_causal_h0.2_cases_0.3": (2, 3, 8, 9, 10, 12, 14, 19),
    "strong_ld_1_causal_h0.05": (14,),
    "strong_ld_0.05_causal_h0.2": (2, 4, 11, 14, 15, 16, 18),
    "strong_ld_1_causal_h0.2": (1, 3, 4, 10, 15, 17),
    "strong_ld_1_causal_h0.2_cases_0.3": (9, 10, 12),
    "strong_ld_0.05_causal_h0.05": (3,),
}
"""Of the 240 traits with seeds 0 to 19, the 26 where the package with 8 orders had an r2 more than .002 below the one with 64. They were picked by that
difference, so there 8 orders look worse than they are and 64 look better: a table of them stands beside the one of all others, never alone."""


def against_cohort(rows: list[dict]) -> bool:
    return any(row["setting"] not in correctness.SETTINGS for row in rows)


def printed(rows: list[dict], against: str = "package") -> None:
    failed = [row for row in rows if row["way"] == "failed"]
    for row in failed[:3]:
        print("FAILED", row["setting"], row["seed"], row["why"])
    ended = {(row["setting"], row["seed"]) for row in failed}
    rows = [row for row in rows if (row["setting"], row["seed"]) not in ended]
    groups = {} if against_cohort(rows) else {"strong LD": lambda name: name.startswith("strong") and "cases" not in name, "no LD": lambda name: name.startswith("none"), "strong LD, yes/no": lambda name: "cases" in name}
    sets = [(title, [row for row in rows if own(row["setting"])]) for title, own in groups.items()]
    if groups:
        missed = [row["seed"] in MISSED.get(row["setting"], ()) for row in rows]
        sets += [(title, [row for row, one in zip(rows, missed) if one == which]) for title, which in (("where 8 orders missed, picked for it", True), ("all others", False))]
    sets += [(name, [row for row in rows if row["setting"] == name]) for name in dict.fromkeys(row["setting"] for row in rows)]
    for title, mine in sets:
        if not mine:
            continue
        table: dict[str, dict] = {}
        for row in mine:
            table.setdefault(row["way"], {})[row["setting"], row["seed"]] = row
        reference = table[against]
        print(f"\n== {title}: {len(reference)} traits, {len({seed for _name, seed in reference})} seeds, {len(failed)} failed in all")
        print(f"{'way':56}{'r2':>8}{'less ' + against:>14}{'(se)':>8}{'low 95':>8}{'worst':>8}{'slope':>7}{'off':>7}{'seconds':>9}")
        for way, by in table.items():
            seeds = sorted({seed for _name, seed in by})
            less = np.array([np.mean([by[key]["r2"] - reference[key]["r2"] for key in by if key[1] == seed]) for seed in seeds])
            error = float(less.std(ddof=1) / np.sqrt(len(less))) if len(less) > 1 else np.nan
            slopes = [row["slope"] for row in by.values() if row["slope"] is not None]
            worst = min(by[key]["r2"] - reference[key]["r2"] for key in by)
            print(f"{way:56}{np.mean([row['r2'] for row in by.values()]):8.4f}{less.mean():+14.4f}{error:8.4f}{less.mean() - 2.09 * error:+8.4f}{worst:+8.3f}"
                  f"{np.median(slopes):7.3f}{np.mean([np.nan if row['off'] is None else row['off'] for row in by.values()]):7.3f}{np.mean([row['seconds'] for row in by.values()]):9.2f}")
        told = [key for key, row in reference.items() if row.get("sv_r2") is not None]
        if told:
            print(f"   the SVs' part alone, {len(told)} traits with SVs that act; their share of the genetic variance {np.mean([row['true_sv_share'] for by in table.values() for row in by.values() if 'true_sv_share' in row] or [np.nan]):.3f}")
            for way, by in table.items():
                keys = [key for key in told if key in by and by[key].get("sv_r2") is not None]
                if len(keys) > 1:
                    gain = np.array([by[key]["sv_r2"] - reference[key]["sv_r2"] for key in keys])
                    print(f"      {way:53}{np.mean([by[key]['sv_r2'] for key in keys]):8.4f}{gain.mean():+14.4f}{gain.std(ddof=1) / np.sqrt(gain.size):8.4f}   share {np.mean([by[key]['sv_share'] or 0.0 for key in keys]):.3f}")
        for part in ("search", "sweeps", "rounds", "solutions", "moved", "people inside"):
            shown = {way: round(float(np.mean([row[part] for row in by.values()])), 3) for way, by in table.items() if all(row.get(part) is not None for row in by.values())}
            print(f"   {part}: {shown}")
        if "exact" not in table:
            continue
        found = [row["repaired"] for row in table["exact"].values()]
        halves = np.mean([row["halves"] for row in table["exact"].values()])
        print(f"   what orders repair: {np.mean([f['solutions'] for f in found]):.1f} solutions worth {np.mean([f['worth'] for f in found]):.1f}, {np.mean([f['apart'] for f in found]):.2f} nats apart, "
              f"{np.mean([f['linked'] for f in found if f['linked'] is not None] or [np.nan]):.2f} of it in records linked above .8; exact's own error {halves:.3f}")
        carriers, sums = (np.array([f[part] for f in found if f[part]]) for part in ("carriers", "sums"))
        if len(carriers):
            print(f"   carriers of an effect: first {carriers[:, 0].mean():.2f}, average {carriers[:, 1].mean():.2f}, exact {carriers[:, 2].mean():.2f}; its group's sum off by first {np.median(sums[:, 0]):.3f}, average {np.median(sums[:, 1]):.3f}")


def each_trait(rows: list[dict], against: str) -> None:
    """Every trait's r2 by each version of the package, the largest losses to ``against`` first: whether its law has settled and the r2 of each start stand beside a learned one's."""
    by: dict[str, dict] = {}
    for row in rows:
        if row["way"] not in ("failed", "exact"):
            by.setdefault(row["way"], {})[row["setting"], row["seed"]] = row
    reference = by.pop(against)
    for way, mine in by.items():
        shared = sorted(reference.keys() & mine.keys(), key=lambda trait: mine[trait]["r2"] - reference[trait]["r2"])
        if not shared:
            sys.exit(f"no trait has both {way} and {against}")
        less = np.array([mine[trait]["r2"] - reference[trait]["r2"] for trait in shared])
        error = less.std(ddof=1) / np.sqrt(less.size) if less.size > 1 else np.nan
        print(f"\n== {way} less {against}, trait by trait: {less.size} traits, mean {less.mean():+.4f} ({error:.4f}), {np.sum(less < -0.005)} lose more than .005, {np.sum(less > 0.005)} gain more")
        for trait, change in zip(shared, less):
            row = mine[trait]
            told = "" if row.get("settled") is None else f"  {'settled' if row['settled'] else 'NOT settled'}, by start {', '.join(f'{start} {own:.4f}' for start, own in row['starts'].items())}"
            print(f"{change:+.4f}  {reference[trait]['r2']:.4f} {row['r2']:.4f}  people inside {row['people inside']}  {trait[0]} {trait[1]}{told}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, nargs=2, default=(0, 10))
    parser.add_argument("--settings", nargs="+", default=list(correctness.SETTINGS))
    parser.add_argument("--cohort", type=Path, help="a cohort of prior_study.cohort with its traits; --settings then names them without the seed")
    parser.add_argument("--people", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--package", help="only the fit of the package that is here, its rows under this name beside the others in OUT")
    parser.add_argument("--arm", choices=("full", "oracle"), default="full", help="with --package: the prior is the fit's own, or the one that the effects were drawn from")
    parser.add_argument("--read", action="store_true", help="fit nothing: the tables of the rows that OUT holds")
    parser.add_argument("--against", default="package", help="the way that the others are compared with")
    given = parser.parse_args()
    if given.arm != "full" and not given.package:
        parser.error("--arm goes with --package")
    if given.read:
        rows = [json.loads(line) for path in sorted(given.out.glob("rows*/*.jsonl")) for line in path.read_text().splitlines()]
        held = {row["way"] for row in rows}
        if given.against not in held or len(held - {"failed"}) < 2:
            sys.exit(f"nothing to compare with {given.against}: {given.out} holds {', '.join(sorted(held)) or 'no rows'}")
        printed(rows, given.against)
        each_trait(rows, given.against)
        by = {(row["way"], row["setting"], row["seed"]): row for row in rows}
        for (way, name, seed), row in by.items():
            if way == "whole, 64 orders" and abs(row["r2"] - (own := by["package", name, seed])["r2"]) > 0.005:
                print(f"package {own['r2']:.4f} with {own['solutions']} solutions, its search repeated here {row['r2']:.4f}, exact {by['exact', name, seed]['r2']:.4f}, "
                      f"squares {own['squares']:.1e}, shifts {own['shifts']}, converged {own['converged']}: {name} {seed}")
        return
    for folder in ("problems", "problems_true", "rows", "means", *([f"rows {given.package}"] if given.package else [])):
        (given.out / folder).mkdir(parents=True, exist_ok=True)
    tasks = [(given.out, name, seed, given.cohort, given.people, given.package, given.arm) for seed in range(*given.seeds) for name in given.settings]
    rows: list[dict] = []
    with multiprocessing.get_context("spawn").Pool(given.workers) as pool:
        for count, more in enumerate(pool.imap_unordered(one, tasks), 1):
            rows += more
            if count % 24 == 0:
                print(f"{count} of {len(tasks)} traits", flush=True)
    if given.package:
        print(f"{given.package}: {len(rows)} fits, {sum(row['way'] == 'failed' for row in rows)} failed")
    else:
        rows = [json.loads(line) for task in tasks for path in given.out.glob(f"rows*/{task[1]}.{task[2]}.jsonl") for line in path.read_text().splitlines()]
        printed(rows, given.against)
    if failed := [row for row in rows if row["way"] == "failed"]:
        sys.exit(f"{len(failed)} of {len(tasks)} traits failed, {failed[0]['setting']} {failed[0]['seed']} by this:\n{failed[0]['why']}")


if __name__ == "__main__":
    main()
