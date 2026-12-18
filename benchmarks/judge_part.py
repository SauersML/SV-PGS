"""The paired test's rules, written before its rows, on those of all its parts: judge_part.py PART.TSV..."""
import csv
import statistics
import sys

rows = [row for path in sys.argv[1:] for row in csv.DictReader(open(path), delimiter="\t")]
SHOWN = ("r2", "slope", "squared_error", "variance", "largest_variance", "in_range", "width", "their_share", "share_below", "share_added", "carriers_variance", "others_variance")
WAYS = ("own", "all", "bent")


def paired(values):
    return statistics.mean(values), statistics.stdev(values) / len(values) ** 0.5


for kind in ("ordinary", "imputed"):
    for people in ("all", "a third", "one sex"):
        cell = {way: {int(row["seed"]): {name: float(row[name]) for name in SHOWN} | {"settled": int(row["settled"])} for row in rows if (row["records"], row["people"], row["frequencies"]) == (kind, people, way)} for way in WAYS}
        seeds = sorted(set.intersection(*(set(cell[way]) for way in WAYS)))
        print(f"\n{kind}, {people}: {len(seeds)} cohorts {seeds}, settled {[sum(cell[way][seed]['settled'] for seed in seeds) for way in WAYS]}")
        for name in SHOWN:
            values = {way: [cell[way][seed][name] for seed in seeds] for way in WAYS}
            if any(value != value for value in values["own"]):
                continue
            print(f"  {name:18s}" + "".join(f" {way} {statistics.mean(values[way]):.4g}" for way in WAYS), end="")
            for before, after in (("own", "all"), ("all", "bent")):
                by, error = paired([values[after][place] - values[before][place] for place in range(len(seeds))])
                print(f" | {after}-{before} {by:+.3g} ({error:.2g})", end="")
            print()
        # How far from right: the share inside from .90, and the mean variance from the squared error, on the log scale and as it is. Below 0: nearer.
        for name, off in (
            ("in_range off", lambda one: abs(one["in_range"] - 0.9)), ("variance off", lambda one: abs(one["variance"] - one["squared_error"])),
        ):
            for before, after in (("own", "all"), ("all", "bent")):
                by, error = paired([off(cell[after][seed]) - off(cell[before][seed]) for seed in seeds])
                verdict = "NEARER" if by < -2 * error else "FARTHER" if by > 2 * error else "same"
                print(f"  {name}: {after} against {before} {by:+.3g} ({error:.2g}) {verdict}")
        for before, after in (("own", "all"), ("all", "bent")):
            by, error = paired([cell[after][seed]["r2"] - cell[before][seed]["r2"] for seed in seeds])
            print(f"  r2 rule, {after} against {before}: {'LOWER THAN ALLOWED' if by < -(0.002 + 2 * error) else 'fine'}")
        ratio = statistics.mean(cell["all"][seed]["variance"] for seed in seeds) / statistics.mean(cell["all"][seed]["squared_error"] for seed in seeds)
        print(f"  mean variance over squared error with all: {ratio:.3f}; the added records' share of the spread: {statistics.mean(cell['all'][seed]['share_added'] for seed in seeds):.4f}")
