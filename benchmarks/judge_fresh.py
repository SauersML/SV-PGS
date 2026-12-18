"""The rules for true_law.py on the first twelve cohorts, written before any of its rows: judge_fresh.py PART.TSV...

R is the mean variance of the draws over the mean squared error, both summed over the cohorts first, because a mean of ratios lies above 1 by itself. Its
standard error leaves out one cohort at a time. A difference counts from two standard errors on.

1. The sampler: R under the true law, all six cells together. It has to be 1. Off by more than two errors: a fault of the draws.
2. The learned law: log R of ``own`` less log R of ``true``, all six cells together. Above 0: the learned law makes the ranges too wide; below 0: too narrow.
3. The added records: variance and squared error of ``own``, imputed less ordinary, trait known in everybody. The variance up and the error not: they widen the
   ranges for nothing. Then the learned law's expectation over the ordinary records, over the true law's, says in both settings whether it comes from there.
4. The frequencies of all training people (``all``) are no worse than each trait's own (``own``) if, by how far R lies from 1 and by r2, neither the mean over the
   six cells is worse by more than 2 errors nor any single one of the twelve by more than 3.2. (With 2 errors for each of twelve, at least one would look worse in about a
   third of the cases where nothing differs; 3.2 makes that about one in twenty.)
"""
import csv
import math
import statistics
import sys

rows = [row for path in sys.argv[1:] for row in csv.DictReader(open(path), delimiter="\t")]
NUMBERS = ("r2", "slope", "squared_error", "variance", "variance_with_covariates", "in_range", "width", "lost", "expected_ordinary", "expected_added", "added_share", "true_variance", "settled")
cell = {(row["records"], row["people"], row["law"], int(row["seed"])): {name: float(row[name]) for name in NUMBERS} for row in rows}
seeds = sorted({key[3] for key in cell})
CELLS = [(kind, people) for kind in ("ordinary", "imputed") for people in ("all", "a third", "one sex")]
LAWS = ("true", "own", "all")
assert len(cell) == len(seeds) * len(CELLS) * len(LAWS), "some rows are missing"


def jackknife(number):
    """``number(seeds)`` and its standard error, leaving out one cohort at a time."""
    left = [number([seed for seed in seeds if seed != out]) for out in seeds]
    middle = statistics.fmean(left)
    return number(seeds), math.sqrt((len(seeds) - 1) / len(seeds) * sum((one - middle) ** 2 for one in left))


def paired(values):
    return statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))


def ratio(law, cells, among):
    variance, error = (sum(cell[kind, people, law, seed][name] for kind, people in cells for seed in among) for name in ("variance", "squared_error"))
    return variance / error


def expected(law, kind, among):
    return sum(cell[kind, "all", law, seed]["expected_ordinary"] for seed in among)


def said(name, found, about=0.0):
    value, error = found
    verdict = "ABOVE" if value > about + 2 * error else "BELOW" if value < about - 2 * error else "no difference seen from"
    print(f"{name}: {value:.4f} ({error:.4f}), {verdict} {about:g}")


print(f"{len(seeds)} cohorts {seeds}; not settled: {sum(one['settled'] == 0 for one in cell.values())} of {len(cell)}")
said("1. R under the true law, all six cells", jackknife(lambda among: ratio("true", CELLS, among)), 1.0)
said("2. log R, own less true, all six cells", jackknife(lambda among: math.log(ratio("own", CELLS, among) / ratio("true", CELLS, among))))
said("   R as the package learns it, all six cells", jackknife(lambda among: ratio("own", CELLS, among)), 1.0)
for law in ("own", "true"):
    for name in ("variance", "squared_error"):
        said(f"3. {law}, everybody, imputed less ordinary, {name}", paired([cell["imputed", "all", law, seed][name] - cell["ordinary", "all", law, seed][name] for seed in seeds]))
for kind in ("ordinary", "imputed"):
    said(f"   {kind}: expected over the ordinary records, learned over true", jackknife(lambda among: expected("own", kind, among) / expected("true", kind, among)), 1.0)
said("   the same, imputed over ordinary", jackknife(lambda among: expected("own", "imputed", among) * expected("true", "ordinary", among) / expected("true", "imputed", among) / expected("own", "ordinary", among)), 1.0)


def farther(cells, among):
    return statistics.fmean(abs(ratio("all", [one], among) - 1.0) - abs(ratio("own", [one], among) - 1.0) for one in cells)


def r2_change(cells):
    return paired([statistics.fmean(cell[kind, people, "all", seed]["r2"] - cell[kind, people, "own", seed]["r2"] for kind, people in cells) for seed in seeds])


worse = []
print("4. all against own: how much farther R lies from 1, and the change of r2")
for name, cells, bar in (("mean of the six", CELLS, 2.0), *((", ".join(one), [one], 3.2) for one in CELLS)):
    (far, far_error), (r2, r2_error) = jackknife(lambda among: farther(cells, among)), r2_change(cells)
    found = [what for what, bad in (("R", far > bar * far_error), ("r2", r2 < -bar * r2_error)) if bad]
    worse += [f"{name}: {what}" for what in found]
    print(f"   {name:20s} R {far:+.4f} ({far_error:.4f})   r2 {r2:+.4f} ({r2_error:.4f}) {'WORSE' if found else ''}")
print(f"   {'WORSE in ' + '; '.join(worse) if worse else 'no worse by the rule'}")

print("\nEach cell: R and its error, R with the covariates' part left in the variance, share inside the 90% range and its error, r2, what records outside the fit hold")
for kind, people in CELLS:
    for law in LAWS:
        value, error = jackknife(lambda among: ratio(law, [(kind, people)], among))
        mean = {name: statistics.fmean(cell[kind, people, law, seed][name] for seed in seeds) for name in NUMBERS}
        inside, inside_error = paired([cell[kind, people, law, seed]["in_range"] for seed in seeds])
        print(f"  {kind:8s} {people:8s} {law:4s}  {value:.3f} ({error:.3f})  {mean['variance_with_covariates'] / mean['squared_error']:.3f}  {inside:.3f} ({inside_error:.3f})  {mean['r2']:.4f}  {mean['lost']:.2g}")
