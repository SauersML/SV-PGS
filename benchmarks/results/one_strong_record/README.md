# Does the fit find a trait's one strong record, or does it stop where no record has an effect?

<!-- version -->
*Made with 7b633120 (2026-12-17), the newest of 6 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** That depends on where the search for the prior starts, and on the evidence it climbs. From the densities' own start and with the evidence repaired, as the package does
it since b85dbb88, a fit loses 2 of the 133 signals that can be found. Three starts lose 17 with the same repair, and mean r2 is .815 against .727. Before the repair one start,
another one, lost 62 and three lost 26 or 28. Whether a sweep updates the records in pieces of 1,024 or in panels of 32 makes no difference that these data sets can show.

**Question.** Few people and one record with a fifth of the trait's variance: a search that begins and ends at "no effect" loses the whole signal, r2 near 0 instead of near 1. In a mean over
ordinary traits that hardly shows. [`prior_one_start`](../prior_one_start) found one start to be enough
without linkage disequilibrium, and left open what happens with it.

**Compared.** 144 data sets, each a function of its seed: 140 people in training and 500 to score, 2,877 records, one of them causal, heritability .2. How
closely neighbouring records are linked is drawn for each data set: not at all, or with a correlation of .7, .95 or .995 before their alleles are drawn from it. Six versions of the
package fit each of them once.

| `method` | Commit | A sweep updates | The search at each place of the penalty weights starts |
|---|---|---|---|
| `panels, three starts` | 0cd3b9c4 | 32 records at a time | where it stands, from the flat density, and from the best of a grid of log-normals |
| `panels, one start` | 2b6e0da2 | 32 records at a time | where it stands |
| `pieces, three starts` | e00102c6 | 1,024 records from one table of correlations | as the first |
| `pieces, one start` | 9d87c1e6 | 1,024 records from one table of correlations | where it stands |
| `pieces, three starts, V repaired` | 156b8488 | as the one above | as the first, and the evidence V is repaired (d5dec3e5) |
| `pieces, densities' own start, V repaired` | 7b633120 | as the one above | where it stands; the first of all from the densities' own start, not from one variance for every effect |

A signal can be found if any of the six has an r2 of at least .1 with the true genetic value. It is lost where a version's r2 is less than half of the best one's.

## What was found

| Version | Lost, of 133 | Mean r2 of all 144 | Seconds of all fits | Slowest fit |
|---|---|---|---|---|
| Panels, three starts | 28 | .672 | 3,572 | 1,118 |
| Panels, one start | 62 | .447 | 1,935 | 97 |
| Pieces, three starts | 26 | .686 | 3,528 | 980 |
| Pieces, one start | 62 | .449 | 1,968 | 148 |
| Pieces, three starts, evidence repaired | 17 | .727 | 4,766 | 256 |
| Pieces, densities' own start, evidence repaired | 2 | .815 | 3,313 | 244 |

- **The densities' own start less three starts, both repaired**, over pairs of the same data set: r2 +.089 ± .023. In 18 data sets it is better by more than .05, in 4 worse: .16 instead of .54 in the
  worst.
- **One start less three before the repair**: r2 −.225 ± .038 with panels, −.237 ± .038 with pieces.
- **Pieces less panels**: +.014 ± .012 with three starts, +.002 ± .018 with one. In 7 and 10 of the 144 data sets they are more than .01 apart, in both directions.
- **Hardly any fit converged**: 1 or 2 of 144 with three starts, none with one. What they return is the best state they reached.
- **In 11 data sets no version finds anything.** Whether anything could is not known here.

Lost, by the correlation of neighbouring records before their alleles are drawn:

| Correlation | Signals | Pieces, three starts | Pieces, one start | Three starts, repaired | Densities' own start, repaired |
|---|---|---|---|---|---|
| 0 | 39 | 7 | 25 | 5 | 2 |
| .7 | 32 | 8 | 14 | 5 | 0 |
| .95 | 24 | 5 | 13 | 4 | 0 |
| .995 | 38 | 6 | 10 | 3 | 0 |

`lost.tsv` names the data sets that each version loses.

## What this can't show

- What the start and the repair do apart. The densities' own start was not run here on the evidence before its repair.
- Anything about more people, more causal records or yes/no traits.
- The speed. The four older versions ran beside each other on a busy machine and the two repaired ones on another. With three starts before the repair ten of the 144 fits take half of all seconds.

## Making it again

Each version ran with its own package, tests and benchmarks, and this folder's script. On four cores that took 9 minutes with one start and 21 to 23 with three, with less than 2 GB for each:

    git checkout e00102c6 -- sv_pgs tests benchmarks && git checkout HEAD -- benchmarks/one_strong_record.py
    uv run python -m benchmarks.one_strong_record OUT.tsv --method "pieces, three starts" --commit $(git rev-parse e00102c6) --seeds 0 144 --workers 4
    git checkout HEAD -- sv_pgs tests benchmarks

7b633120 is not on the main branch; the tag `experiment/one_strong_record/7b633120` keeps it.
