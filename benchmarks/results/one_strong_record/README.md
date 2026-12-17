# Does the fit find a trait's one strong record, or does it stop where no record has an effect?

**Answer.** That depends on where the search for the prior starts. With one start it loses 42 of the 115 signals that can be found, with three starts 6 to 8, and r2 is .23 ± .04 lower with
one. Whether a sweep updates the records in pieces of 1,024 or in panels of 32 makes no difference that these data sets can show.

**Question.** Few people and one record with a fifth of the trait's variance: a search that begins and ends at "no effect" loses the whole signal, r2 near 0 instead of near 1. In a mean over
ordinary traits that hardly shows. [`prior_one_start`](../prior_one_start) found one start to be enough
without linkage disequilibrium, and left open what happens with it.

**Compared.** 144 data sets, each a function of its seed: 140 people in training and 500 to score, 2,877 records, one of them causal, heritability .2. How
closely neighbouring records are linked is drawn for each data set: not at all, or with a correlation of .7, .95 or .995 before their alleles are drawn from it. Four versions of the
package fit each of them once.

| `method` | Commit | A sweep updates | The search at each place of the penalty weights starts |
|---|---|---|---|
| `panels, three starts` | 0cd3b9c4 | 32 records at a time | where it stands, from the flat density, and from the best of a grid of log-normals |
| `panels, one start` | 2b6e0da2 | 32 records at a time | where it stands |
| `pieces, three starts` | e00102c6 | 1,024 records from one table of correlations | as the first |
| `pieces, one start` | 9d87c1e6 | 1,024 records from one table of correlations | where it stands |

A signal can be found if any of the four has an r2 of at least .1 with the true genetic value. It is lost where a version's r2 is less than half of the best one's.

## What was found

| Version | Lost, of 115 | Mean r2 of all 144 | Seconds of all fits | Slowest fit |
|---|---|---|---|---|
| Panels, three starts | 8 | .672 | 3,572 | 1,118 |
| Panels, one start | 42 | .447 | 1,935 | 97 |
| Pieces, three starts | 6 | .686 | 3,528 | 980 |
| Pieces, one start | 42 | .449 | 1,968 | 148 |

- **One start less three**, over pairs of the same data set: r2 −.225 ± .038 with panels, −.237 ± .038 with pieces.
- **Pieces less panels**: +.014 ± .012 with three starts, +.002 ± .018 with one. In 7 and 10 of the 144 data sets they are more than .01 apart, in both directions.
- **Three starts still miss some.** In seven data sets a version with three starts has an r2 below .1 where another version has more than .9.
- **Hardly any fit converged**: 2 of 144 with three starts, none with one. What they return is the best state they reached.
- **In 29 data sets no version finds anything.** Whether anything could is not known here.

`lost.tsv` names the data sets that each version loses.

## What this can't show

- How later versions do. All four are from before the repair of the evidence V in d5dec3e5, and the package has had its three starts again since 156b8488.
- Anything about more people, more causal records or yes/no traits.
- Whether signals are lost more often where records are closely linked. The table doesn't split the data sets by it yet.
- The speed. The four versions ran beside each other on a busy machine, and with three starts ten of the 144 fits take half of all seconds.

## Making it again

Each version ran with its own package, tests and benchmarks, and this folder's script. On four cores that took 9 minutes with one start and 21 to 23 with three, with less than 2 GB for each:

    git checkout e00102c6 -- sv_pgs tests benchmarks && git checkout HEAD -- benchmarks/one_strong_record.py
    uv run python -m benchmarks.one_strong_record OUT.tsv --method "pieces, three starts" --commit $(git rev-parse e00102c6) --seeds 0 144 --workers 4
    git checkout HEAD -- sv_pgs tests benchmarks
