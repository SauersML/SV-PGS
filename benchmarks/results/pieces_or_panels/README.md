# Does a fit end somewhere else when a sweep updates a thousand records from shared products, not 32 at a time?

**Answer.** No for traits measured in everybody. Where people are missing or the trait is yes/no, about every second solve ends at another of the optima that strong LD has. On average
that costs nothing: r2 in new people is .0002 ± .0004 higher for traits measured in 70% of people, .0017 ± .0006 with 10% cases and .005 ± .002 with 1% cases. A single yes/no trait can lose
.04 or gain .09. The solves take a third to a fifth of the time.

**Compared.** One solve of the effects at a given prior and noise, from the same start, in two ways. "Panels" read the genotypes again after every 32 records, and only commits up to 28f1fe1e have them on processors. "Pieces" update
1,024 neighbouring records from one table of correlations, the same for every trait, and read the genotypes once for all of them. That table is exact for a trait measured in everybody. Where
people are missing, or have other weights as in a yes/no trait, it isn't: there a piece goes only a part of its way if the whole of it might raise the objective.

Simulated people with imputed dosages, typed densely or sparsely as in [`packed_codes`](../packed_codes); 8,192 records on each of three stretches; four traits of each kind for each stretch, number of people and
typing, 288 in all. 1% of the records have an effect, with heritability .1. r2 is that with the true genetic value in 20,000 people who are in no fit. A lower objective is the better optimum. ± is a
standard error over the 18 groups of traits that share people and records.

| | Traits | r2, panels | r2, pieces less panels | Lowest and highest | Objective, pieces less panels |
|---|---|---|---|---|---|
| Measured | 72 | .884 | .0000 | .0000 to .0000 | .0 |
| Measured in 70% | 72 | .827 | +.0002 ± .0004 | −.012 to +.015 | −.1 ± .5 |
| Yes/no, 10% cases | 72 | .475 | +.0017 ± .0006 | −.014 to +.023 | −2.6 ± 1.3 |
| Yes/no, 1% cases | 72 | .179 | +.0051 ± .0021 | −.041 to +.094 | −5.6 ± 1.7 |
| *15,000 people* | 96 | .453 | +.0009 ± .0003 | −.014 to +.032 | −.6 ± .2 |
| *40,000 people* | 96 | .606 | +.0009 ± .0007 | −.025 to +.027 | −1.1 ± .8 |
| *80,000 people* | 96 | .714 | +.0034 ± .0014 | −.041 to +.094 | −4.5 ± 1.4 |

108 solves end more than .1 apart in the objective, 68 of them lower with pieces and 40 higher. All 576 solves settled. A group of 16 traits took 3.7 times as long with panels for sparsely typed people and 4.5
times for densely typed ones (medians of 9 each; 1.4 to 5.1).

## What this can't show

- Whole fits. They learn the prior around such solves, try several orders and average what these find, so one trait's jump to another optimum counts for less there.
- Why pieces find the lower optimum more often. That may be chance in these stretches.
- Other stretches: the records come from 2 Mb with little recombination.

## Making it again

`traits.tsv` has a row for each trait and way. The people are the set with the most people in `packed_codes`, whose page says how to make them. Then, for each typing, with 40 GB, half an hour of solves on 16 cores of an
EPYC 7763 (dense) or five minutes on those of an EPYC 7702 (sparse):

    git fetch origin tag experiment/pieces_or_panels/e1557c11 && git checkout experiment/pieces_or_panels/e1557c11
    uv run python -m benchmarks.pieces_or_panels PEOPLE/codes_dense.npy found.tsv

The commit is the one at which pieces came to processors, before the panels went; `experiment/pieces_or_panels/3ac80fc6` gives the same numbers for the pieces as they were a little later (`--ways pieces`).
