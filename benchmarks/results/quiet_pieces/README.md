# Can most of the genome get a simple prior, and only the rest the full one?

**Answer.** No. With the full fit's effects kept in the tenth of the genome with the strongest associations and one variance for all effects elsewhere, r2 with the genetic value falls by .037 to .061 in three of four simulated traits (standard errors .003 to .007), where .001 was allowed. In the fourth it rises by .010 (.005), which is not explained yet.

*One trait per row, quantitative traits only. Of the four fits only the fourth was finished.*

## The question

A fit visits every variant many times, and most of the genome holds no strong effect. If the quiet part could be treated with a simple prior, one variance for every
effect, its effects would be the solution of one linear system, and the visits could go where the signal is. This page asks what that costs in accuracy before
anybody builds it.

## What came out

Change of r2 with the genetic value in 10,000 people held out, against the fit's own score, by the share of the genome that counts as quiet:

| People, causal records | r2 of the fit | Quiet part | 50 % | 75 % | 90 % | 95 % | 98 % | 100 % | Standard error at 90 % |
|---|---|---|---|---|---|---|---|---|---|
| 100,000, 1,000 | .4193 | one variance | -.059 | -.039 | -.037 | -.035 | -.064 | -.106 | .007 |
| | | no effects | -.052 | -.095 | -.153 | -.180 | -.262 | -.419 | .006 |
| 30,000, 100 | .6876 | one variance | -.054 | -.062 | -.061 | -.124 | -.168 | -.435 | .003 |
| | | no effects | -.009 | -.041 | -.056 | -.157 | -.236 | -.688 | .002 |
| 30,000, 10,000 | .2493 | one variance | -.059 | -.051 | -.052 | -.054 | -.055 | -.055 | .005 |
| | | no effects | -.070 | -.141 | -.195 | -.211 | -.231 | -.249 | .007 |
| 30,000, 1,000 | .1844 | one variance | -.009 | +.009 | +.010 | +.013 | +.008 | -.042 | .005 |
| | | no effects | -.030 | -.066 | -.092 | -.101 | -.113 | -.184 | .004 |

- **The signal is concentrated, the score is not.** 90 % of the variance of the fit's score sits in 5, 2, 51 and 4 % of the genome, in the order of the table. The rest still carries too much of the
  accuracy to be treated roughly.
- **No part is quiet.** In no fit does any stretch of 256 records end within 1/64 of the noise variance of where one variance puts it.
- **A better choice of the quiet part doesn't help enough.** Chosen with hindsight, by how far the fit moved away from one variance, 90 % cost -.029, -.045 and -.054, and +.014 in the last trait.
- **The last trait** was found by looking, one of four. A mix of the full fit and one variance predicts better there than either alone. A plain average of the two scores may do the same; that and
  fresh traits come next.

## Where do different orders of the search end apart?

The search for other solutions visits the records in 64 random orders. One and the same trait was fitted among more and more records of 30,000 simulated people, heritability .05, its causal
records always in the same 10,000. A stretch of 256 neighbouring records counts as apart if any order's effects lie more than 1/64 nats from the main solution's there.

| Trait | 10,000 records, 39 stretches | 20,000 records, 78 | 50,000 records, 195 | 100,000 records, 389 |
|---|---|---|---|---|
| measured, 200 causal | 37 | 41 | 44 | 46 |
| measured, 1,000 causal | 36 | 41 | no result | 55 |
| yes/no, 10 % cases, 200 causal | 18 | 18 | 14 | not run |

- **The number of such stretches hardly grows while the genome gets ten times as long,** so their share falls: from 95 to 12 % in the first row. That was expected.
- The added records have no effects here. In a real genome signals are spread over all of it, so this is the cheap end, not a forecast for millions of records.
- One trait and one fit per cell. The measured trait with 1,000 causal records ran out of time at 50,000. A fit with 300,000 records and 200 causal ones hit its limit of ten hours on 32 cores.

## What was compared

Simulated people of mixed ancestry and about 99,500 records, heritability .05. Each fit's effects are the last place its search had saved. The genome is cut into stretches of 256 neighbouring
records, ranked by the largest squared z score in them, which is known before a fit. In the quiet ones the effects are

- **one variance:** solved again with the variance h2 / records for each effect, given the fit's effects in the other stretches, with the true h2;
- **no effects:** set to zero.

Standard errors are over the people held out, paired, from 200 resamplings.

It was expected that with 100 causal records 85 % of the stretches would never move from the simple solution. That was wrong: all of them moved.

## What this can't show

- Anything about yes/no traits.
- How the fit would change if the rest were fitted again beside a simple quiet part. The effects in the active stretches are the full fit's.
- How another draw of the effects comes out. The standard errors don't include that.
- A treatment that gives the same answer with fewer visits. Only approximate ones are ruled out here.

## The command

The program is at `602fb0c7`, which isn't in main: `git fetch origin tag experiment/quiet_pieces/602fb0c7`. The first fit was made by `e02d5109`, the other three by `f614e62c`.

    uv run python -m benchmarks.quiet_ceiling COHORT TRAITS STATE --people 30000

`COHORT` is a folder made by `benchmarks.simulate`, `TRAITS` an `.npz` with `quantitative` and `genetic` for its people, and `STATE` a pickled dictionary with a fit's `mean` for each record and its
`noise`. The four saved places are not in the repository, so these exact rows can't be made again from it, only the same measurement on a new fit. All rows together took 11 minutes on 16 cores
(AMD EPYC 7763) with less than 44 GB.

The count of stretches is made by `benchmarks.quiet_pieces` at `a6b97a43`, where main's history has it; the program isn't in main any more. `HOME` holds a cohort of `benchmarks.simulate`, and `--every` 10, 5, 2
and 1 give the four sizes:

    uv run python -m benchmarks.quiet_pieces HOME OUT --people 30000 --every 1 --causal 200 --among 10 --within 100000 --heritability 0.05 --seed 21 --count
