# What does a rare disease gain from a common relative?

*Nothing has been fitted yet. The question, the design, the guesses and the rule were written down first.*

**Question.** Many diseases are measured on the same people. Some of them are related: the same records have effects on both, mostly in the same
direction. A disease with 50, 200 or 500 cases may have a relative with thousands. How much better could its score be, how much of that can be
had without fitting anything a second time, and does it hurt a disease that has no relative?

Knowing only the *place* of the effects was [not worth it](../shared_places). Here size and sign are shared as well.

## Two traps

- **The same people.** Diseases can occur together without sharing a gene. The chance errors of their scores are then correlated, and a plain regression of
  one disease on the other's score takes that for a relation. The errors' correlation is known: it is that of the diseases among the people.
- **Few cases cannot say who the relatives are.** One region of 5 Mb says next to nothing about it. The whole genome does, so the relation has to be learned
  from all regions at once, while the effects are learned region by region.

## Design

- **People, records, strength:** as in [`shared_places`](../shared_places): 99,999 people in training, 20,001 held out, ten copies of 10,000 records, together a sixtieth
  of a genome, heritability .008 on the liability scale. Thirty such parts, with the same diseases and relations, stand for half a genome.
- **Diseases:** 100, ten each with 50, 200, 500 and 2,000 cases, sixty with 1,000 to 30,000, evenly spread on the log scale.
- **Effects:** about 20 records per copy, SVs three times as often and with twice the variance. Relatives have theirs at the same records, with a correlation.

| Scenario | Who is related | Correlation of effects | Share of the rest of the liability in common |
|---|---|---|---|
| `apart` | nobody | 0 | .3 in groups of ten |
| `apart_together` | nobody | 0 | .8 in groups of ten |
| `pair` | each disease with 50 to 2,000 cases has one relative with 1,000 to 30,000 | .5 | .3 in the pair |
| `pair_weak` | the same | .25 | .3 in the pair |
| `group` | ten groups of ten | .5 | .3 in the group |
| `group_together` | ten groups of ten | .5 | .8 in the group |

- **Scores:**
  - `nothing`: the exact posterior mean from the disease's own data.
  - `told` (**the ceiling**): the exact posterior mean from the data of all its relatives, who they are and how strongly they are related being known.
  - `relatives`: the finished effects of all diseases, added up with weights. The weights solve the normal equations of the finished scores. How well
    another disease's score predicts this one is taken from the training people, less what the shared chance errors explain, and shrunk by the prior that
    the package has for variants: most diseases are no relatives, a few are. Learned from the thirty parts together.
  - `relatives_part`: the same, learned from the one part alone.
- **Measure:** r2 with the true genetic value within the ancestry groups, in the held-out people; the slope of that value on the score.

## Guesses

r2 at 50 / 200 / 500 cases. `nothing` is known from `shared_places`: .002 / .005 / .010.

| Scenario | `told` | `relatives` |
|---|---|---|
| `pair` | .045 / .050 / .055 | .040 / .043 / .047 |
| `pair_weak` | .013 / .016 / .021 | .010 / .012 / .017 |
| `group` | .15 / .15 / .16 | .10 / .10 / .11 |
| `group_together` | .12 / .12 / .13 | .08 / .08 / .09 |
| `apart`, `apart_together` | as `nothing` | at most .0005 less |

A relative's score has an r2 of about .18 on average here, and a correlation of .5 passes a quarter of it on. `relatives_part`: a fifth of the gain at best.

## Rule

50, 200 and 500 cases are three questions, each with its own answer.

1. **Ceiling:** in `pair`, `told` has at least twice the r2 of `nothing` and at least .01 more. Where this fails, nothing is built for that number of cases.
2. **Learned:** `relatives` brings at least half of that gain in `pair` and in `group`.
3. **No harm:** in `apart` and `apart_together`, r2 falls by at most .001 for every number of cases, also for the common diseases, and the slope by at most .05, at 50 cases by at most .1.
4. **Cost:** for 100 traits, 100,000 people and millions of records less than a minute and less than 2 GB on top of the separate fits.

If 1 fails for all three, the page says so and the work stops.
