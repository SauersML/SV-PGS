# Does adding up scores of relatives work with the package's own fits?

*No fit has been looked at yet. The question, the design, the guesses and the bar were written down first. Since 5ef85e73 the package does this whenever several yes/no traits are fitted together
([`sv_pgs/related_traits.py`](../../../sv_pgs/related_traits.py)). It went in before this result; what the result says decides whether it stays as it is.*

*First round of fits, given up unread: they were on 2b6e0da2, before the repair of V and before c9738320 changed the search for other solutions, and with 4 search orders to save time. The same four cohorts are
fitted again on a later version, with the package's own search. Question, guesses and bar stay as they were.*

**Question.** [`related_diseases`](../related_diseases) found that a disease with 200 cases gets most of what a common relative knows about it, just by adding up finished scores with
weights from the training people. The scores there were exact posteriors that knew the law of the effects. Does it hold for the scores that the package
fits, and when many of the training people have both diseases?

## Design

- **People and records:** 5,000 simulated people in training and 5,000 new ones, 20,000 records in 7 Mb with imputation errors and all kinds of variants. The whole
  heritability, .4 on the liability scale, is in this stretch. What tells relatives from others depends on the number of cases, the heritability and how good the common traits' scores
  are, not on the number of records. So this stands for a genome, somewhat smaller than a real one with the same numbers of cases.
- **Traits:** 100, in fifty pairs of one with 50, 200 or 500 cases and one with 1,000 to 2,500. 1 % of the records have an effect on a trait.

| Pairs | Correlation of effects | Causal records that are the same |
|---|---|---|
| 12 | .2 | 60 % |
| 12 | .5 | 75 % |
| 12 | .8 | 90 % |
| 14 | 0, no relatives | none but by chance |

- **The same people:** half of the pairs, related or not, have .3 of the rest of the liability in common, the other half .8. The latter occur together far more often than their genes explain.
- **Fits:** the package's own with nothing changed, each trait by itself.
- **Scores:**
  - `nothing`: the trait's own fit.
  - `relatives`: finished scores added up with weights. They come from the training people's labels and finished scores alone: a trait's residuals say what its own score misses, and another trait's score
    that goes with them is a relative's, less what the shared residuals explain. No people are set aside, and nothing is fitted a second time.
  - `uncorrected`: the same without that last correction, to see what the same people do to it.
  - `best` (**the ceiling**): the best sum of a trait's own score and its true partner's, with weights from the new people's true genetic values.
- **Measure:** r2 with the true genetic value of the new people beyond the covariates, and the slope of that value on the score. Four such cohorts, 400 traits.

## Guesses

r2 of the rare trait at 50 / 200 / 500 cases:

| Correlation | `nothing` | `best` | `relatives` |
|---|---|---|---|
| .2 | .01 / .04 / .10 | .03 / .05 / .11 | .01 / .04 / .10 |
| .5 | .01 / .04 / .10 | .10 / .12 / .16 | .05 / .10 / .14 |
| .8 | .01 / .04 / .10 | .23 / .24 / .27 | .19 / .22 / .25 |
| 0 | .01 / .04 / .10 | the same | the same |

`uncorrected` takes most unrelated pairs with .8 in common for relatives and loses .01 to .03 there.

## Bar

50, 200 and 500 cases are three questions, each with its own answer. The means are over the four cohorts.

1. **Gain:** for correlations of .5 and .8, `relatives` brings at least half of what `best` gains over `nothing`.
2. **No harm:** traits without a relative lose at most .002 of r2 on average, common ones at most 1 % of it, and so do they when the pair has .8 of the rest in common. No single trait loses more than .02. The same for
   relatives with a correlation of .2.
3. **Honest scores:** the median slope of every kind of trait moves by at most .1, or gets nearer to 1.
4. **Time:** the weights take less than a minute for a hundred traits, once everybody's scores are there.

Traits with different covariates, such as those that only one sex has, are not in one group and don't learn from each other yet.

Where 1 and 2 hold, adding up stays the ordinary way when several traits are fitted together, not an option.

## Again

    uv run --with msprime==1.4.5 python -m benchmarks.related_traits cohort WORK/people_1 --seed 1
    uv run python -m benchmarks.related_traits fits WORK/people_1 0 20
    uv run python -m benchmarks.related_traits join WORK/people_1 WORK/people_2 WORK/people_3 WORK/people_4 --out fits.tsv
