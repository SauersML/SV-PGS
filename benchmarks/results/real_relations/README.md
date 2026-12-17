# A hundred diseases related as they really are: what do the rare ones gain?

*Being made anew. A first version took the correlations between diseases from a biobank's public summary statistics. Results here use no biobank tables, so it was withdrawn with
everything that was computed from it. Two made-up sets of relations, one at the cautious and one at the generous end of what papers report, take its place, and will be written down here before their first fit. The bar stays as it was. The
guesses are no longer blind: the withdrawn numbers of `relatives` and wMT-SBLUP had been read.*

**Question.** In [`shared_effects`](../shared_effects) a quarter, half or nine tenths of the effects are shared within families of ten. Real diseases are related in overlapping groups, mostly
weakly, and some the other way round. How much does a rare one gain then, does it gain from common relatives or from other rare ones, and is it more than published ways bring on
the same people?

## Design

- **Relations:** two made-up sets for a hundred diseases, still to be written down.
- **Effects:** fifteen sources that several diseases have, and one of each disease's own, give these correlations to within .05. The sources are at different records, so two related diseases share some of their
  places and not others. Everything else is as in `shared_effects`: 99,999 people in training, 20,001 held out, thirty parts that make half a genome, a heritability of .5 for a whole one.
- **Cases:** ten diseases each with 20, 11, 6.2, 3.4, 1.9, 1.1, .58, .32, .18 and .1 %. Which disease gets how many is drawn, so that rare and common ones are related alike.
- **The rest of the liability** has half of the genetic correlation. That is an assumption.
- **Scores:** `nothing`, `relatives` and `told` as in `shared_effects`, and
  - `from_common`, `from_rare`: `relatives` that may only be diseases with at least 1 % cases, or only with fewer.
  - `wmt`: the index weights of wMT-SBLUP, [Maier and others 2018](https://doi.org/10.1038/s41467-017-02769-6), for the same finished scores.
  - `mtag`: MTAG, [Turley and others 2018](https://doi.org/10.1038/s41588-017-0009-4): the diseases' associations are added up record by record, and each sum is fitted like one disease.
  - Both take the genetic correlations from LD score regression in the training people, those above 2 standard errors, or above 4 (`_strict`). With `_told` they get the true ones, which nobody has.
- **The published ways are written from the published formulas, not run with the authors' programs,** and get more than they would have in practice: the true heritability and the exact tagging of every record. They are also run on `share_50` of `shared_effects`.

## Guesses

Mean r2 of the four rarest kinds, .58 to .1 % cases:

| | `nothing` | `relatives` | `from_common` | `from_rare` | `wmt` | `mtag` | `told` |
|---|---|---|---|---|---|---|---|
| real relations | .007 | .07 | .065 | .015 | .05 | .07 | .17 |
| `share_50` | .007 | .12 | | | .10 | .13 | .25 |

## Bar

1. **Gain:** each of the four rarest kinds has at least three times the r2 of `nothing`, and at least a third of the ceiling's gain.
2. **No harm:** no kind of disease loses more than .001 of r2.
3. **Honest scores:** the slope of the whole score, the sum over the thirty parts, is between .9 and 1.1 for every kind. (`shared_effects` took the mean of the parts' own slopes; that is reported too.) This also tests the repair of the weights that `shared_effects` led to.
4. **Ours or known:** if the better of `wmt` and `mtag`, without being told the correlations, reaches the mean r2 of `relatives` in the four rarest kinds or comes within 5 % of it, the known way is taken over and named.

## The data first

*Added after MTAG had been read on `share_50`, and before the first fit of this way was read.*

On `share_50` MTAG was not better than `relatives` for the rarest traits, .056 against .114 at .1 % cases. But told the true correlations it had .238, nearly the ceiling's .253. So the data should be added up
before anything is shrunk, as MTAG does, and what fails is finding out who is related. That is what finished scores are good at. `data_first` puts the two together:

1. The first round is one fit per trait. The finished scores say how the effects of every two traits correlate. For a rare trait a single pair is measured badly, but its relation to a hundred others has a
   pattern: every trait gets a few hidden numbers, and a pair's correlation is their product (`correlations`). A few pairs may be related beyond the pattern. How many numbers are needed, and how large all this
   is, is learned from all pairs.
2. With these correlations MTAG's weights add up the data of all traits, and each sum is fitted like one trait.
3. MTAG counts the relatives' own effects in a sum as noise. But they lie in the LD like effects, and a fit takes them for the trait's: on `share_50` the scores come out 1.3 to 1.8 times too large
   below 5 % cases (slopes .57 to .76). So here a fit gets the sum's chance error alone and the variance of its effects, and its result is multiplied by the regression of the trait's effects on the sum's.

`data_first_told` is the same with the true correlations.

At first each pair stood by itself. That was changed before any result of `data_first` was read: compared with the true correlations of `share_50`, the typical error was .08 with each pair by itself and is
.06 with the pattern (LD score regression: .11).

Guesses for the mean r2 of the four rarest kinds:

| | `relatives` | `data_first` | `data_first_told` | `told` |
|---|---|---|---|---|
| `share_50` | .121 (known) | .19 | .24 | .254 (known) |
| real relations | .07 | .09 | .14 | .17 |

**Bar.** The second round of fits is worth its time if all of these hold:

1. The four rarest kinds have at least 1.25 times the mean r2 of `relatives`, in `share_50` and here.
2. In `share_0` and here no kind of trait loses more than .001 of r2 against `nothing`.
3. The slope of the whole score is between .9 and 1.1 for every kind, in all three.

## Again

    python -m benchmarks.prior_study.real_relations sums --scenario share_50 --cohort COHORT --parts PARTS --seeds 0 1 2
    python -m benchmarks.prior_study.real_relations known --scenario share_50 --cohort COHORT --parts PARTS --seeds 0 1 2
    python -m benchmarks.prior_study.real_relations data_first --scenario share_50 --cohort COHORT --parts PARTS --seeds 0 1 2
    python -m benchmarks.prior_study.real_relations join --scenario share_50 --parts PARTS --out fits.tsv
