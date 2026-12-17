# A hundred diseases related as they really are: what do the rare ones gain?

*No part has been fitted yet. The question, the design, the guesses and the bar were written down first.*

**Question.** In [`shared_effects`](../shared_effects) a quarter, half or nine tenths of the effects are shared within families of ten. Real diseases are related in overlapping groups, mostly
weakly, and some the other way round. How much does a rare one gain then, does it gain from common relatives or from other rare ones, and is it more than published ways bring on
the same people?

## Design

- **Relations:** the genetic correlations of a hundred diseases of the UK Biobank, estimated here by LD score regression from the public summary statistics of the
  [Neale lab](https://www.nealelab.is/uk-biobank) (second round, 361,000 people) with the public
  [LD scores](https://zenodo.org/records/8182036) of [Bulik-Sullivan and others 2015](https://doi.org/10.1038/ng.3406). Of the 250 diseases with the clearest heritability, the first hundred that have no correlation above .9
  with an earlier one; estimates are shrunk by their errors, the MHC is left out. On average .20; 71 % of the pairs above .1, 20 % above .3, 3 % above .5, and .7 % below -.1.
  The table is `benchmarks/prior_study/real_relations.tsv`.
- **Effects:** fifteen sources that several diseases have, and one of each disease's own, give these correlations to within .05. The sources are at different records, so two related diseases share some of their
  places and not others. Everything else is as in `shared_effects`: 99,999 people in training, 20,001 held out, thirty parts that make half a genome, a heritability of .5 for a whole one.
- **Cases:** ten diseases each with 20, 11, 6.2, 3.4, 1.9, 1.1, .58, .32, .18 and .1 %. Which disease gets how many is drawn, because the published correlations are only known for diseases with many cases.
- **The rest of the liability** has half of the genetic correlation. That is an assumption.
- **Scores:** `nothing`, `relatives` and `told` as in `shared_effects`, and
  - `from_common`, `from_rare`: `relatives` that may only be diseases with at least 1 % cases, or only with fewer.
  - `wmt`: the index weights of wMT-SBLUP, [Maier and others 2018](https://doi.org/10.1038/s41467-017-02769-6), for the same finished scores.
  - `mtag`: MTAG, [Turley and others 2018](https://doi.org/10.1038/s41588-017-0009-4): the diseases' associations are added up record by record, and each sum is fitted like one disease.
  - Both take the genetic correlations from LD score regression in the training people, those above 2 standard errors, or above 4 (`_strict`). With `_told` they get the true ones, which nobody has.
- **The published ways are run from their formulas, not with the authors' programs,** and get more than they would have in practice: the true heritability and the exact tagging of every record. They are also run on `share_50` of `shared_effects`.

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

## Again

    python -m benchmarks.prior_study.real_relations table --downloads FOLDER
    python -m benchmarks.prior_study.real_relations part --cohort COHORT --parts PARTS --seeds 0 1 2
    python -m benchmarks.prior_study.real_relations known --cohort COHORT --parts PARTS --seeds 0 1 2
    python -m benchmarks.prior_study.real_relations join --parts PARTS --out fits.tsv
