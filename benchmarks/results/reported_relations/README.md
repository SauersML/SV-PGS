# A hundred diseases related as papers report: what do the rare ones gain?

*No result yet. Twelve of the sixty parts were fitted on 17 December (cautious 0 to 3; generous 0, 1, 6, 7 and 12 to 15), then the jobs stopped. The parts were never joined, and nobody has read an r2 from
them. Next, the chains of [`shared_effects`](../shared_effects#chains-side-by-side) run on these two sets; the arms below are older than they are.*

*A first version took the correlations between diseases from a biobank's public summary statistics. Results here use no biobank tables, so it was withdrawn with everything
that was computed from it. The two made-up sets of relations below take its place. The bar is older than they are. The guesses are no longer blind: the withdrawn numbers of `relatives` and
wMT-SBLUP had been read.*

**Question.** In [`shared_effects`](../shared_effects) a quarter, half or nine tenths of the effects are shared within families of ten. Real diseases are related in overlapping groups, mostly
weakly, and some the other way round. How much does a rare one gain then, does it gain from common relatives or from other rare ones, and is it more than published ways bring on
the same people?

## Design

- **Relations:** two made-up sets for a hundred diseases (below), one at the cautious and one at the generous end of what papers report. The answer is the range between them.
- **Effects:** every source of a relation has records of its own, and moves each of its diseases by that disease's share of it. So two related diseases have some of their places in common and not
  others. Each disease also has effects of its own. Everything else is as in `shared_effects`: 99,999 people in training, 20,001 held out, thirty parts that make half a genome, a heritability of .5 for a
  whole one.
- **Cases:** ten diseases each with 20, 11, 6.2, 3.4, 1.9, 1.1, .58, .32, .18 and .1 %. Which disease gets how many is drawn, so that rare and common ones are related alike.
- **The rest of the liability** has half of the genetic correlation. That is an assumption.
- **Scores:** `nothing`, `relatives` and `told` as in `shared_effects`, and
  - `no_middle`: `relatives` whose weights are spread around 0, as they were before the repair that `shared_effects` led to.
  - `from_common`, `from_rare`: `relatives` that may only be diseases with at least 1 % cases, or only with fewer.
  - `wmt`: the index weights of wMT-SBLUP, [Maier and others 2018](https://doi.org/10.1038/s41467-017-02769-6), for the same finished scores.
  - `mtag`: MTAG, [Turley and others 2018](https://doi.org/10.1038/s41588-017-0009-4): the diseases' associations are added up record by record, and each sum is fitted like one disease.
  - Both take the genetic correlations from LD score regression in the training people, those above 2 standard errors, or above 4 (`_strict`). With `_told` they get the true ones, which nobody has.
- **The published ways are written from the published formulas, not run with the authors' programs,** and get more than they would have in practice: the true heritability and the exact tagging of every record. They are also run on `share_50` of `shared_effects`.

## The two sets

Mean correlation of two diseases of a group:

| | diseases | cautious | generous | reported |
|---|---|---|---|---|
| mind | 12 | .20 | .40 | .40 on average among five common disorders [1]; schizophrenia and anorexia .19 [2] |
| cancer | 14 | .10 | .25 | twelve of the fifteen pairs of six cancers are printed: −.03 to .57, on average .16 [3] |
| immune | 14 | .10 | .45 | lupus and rheumatoid arthritis .48, multiple sclerosis and rheumatoid arthritis .44 [4]; Crohn's disease and rheumatoid arthritis −.03, ulcerative colitis and rheumatoid arthritis .09 [2] |
| heart and metabolism | 18 | .20 | .40 | type 2 diabetes and coronary artery disease .40 [5], and stroke .35 [6] |
| allergy | 6 | .50 | .75 | asthma and other allergic diseases .75, and .50 against another study of asthma [7] |
| nerves | 10 | .03 | .15 | focal and generalized epilepsy .16, not significant [1] |
| no group | 26 | | | |

- **Between groups:** .03 on average in the cautious set, as between neurology and psychiatry [1], and .08 in the generous one. Of 36 pairs of an autoimmune and a cardiovascular disease nine were
  nominally significant, with .09 to .21 [8].
- **Negative ones:** every disease's share of what all have in common differs, and can be negative. On top of that, ten more sources each connect eight diseases of any group, with either sign, by .05 or
  .20. Reported are −.04 for schizophrenia and rheumatoid arthritis [2], −.03 for migraine and bipolar disorder [1] and, the largest, −.34 for ulcerative colitis and childhood obesity [2].
- **Close pairs:** eight pairs within groups have .15 or .40 more in common, like two forms of one disease: .54 for Crohn's disease and ulcerative colitis [2], .58 for two kinds of lung cancer and .60 for two of
  breast cancer [3], .48 for migraine with and without aura [1].

**What came out** (`relations`, commit f95e3299, before any fit): mean correlation, its standard deviation, the lowest and the highest, and the share of pairs above .1 in size.

| pairs | number | cautious | generous |
|---|---|---|---|
| mind | 66 | .22 (.14), −.06 to .69, 83 % | .42 (.16), .07 to .86, 98 % |
| cancer | 91 | .11 (.06), .01 to .24, 55 % | .26 (.13), .05 to .61, 88 % |
| immune | 91 | .12 (.09), −.09 to .34, 55 % | .43 (.16), .07 to .75, 99 % |
| heart and metabolism | 153 | .33 (.17), .04 to .71, 93 % | .54 (.18), .16 to .94, all |
| allergy | 15 | .43 (.15), .24 to .78, all | .68 (.09), .55 to .85, all |
| nerves | 45 | .03 (.05), −.11 to .19, 7 % | .17 (.11), −.14 to .49, 84 % |
| between groups | 4,489 | .03 (.05), −.17 to .29, 10 % | .08 (.08), −.34 to .43, 37 % |
| all | 4,950 | .05 (.09), −.17 to .78, 16 % | .11 (.14), −.34 to .94, 43 % |

Heart and metabolism came out above the mean asked for in both sets, by .13 and .14: how much each disease shares with its group is drawn once, and for this group the draw came out high, in both sets because they use the same random numbers. The sets stay as
they are, since the parts are made from them; for these 18 diseases they promise more than the papers do. A quarter of all pairs are negative in the cautious set, a tenth in the generous one.

What the papers don't settle: how correlations are spread over a hundred diseases, and how many are negative. None of the papers that could be opened prints it. Here it follows from the rules above, and
`relations` prints it. Papers also print clear correlations sooner than others, so even the cautious set may be too generous. And the relations have few sources, which is what `correlations` looks for: the
close pairs and the ten crossing sources are there so that this isn't the whole truth.

1. [Anttila and others 2018](https://doi.org/10.1126/science.aap8757)
2. [Bulik-Sullivan and others 2015](https://doi.org/10.1038/ng.3406)
3. [Jiang and others 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6347624/)
4. [Wang and Shi 2024](https://doi.org/10.3389/fimmu.2023.1303675)
5. [Strawbridge and van Zuydam 2018](https://doi.org/10.1007/s11892-018-1021-5), a review; read in excerpts
6. [Type 2 diabetes and stroke, 2023](https://doi.org/10.2337/db22-0954); abstract
7. [Zhu and others 2018](https://doi.org/10.1038/s41588-018-0121-0); abstract and excerpts
8. [Autoimmune and cardiovascular diseases, a preprint](https://www.researchsquare.com/article/rs-5305632/v1); read in excerpts

## Guesses

Mean r2 of the four rarest kinds, .58 to .1 % cases:

| | `nothing` | `relatives` | `no_middle` | `from_common` | `from_rare` | `wmt` | `mtag` | `told` |
|---|---|---|---|---|---|---|---|---|
| cautious | .007 | .03 | .03 | .028 | .009 | .025 | .02 | .08 |
| generous | .007 | .11 | .10 | .105 | .015 | .09 | .12 | .24 |

## Bar

For each of the two sets by itself:

1. **Gain:** each of the four rarest kinds has at least three times the r2 of `nothing`, and at least a third of the ceiling's gain.
2. **No harm:** no kind of disease loses more than .001 of r2.
3. **Honest scores:** the slope of the whole score, the sum over the thirty parts, is between .9 and 1.1 for every kind. (`shared_effects` took the mean of the parts' own slopes; that is reported too.)
4. **Ours or known:** if the better of `wmt` and `mtag`, without being told the correlations, reaches the mean r2 of `relatives` in the four rarest kinds or comes within 5 % of it, the known way is taken over and named.
5. **The middle of the weights** stays if in both sets the mean r2 of the four rarest kinds is at most 2 % below that of `no_middle`, and no kind's slope is further from 1 by more than .02.
   *(Added with the two sets, before their first fit.)*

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
| cautious | .03 | .035 | .06 | .08 |
| generous | .11 | .16 | .22 | .24 |

**Bar.** The second round of fits is worth its time if all of these hold:

1. The four rarest kinds have at least 1.25 times the mean r2 of `relatives`, in `share_50` and in both sets here.
2. In `share_0` and here no kind of trait loses more than .001 of r2 against `nothing`.
3. The slope of the whole score is between .9 and 1.1 for every kind, everywhere.

## Again

    python -m benchmarks.prior_study.reported_relations relations --scenario cautious
    python -m benchmarks.prior_study.reported_relations part --scenario cautious --cohort COHORT --parts PARTS --seeds 0 1 2
    python -m benchmarks.prior_study.reported_relations known --scenario cautious --cohort COHORT --parts PARTS --seeds 0 1 2
    python -m benchmarks.prior_study.reported_relations data_first --scenario cautious --cohort COHORT --parts PARTS --seeds 0 1 2
    python -m benchmarks.prior_study.reported_relations join --scenario cautious --parts PARTS --out fits.tsv

The same with `generous`, and with `share_50`, whose parts come from `shared_effects`, with `sums` in place of `part`.
