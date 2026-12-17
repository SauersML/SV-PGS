# A hundred yes/no traits that share part of their effects: what do the rare ones gain?

*No part that counts has been fitted yet. The question, the design, the guesses and the bar were written down first.*

**Question.** A hundred yes/no traits are measured on the same 100,000 people, some with 20 % cases and some with 0.1 %. Relatives share a part of
their effects. How much better do the scores of the rare traits get if all traits are learned together, compared with one fit per trait? And
what does it cost where nothing is shared?

[`related_diseases`](../related_diseases) asks about one relative and about effects that are alike but not equal. Here the shared *part* is what
varies, and the traits have fewer cases step by step.

## Design

- **People and records:** 99,999 people in training and 20,001 held out, real mosaics with all structural variants. A part is ten copies of 10,000 records with the
  people shuffled within their ancestry group, a sixtieth of a genome with a heritability of .008 on the liability scale. Thirty parts: half a genome, 3 million records.
- **Traits:** ten families of ten. The traits of a family have 20, 11, 6.2, 3.4, 1.9, 1.1, .58, .32, .18 and .1 % cases.
- **Effects:** about 20 records per copy and trait, SVs three times as often and with twice the variance. A part of them is the family's: the same records, with the
  same size and direction on the liability scale. The others are the trait's own, at other records. The part is also the genetic correlation.
- **The rest of the liability** has .3 in common within a family. Traits therefore occur together more often than their genes explain.

| Scenario | Shared part | Who shares |
|---|---|---|
| `share_0` | 0 | nobody |
| `share_25`, `share_50`, `share_90` | 25, 50, 90 % | each family of ten |
| `all_50` | 50 % | all hundred |

- **Scores:**
  - `nothing`: one fit per trait, the exact posterior mean from its own data.
  - `relatives`: the finished effects of all traits added up with weights, as in `related_diseases`. Who is related is learned from the training people.
  - `pooled`: the same with a second round of fits before the adding. Each trait with relatives gets a new trait beside it: the sum of all its relatives' scores, weighted by how
    much their data say about it. That is one more ordinary fit. So relatives' data are added up before anything is shrunk.
  - `told` (**the ceiling**): the exact posterior mean from the data of all traits, the family and the shared part being known.
- **Measure:** r2 with the true genetic value within the ancestry groups, in the held-out people; the slope of that value on the score.
- `pooled` came in after `related_diseases` had shown that adding up finished effects leaves half of the gain. Before it stood another second round, with traits turned so that their
  effects and errors are independent. One part of `related_diseases` was enough to drop it: a turned trait has the effects of ten traits and is no longer sparse, and
  unrelated common diseases fell from .28 to .19.
- The exact posterior stands in for the package's fit. It knows the law of the effects, which a fit has to learn.

## Guesses

r2 for the four rarest kinds of traits (.58 to .1 %, 100 to 600 cases) on average; `nothing` about .006.

| Scenario | `told` | `relatives` | `pooled` |
|---|---|---|---|
| `share_0` | as `nothing` | at most .0005 less | the same |
| `share_25` | .11 | .04 | .07 |
| `share_50` | .24 | .14 | .19 |
| `share_90` | .45 | .36 | .41 |
| `all_50` | .35 | .25 | .30 |

The column `pooled` was guessed for the turned traits that stood there before, and kept.

## Bar

For each kind of trait by itself, over the thirty parts, and for `pooled` as for `relatives`:

1. **No harm:** in `share_0`, `relatives` loses at most .001 of r2, and for traits with over 1 % cases at most 1 % of it. The slope moves by at most .05, at 0.1 % by at most .1.
2. **Gain:** for the four rarest kinds, `relatives` has at least 1.5 times the r2 of `nothing` in `share_25` and at least twice in `share_50` and `share_90`.
3. **Of what is possible:** `relatives` brings at least half of the ceiling's gain for the four rarest kinds in `share_50` and `share_90`.
4. **Honest scores:** its slope is between .9 and 1.1 wherever something is shared.

The extra time is already known from `related_diseases cost`: 234 s for a hundred traits and 10 million records on 16 processors, on top of the fits.
