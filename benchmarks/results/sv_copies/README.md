# How much of a causal SV does the best score hold if near copies of it are around?

<!-- version -->
*Made with da5fcc69 (2026-12-16). Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Not decided. Two formulas were to be told apart on 28 structural variants (SVs) with near copies: the best score holds .73 of what is the SV's
own, one formula says .66 (off by .070, standard error .073), the other .83 (off by -.101, .058). Both are within two standard errors.

## What is compared

The best score is the exact posterior mean under the prior that the effects were drawn from, with true genotypes, as in `../ceilings`. People and records
are the same as there: 10,000 simulated people in training and 20,001 held out, 10,000 records of 5 Mb with 176 SVs. The 64 traits are new. Each was
drawn with a causal SV's variance 1, 10 and 30 times another record's (`sv_1`, `sv_10`, `sv_30`), and scored at three heritabilities.

- `svs.tsv`: a row for each causal SV of each trait, with what the best score holds of it (`recovered`) and what the formulas say.
- `recovered.tsv`: the same in groups. The rule's number is in the row over all scenarios and heritabilities, group "near copies of a strong SV", "some,
  can't be told apart". `_off_by` is what the score holds less what the formula says.
- `fits.tsv` and `summary.tsv`: r2 with and without the SVs, and with the SVs guessed from the other records.

## How it came out by the rule

| Formula | It says | Off by (standard error) | Within two standard errors |
|---|---|---|---|
| One causal record | .66 | +.070 (.073) | yes |
| Averaged neighbours | .83 | -.101 (.058) | yes |

The 28 are few: they come from 11 seeds, and the same SV counts again at another variance or heritability. Single settings point in opposite directions.
At `sv_30` and heritability .05 the averaged neighbours fit and one causal record doesn't, at .005 it is the other way round (4 SVs). We don't read
anything into that. An SV counts by the variance of its own part, as in `../ceilings`; counted alike, the differences are +.125 (.095) and -.049 (.078).

A first table of these traits was seen before this reading. It was made without that weight, which had been settled before the traits were seen.

## Seen beside it, not planned

- **What SVs add**, in r2 of the best score, with the SVs' genotypes less without (standard error over 64 traits):

  | A causal SV's variance | SVs' share of the trait | heritability .05 | .005 | .0008 |
  |---|---|---|---|---|
  | as another record's | 1.4% | +.002 (.001) | +.000 (.000) | +.000 (.000) |
  | 10 times | 9.6% | +.041 (.007) | +.014 (.007) | +.006 (.006) |
  | 30 times | 19.3% | +.088 (.014) | +.071 (.016) | +.012 (.007) |

  So with 1% of all records causal, SVs hardly help here unless their effects are larger than other records'. What `../ceilings` says about the size of such gains holds
  here too: they are those of this set of records, not of real people.
- **With a weak signal every formula promises too much for a strong SV without near copies.** At heritability .005 the best score holds .55 of the 14 SVs of
  `sv_30` where the formulas say .70 (off by about -.155, .051), and .43 of the 5 SVs of `sv_10` where they say .65 (about -.22, .12). At .05 it is .93
  where they say .96. Why isn't known: the formulas already count that the score has to find out which record is causal. The two shortfalls aren't
  independent either, because a seed has the same causal records and the same noise in `sv_10` and `sv_30`.

## A second look at the same SVs, with the noise each one had

*Written before any of its numbers was seen. The comparison above stays as it came out.*

The formulas above are averages over the noise in an SV's score. Of a medium-strong SV the best score holds nearly all or nearly nothing, depending on that
noise, so a few SVs say little about an average. The noise of simulated traits is known. Both formulas are therefore calculated again at the score that each SV
really had: `own noise` with the true effects of all other records taken out, `whole trait` with them in it.

- **Is the shortfall at .005 luck?** Yes, if one causal record with the own noise is off by less than half of the -.155 on the 14 SVs of `sv_30` without near
  copies, and within two standard errors of zero. If it isn't but the whole trait's is, the other causal records take the evidence away.
- **Which formula fits near copies?** The same 28 SVs, weights and errors, both formulas with the own noise. One holds if it is within two standard errors of zero
  and the other isn't. These SVs have been looked at once, so this is weaker evidence than new ones would give.

**Expected:** luck. The standard error of one causal record on the 28 falls from .073 to below .04, and it is off by less than .05, averaged neighbours by about
-.08.

## Written down before the fresh traits were seen

*Written in commit 54b1ec4e, in `../ceilings/README.md`, and moved here. Since then only the two forms' names in `svs.tsv` were added.*

**The traits:** seeds 100 to 163, drawn by `ceiling.py --draw 64 --first-seed 100`, with a causal SV's variance 10, 30 and 1 times
another record's, at heritability 0.05, 0.005 and 0.0008, 10,000 people in training.

**The question:** what does the best score hold of a causal SV that has near copies among its neighbours? Two forms are compared, both
calculated for each SV at its real effect by the same program:

- **One causal record** (`one`, in `svs.tsv` `one_causal_record`): the SV and its neighbours compete to be the one record with an effect. Close copies
  can't be told apart, so part of the effect goes to them.
- **Averaged neighbours** (`one_by_q1`, in `svs.tsv` `averaged_neighbours`): the neighbours only take away the part of the signal that a ridge
  regression with their average variances gives them.

They part where a causal SV explains at least 10 / people of the variance the noise leaves, less than 4 / people of it beyond what the
neighbours predict, has at least one neighbour with r2 above 0.9, and no second causal record among those with r2 of at least 0.1.

**The reading:** the mean over these SVs of what the exact posterior recovers, less each form's value for the same SVs, with the error
taken over the seeds. A form holds if this difference is within 2 standard errors of 0 and the other form's isn't. Anything else is
"not decided".

**What had been seen when this was written:** the same comparison in the two finished sets, where it isn't decided.

## Run it again

With the cohort `wide` in `$C` (`benchmarks/prior_study`) and `tagging.py`'s output in `$T`, as in `../ceilings`:

    uv run python -m benchmarks.prior_study.ceiling --cohort $C --tagging $T/tagging.npz --draw 64 --first-seed 100 --ratios 10 30 1 \
        --heritabilities 0.05 0.005 0.0008 --workers 16 --out fresh.jsonl
    uv run python -m benchmarks.prior_study.ceiling_tables --cohort $C --ceilings fresh.jsonl --commit da5fcc69 --all-only \
        --out benchmarks/results/sv_copies
    uv run python -m benchmarks.summarize

On 16 cores the 1,728 scores took 80 minutes.
