# On which traits does another method beat SV-PGS?

*Written before the first fit. Not known yet.*

The twelve settings where the package lost most, or was expected to, are now a yardstick for every new version: [`yardstick`](../yardstick).

## What is done

SV-PGS should be the most accurate method on every trait. This page looks for the traits where it isn't, on purpose: every one is a
repair and then a test.

- **The studies** are the simulated ones of [`drivers`](../drivers): 1,000 to 8,000 people in training, 500 to 5,000 records, 3,000 other
  people to judge the scores by the true genetic value. The hunt adds six ways to go wrong: effects that all have one size, one huge
  effect, a jump in the size of effects at a frequency of 2%, SVs that are near copies of a neighbour, effects that differ between
  populations, and up to 20 annotations that say nothing.
- **The rivals** see the same people and records: ridge regression with one variance per allele, ridge regression with one per standard
  deviation, both by restricted maximum likelihood, LDpred2-auto as its authors run it, and LDAK's elastic net.
- **The bets** are 14 settings where I expect trouble. Each changes a few knobs of one middle setting.
- **The search** then goes through all knobs at once. It draws 200 settings at random, and after that a Gaussian process over all results
  so far says where the loss could be largest. It has other aims too: the worst slope, scores that say nothing where a rival finds
  something, fits that aren't certified, and the longest seconds.

## What counts

The search picks the worst of many noisy results, so its own numbers are too bad. Only `confirm` counts: the same setting on at least
eight studies whose seeds no search uses. The rival is the one with the highest mean there. **A find** is a setting where the package's
mean r2 is lower than that rival's by more than two standard errors, over studies. The bets and the search's finds are corrected for nothing beyond that,
so of 40 settings without any loss about one would look like a find; a loss below three standard errors is therefore repeated once more on new
seeds before anything is repaired for it.

A fit that hasn't ended after 20 minutes on two processors has no score. It is counted in `no_end` and never as a loss: in the first 60 studies such
fits, then with an r2 of 0, stood at the top of the search.

**How realistic a setting is** stands beside it as `strength`: people x heritability / records, for a yes/no trait on the scale of zeros and ones. A study
of 100,000 people, a million records and heritability .2 has .02, and the largest today, of height, about .5. What only happens far above that
matters for gene expression and for traits with a few strong genes, and not for common diseases.

## What is expected

The loss is the best rival's r2 less the package's. Below 0 the package leads.

| Bet | What it changes | Loss | Why |
|---|---|---|---|
| `middle` | nothing | -.02 | SVs with large effects and an annotation that says something |
| `few_cases_polygenic` | 160 cases, every record causal | +.015 | it learns too little variance from few cases |
| `few_cases_sparse` | 160 cases, 1% causal | 0 | |
| `all_causal` | every record causal | +.015 | the known loss to ridge regression |
| `all_causal_weak` | the same at heritability .02 | +.01 | |
| `one_size` | every causal effect has one size | +.005 | a smooth density can't end sharply |
| `sv_copies` | every SV is a near copy of a neighbour, 60% of the variance in SVs | +.01 | the fit gives an effect to one of two copies |
| `strong_ld_rare_large` | 2,000 records a megabase, half of them causal, effects per standard deviation | +.05 | the fit has to learn the frequency curve and doesn't try it |
| `step_at_frequency` | variance 100 times larger below 2% | -.01 | the curve over frequency should catch most of it |
| `one_huge` | one variant holds 70%, the rest is spread over all | +.01 | two very different sizes in one density |
| `near_zero` | heritability .004 | +.004, half of the scores silent | |
| `near_one` | heritability .9 | +.01, most fits not certified, the slowest | |
| `ancestries_apart` | effects correlate by .4 between populations | +.005 | nothing in the model knows this, nor in the rivals' |
| `useless_annotations` | 20 of them | -.015 | the weights should close |

I expect the search to find its largest loss near `strong_ld_rare_large`, against LDpred2 or ridge regression per standard deviation, between .05 and .10.

## What it can't show

Regions of a genome with at most 5,000 records and 8,000 people. LD comes from a simulated history, not from people. LDpred2 leaves out records
with a minor allele frequency below 1%, as its authors advise.

## Run it again

    benchmarks/r_environment.sh R && benchmarks/rivals_environment.sh RIVALS && export PATH=$PATH:$PWD/R/bin:$PWD/RIVALS/bin
    uv run --with msprime python -m benchmarks.hunt confirm FOLDER --seeds 0 12 --workers 7
    uv run python -m benchmarks.hunt fits benchmarks/results/hunt FOLDER/confirm.*.jsonl
    uv run python -m benchmarks.summarize hunt
