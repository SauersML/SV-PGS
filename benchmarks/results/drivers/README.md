# What drives the accuracy of SV-PGS: people, heritability, the share of causal variants, or something else?

<!-- version -->
*Made with 667d2a80 (2026-12-18).*
<!-- /version -->

**Answer.** So far for measured traits: in 102 studies with 241 traits SV-PGS reaches an r2 of .450 with the true genetic value, where the best possible score has .490 and ridge regression .333. It is ahead of ridge
regression by .113 (95% interval .089 to .136), in 88 of 101 studies, and loses .039 (.031 to .048) of the best, 8% of it. The SVs add .032 (.019 to .044).
230 of the 241 traits settled. A study's fits took 8 seconds in the median on 4 cores and at most 1.7 GB.

These are the measured traits among the first 256 of the 1,024 studies, at 667d2a80. All r2 are the expected ones, with the luck of the one draw taken out; as found they are .456, .493 and .341. The best possible score has on average
the r2 that it expects (.004 more, -.009 to .016), so the samplers are right. In one study ridge regression ended without a number. There are too few studies for the map of the knobs. At 667d2a80 no yes/no trait is fitted.

**What the thirds say already:**

- **Few causal records help most.** The lead over ridge is .165 (.119 to .212) in the third with the fewest, and .082 (.052 to .112) in the third with the most.
- **Strong heritability helps both ways:** the lead grows from .040 (.016 to .064) to .152 (.111 to .192), and the loss against the best falls from .054 (.040 to .069) to .019 (.008 to .030).
- **Badly typed SVs add little:** .051 (.024 to .078) in the third with the fewest errors, .010 (-.004 to .025) in the third with the most.

**What was expected and isn't so:** with more than a third of the records causal the package was to be up to .02 behind ridge regression. It is ahead by .065 (.024 to .106), in 14 of 18 studies. The loss of about a tenth was right, and more
fits settle than the 7 in 10 expected.

*What follows was written before the first fit.*

## What is done

1,024 small simulated studies. Each is one setting of twelve knobs that all move at once and are spread evenly over their ranges:

| Knob | From | To |
|---|---|---|
| people in training | 1,000 | 8,000 |
| records (variants) | 500 | 6,000 |
| heritability | .01 | .5 |
| share of the records that are causal (of the SVs at least a tenth) | .005 | 1 |
| share of the genetic variance in SVs, which are 5% of the records; in one study of sixteen the SVs' effects are drawn exactly like the others' instead | 0 | .8 |
| power of 2p(1 - p) in an effect's variance: below 0, rare alleles have larger effects | -1 | .25 |
| records per megabase, which sets how strong the LD is | 150 | 2,000 |
| share of cases; four studies in ten have a measured trait instead | .005 | .5 |
| how much the distance to a gene says about an effect (standard deviation of its log variance) | 0 | 1.5 |
| r2 that errors take from the SVs' genotypes, and an eighth of it from the others' | 0 | .6 |
| share of people from the two smaller populations | 0 | .67 |
| traits fitted together | 1 | 4 |

In each study every trait gets four scores, judged in 3,000 other people against the true genetic value:

- **the package**, as shipped, and **the package without SVs**, where every SV has one value in everybody;
- **ridge regression** with its variance by restricted maximum likelihood, on zeros and ones for a yes/no trait;
- **the best possible score**: the exact posterior mean, given the prior that the effects were drawn from. Two samplers find it. Where
  their r2 differ by more than .01 they run again, four and then sixteen times as long.

**Each r2 is also given as expected.** The r2 in one study is part luck: with the same data the true effects could have been others, and then
the same score would have had another r2, often .05 to .1 higher or lower. The samplers' 400 draws are such truths, in their right
proportions. The mean r2 over them is the same on average as the one found, with that luck taken out, and the map is made from it. Whether
the samplers are right shows in `summary.tsv`: the best possible score's r2 must be on average the expected one.

A yes/no trait's risks are compared with the true ones as well. Every fit also says whether it settled, how much was still open, whether it found
no genetic variance it can measure, and where its time went ([the columns](../README.md)).
Traits fitted together share one time. A fit that isn't done after half an hour is stopped: it counts as not settled and as half an hour, and
has no scores.

**How much the SVs matter**, by the fit and in truth: for the SVs and for the others, `fits.tsv` gives the sum of squared effects (the
posterior's mean, the range that holds 90% of its draws, and what the learned prior says) beside the true sum, over the true genotypes and
over the observed ones. [`variant_effects`](../variant_effects) asks the same of each type, from the same fits.

## What is read from it

Seven numbers per trait: the share of the best r2 that the fit **loses**, its lead over **ridge** as a share of the best r2 (both only where the
best r2 is at least .02 and both samplers agree on it), what the **SVs add** to r2 (these three from the expected r2), how far off it is on the **SVs' share** of the summed squared effects, whether
its search found a **better solution** than the one it stopped at, whether it **settled**, and its **seconds** (in the logarithm).

Some studies have so few cases or so little heritability that even the best r2 is below .02. They stay in the table, and count for the SVs,
the SVs' share, settling and the seconds.

For each, a smooth model over all knobs is fitted with `gamfit`: a curve for each knob, then a surface for each of the 66 pairs.

- **A knob matters** if shuffling it makes the model's error in left-out studies larger by at least 1% of the number's variance, and by
  more than two standard errors.
- **Two knobs matter only together** if their surface improves the prediction of left-out studies by at least 1% of the variance, and by
  more than two standard errors. Of 66 pairs about one passes by chance, as it did on made-up studies with known causes. So a pair just above the
  limit is a hint, not a finding.
- **Chance** is what still differs between traits of one study, and between 64 studies and their repeats with other people. No model can
  explain it.

**Are 1,000 enough?** For the knobs, yes: a curve that explains 2% of what the others leave is found four times in five, with room for twelve
tests. For pairs it takes 3%. Three knobs that matter only together would need many times as many studies, and are not looked for.

## What is expected

The order in which the knobs matter, the strongest first, and the share of the explained variation I'd give them:

| | loses against the best | lead over ridge | SVs add |
|---|---|---|---|
| 1 | causal share, 30% | causal share, 50% | share of variance in SVs, 50% |
| 2 | heritability, 15% | heritability, 12% | heritability, 15% |
| 3 | people, 12% | people, 10% | people, 10% |
| 4 | cases, 12% | records, 8% | cases, 8% |
| 5 | records, 10% | cases, 6% | errors of SV genotypes, 7% |
| 6 | annotation, 6% | annotation, 6% | records per megabase, 4% |
| 7 | records per megabase, 6% | share of variance in SVs, 4% | causal share, 3% |
| 8 | share of variance in SVs, 4% | the others | the others |
| 9 | the others, 5% | | |
| last | traits fitted together, nothing | the same | the same |

- **On average** a fit loses a tenth of the best r2. It loses least where few records carry strong effects, and most at medium strength,
  where people x heritability / causal records lies between 3 and 30. With few cases it loses about a third.
- **Against ridge** it leads wherever fewer than about a third of the records are causal, and is up to .02 behind above that.
- **Only together:** causal share with heritability, and causal share with people. Both come from the one number above: put in place of
  people, heritability, records and causal share, it should explain at least two thirds of what these four explain.
- **Errors in SV genotypes** take from the SVs' gain about the share of r2 they take from the genotypes.
- **The SVs' share:** where the best r2 is above .1 the posterior is right within a tenth on average; where it's below .02 it says what the
  prior started from, about the SVs' share of the records. Its 90% ranges hold the truth in only 65% of the studies, as they leave out
  what isn't known about the prior. The learned prior itself says too much, 1.2 to 2 times the truth.
- **What the SVs add comes out too small here.** Small variants stand in for a simulated SV more often than for a real one: in 64 of the settings
  32% of the SVs have a small variant with an r2 above .8, against 11% among people made of real haplotypes (`--panel`). So the same settings
  should show a larger gain from the SVs in those people. 128 of the studies are repeated with them.
- **The lead over ridge comes out too small too.** It isn't only the SVs: about two thirds of what is left of that gap at equal frequencies shows in small
  variants as well ([`people.tsv`](../variant_effects/people.tsv)). Where variants stand in for each other less, it is clearer which of
  them carries an effect, and that helps a prior with few causal records more than ridge. The same 128 studies test it.
- **SVs drawn like the others:** SVs come out right on average, but in one study of ten the 90% range says they matter more than the others.
- **A better solution** than its own is found by one fit in four, most often in yes/no traits with many people or strong LD.
- **Settled:** 7 fits in 10; fewest where many records per megabase meet many causal ones.
- **Seconds** grow with people to the power .7 and with records to the power 1.3; a yes/no trait takes three times as long.

## Then: are they causes?

A model over many settings shows what goes with what. So for the five knobs that matter most for the loss, 40 new studies are each fitted
again with one knob moved from its lower to its upper quartile, and all else the same: people, causal records, effects and noise. A knob
**is a cause** if the mean difference has the sign the map says and is more than two standard errors from 0. If it is also within two
standard errors of the map's own difference, the map can be trusted for that knob.

## What it can't show

These are regions of a genome, with at most 6,000 variants and 8,000 people. The LD comes from a simulation, not from people, and it links all
variants too strongly, small ones as well as SVs. So it may be too kind to every method that lives from those links. One thing pulls the other
way: with two records per kilobase at most, a variant has fewer neighbours that could stand in for it than in a real data set. What
only appears with hundreds of thousands of people, or with a trait spread over a whole genome, isn't here.

## Run it again

    python -m benchmarks.reproduce drivers

[`run.toml`](run.toml) has the steps of what is fitted so far; they took 31 minutes on 16 cores. 667d2a80 stands at a tag: `git fetch origin tag try-small-run-6`. All 1,024 studies, the map and its tables:

    uv run --with msprime python -m benchmarks.run drivers --settings 0-1023 --workers 8 --out RUN
    uv run python -m benchmarks.drivers_map fits benchmarks/results/drivers RUN
    uv run --with "gamfit[pandas]" python -m benchmarks.drivers_map map benchmarks/results/drivers --workers 16
    PYTHONPATH=. python -m benchmarks.summarize drivers

For the causes, the 40 new studies with each of the five knobs, here heritability, at its lower and at its upper quartile. `fits` then writes
these studies to `moved.tsv`, and `summarize` makes `causes.tsv` of them:

    uv run --with msprime python -m benchmarks.run drivers --settings "1024-1063 heritability=lower" "1024-1063 heritability=upper" --methods best ridge package --workers 8 --out MOVED

The 102 studies of measured traits took 21 minutes with four at a time on 4 cores each.
