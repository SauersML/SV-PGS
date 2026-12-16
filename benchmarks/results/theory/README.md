# Can theory say beforehand what structural variants add to a score, at home and in other ancestries?

**Answer.** Not with the first attempt. It said that a score trained in Europeans gains 1.9 times as much from structural variants (SVs, 50 bp or
more) in admixed Africans as in Europeans. In nine simulated traits it gains @RATIO@ times as much (95% range @LOW@ to @HIGH@), so that was wrong.

## What was compared

The gain is the r2 of the score with the true genetic value, with the SVs less without them. Divided by the SVs' share of the genetic variance, it says how
much of what lies in SVs a score reaches only through their own genotypes.

- **The fits:** 36 of those in `../sv_gain`: 10,000 simulated Europeans in training, 10,000 records of 5 Mb of chromosome 22 with all 176 SVs, 5% of the trait
  explained by them. 10% of the SVs and 1% of the other records have an effect, and a causal SV's has 10 times the variance. Nine traits, each fitted with and
  without the SVs, with one prior for each class of variant (`full`, the default) and with one for all records (`one_density`).
- **The predictions** in `predicted.tsv`. `prediction` names the way it was made, `written` the time, `commit` the code that gives it, and `seen` what was known by then.

Gain per share, with its standard error. Measured with one density, whose fits all converged:

| Scored in | By hand | Calculated from simulated family trees | Measured | Verdict on the calculation |
|---|---|---|---|---|
@FIRST@

**By the rule, the ratio of 1.9 was wrong, and the range by hand, 0.9 to 1.6, is not decided:** the measured range reaches into it, but the measured value lies below.
Europeans and East Asians count as right only because the measured errors are so wide. We don't take that as a success. The same fits with the default prior
decide less, as @CONVERGED@ of the nine traits converged both with and without the SVs.

## The rule, and what can be checked of it

The rule is in `benchmarks/theory_score.py`. Three things to know about it:

- **It was written down before the first fit was seen, but in a note outside this repository.** So were the predictions by hand. No commit shows that, and nobody can check it. For the
  calculation the code was committed on 16 December 2026 at 13:06, before the fits, and it gives the same numbers again.
- It didn't say what happens if the measured range touches one prediction and misses the other. That was settled after the numbers were seen.
- The range counted as right around the calculated ratio, 1.6 to 2.4, was chosen by judgement, because the simulated history of the populations isn't the real one.

## Why it was wrong: three suspects

After the miss the calculation was made again for the same nine traits, from their genotypes and true effects and without any fit. `seen` says `these fits` for
these rows, and they get no verdict: they were chosen with the miss in mind, so agreement proves nothing.

| Version | Europeans | East Asians | Admixed Africans |
|---|---|---|---|
@AFTER@

1. **Small weights on records without an effect** were left out. This is a mistake, but it hardly changes the gains.
2. **Another set of SVs** than the calculation assumed. That explains a part of the miss in Europeans and none in Africans.
3. **What the score without SVs can use in their place.** The calculation gave it the best sum of all other records, as if that were known. A real score has to learn from the trait which of them carry the
   effect. This is the only one of the three that turns the order of the groups around, so it is the main suspect. It isn't proved.

## Written down before their fits were seen

- Seeds 9 to 13 of the same kind of trait, with every version. They can decide between the versions.
- Traits as strong as real ones, with all 72,508 records of the region: seeds 200 to 215, trained in 10,000 Europeans or 10,000 people of all groups, heritability .05 and .008. The
  prediction that counts is `all neighbours, other weights counted`: the score has to find the one causal record among all its neighbours.
- The first calculation's numbers for weaker signals and for 16,000 people.

@NEXT@

## What this can't show

- **How much SVs add in real people.** That also depends on how much of a trait's variance lies in SVs, which was chosen here.
- **Real admixture and real SVs:** people are mosaics of the 1000 Genomes haplotypes, with every SV read without error.
- **Every way of learning.** The calculation takes one causal record at a time, as if all others were known.

## Run it again

The tables, from the files in this folder, in seconds:

    uv run python -m benchmarks.summarize

The predictions, on 12 cores:

    uv run --with stdpopsim==@STDPOPSIM@ --with msprime==@MSPRIME@ python -m benchmarks.sv_study_prediction --out trees --draws 60 --workers 12
    uv run python -m benchmarks.sv_study_by_trait --cohort wide/chr22 --tagging tagging/tagging.npz --seeds 0 1 2 3 4 5 6 7 8 --workers 4 --out traits-0-8
    uv run python -m benchmarks.sv_study_by_trait --cohort wide/chr22 --tagging tagging/tagging.npz --seeds 9 10 11 12 13 --workers 4 --out traits-9-13
    uv run python -m benchmarks.sv_study_by_trait --cohort full/chr22 --draw 24 --trained EUR --heritability 0.05 --workers 8 --out full-EUR-0.05

@TIMES@ The last command is repeated for `--trained all` and `--heritability 0.008`. `python -m benchmarks.theory_score` puts the results together; its first lines say how. The cohorts and the
traits are made by `benchmarks/prior_study`, the prediction of the SVs from their neighbours by `benchmarks/prior_study/tagging.py`, and the fits as `../sv_gain` says.
