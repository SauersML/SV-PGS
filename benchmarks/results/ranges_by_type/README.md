# Does the report say rightly how much each type of variant matters, and how sure that is?

<!-- version -->
*Made with e47f38c8 (2026-12-17), the newest of 3 versions here.*
<!-- /version -->

**Answer.** Not yet. With 10,000 people the 90% range of the genetic variance in deletions holds the truth in 21 of 37 simulated traits, and of all structural variants (SVs) in 22; under the true law of the effects it is 32 and 31.
With 100,000 people it holds in 7 of 10 traits for each of the two, and in all 10 under the true law. The means are better than the ranges: SVs' variance comes out at .83 of the truth with 10,000 people (posterior error .05) and at 1.05 (.06)
with 100,000. So the package prints no such range as valid.

**What is compared.** Measured traits whose effects come from a known law, with a heritability of .05, .01 or .006 beyond the covariates. Each goes through the package's own fit, which learns its law from the trait alone. Four sets of draws
of all effects then say how much variance each type of variant has among the people of the fit:

- `package`: what the fit keeps for its reports. Each of its two starts samples under one law, the middle of what it learned, with an overall size drawn beside it.
- `package's middle`: the same two laws without that size.
- `package's laws`: 8 to 10 laws for each start, drawn from the learner's own estimate of its error.
- `true law`: the law that made the effects. No learner can beat it on average.

**The rule, from before the runs.** A range counts as valid if, for every main type, 90% ranges hold the truth in .84 to .96 of the traits.

**The ranges.** In how many traits the 90% range holds the true genetic variance, on the same traits in each row (`package's laws` lack one of the 37):

| Type | 10,000: package | its laws | true law | 100,000: package | its laws | true law |
|---|---|---|---|---|---|---|
| all | 34 of 37 | 29 of 36 | 35 of 37 | 6 of 10 | 6 of 10 | 8 of 10 |
| all SVs | 22 | 33 | 31 | 7 | 10 | 10 |
| deletions | 21 | 33 | 32 | 7 | 8 | 10 |
| duplications | 31 | 35 | 36 | 8 | 9 | 7 |
| insertions | 30 | 34 | 34 | 8 | 10 | 10 |
| repeats | 31 | 33 | 35 | 10 | 10 | 10 |
| SNVs | 30 | 26 | 34 | 5 | 7 | 9 |
| short indels | 30 | 30 | 36 | 8 | 8 | 9 |

- **More rounds don't mend it.** With 10,000 people 28 of the 37 fits had settled, and deletions hold in 15 of these and in 6 of the other 9.
- **Drawing the law mends the types, not the total.** With `package's laws` the ranges of SVs hold, but the total then lies far too high: 2.0 times the truth with 10,000 people, 1.2 times with 100,000.

**The means.** The sum of the posterior means over the sum of the truths, with the posterior error in brackets. With 100,000 people these are the nine settled traits:

| Type | 10,000: package | true law | 100,000: package | true law |
|---|---|---|---|---|
| all | 1.10 (.03) | 1.00 | 1.09 (.02) | 1.02 (.02) |
| all SVs | .83 (.05) | .97 (.07) | 1.05 (.06) | 1.00 (.05) |
| deletions | .74 (.08) | .88 (.10) | 1.00 | .95 (.08) |
| SNVs | 1.16 (.04) | 1.00 | 1.09 (.03) | 1.01 (.03) |

- **With 10,000 people SVs lose to small variants, most in weak traits.** The mean share of the genetic variance in SVs, where every trait counts the same, is .55 of the truth, against .90 under the true law. With 100,000 people
  the medians give .92 and .99 on the same ten traits.
- **With 100,000 people the total is too high in weak traits.** In 7 of the 8 traits with a genetic variance below .013 the package's median lies above the true law's, by 9 to 30%; in the two stronger ones they agree within 1%. Two of the
  package's four misses are misses under the true law too.

**Slopes.** How the effects' expected square falls with a variant's frequency: with 10,000 people the package's 90% ranges hold in 28 of 37 traits for deletions and 29 for SNVs, those under the true law in 35 and 37. The law's own power, drawn as in
`package's laws`, holds in 35 of 36. With 100,000 people it holds in 10 of 10. The range of the slope with an SV's length nearly always holds, but it says little: even under the true law its mean for deletions is -3.0 times the truth with 10,000 people and 4.1 times with 100,000.

**What this doesn't show.**

- Ten traits with 100,000 people are few: .7 of them has a standard error of .14.
- Nothing about yes/no traits, a million records or real data.
- The columns of `coverage.tsv` for the true law with 100,000 people count two traits more than the package's. One of them, `few_0`, is a yes/no trait, whose chain shifts linked records wrongly in this version. The tables above leave both out.
- The learner has changed since. This is the package at 591f4350.
- The package also has a mean factor of an SV against small variants near it. Even under the true law its mean for SVs is 138 times the truth with 10,000 people, so nothing follows from it here.

**The files.** `coverage.tsv` counts for each set of draws, type and quantity how often the ranges hold (`held_90`, `held_95`), how often the truth lies above or below the 90% range, and the means and medians over the truths; `excess` is by how many
posterior standard deviations the truths' sum lies above the means'. `traits.tsv` has the genetic variance and SVs' share for each trait: the truth, and the 2.5, 50 and 97.5% points of the draws.

**Again.** At the tag `experiment/slopes_of_varying_records/96f00d39`, which is 591f4350 with one repair of the benchmark: the true slopes leave out records that don't vary in training. Main has that repair as e47f38c8. The cohorts are those of
[`learn_on_genotypes`](../learn_on_genotypes/README.md):

    uv run --with msprime python -m benchmarks.simulate 100k 1 SOURCE
    uv run python -m benchmarks.law_test cohort SOURCE SMALL --people 10000 --records 10000
    uv run python -m benchmarks.law_test products SMALL
    uv run python benchmarks/run_commit.py store SMALL SMALL/work
    T=$(for s in 0 1 2; do for k in measured published none_sparse sparse wide_sparse against_sparse weak dense none_dense faint wide_dense against_dense; do echo ${k}_$s; done; done)
    uv run python -m benchmarks.averages.type_findings SMALL OUT/small.tsv $T measured_3 --starts --laws 10 --store SMALL/work/store
    uv run python -m benchmarks.averages.type_coverage OUT/small.tsv

The large cohort is made without `--people` and `--records`:

    T="measured_0 published_0 none_sparse_0 sparse_0 wide_sparse_0 against_sparse_0 few_0 weak_0 dense_0 none_dense_0 faint_0 wide_dense_0"
    uv run python -m benchmarks.averages.type_findings LARGE OUT/large.tsv $T --starts --laws 8 --store LARGE/work/store
    uv run python -m benchmarks.averages.type_coverage OUT/large.tsv

On 16 processors the small one took 38 minutes and the large one 108. Both runs had more traits on their list and were stopped at that time, so the last trait of each is incomplete. The large one holds the products of all records, 40 GB.
