# Can the effects' law be learned from the genotypes, without the products of all records with each other?

**Answer.** Yes for 10,000 people and 10,000 records, if every round draws all effects anew: the r2 is then .0003 below that of the same learner with all products (standard error .0006). With an eighth of the genome
a round it isn't as good at this size, .0036 below on average (standard error .0033) and .055 for one trait. More records haven't been tried yet.

**Why.** The learner `benchmarks/averages/learn_law.py` finds the law of the effects from samples of them. It needs the product of every record with every other one, which is 40 GB for 100,000 records and 4 TB for a
million. `benchmarks/averages/learn_on_genotypes.py` takes the same steps, but its samples come from the package's own chains, which go through the genotypes piece by piece and keep what is left of the trait
in every person.

**What is compared.** Sixteen simulated traits with a heritability of .05, eight of each kind: `measured`, where one record in 100 acts, and `published`, where about 14 of all do. Each law is learned from two starts, `few`
and `wide`. r2 is with the true genetic value in 10,000 people outside the fit, beyond the covariates. Every law is compared with the one that the learner with all products finds for the same trait from the same start.

**The bars were written before the first number.**

| | Bar | 60 rounds, everything each time | 65 rounds, an eighth each time |
|---|---|---|---|
| mean difference in r2 (its standard error) | within .002 | -.0003 (.0006) | **-.0036 (.0033)** |
| largest difference in r2 | .01 | .0091 | **.0547** |
| the law's four numbers, difference in standard errors, root mean square | .5 | .20, .16, .08, .21 | **.86**, .47, .49, .44 |
| largest difference in the noise | 1 % | .62 % | .76 % |

Bold numbers miss their bar. The differences in r2 are between endlessly many chains of the same kind (`r2_endless`), so the chains' own chance is taken out. The four numbers are the log odds of acting, the middle and
the width of the effects' log variance, and the log variance of those that don't act. As a yardstick, the two starts of the learner with all products end .29, .28, .05 and .44 standard errors apart.

With eighths the loss is mostly in the measured traits from the start `few`: .013 in r2 (standard error .005, eight traits). In the other three groups the mean is between -.005 and +.008, each with a standard error of .005
to .008. We looked at the groups only after the result.

**What this doesn't show.**

- Why an eighth isn't enough here. These 10,000 records are ten pieces, so a round moves one or two of them; 100,000 records are about a hundred.
- Which learner is faster. The one on the genotypes had 12 threads and took 28 to 34 seconds for both starts of a trait, or 15 to 19 with eighths. The one with all products had 4 threads and took 29 to 41 seconds for each start, without
  the time for the products.
- Yes/no traits. The learner on the genotypes takes measured traits only.
- The standard errors count the 32 pairs as independent, but the two starts of a trait share its people and effects.

**Again.** The cohort is the small one of [`law_from_statistics`](../law_from_statistics/README.md), with eight draws of each kind:

    uv run --with msprime python -m benchmarks.simulate 100k 1 SOURCE
    uv run python -m benchmarks.law_test cohort SOURCE COHORT --people 10000 --records 10000
    uv run python -m benchmarks.law_test products COHORT
    uv run python benchmarks/run_commit.py store COHORT COHORT/work
    T=$(echo measured_{0..7} published_{0..7})
    uv run python -m benchmarks.averages.learn_law COHORT OUT/table $T --starts few wide --rounds 60
    uv run python -m benchmarks.averages.learn_on_genotypes COHORT COHORT/work/store OUT/whole $T --rounds 60 --kept 40 --truth
    uv run python -m benchmarks.averages.learn_on_genotypes COHORT COHORT/work/store OUT/eighths $T --rounds 65/8 --kept 40

The last three took 46, 15 and 8 minutes and at most 1.1 GB on 16 processors, the first of them beside the other two. Every line `LEARNED` they print is a row of `fits.tsv`.
