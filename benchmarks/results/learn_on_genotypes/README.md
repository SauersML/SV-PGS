# Can the effects' law be learned from the genotypes, without the products of all records with each other?

**Answer.** Yes for 10,000 people and 10,000 records, if every round draws all effects anew: the r2 is then .0003 below that of the same learner with all products (standard error .0006). With an eighth of the genome
a round it isn't as good at this size, .0036 below on average (standard error .0033) and .055 for one trait. With 100,000 people and 100,000 records an eighth a round is as good as with all products on the two
traits we tried, within .006 in r2, and it takes 3.4 GB. From the start `few` it comes within .002 of the true law. From the far start `wide` one of the two stays .016 below it, as it does with all products.

**Why.** The learner `benchmarks/averages/learn_law.py` finds the law of the effects from samples of them. It needs the product of every record with every other one, which is 40 GB for 100,000 records and 4 TB for a
million. `benchmarks/averages/learn_on_genotypes.py` takes the same steps, but its samples come from the package's own chains, which go through the genotypes piece by piece and keep what is left of the trait
in every person. Since commit 7a057552 these steps are in the package, `sv_pgs/law_learning.py`; the numbers here are from before.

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

## With 100,000 people and 100,000 records

Two traits, one draw of each, 65 rounds of an eighth. The bars, again from before the first number: r2 within .01 of that with the true law, in the same chains; and that difference within .01 of the one that
the learner with all products has with the same schedule ([`learning_schedules`](../learning_schedules/README.md)).

| Trait, start | r2 | less the true law | with all products | the last rounds' means, less |
|---|---|---|---|---|
| `measured_0`, `few` | .7034 | +.0011 | -.0045 | **-.0032** |
| `measured_0`, `wide` | .6885 | **-.0164** | -.0146 | **-.0127** |
| `published_0`, `few` | .9253 | +.0004 | -.0012 | **-.0029** |
| `published_0`, `wide` | .9225 | -.0026 | -.0021 | **-.0068** |

- **The one miss is the start's, not the schedule's or the genotypes'.** From `wide` the learner with all products ends .0219 below the true law on this trait even after 60 full rounds.
- **The effects' means over the last 32 rounds can't replace reads of their own.** They come for free with the learning, and were to be within .001 of ten reads under the final law. All four miss that.
  Between endlessly many chains they are still .0014 to .0101 below, so the chains' chance explains only a part of it.
- **Learning took 69 and 68 seconds for both starts of a trait** on 16 processors, of which 37 and 36 were reads. A read in which everything moves takes 2.1 to 2.2 seconds, one with an eighth .3. The first two reads take
  16 to 18 seconds together; each piece is set up once in them, but we haven't measured how much of the time that is. The ten reads for the means took 22 and 21 seconds more, and what comes before the chains 17 and 15. The learner with all
  products needs 23 to 26 seconds, without the time for the products.
- **The whole program took at most 3.4 GB.**

**What this doesn't show.**

- Why an eighth isn't enough with 10,000 records. These are ten pieces, so a round moves one or two of them; 100,000 records are 98.
- Averages at the large size: two traits with one draw each say nothing about a mean difference of less than about .01.
- Which learner is faster. The one on the genotypes had 12 threads and took 28 to 34 seconds for both starts of a trait, or 15 to 19 with eighths. The one with all products had 4 threads and took 29 to 41 seconds for each start, without
  the time for the products.
- Yes/no traits. The learner takes them by now, but none is measured here.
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

The large cohort, in commit f08f85f6; a line `LEARNED` is three rows here, and the last command took 4.5 minutes for both traits:

    uv run python -m benchmarks.law_test cohort SOURCE COHORT
    uv run python benchmarks/run_commit.py store COHORT COHORT/work
    uv run python -m benchmarks.averages.learn_on_genotypes COHORT COHORT/work/store OUT measured_0 published_0 --starts few wide --rounds 65/8 --truth
