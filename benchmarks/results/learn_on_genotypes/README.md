# Can the effects' law be learned from the genotypes, without the products of all records with each other?

**Answer.** Yes for 10,000 people and 10,000 records, if every round draws all effects anew: the r2 is then .0003 below that of the same learner with all products (standard error .0006). With an eighth of the genome
a round it isn't as good at this size, .0036 below on average (standard error .0033) and .055 for one trait. With 100,000 people and 100,000 records an eighth a round is enough on the two
traits we tried: the r2 is within .006 of the true law's after 65 rounds and within .005 after 260, from both starts, in 3.3 GB. At commit 35b6215d the learner went on by itself until a trait had settled:
both did after 130 rounds, within .002 of the true law from both starts. Since commit 0b2b06d5 it stops after 65 rounds and says whether the trait has settled.

**Why.** The learner `benchmarks/averages/learn_law.py` finds the law of the effects from samples of them. It needs the product of every record with every other one, which is 40 GB for 100,000 records and 4 TB for a
million. `benchmarks/averages/learn_on_genotypes.py` takes the same steps, but its samples come from the package's own chains, which go through the genotypes piece by piece and keep what is left of the trait
in every person. Since commit 7a057552 these steps are in the package, `sv_pgs/law_learning.py`. Nothing here comes from the package's fit: the numbers are the benchmark's own learner's.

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

Two traits, one draw of each, an eighth of the genome a round, at commit 17d09b91. The bar, from before the first number: r2 within .01 of that with the true law, in the same chains. After its rounds each trait is asked
whether it has settled (`sv_pgs/settled.py`): the scores from both starts agree, or the trait can't tell their laws apart, and the laws' numbers no longer move. The table has r2 less that with the true law.

| Trait, start | 65 rounds | 130 rounds | 260 rounds |
|---|---|---|---|
| `measured_0`, `few` | +.0007 | +.0018 | +.0008 |
| `measured_0`, `wide` | -.0060 | -.0041 | +.0003 |
| settled? | no | no | **yes** |
| seconds for both starts | 40 | 64 | 125 |
| `published_0`, `few` | -.0030 | -.0007 | -.0045 |
| `published_0`, `wide` | +.0012 | -.0013 | -.0011 |
| settled? | no | no | **yes** |
| seconds for both starts | 39 | 64 | 109 |

- **All twelve are within the bar.** Each "no" has a law that still moved, by 1.5 to 3.4 standard errors over the last quarter of the rounds, where 1 is allowed. For `measured_0` after 65 rounds the scores from the two starts were
  also too far apart, by .008 in r2.
- **A fixed number of rounds is therefore a poor rule.** The next section has the rounds that go on until the trait has settled.
- **An earlier commit missed the bar.** At f08f85f6 `measured_0` ended .0164 below the true law from `wide` after 65 rounds. The learner changed in many places between the two commits, and we haven't tested which change made the difference.
- **The effects' means over the last half of the rounds can't replace reads of their own.** They come for free with the learning, and were to be within .001 of ten reads under the final law. Only 2 of the twelve are.
- **What comes on top of the learning:** ten reads for the means take 21 to 28 seconds, and what comes before the chains 17 to 26, on 16 processors.
- **The whole program took at most 3.3 GB.**

### Rounds that go on until the trait has settled

This is no longer how it works. Commit 0b2b06d5 took it out: over 15 measured traits with 10,000 people and 10,000 records, going on lost .0090 of r2 (standard error .0043).

At commit 35b6215d a trait that hasn't settled after 65 rounds gets as many again, up to 520 in all, and only the new ones count. Its "yes" isn't the one of the table above: since commit 3ca1fd4a a start still moves if its scores do,
no longer if a number of its law does. The bars, from before the run: settled after at most 260 rounds, r2 within .01 of that with the true law from both starts, at most 150 seconds of learning. All are met, with one draw of each trait.

| | `measured_0` | `published_0` |
|---|---|---|
| settled after | 130 rounds | 130 rounds |
| r2 less that with the true law, `few` | +.0019 | +.0013 |
| the same, `wide` | +.0006 | -.0015 |
| seconds of learning for both starts | 62 | 60 |

- **Why 65 rounds weren't enough:** for `measured_0` the law from `few` lay 1.13 steps from the last round, where 1 is allowed. For `published_0` the scores from `wide` still moved, by .0067 in r2.
- **With another step from law to law it failed.** At commit 810c95fe neither trait settled within 520 rounds, and r2 fell to .16 and .22 for `measured_0` (true law .71) and to .32 and
  .28 for `published_0` (.91). The verdict said "no" every time. That step is withdrawn; the table has the one from before it.
- **The step has changed once more since,** in commit 591f4350. It isn't measured against these bars.
- **The seconds aren't a fair measure of the learner.** What comes before the chains took 176 and 223 seconds in this run and 10 to 26 in the others here. The cause was a file that a fit wrote its genotypes into, on a network disk. It
  came with commit 1b7b3fea and is gone since 6d79247e.
- **Whether the rounds were slower too isn't settled.** They took .47 seconds each, against .23 at 810c95fe on the same type of processor. But that run had 520 rounds and this one 130, so the slow first one weighs four times as much here.

### Does the slope fall as far as the law's information says?

The steps and the stated errors come from the information about the law. If it is right, a law that is shifted by one standard error has a slope of the log evidence, along the shift, that is lower by 1. We held each settled law for twelve
reads of ten passes, shifted in the direction in which it had moved over the last quarter of its rounds; then it was put back, and shifted the other way. How far the slope fell, mean of both directions:

| Trait, start | reads 1 to 3 | reads 7 to 12 |
|---|---|---|
| `measured_0`, `few` | 1.77 | 1.48 |
| `measured_0`, `wide` | 1.24 | .99 |
| `published_0`, `few` | 1.32 | 1.53 |
| `published_0`, `wide` | 2.35 | 2.09 |
| mean | 1.67 | 1.52 |

- **The effects follow within the first read.** The slope has its new height from then on, and is at 0 again within three reads after the law is put back (largest rest .47, standard error .22).
- **The information is too small in these directions,** on average by half. Each number has a standard error of .1 to .15 if the reads are independent.
- **One direction for each start, two traits with one draw each.** That is no factor for all directions.

**What this doesn't show.**

- Why an eighth isn't enough with 10,000 records. These are ten pieces, so a round moves one or two of them; 100,000 records are 98.
- Averages at the large size: two traits with one draw each say nothing about a mean difference of less than about .01.
- Which learner is faster. The one on the genotypes had 12 threads and took 28 to 34 seconds for both starts of a trait, or 15 to 19 with eighths. The one with all products had 4 threads and took 29 to 41 seconds for each start, without
  the time for the products.
- Yes/no traits. The learner takes them by now, but none is measured here.
- The standard errors count the 32 pairs as independent, but the two starts of a trait share its people and effects.

**Again.** The first cohort is the small one of [`law_from_statistics`](../law_from_statistics/README.md), with eight draws of each kind:

    uv run --with msprime python -m benchmarks.simulate 100k 1 SOURCE
    uv run python -m benchmarks.law_test cohort SOURCE COHORT --people 10000 --records 10000
    uv run python -m benchmarks.law_test products COHORT
    uv run python benchmarks/run_commit.py store COHORT COHORT/work
    T=$(echo measured_{0..7} published_{0..7})
    uv run python -m benchmarks.averages.learn_law COHORT OUT/table $T --starts few wide --rounds 60
    uv run python -m benchmarks.averages.learn_on_genotypes COHORT COHORT/work/store OUT/whole $T --rounds 60 --kept 40 --truth
    uv run python -m benchmarks.averages.learn_on_genotypes COHORT COHORT/work/store OUT/eighths $T --rounds 65/8 --kept 40

The last three took 46, 15 and 8 minutes and at most 1.1 GB on 16 processors, the first of them beside the other two. Every line `LEARNED` they print is a row of `fits.tsv`.

The large cohort, in commit 17d09b91; a line `LEARNED` is two rows here. The last command took 3.7, 4.5 and 6.9 minutes for both traits, with 65, 130 and 260 rounds. Later commits need `--again 0` for a fixed number:

    uv run python -m benchmarks.law_test cohort SOURCE COHORT
    uv run python benchmarks/run_commit.py store COHORT COHORT/work
    uv run python -m benchmarks.averages.learn_on_genotypes COHORT COHORT/work/store OUT measured_0 published_0 --starts few wide --rounds 65/8 --truth  # and 130/8, 260/8

The rounds until settled, in commits 810c95fe and 35b6215d:

    uv run python -m benchmarks.averages.learn_on_genotypes COHORT COHORT/work/store OUT measured_0 published_0 --starts few wide --truth

The shift, at the tag `experiment/speed_100k/29a9f076`, which is 35b6215d with this one script more; 14 minutes for both traits:

    uv run python -m benchmarks.averages.slope_shift COHORT COHORT/work/store measured_0 published_0
