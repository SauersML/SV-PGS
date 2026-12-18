# A million records of 100,000 people: does a whole fit end, how fast, and how well does it predict?

<!-- version -->
*Made with ddc6839d (2026-12-17), the newest of 3 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Not yet. Three fits are recorded here, and all were ended from outside while they searched for the prior. Two were stuck in a solve of the effects' means, after 106
minutes on 16 processors and 70 on 64. The newest, after 157 minutes on 32, was not stuck, but 69 % of its time went into the evidence's curvature. The sweeps are fast enough: one over
all genotypes takes 4 to 7 seconds for one model and 27 to 50 for 64 models together. The bars for the predictions are an r2 with the genetic value of .146 for a measured trait
(ridge regression) and .049 in the mean over 100 yes/no traits (logistic ridge regression).

The bars and the expectation below were written before any fit. The first two fits read another cohort, with simulated haplotypes; the newest read the one below.

**Data.** 100,000 people to fit and 10,000 held out, 1,000,000 records. The people are mosaics of the real haplotypes of the public
1000 Genomes panel, chromosomes 17 to 22. Every SV of the panel that at least three of the donors' alleles differ in is among the
records. The fit sees dosages with imputation's errors: values between whole numbers where a haplotype changes its donor, and wrong
alleles at repeats and SVs. The measured trait has 5,000 causal records and a heritability of .1. The 100 yes/no traits have 300,
3,000 or 30,000 causal records, a heritability of .1 on the liability, and cases in .2, 1, 3, 10 or 30 % of the people. SVs are causal
more often than other records and have larger effects.

**Bars.**

| | One measured trait | 100 yes/no traits together |
|---|---|---|
| Ends by itself, converged | yes | yes, every trait |
| Time on 64 processors, genotypes read and prepared included | at most 1 hour | at most 5 minutes a trait |
| r2 with the genetic value in held-out people | at least that of ridge regression | at least that of logistic ridge regression, in the mean over the traits |

A missed bar is reported as missed. A fit that is stopped or doesn't converge has its row too.

**Expected for the first fit of the measured trait:** 40 to 90 minutes, 25 to 40 GB, and not converged. With 100,000 records nearly
every order of the search for other solutions found one of its own (`../speed_100k/`), and more records don't make that rarer.

**What came:** the bar of one hour is missed. After 157 minutes on 32 processors the fit was still searching for the prior and held 33.5 GB. It has no r2.

**The cohort, as made.** The commands, on 16 processors:

    python -m benchmarks.panel_parts PARTS WORK chr17 chr18 chr19 chr20 chr21 chr22     # 14 minutes with the downloads, 10.6 GB
    python -m benchmarks.panel_cohort PARTS OUT                                        # 8 minutes, 15.3 GB, a store of 7 GB

The panel's six chromosomes have 5,201,589 records that at least three of 3,108 donor haplotypes differ in. All 16,883 SVs among
them are in the cohort, and 983,117 of the others.

| Class | Records | Mean r2 of dosage and genotype |
|---|---|---|
| SNV | 805,346 | .990 |
| Deletion | 61,156 | .990 |
| Insertion | 66,159 | .990 |
| Repeat | 50,456 | .761 |
| SV, deletion | 10,775 | .854 |
| SV, duplication | 1,025 | .620 |
| SV, inversion | 38 | .777 |
| SV, other insertion | 5,045 | .805 |

60 % of the records have a minor allele below 1 %, and .5 % of the dosages lie between whole numbers.

**Ridge regression on this cohort** (`fits.tsv`, at ad9e7b4e). Its heritability is given, so it knows more than a method may; the simulation's own is .1. The best of the six is the bar.

| Same variance for every | Heritability | r2 with the genetic value | Slope of the genetic value on the score |
|---|---|---|---|
| dosage | .05 | .144 | 1.17 |
| dosage | .1 | .146 | .78 |
| dosage | .2 | .140 | .52 |
| standard deviation | .05 | .111 | 2.02 |
| standard deviation | .1 | .112 | 1.16 |
| standard deviation | .2 | .108 | .67 |

Beyond the covariates the genetic value is .083 of the trait's variance in the held-out people. The packed genotypes take 11.7 GB. Reading and packing took 50 seconds
on 16 processors, and three heritabilities together 157 to 204 seconds.

**Logistic ridge regression of the 100 yes/no traits** (`fits.tsv`, at ddc6839d). The variance is the same for every dosage and its heritability, on the logistic scale, is given.
Mean r2 with the genetic value, over all 100 traits and over the 20 with each share of cases:

| Heritability | All | .2 % cases | 1 % | 3 % | 10 % | 30 % | Seconds, all traits together |
|---|---|---|---|---|---|---|---|
| .05 | .0492 | .0057 | .0203 | .0383 | .0722 | .1096 | 461 |
| .1 | .0494 | .0057 | .0203 | .0386 | .0729 | .1093 | 595 |
| .2 | .0481 | .0057 | .0205 | .0386 | .0715 | .1042 | 802 |

The bar is .0494. The number of causal records hardly matters here: .0484, .0511 and .0484 with 300, 3,000 and 30,000 of them. The seconds are on 32 processors; the memory's peak was 11.8 GB.

**One sweep over a million records** (`sweeps.tsv`). Since ddc6839d a sweep goes over pieces of 1,024 records, and all models beside each other share its products. The measured trait, a made-up sparse prior,
seconds on a machine with 128 processors that others used too:

| Haplotypes | Threads | One model | 64 models together | First sweep, with the pieces' tables | Peak memory, GB |
|---|---|---|---|---|---|
| panel, this cohort | 16 | 4.0 to 4.4 | 30 to 37 | 149 | 20.7 |
| | 32 | 4.2 to 4.7 | 27 to 40 | 104 | 20.7 |
| | 63 | 4.7 to 5.5 | 31 to 38 | 106 | 21.0 |
| simulated | 16 | 5.1 to 6.5 | 44 to 50 | 156 | 33.6 |
| | 32 | 5.0 to 6.0 | 37 to 38 | 114 | 33.7 |
| | 63 | 5.8 to 6.8 | 37 to 43 | 113 | 33.9 |

One model gains nothing from more than 16 threads, 64 models little from more than 32. The tables are made once. No model's objective rose in any sweep. The sweeps ran just before the
pieces came to main, with the same files. In the fit at b6c83605, the sweep before the pieces took 21 to 31 seconds for one model, with 63 threads on a newer processor.

**The newest fit** (ddc6839d, 32 processors, 33.5 GB). It was cut off from outside, not by a fault of its own. This version searches for the prior from one start instead of
three, and its evidence can be far too high at some places. Where its 9,424 seconds went:

| Part | Seconds |
|---|---|
| The evidence's curvature, 27 times | 6,492 |
| of that, products with the genotypes | 5,173 |
| of that, solves and the factor | 768 |
| of that, everything else | 551 |
| Solves of the effects' means: 50, with 257 sweeps | 1,768 |
| Directions for the curvature | 164 |
| Reading and packing, to 6.3 GB | 49 |

- The search's first two parts ended after 371 and 553 seconds. The third had not ended after 26 rounds.
- Its last eleven rounds took 62 minutes and raised the evidence by 1.8 in all, the last one by .07.
- The peak of the memory came from one curvature in 1,050 directions at once: 17.5 GB before it, 33.5 after. The search for other solutions was never reached.

**The two that were stuck.** At b6c83605, with 64 processors and 41.5 GB, reading and packing took 12 seconds, the first pass over the data 15, the directions for the evidence's curvature 113 and the first search for the prior 371.
In the second search a step to a much wider prior was accepted, and the next solve didn't end. Why isn't shown yet. The search for the trait's other solutions was never reached. This version isn't in
main, and its evidence can be far too high at such places. The fit before it (0434be1f, 16 processors, 37.5 GB) was stuck at a
similar step: a solve that began after 21 minutes had made 206 sweeps when the limit of 106 minutes ended the fit. The recipe of its cohort isn't here, so these two rows and the sweeps over simulated haplotypes can't be repeated from the repository alone.

**Make the numbers again.** The three scripts are under a tag. The first needs 16 processors and 18 GB, the second 32 and 16 GB, the third 32 and 28 GB:

    git fetch origin tag experiment/million_records/ae6d5bb3 && git checkout experiment/million_records/ae6d5bb3
    python -m benchmarks.million_ridge OUT 100000 scores.npz                                                    # 7 minutes
    python -m benchmarks.million_logistic_ridge OUT 100000 logistic.npz                                        # 32 minutes
    mkdir FIT && ln -s $(realpath OUT/store) FIT/store && python benchmarks/run_commit.py whole OUT FIT 100000 8192 all quantitative   # the newest fit, at ddc6839d
    NUMBA_NUM_THREADS=32 OPENBLAS_NUM_THREADS=1 python -m benchmarks.million_sweeps OUT 100000 1000000          # 7 minutes

**What it won't show.** SNVs are easier here than after a real imputation, where rare ones are often wrong: their r2 is .99. All
people descend from about 3,000 donor haplotypes, so records together tell an SV better than in as many real people. Records that
fewer than three donor haplotypes carry are missing.
