# A million records of 100,000 people: does a whole fit end, how fast, and how well does it predict?

**Answer.** Not yet. The one fit of this size that ran on 64 processors was ended from outside after 70 minutes: in the search for the prior, one solve of the effects'
means had not ended after 52. The sweeps themselves are now fast enough. One over all genotypes takes 4 to 7 seconds for one model and 27 to 50 for 64 models together.
Ridge regression, the bar for the predictions, reaches an r2 of .146 with the genetic value.

The bars and the expectation below were written before any fit. No whole fit has read the cohort below yet; the one that was ended read another one, with simulated haplotypes.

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
pieces came to main, with the same files. In the fit that was ended, the sweep before the pieces took 21 to 31 seconds for one model, with 63 threads on a newer processor.

**The fit that was ended** (b6c83605, 64 processors, 41.5 GB). Reading and packing took 12 seconds, the first pass over the data 15, the directions for the evidence's curvature 113 and the first search for the prior 371.
In the second search a step to a much wider prior was accepted, and the next solve didn't end. Why isn't shown yet. The search for the trait's other solutions was never reached. This version isn't in
main, and its evidence can be far too high at such places. The recipe of its cohort isn't here, so this row and the sweeps over simulated haplotypes can't be repeated from the repository alone.

**Make the numbers again.** The two scripts are under a tag. For the first one 16 processors and 18 GB, for the second 32 and 28 GB:

    git fetch origin tag experiment/million_records/ae6d5bb3 && git checkout experiment/million_records/ae6d5bb3
    python -m benchmarks.million_ridge OUT 100000 scores.npz                                                    # 7 minutes
    NUMBA_NUM_THREADS=32 OPENBLAS_NUM_THREADS=1 python -m benchmarks.million_sweeps OUT 100000 1000000          # 7 minutes

**What it won't show.** SNVs are easier here than after a real imputation, where rare ones are often wrong: their r2 is .99. All
people descend from about 3,000 donor haplotypes, so records together tell an SV better than in as many real people. Records that
fewer than three donor haplotypes carry are missing.
