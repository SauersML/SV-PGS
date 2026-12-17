# A million records of 100,000 people: does a whole fit end, how fast, and how well does it predict?

The bars and the expectation were written before any fit. No fit has read this cohort yet.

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

**What it won't show.** SNVs are easier here than after a real imputation, where rare ones are often wrong: their r2 is .99. All
people descend from about 3,000 donor haplotypes, so records together tell an SV better than in as many real people. Records that
fewer than three donor haplotypes carry are missing.
