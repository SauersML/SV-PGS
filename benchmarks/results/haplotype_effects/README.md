# Can effects of haplotypes raise r2?

*The bar of .001, the calculation and the guesses were written down before the job began; the bar stands in the message of the script's first commit. Nothing here is a fit.*

**Question.** A fit gives every record an effect of its own. A stretch of a chromosome is inherited as a whole, though, and says more about a variant that nobody read than single records do. How much r2 could effects of haplotypes bring at most?

**Answer.** No, not by an amount worth building: at 100,000 people at most .0008 of r2 for a measured trait, and .0003 as the best estimate, where .001 was asked for. If effects add up, haplotypes can only help with causal variants that are missing from the data. Of 156 structural variants hidden in public genomes, the records nearby explain .773 of the variance in people left out, and the haplotypes on top of them .010 more (standard error .008). That gain shrinks with more people. It was measured on 4 of about 34 million bases of chromosome 22.

## Why only missing variants count

A variant that is in the data has its own effect, and if effects add up its haplotype has nothing to say beyond it. So haplotypes bring at most

    the missing variants' share of the genetic variance  x  what local haplotypes tell of them beyond the best linear score of the records nearby.

Effects that don't add up aren't in this. Neither is a better prior for records that are there, such as one effect for the length of a repeat: effects count as known here.

## What was measured

Every structural variant (SV) of a stretch was hidden among the 2,590 founders of the 1000 Genomes, and 300 SNVs and indels of each stretch with them. Each was predicted in five folds of people by three scores:

- **nearby records:** ridge regression on the haplotypes' alleles within 250 kb, with four strengths and two scalings, and the best 1, 3 and 10 records, put together;
- **haplotypes:** the model of Li and Stephens, in which a haplotype copies from those of the other folds, with two rates of switching;
- **both** together. The gain is this one's r2 less that of the nearby records.

The 26 populations' means are taken out of everything. Means are weighted by the variants' variance, errors come from leaving out one million bases after the other.

| Hidden variants | how many | nearby records | haplotypes | both | gain (error) |
|---|---|---|---|---|---|
| **all SVs** | 156 | .773 | .710 | .782 | .010 (.008) |
| under 1 % frequency | 108 | .361 | .318 | .386 | .025 (.006) |
| 1 to 5 % | 31 | .580 | .520 | .596 | .016 (.011) |
| from 5 % | 17 | .891 | .824 | .896 | .006 (.009) |
| 50 to 99 bases | 92 | .739 | .715 | .758 | .019 (.016) |
| 100 to 999 | 46 | .739 | .670 | .744 | .006 (.002) |
| 1,000 to 9,999 | 14 | .884 | .752 | .880 | -.004 (.011) |
| outside of tandem repeats | 48 | .882 | .837 | .886 | .005 (.001) |
| in a tandem repeat | 108 | .683 | .604 | .697 | .014 (.015) |
| - with one allele beside the reference | 8 | .731 | .469 | .712 | -.019 (.016) |
| - with 2 to 4 | 15 | .855 | .879 | .893 | .037 (.013) |
| - with 5 or more | 85 | .527 | .431 | .534 | .007 (.004) |
| SNVs and indels, for comparison | 600 | .906 | .904 | .927 | .022 (.002) |
| SVs exchanged between people | 33 | .001 | -.001 | .001 | -.000 (.000) |

`gain.tsv` has all rows, also by type, for data that has only records from 1 % frequency on, and weighted by the variance's power .62, which changes little: .0007 in place of .0008.

**The gain shrinks with more people,** because the linear score learns what the haplotypes know:

| People that teach | a quarter | half | all, about 2,070 |
|---|---|---|---|
| all SVs | .023 | .014 | .010 |
| SVs under 1 % frequency | .048 | .025 | .025 |
| SVs in repeats with 2 to 4 alleles | .064 | .046 | .037 |

## From the gain to r2

At 100,000 people, a heritability of .23 and a law known in full, all common SVs together bring .0219 if they hold a tenth of the genetic variance ([sv_losses](../sv_losses/README.md)). Of this .0104 is for SVs that short reads call, and .0115 for those that they miss.

| | called, all counted as missing | never called | together |
|---|---|---|---|
| best estimate | .0104 x .010 = .0001 | .0115 x .014 = .0002 | **.0003** |
| with two errors on both | .0104 x .026 = .0003 | .0115 x .045 = .0005 | **.0008** |
| with two errors, and the group of repeats with the largest gain | .0003 | .0115 x .064 = .0007 | .0010 |

With a twentieth of the variance, which is nearer to what is known of SVs, all of it is about half. For yes/no traits the second row gives .0002 at 20 % cases, .0001 at 5 % and less at 1 %.

## What this could have missed

- **It is small.** Two of 17 stretches were through when the time was up, both in 22q11, a part with many duplicated segments. A gain of .02 of the SVs' variance would have been seen, .01 not.
- **SVs that short reads never call** are missing from the 1000 Genomes as well. The gain of SVs in tandem repeats stands for them, where most of them lie. That is carried over and not measured.
- **One group came close:** repeats with 2 to 4 alleles beside the reference, .037 from 15 variants. The calculation had asked for at least 20 variants in a group, so it isn't the row that decides. It is the one thing worth measuring again if repeats ever turn out to be a large part of a trait.
- **Data without rare variants,** as from arrays, is another matter: there haplotypes tell .21 more of a hidden rare SNV. Imputation already does that.

## Guesses

| SVs | nearby records, guessed | found | gain, guessed | found |
|---|---|---|---|---|
| from 5 % | .80 | .89 | .01 to .02 | .006 |
| 1 to 5 % | .60 | .58 | .04 | .016 |
| under 1 % | .35 | .36 | .10 | .025 |
| all, by variance | | .77 | .02 | .010 |

The guess that rare variants gain more with more people was wrong too: .048, .025, .025.

## Again

The script has its answer and is no longer on main:

    git checkout 49761bc360fb7ade6dc5275abd9e4161c39f6428
    python -m benchmarks.haplotype_effects measure FOLDER OUT --workers 16 --minutes 100

FOLDER gets the public files, about .5 GB. A stretch of two million bases takes about 35 minutes on 16 processors and 2.7 GB, all 17 about ten hours. Started again with the same OUT, it goes on with the stretches that are missing.
