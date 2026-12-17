# Does LD in simulated people reach as far as in real ones?

**Answer.** In our simulator, `benchmarks/simulate.py`, about as far up to 100 kb and less far beyond, with 41% of the common variants per
megabase that people have. Three changes together bring both close to real people: mutation and recombination at the rates that the simulated
history was estimated for, the uneven recombination of real stretches of the genome, and 1.3 times the mutations on top. LD then stays a little
lower from 20 kb on (r2 .100 against .114 at 50 to 100 kb, standard errors .008 and .007).

| Mean r2 | People | Simulator as it is | Both rates times 1.88 | and real maps | and 1.3 times the mutations | Only 2.4 times the mutations |
|---|---|---|---|---|---|---|
| 0 to 5 kb | .418 | .459 | .426 | .423 | .423 | .458 |
| 20 to 50 kb | .190 | .209 | .146 | .178 | .177 | .209 |
| 50 to 100 kb | .114 | .109 | .063 | .100 | .100 | .109 |
| 100 to 200 kb | .062 | .043 | .020 | .051 | .051 | .043 |
| 200 to 500 kb | .023 | .009 | .003 | .022 | .022 | .009 |
| Common variants per megabase | 2,147 | 875 | 1,642 | 1,652 | 2,148 | 2,096 |

The 1.3 and the 2.4 were chosen to meet the number of variants, so that row tests nothing in the last two columns. More mutations leave LD as it is.

**Rarer variants.** In 525 unrelated Europeans, counting variants with 5 or more copies of the rarer allele, the version with all three changes has
the number of people from 1 to 5% too, which nothing was chosen for. Below 1% it has 1.4 times as many.

| Variants per megabase | People | Simulator as it is | With all three changes |
|---|---|---|---|
| 5 copies to 1% | 700 | 396 | 980 |
| 1% to 5% | 1,008 | 433 | 1,014 |
| 5% and more | 2,112 | 881 | 2,138 |

The people come from five groups and the simulated ones from one. That should give people more rare variants, not fewer.

**Compared.** 122 unrelated people of the group CEU in the public 1000 Genomes panel, in 114 random windows of 2 Mb over all autosomes, and as many
simulated people in as many windows. r2 is that of the allele counts of two variants, each with a frequency of 5% or more, less what chance adds.

**Why.** The history of Gutenkunst et al. (2009) was estimated with 2.35e-8 mutations a base and generation, and the simulator uses 1.25e-8 with it.
Its numbers of people and generations are then too small by 1.88, and with today's rates there are too few variants and too few crossovers. The missing
crossovers happen to make up for something else that is missing: in people, recombination differs much between stretches of the genome, and the
stretches with little of it carry most of the LD over long distances.

**What it doesn't show.**
- LD in other groups than CEU, and that of variants rarer than 5%.
- Why people have 1.3 times as many common variants as the matching rates give.
- Whether the simulator has too many variants below 1% or the panel lacks some.
- What the difference does to a fit's time or accuracy.
- The cohorts of `benchmarks/prior_study` aren't in question: they are mosaics of real haplotypes. In one check of two windows with 150 people,
  their r2 agreed with that of the people they were made from.

**Files.** `ld.tsv` has the mean and the standard error over windows for each source and distance, `rare.tsv` the same for the counts (57 windows,
the same command with `--rare`).

**Again,** with the panel of every autosome from the folder that `benchmarks/fetch.py` names, its index files, and Beagle's zip file of maps;
2 minutes on 8 cores with less than 24 GB:

```
uv run --with msprime --with cyvcf2 python -m benchmarks.ld_reach --panels PANELS --people PED --maps MAPS --out ld.tsv --windows 120 --workers 8
```
