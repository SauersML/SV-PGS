# Does LD in simulated people reach as far as in real ones?

**Answer.** In our simulator, `benchmarks/simulate.py`, about as far up to 100 kb and less far beyond, with 41% of the common variants per
megabase that people have. Two changes together bring LD close to that of real people at every distance up to 500 kb, though a little lower from
20 kb on (r2 .100 against .114 at 50 to 100 kb, standard errors .008 and .007): mutation and recombination at the rates that the simulated
history was estimated for, and the uneven recombination of real stretches of the genome. The first change alone makes LD beyond 20 kb too short.

**Compared.** 122 unrelated people of the group CEU in the public 1000 Genomes panel, in 114 random windows of 2 Mb over all autosomes, and as many
simulated people in as many windows. r2 is that of the allele counts of two variants, each with a frequency of 5% or more, less what chance adds.

**Why.** The history of Gutenkunst et al. (2009) was estimated with 2.35e-8 mutations a base and generation, and the simulator uses 1.25e-8 with it.
Its numbers of people and generations are then too small by 1.88, and with today's rates there are too few variants and too few crossovers. The missing
crossovers happen to make up for something else that is missing: in people, recombination differs much between stretches of the genome, and the
stretches with little of it carry most of the LD over long distances.

**What it doesn't show.**
- Other groups than CEU, and variants rarer than 5%.
- Why 23% of the common variants are still missing with both changes.
- What the difference does to a fit's time or accuracy.
- The cohorts of `benchmarks/prior_study` aren't in question: they are mosaics of real haplotypes. In one check of two windows with 150 people,
  their r2 agreed with that of the people they were made from.

**Files.** `ld.tsv` has the mean and the standard error over windows for each source and distance.

**Again,** with the panel of every autosome from the folder that `benchmarks/fetch.py` names, its index files, and Beagle's zip file of maps;
2 minutes on 8 cores with less than 24 GB:

```
uv run --with msprime --with cyvcf2 python -m benchmarks.ld_reach --panels PANELS --people PED --maps MAPS --out ld.tsv --windows 120 --workers 8
```
