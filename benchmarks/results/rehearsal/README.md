# What will a run over many people and many yes/no diseases give, and what can go wrong on the way?

<!-- version -->
*This page doesn't say with which version of the package its numbers were made.*
<!-- /version -->

**Answer.** The six steps before the fit run through, also with 100 diseases. A measured trait can hold them up for a long time. The fits have not
run yet: the page says what we expect of them, written before the first one.

**Question.** The biobank pipeline is meant for about 100,000 people with very many yes/no diseases. What accuracy should one expect for a disease with a given
number of cases, how much do structural variants add, how long does it take, and which steps fail or need a hand?

**Compared.** Simulated people go through the whole pipeline in its own file formats, from imputed genotypes, short-read SV calls and health records to held-out
scores. The people are mosaics of public 1000 Genomes haplotypes of chromosomes 21 and 22, in a mix of ancestries, with relatives among them. The diseases are made up. Nothing of a real study is
read, and no row says anything about a disease that exists. The first run has a tenth of the size: 10,000 people, with 100 diseases.

**How a small run stands for the large one.** What a fit can learn about one variant depends on the number of people times the variant's share of the trait. A
tenth of the people on one chromosome learn as much per variant as all people do on the whole genome if the chromosome's heritability is (100,000 / 10,000) / 70
of the genome's, because chromosome 22 is about a seventieth of it. A disease with n cases here then stands for one with 10 n cases there. Two things don't
carry over: what so few cases do to a fit's stability, which is worse here, and time and memory, which grow with the records.

## The steps before the fit

Very small studies, to see whether the steps go through; they say nothing about time at full size. Seconds:

| People | Records | Diseases | Measured traits | Processors | samples | store | phenotypes | cohort | measurement | direct_sv |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5,000 | 20,000 | 15 | 0 | 8 | 2.5 | 47.2 | 21.3 | 0.6 | 0.4 | 19.6 |
| 1,500 | 4,000 | 6 | 4 | 16 | 1.7 | 30.6 | 504.6 | 0.2 | 0.3 | 13.2 |
| 1,500 | 4,000 | 100 | 0 | 4 | 1.1 | 29.3 | 35.4 | 1.4 | 0.3 | 15.8 |

- **Measured traits are slow, and how slow depends on the data.** The fit of LDL cholesterol for 1,250 people took 195 seconds in one study and was unfinished after
  40 minutes in another whose readings were drawn by the same recipe.
- **The phenotypes step finds the people it should.** With 15 diseases and 5,000 people, its cases and those of a separate reading of the raw tables are the same
  people. Not all of them have the disease in the made-up truth: two high readings make a case by the disease's own rule, and a healthy person near the
  threshold can have them.

## What we expect, written before the first fit

Accuracy, as the share of the best possible r2 (that of the true genetic risk) that the held-out scores reach:

| Cases of 10,000 | Stands for | Expected share, SV-PGS with SVs | Expected share, ridge |
| --- | --- | --- | --- |
| 20 to 60 | 200 to 600 | under .05, not distinguishable from 0 | the same |
| 100 to 350 | 1,000 to 3,500 | .05 to .2 | the same or a little more |
| 500 to 1,000 | 5,000 to 10,000 | .15 to .4 | .15 to .35 |
| 1,700 to 3,000 | 17,000 to 30,000 | .3 to .6 | .25 to .45 |

SVs add less than .02 of the best possible r2 in most diseases, and a clear amount only where SVs have larger effects and there are over 1,000 cases.

What we expect to fail or to need a hand:

1. **More diseases than definitions.** The pipeline takes only diseases that have a definition in the package. There are fewer than 100, so a hundredth disease needs code. *(Since then a disease can also be defined in the config.)*
2. **The rarest diseases.** 20 cases leave about 14 to train on and one or two in some folds. We expect empty cells in the tables, a calibration that has no solution, and
   perhaps a stop. One such disease must not end the run for the others.
3. **Time.** One fit of 10,000 people and 10,000 records took 200 to 6,000 seconds on 8 cores. Five folds and a final model, with and without SVs, for 10 diseases are
   120 models. We expect more than a day, and at 100 diseases and the whole genome far more than anybody will wait for on processors alone.
4. **Little sharing between diseases.** People with a single diagnosis are left out of that disease only, so no two diseases train on the same people. What fits of the
   same people share has to be made again for each.
5. **Memory has to be guessed.** `fit_memory_gb` is required, and nothing says what to put there.
6. **Fits that don't converge.** We expect at least a third of the models to be reported as uncertified, mostly the diseases with few cases.
7. **Direct SV calls.** The step stops when most of them contradict the imputed records of the same SVs. Short reads with ordinary errors might be enough for that.
8. **One missing entry stops everything.** One person without a predicted ancestry ends the first step.
9. **The likelihood.** The template fits diseases as if 0 and 1 were measurements (`gaussian_working`). We expect the same r2 as with `bernoulli` for common diseases, and
   a worse one below 1% cases.

**The rule.** A share outside its range is a finding, whichever side it is on. Every step that stops or needs a hand gets a row in `steps.tsv`, and is repaired or named here.
