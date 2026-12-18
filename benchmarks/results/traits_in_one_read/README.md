# What does it save to fit several traits in the same reads of the genotypes?

<!-- version -->
*Made with c0a5a5bd (2026-12-18), the newest of 3 versions here.*
<!-- /version -->

**Answer.** With 100,000 people and 100,000 records, drawing the chains of 5 or 8 measured traits together takes .80 and .87 of the time of the same fits side by side with chains of their own, with 32 traits .94, and with 2 nothing that
could be told from chance (73a17071, one or two runs each). The learning of the effects' law gains at every number of traits, the sampling after it hardly or not at all. Every trait has the same result to the last bit either way.
With a million records a whole fit of 15 measured traits takes 940 s, 63 s a trait, and a lone one 159 s (c0a5a5bd, 16 processors, one run each).

**What was compared.** `apart`: the traits share every read of the genotypes, and each one's chains go through a piece of 1,024 records by themselves. `joined`: the chains of all traits go through it as one set of at most 256, as the
package has done since 6823e8f6. All traits have the same values here and random numbers of their own. 16 processors of an EPYC 7763, other programs beside.

| Traits | Apart, seconds a trait | Joined, seconds a trait | Joined / apart | Learning | Sampling |
|---|---|---|---|---|---|
| 1 | | 96.0 (also compiles), 88.9 | | | |
| 2 | 84.9, 79.6 | 72.2, 90.7 | .99 | .80 | 1.10 |
| 5 | 79.5, 78.6 | 63.0, 63.8 | .80 | .67 | .87 |
| 8 | 77.7, 84.1 | 61.4, 78.7 | .87 | .57 | 1.03 |
| 32 | 72.9 | 68.3 | .94 | .64 | 1.10 |

**Set beforehand:** joining stays if each trait keeps its bits and if 8 and 32 traits take less than .9 of the time apart. The bits are the same and 8 traits meet the bar. **32 traits miss it.** Joining stayed all the same, because it saves
13 to 20% at 5 to 8 traits. Sets of at most 64 chains were to become the limit if they were faster at 8 traits both times. They were once (62.0 against 78.7 seconds) and once not (69.3 against 61.4), so it stays at 256.

**Why the sampling gains so little** is only partly clear. Counted from the code, not measured:

- The traits share the genotypes and the tables of correlations. The genotypes are 9% of the bytes that one trait's 32 chains move in a read of the sampler, and about 1% with 8 traits. The rest are three columns by person for every chain.
- A thread draws whole chains, and a fit has 15 of them on 16 processors. The learner has 8 chains for a trait, so a trait alone keeps 8 threads busy while it draws, and joining fills the others.
- The sampler's 32 chains of one trait go in three turns, which is 71% of the threads' time, and 256 together are 95%. So the draws should gain about a quarter there too, yet the sampling as a whole gets no faster. Something in a wide
  set costs as much as that saves. What it is isn't known.

**Before the package could do it,** a stand-in was timed at 5568d390 on an EPYC 9534. All chains together took .65 of the time apart at 8 traits (two runs) and .75 at 32 (one run). That was a larger gain than the package's own step shows, on
another type of processor and without the limit of 256, so the two can't be told apart here.

## Whole fits with a million records

Measured with c0a5a5bd: 100,000 made-up people with 999,986 records, measured traits, 16 processors of an EPYC 7702 that others used too (load 30 to 54), one run each. The seconds are those of the learning and of the reads after it. Opening the genotypes isn't in them.

| traits | seconds | seconds a trait | core-hours a trait | peak memory, GB |
|---:|---:|---:|---:|---:|
| 1 | 159 | 159 | .71 | 10.1 |
| 4 | 323 | 81 | .36 | 12.4 |
| 15 | 940 | 63 | .28 | 19.8 |

A trait among 15 takes .39 of the time of a lone one. The first trait learned the same law to the last bit alone, among 4 and among 15. The core-hours count all 16 processors, though on average only 8.9, 9.5 and 12.3 of them were busy during the reads.

## What this doesn't show

- **Whole fits, `apart` against `joined`.** Timed for that comparison are 17 rounds of the learner and 2 reads of the sampler, scaled to the 65 rounds and 10 reads of a fit whose law settles at once. Reading the genotypes and preparing them aren't in it.
- The time and the memory of several traits with 5 to 10 million records, which is what a real study has. The largest fits here have one million.
- Traits with missing people, traits whose laws settle at different times, and yes/no traits.
- Small differences. Two joined runs, one with 2 and one with 8 traits, spent 9 and 19 seconds more than their twins outside the reads. Nobody knows why, and the scaling counts them five times.

## Make it again

The scripts have tags: `git fetch origin tag experiment/traits_in_one_read/6eeda0b6` for 73a17071 and `experiment/traits_in_one_read/2323e321` for 5568d390. The cohort is
the large one of [`learn_on_genotypes`](../learn_on_genotypes/README.md), 100,000 people with 100,000 records, and STORE its store. In that checkout,

    uv run python -m benchmarks.averages.traits_beside COHORT STORE measured_0 apart.8 set.8 set.8 apart.8

A word is a way and a number of traits. It takes up to 3 minutes for 8 traits and 10 for 32, on 16 cores, with up to 17 GB of memory.

`seconds` in `fits.tsv` is what was timed, `seconds_a_fit`, `learning_a_fit` and `sampling_a_fit` are scaled. `draws`, `residuals` and `products` are the seconds of all reads together. `repeated.tsv` has the second run of each.

The whole fits with a million records are made at c0a5a5bd with

    uv run python -m benchmarks.averages.learn_together WORK --traits 1 4 15

on the cohort of `benchmarks/panel_cohort.py` with its default sizes. WORK holds that cohort's `people.npz`, `records.npz` and `store`, a `traits.npz` with the first trait as `binary` and its genetic value as `genetic`, and a `many.npz` with the 15 traits as the columns of `labels` and their genetic values as those of `genetic`.
The first trait is the cohort's `quantitative`. Each further one has the same genetic value and the first one's remainder in a new order of the people. The script that wrote these two files isn't in the repository. The three fits take 24 minutes on 16 cores, with up to 20 GB of memory.
