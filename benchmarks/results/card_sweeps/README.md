# How long does one sweep over a million records take on a card?

**Question.** How long does an H100 take for one sweep of many yes/no traits over 100,000 people and a million records, and which of two ways to form
the products of genotypes is faster?

**Answer.** On an H100 with 100,000 simulated people 0.62 s for one yes/no trait and 0.83 s for 100 together, or 0.008 s a trait. These are sweeps, not fits. The faster way decodes the genotypes and multiplies them as
matrices ("tile"). Products straight from the packed genotypes ("direct") lose at every number of traits that was tried.

| traits together | tile, s | direct, s |
|---:|---:|---:|
| 1 | 0.62 | 0.80 |
| 4 | 0.64 | 1.32 |
| 8 | 0.65 | 2.85 |
| 15 | 0.66 | 4.12 |
| 24 | 0.69 | 6.50 |
| 100 | 0.83 | not run |

Each number is the last of four sweeps (100 traits: of six) in one run. A sweep's first repeats take up to half longer: `sweeps.tsv` has every one, with
the objective it reached. Both ways reach the same objective to 4 parts in a billion.

**Where the time goes** (`parts.tsv`; the card is waited for after every kernel there, so the parts add up to about 0.15 s more than a sweep):

| part of a sweep, s | 1 trait | 100 traits |
|---|---:|---:|
| the effects' steps within a piece of 1,024 records | 0.20 | 0.22 |
| decoding the genotypes | 0.15 | 0.15 |
| products with the genotypes, both directions | 0.20 | 0.22 |
| moving each trait's predictor | 0.03 | 0.09 |
| shorter steps, where a trait's own correlations differ from the shared table | 0.04 | 0.06 |
| everything else | 0.15 | 0.25 |

So a sweep of one trait does nearly all the work of a sweep of 100, and a card pays off only with many traits in each pass.

**Pieces that step together.** Four pieces far apart on the genome take their steps at the same time. With 100 traits, the fourth sweep took 1.80 s with one
piece at a time, 0.85 s with four and 0.76 s with eight. The objective after four sweeps was behind that of one piece at a time by 0.6% of what the fourth
sweep gained with four pieces, and by 1.5% with eight.

**Memory.** The genotypes, their correlation tables and the traits took 33 GB of the card with one trait and 38 GB with 100.

**Bars, written down before the run, for an A100:** 1.2 s for a sweep of one trait by the tile, 2.0 s for 100 traits, and 0.35 s for one trait by direct products.
The first two were reached, but on the faster H100, so they are open for an A100. The third was missed by more than a factor of two.

**What this doesn't say.** These are sweeps, not fits: the search for the prior and its curvature come on top. The genotypes are simulated: runs of
50 records are nearly copies of each other, and the million records repeat 32,768 different ones, each in memory of its own. Neighbouring pieces are hardly
correlated, unlike in people, so progress a sweep will differ with real genotypes; the seconds hang on it only through the shorter steps. Every setting ran once.

**Repeat it** at commit 7c049120 with a card of at least 40 GB:

```
uv run --extra gpu python -m benchmarks.card_sweeps --traits 100 15 1 --beside 4
uv run --extra gpu python -m benchmarks.card_sweeps --traits 100 1 --beside 1 8 --sweeps 4
uv run --extra gpu python -m benchmarks.card_sweeps --traits 1 4 8 15 24 --directly 0 100 --sweeps 4
```

The first two are run 1 in the tables, the third is run 2. Measured on 17 December 2026 with an H100 (96 GB) and 6 cores of an EPYC 9534.
