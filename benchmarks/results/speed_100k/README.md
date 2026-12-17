# How long does a whole fit of 100,000 people take, and where does the time go?

**Answer.** With 30,000 people and 100,000 records a whole fit converges in 15 minutes on 16 cores (f614e62c), and in 28 on an older
processor (8d4c36ac, with the same r2). With 100,000 people none has converged yet: the
one that came furthest had finished the first of three searches when it was stopped after 79 minutes, and it lacked the changes named below.

Of those 15 minutes, 8 are the rounds of the three searches (44% of them the curvature of the evidence, 21% the effects' means, 35% the prior's own work and the
rest), 2 are reading the data, and 5 are what follows, nearly all of it the search for other modes. With 4 orders in place of 64 that last part is short and the
fit takes 13 minutes, but it is a worse fit: its scores differ from the full one's by .16 of their standard deviation, and r2 with the genetic part is .242, not .259.

**The seconds of the other rows of `100k` don't hold for main.** They are older than one or more of three changes: the sweep over the genotypes that reads the
int8 codes on every core (a3e7abe5), the threaded solve with the band's factor (0c052506) and the processor that a fit leaves free (ff9871f4). Only 8d4c36ac and f614e62c have all.

**Goal.** A whole fit of one quantitative trait of 100,000 people that converges in 10 minutes on 16 cores, then in 3.

**Compared.** Fits at different commits over one simulated cohort, `100k`: 100,000 records on 35 Mb, 1,000 of them causal, one draw. Its heritability is .05, but the covariates take
out the differences between the ancestries, and .016 is left beyond them: a perfect score would have r2 .020 with the trait. Some fits take only its first 30,000 people. `2k` is a small cohort like it, to try the command. Five rows are about memory alone, from the cohort `wide` of the prior study: their prior was given, so they had nothing to search.

**How to read it.** The fits stopped after different numbers of rounds, so their totals can't be compared. In five rounds main (0693bad7) took 1,497 seconds and
another outer loop (5b0175a8) 1,633; main's 6,011 seconds are 16 rounds. Two loops needn't be equally far after five rounds either.
`seconds_rounds` leaves out reading the data (`seconds_stage0`) and whatever came after the last finished round (`seconds_after`).
`converged` is about the whole fit: a fit that was stopped has "no", also where its searches had converged.
In c6063aeb all three searches converged too, but it had made only 25 of up to 65 solves of the search for other modes when it was stopped after 65 minutes of them.

## What this doesn't show

- What a converged fit costs at 100,000 people.
- Small differences. Nearly every row is one fit, the processors differ, and other programs ran on the same machines: the factor of one LD matrix took
  between 7 and 39 seconds within single fits.
- Diseases, several traits in one fit, other draws, or longer LD.
- How good the scores are: only the three fits that converged at 30,000 people were scored, on 10,000 others, and one trait decides nothing.

## Make a row again

```
uv run --with msprime==1.4.5 python -m benchmarks.speed fit 2k WORK
uv run --with msprime==1.4.5 python -m benchmarks.speed fit 100k WORK --people 30000 --commit COMMIT --minutes 105
uv run --with msprime==1.4.5 python -m benchmarks.speed fit 100k WORK --people 30000 --traits 8 --cases 0.01 --orders 4
uv run python -m benchmarks.summarize
```

The first is the small version: one to two minutes on 8 to 16 cores. It converged up to 84a23460. At e76de5bb its scores are better, but it isn't certified: the evidence
has no value yet for a prior that has narrowed to one variance. The second makes a row of the table; without `--people` it takes all
100,000. It needs Linux and 16 cores. With LD blocks of this width the fits took up to 41 GB of memory, and simulating the cohort takes 8 to 10 minutes, 39 GB of memory and 11 GB of disk. Both
check the cohort's checksum before they fit. The third fits eight diseases together, each with causal records of its own and 1% cases; without `--cases` the
traits are quantitative. `--orders 4` cuts the search for other modes from 64 orders to 4. The last makes `summary.tsv`.

A commit that isn't in main has a tag: `git fetch origin tag experiment/speed_100k/COMMIT`. Rows whose note names `--blas-threads` were started with that
option by their commit's own `benchmarks/scale_fit.py`; `speed.py` runs them with the factor on one thread. The rows of `wide` come from
`benchmarks/prior_study`.
