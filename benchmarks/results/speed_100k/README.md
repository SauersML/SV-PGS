# How long does a whole fit of 100,000 people take, and where does the time go?

**Answer.** Not there yet: no fit at 100,000 people and 100,000 records has converged, and the longest on 16 cores were stopped after 79 to 102 minutes of rounds, still
in the first of three searches. With 30,000 people one fit had all three converge after 35 minutes of rounds, but its limit ended it more than an hour later in the
search for other modes that follows. In the two newest fits at 100,000 people 65% of the rounds' time goes to the curvature of the evidence.

**Goal.** A whole fit of one quantitative trait that converges in under 30 minutes on 16 cores, then in under 10.

**Compared.** Fits at different commits over one simulated cohort, `100k`: 100,000 records on 35 Mb, 1,000 of them causal, heritability .05, one draw. Some
take only its first 30,000 people. `2k` is a small cohort like it, to try the command. Five rows are about memory alone, from the cohort `wide` of the prior study: their prior was given, so they had nothing to search.

**How to read it.** The fits stopped after different numbers of rounds, so their totals can't be compared. In five rounds main (0693bad7) took 1,497 seconds and
another outer loop (5b0175a8) 1,633; main's 6,011 seconds are 16 rounds. Two loops needn't be equally far after five rounds either.
`seconds_rounds` leaves out reading the data (`seconds_stage0`) and whatever came after the last finished round (`seconds_after`).
`converged` is about the whole fit: a fit that was stopped has "no", also where its searches had converged.
The one fit whose three searches converged had made 25 of up to 65 solves of the search for other modes in 65 minutes when it was stopped.

## What this doesn't show

- What a converged fit costs at 100,000 people.
- Small differences. Nearly every row is one fit, the processors differ, and other programs ran on the same machines: the factor of one LD matrix took
  between 7 and 39 seconds within single fits.
- Yes/no traits, other draws, or longer LD.

## Make a row again

```
uv run --with msprime==1.4.5 python -m benchmarks.speed fit 2k WORK
uv run --with msprime==1.4.5 python -m benchmarks.speed fit 100k WORK --people 30000 --commit COMMIT --minutes 105
uv run python -m benchmarks.summarize
```

The first is the small version: about two minutes on 8 cores, and it converges. The second makes a row of the table; without `--people` it takes all
100,000. It needs Linux and 16 cores. With LD blocks of this width the fits took up to 41 GB of memory, and simulating the cohort takes 8 to 10 minutes, 39 GB of memory and 11 GB of disk. Both
check the cohort's checksum before they fit. The third makes `summary.tsv`.

A commit that isn't in main has a tag: `git fetch origin tag experiment/speed_100k/COMMIT`. Rows whose note names `--blas-threads` were started with that
option by their commit's own `benchmarks/scale_fit.py`; `speed.py` runs them with the factor on one thread. The rows of `wide` come from
`benchmarks/prior_study`.
