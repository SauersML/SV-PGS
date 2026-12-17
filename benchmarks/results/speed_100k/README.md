# How long does a whole fit of 100,000 people take, and where does the time go?

**Answer.** It depends on the trait. With 30,000 people, 100,000 records and 16 cores, one simulated trait with 1,000 causal records took 15 minutes to converge
(f614e62c), and 28 on an older processor (8d4c36ac, with the same r2). Another draw of 1,000 causal records took 43 minutes on a third processor. With 10,000 causal records the fit
wasn't done after 55 minutes, and with 100 not after 52. A disease that 10% of the people have took 21 minutes; one that 1% have got no score at all (84a23460, and again at 5b690bb7).
With 100,000 people no fit has converged yet. One ran to its end in 3.8 hours on 16 cores (8d4c36ac), and it was two fits: the first lost the release of the only two annotations it tried,
ended uncertified and was refused; about 45 minutes of the time are a second fit from the start, solved from the genotypes. That one isn't certified either: it never tried the annotations, and its
search for other modes hadn't settled after 64 orders. Another was in its second search when it was stopped after 3.5 hours on 64 cores (61903549), and it lacked two of the changes
named below.

From e76de5bb on, a fit began with one variance for all effects, and only from 3881309b on does a quantitative trait get a second start. The two commits measured in between (67d3b701, 71a71c53)
end uncertified, and on the trait that took 15 minutes r2 with the genetic part is .215 instead of .259. Those rows say "no" under `converged`, and their time isn't that of a finished fit.

Of the 15 minutes, 8 are the rounds of the three searches (44% of them the curvature of the evidence, 21% the effects' means, 35% the prior's own work and the
rest), 2 are reading the data, and 5 are what follows, nearly all of it the search for other modes. With 4 orders in place of 64 that last part is short and the
fit takes 13 minutes, but it is a worse fit: its scores differ from the full one's by .16 of their standard deviation, and r2 with the genetic part is .242, not .259.

**The seconds of the other rows of `100k` don't hold for main.** They are older than one or more of three changes: the sweep over the genotypes that reads the
int8 codes on every core (a3e7abe5), the threaded solve with the band's factor (0c052506) and the processor that a fit leaves free (ff9871f4). Of the rows of `100k` and `linked`, those of f614e62c, 8d4c36ac, 84a23460, 5b690bb7, 67d3b701 and 71a71c53 have all.

**Goal.** A whole fit of one quantitative trait of 100,000 people that converges in 10 minutes on 16 cores, then in 3.

**Compared.** Fits at different commits over one simulated cohort, `100k`: 100,000 records on 35 Mb, 1,000 of them causal, one draw. Its heritability is .05, but the covariates take
out the differences between the ancestries, and .016 is left beyond them: a perfect score would have r2 .020 with the trait. Some fits take only its first 30,000 people. The other traits (`causal` other than 1,000, `cases`, or a note that says so) belong to the same people and
have the same heritability. `linked` is another cohort of 30,000 with a stretch of 6 Mb in strong long-range LD, as beside a centromere. `2k` is a small cohort like it, to try the command. Five rows are about memory alone, from the cohort `wide` of the prior study: their prior was given, so they had nothing to search.

**How to read it.** The fits stopped after different numbers of rounds, so their totals can't be compared. In five rounds main (0693bad7) took 1,497 seconds and
another outer loop (5b0175a8) 1,633; main's 6,011 seconds are 16 rounds. Two loops needn't be equally far after five rounds either.
`seconds_rounds` leaves out reading the data (`seconds_stage0`) and whatever came after the last finished round (`seconds_after`).
`converged` is about the whole fit: a fit that was stopped has "no", also where its searches had converged.
In c6063aeb all three searches converged too, but it had made only 25 of up to 65 solves of the search for other modes when it was stopped after 65 minutes of them.

## What this doesn't show

- What a converged fit costs at 100,000 people.
- Small differences. Nearly every row is one fit, the processors differ, and other programs ran on the same machines: the factor of one LD matrix took
  between 7 and 39 seconds within single fits.
- Several traits in one fit, or whether a trait that takes long does so in every draw: each kind of trait is one or two draws.
- How good the scores are. The finished fits were scored on 10,000 other people, but one trait of a kind decides nothing.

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
