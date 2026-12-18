# How much do many traits save by sharing a product with all genotypes?

<!-- version -->
*Made with 5961fcb5 (2026-12-16). Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*The question, the rule and the expectation were written before the first number was in.*

**Question.** A fit reads all genotypes for every product `X v` and `X'u`. Traits fitted side by side can ask for their products at the same time, so
that one pass carries the columns of all of them. How much less does a column cost then, on processors alone?

**Answer.** A column costs less than half as much when 32 traits share a product (800 columns) as when one trait asks alone (25 columns): .41 for `X v` and .47 for `X'u`.
Most of that is there from about 130 columns on. Far wider products (3,200 columns) cost 2 to 3 times as much a column again on one processor, an EPYC 7702, and no more on another, an EPYC 7763. The genotypes are made up.

**Compared.** 1 to 3,200 columns in one product with 8,192 made-up records of 100,000 people as signed codes, to float64's rounding. The two
products are timed one by one. Every width runs three times after a first round that isn't counted, and the widths take turns, one round upwards and
the next one downwards. One processor is left free.

Nanoseconds for a thousand genotypes and one column, median of three runs, 15 threads of an EPYC 7702:

| Columns | `X v` | `X'u` |
|---|---|---|
| 1 | 17.7 | 19.3 |
| 2 | 11.6 | 9.5 |
| 5 | 29.0 | 20.7 |
| 10 | 15.8 | 11.9 |
| 25 | 8.4 | 6.6 |
| 36 | 6.3 | 5.2 |
| 64 | 4.7 | 4.1 |
| 132 | 3.9 | 3.8 |
| 264 | 3.5 | 3.6 |
| 800 | 3.4 | 3.1 |
| 3,200 | 9.7 | 5.7 |

The wide ones again on an EPYC 7763, also with 15 threads:

| Columns | `X v` | `X'u` |
|---|---|---|
| 264 | 4.3 | 5.0 |
| 800 | 4.2 | 3.3 |
| 1,200 | 3.7 | 4.2 |
| 1,600 | 4.1 | 3.9 |
| 2,400 | 4.4 | 5.0 |
| 3,200 | 3.7 | 3.7 |

Single runs there differ by up to 1.7 times at one width, so only a large difference would show. A third run, on another EPYC 7763, took 800 and 3,200 columns with the threads pinned and
free: 3.7 and 3.2 for `X v`, 3.5 and 3.1 for `X'u` pinned, and within .15 of that free. So pinning isn't what made 3,200 columns dear on the EPYC 7702. Whether its processor is, one run can't tell.

`times.tsv` has every run.

## How it is judged

A yes/no trait's curvature asks for about 25 columns at a time. Sharing is worth it on processors if a column costs at most half as much among 800
(32 traits) as among 25.

## What was expected

From the log of one fit (30,000 people x 100,000 records, 16 processors), in nanoseconds for a thousand genotypes and one column: 26 with 5 columns, 4 with
36 and 2.6 with 134. The last one includes reading the codes. So:

- 25 columns should cost 5 to 6 each and 800 a little over 2, which makes sharing 2 to 2.5 times cheaper.
- Beyond about 134 columns little more is gained: the arithmetic is the limit then, not the reading.
- One column alone should cost at least 20 times as much as one of 800.

**What came out differently:**
- Both widths cost more than expected, 6.6 to 8.4 with 25 columns and 3.1 to 3.4 with 800. The gain from sharing is as expected, 2.1 to 2.5 times.
- One column alone costs only 5 to 6 times as much as one of 800, not 20 times.
- Five columns take five to six times as long as two, and nearly as long as ten. So five is a bad size.
- 3,200 columns in one product cost two to three times as much a column as 800 on the EPYC 7702, but no more on two EPYC 7763. So wide requests stay whole.

## What this can't show

- What a whole fit gains. Only the products get cheaper, and only where the traits ask at the same time.
- Anything about a card, where the arithmetic is cheap and reading the codes costs relatively more.

## Making it again

    git fetch origin tag experiment/read_widths/5961fcb5 && git checkout experiment/read_widths/5961fcb5
    export NUMBA_NUM_THREADS=15 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES=threads
    uv run python -m benchmarks.read_widths 100000 8192 > times.tsv

It takes 4 minutes on 16 cores. The commit and the processor in `times.tsv` were added afterwards.
