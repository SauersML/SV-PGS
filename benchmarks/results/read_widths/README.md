# How much do many traits save by sharing a product with all genotypes?

*Everything but the answer was written before the first number was in.*

**Question.** A fit reads all genotypes for every product `X v` and `X'u`. Traits fitted side by side can ask for their products at the same time, so
that one pass carries the columns of all of them. How much less does a column cost then, on processors alone?

**Answer.** Not known yet.

**Compared.** 1 to 3,200 columns in one product with 8,192 made-up records of 100,000 people as signed codes, to float64's rounding. The two
products are timed one by one. Every width runs three times after a first round that isn't counted, and the widths take turns, one round upwards and
the next one downwards. One processor is left free.

## How it is judged

A yes/no trait's curvature asks for about 25 columns at a time. Sharing is worth it on processors if a column costs at most half as much among 800
(32 traits) as among 25.

## What was expected

From the log of one fit (30,000 people x 100,000 records, 16 processors), in nanoseconds for a thousand genotypes and one column: 26 with 5 columns, 4 with
36 and 2.6 with 134. The last one includes reading the codes. So:

- 25 columns should cost 5 to 6 each and 800 a little over 2, which makes sharing 2 to 2.5 times cheaper.
- Beyond about 134 columns little more is gained: the arithmetic is the limit then, not the reading.
- One column alone should cost at least 20 times as much as one of 800.

## What this can't show

- What a whole fit gains. Only the products get cheaper, and only where the traits ask at the same time.
- Anything about a card, where the arithmetic is cheap and reading the codes costs relatively more.

## Making it again

    uv run python -m benchmarks.read_widths 100000 8192 > times.tsv

It needs 12 GB of memory.
