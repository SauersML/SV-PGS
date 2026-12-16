# Does a card solve many small matrices at once faster than processors?

*Nothing has been measured yet. This page was written before the first result.*

**Question.** If each LD block of p records is kept as r directions instead of its full p x p correlations, a solve becomes one independent r x r
matrix for each block. Is one card enough faster at making, factoring and solving hundreds of them to be worth its own code?

**Answer.** Not known yet.

**Compared.** 100 to 2,000 matrices of size 200 to 2,000 with made-up numbers, in float64 and float32, each block with four records for each direction.
One card, by CUDA's batched routines and by one matrix after the other, against processors with one block to a worker and one processor left free. The
steps are timed one by one: `form` (every matrix from its directions and weights), `factor`, and `solve` for 3 and for 100 columns. Every size runs three
times after a first round that isn't counted, and the sides take turns.

## How it will be judged

The card is used only if it is at least three times faster than the processors over all steps together, at size 1,000 in float64. Below that the code
stays simpler without it.

## What was expected

- `form` takes most of the time everywhere: with four records for each direction it is about twelve times the arithmetic of `factor`.
- By the makers' peak rates in float64, a V100 (7 TFLOP/s) should be 5 to 8 times faster than 15 processors of an EPYC 7763 and about twice as fast as 63.
- At size 200 the card should lose much of that lead to the start of each call.
- A card made for graphics, such as an A40, does float64 at a small fraction of its float32 rate and should lose to the processors there.

## What this can't show

- Whether the directions are few enough, or what leaving the others out costs in accuracy.
- The time to bring the directions to the card, or what happens where they don't fit in its memory.

## Making it again

    uv run --extra gpu python -m benchmarks.batched_factors > times.tsv

Without a card it measures the processors alone. The times' rows belong in `times.tsv`, and `uv run python -m benchmarks.summarize` makes `summary.tsv`.
It needs 16 GB of memory, and 12 GB on the card.
