# Does a card solve many small matrices at once faster than processors?

*Only the processors have been measured so far. Everything but the marked paragraph below was written before that.*

**Question.** If each LD block of p records is kept as r directions instead of its full p x p correlations, a solve becomes one independent r x r
matrix for each block. Is one card enough faster at making, factoring and solving hundreds of them to be worth its own code?

**Answer.** Not known yet.

**Compared.** 100 to 2,000 matrices of size 200 to 2,000 with made-up numbers, in float64 and float32, each block with four records for each direction.
One card, by CUDA's batched routines and by one matrix after the other, against processors with one block to a worker and one processor left free. The
steps are timed one by one: `form` (every matrix from its directions and weights), `factor`, and `solve` for 3 and for 100 columns. Every size runs three
times after a first round that isn't counted, and the sides take turns.

## How it is judged

*Changed on 16 December 2026 at 19:31, with the processors' times known and no card's.* Until then a card was to be used only if it was three times faster over
all steps together, at size 1,000 in float64: first than any processors, from 19:19 than 16 cores, and from 19:25 than the 36 cores that cost as much as a machine
with a V100. Now the rest of a fit with many diseases is to run on the card, with one such matrix for each disease. The choice is then between the card and
the 6 cores beside it, so the card is used at every size where it is faster than those.

The 36 cores stay in the table, because they say what the card's machine is worth. For 500 matrices of size 1,000 the steps took 3.24 s on 15 processors of an
EPYC 9534 and 1.27 s on 63 (sums of the steps' medians over three rounds). On an EPYC 7763 they took 4.61 s on 15 processors and 3.74 s on 36, so more
than twice the cores brought a quarter more speed there. At its peak rate a V100 takes 0.61 s for the same arithmetic, 0.57 s of it for
forming the matrices.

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
