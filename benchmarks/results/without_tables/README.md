# Does a fit need tables of the correlation between records?

*The fits are handed in. Everything on this page was written before any of them was read.*

**Question.** Before a quantitative trait is fitted, the package computes the correlations between neighbouring records and stores them. A band cut from
these tables is one of two ways to update the effects; the other goes through the genotypes, and the fit takes the one it times as faster. Yes/no traits
have only the second way. Can the tables and the band go for all traits?

**Seen before.** One quantitative trait, one fit per size, 12,000 people in training, 32 processors, commit `7bf541ab`. All four fits took the way through
the genotypes, where one pass is 36 to 125 times as fast as over the band. So the tables were made, timed once and left:

| Records | Whole fit | Making the tables | Peak memory |
|---|---|---|---|
| 20,000 | 247 s | 18 s | 12.5 GB |
| 78,984 | 858 s | 346 s | 111 GB |
| 100,000 | over its limit of 2,400 s | 420 s | 129 GB |
| 400,000 | 4,395 s | 2,366 s | 178 GB |

**Compared.** `b28a991e`, with the tables for quantitative traits, and `a7bd5467`, which gives every trait the statistics made from products of the genotypes
(`product_statistics`) and has no band. The same simulated people and trait (sparse, heritability 0.05, seed 0), 12,000 people in training and 20,000, 78,984
and 400,000 records, on the same 32 processors one after the other: with, without, without, with at the two smaller sizes, once each at 400,000. 30,000 and
100,000 people are compared separately; there the band may be the faster way for some traits.

The two versions first named here, `63e4bf27` and `4f1055a8`, were replaced before any of their fits ran. They came from a main in which a quantitative trait's fit could stay
at its first stage, one variance for all records, with nothing else tried. Such fits compare nothing. The new pair is the same two versions on a main where that is
repaired (`ab7ae9c6`), and every fit reports whether its first step was refused and how many parts of the prior were never tried.

**Answer.** Not known yet.

## How it will be judged

The tables and the band go if all of these hold:

1. r2 is not lower by more than .001 on average, and at no size by more than .002.
2. The scores of the two versions are correlated above .999, and the slope differs by at most .01.
3. The fit without tables is faster at every size, 30,000 and 100,000 people included.

If 1 or 2 fails, the reason is looked for first in the one input that is estimated and not exact without the tables: the sums of squares that the start of the search
is computed from. If only 3 fails at some size, the tables aren't kept for that size alone before the reason is known.

## What was expected

r2 and the scores are the same, since both versions run the same updates from starts that differ by a few percent. About 480 s at 78,984 records and 2,050 s at
400,000, which is today's time less the tables', and a peak under 40 GB at 400,000.

**Corrected before any fit was read: the two starts can differ by much more than a few percent.** The start's heritability comes from the sum of the squared correlations of
each record with all others. The tables hold neighbours only. For p records, n unrelated people and a mean LD score l of the neighbours, chance adds about p / n to
each record's score from far away, and the formula subtracts exactly that part. With the tables it is subtracted although it was never added, so the estimate is too
high by the factor 1 / (1 - p / (n l)), and it falls back to one half once p > n l. The products estimate the whole sum. In these fits p / n is 1.6 at 20,000
records, 6 at 78,984 and 30 at 400,000, so there the start from the tables is the wrong one of the two.

What this changes in the reading:

- If the fits differ at 400,000 records, the start is the first suspect, and the version without tables has the better one.
- Seconds at 400,000 then compare two searches from different places, not only the time for the tables. The parts of each fit are reported separately.
- Three traits at 20,000 records are fitted six times each to see how far the start alone moves a fit: with the tables as they are, with their sums times 1.01 and .9, and
  without tables from three seeds.

A second difference: without tables, exact copies of a record are only looked for within 8,192 neighbours, with them within up to 79,104. The number of different records in each
fit is reported.

## What this can't show

- More than one trait and one draw of effects at these sizes, so r2 can only show a large fault here.
- Anything about traits with much stronger correlation between records, or heritability far above 0.05.
