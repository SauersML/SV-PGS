# How many independent pieces does the genome have?

**Answer.** It depends on which records are in it. Europeans have 63,000 with the records from 5 % on, 102,000 from 1 % on and 138,000 with everything seen at least five times; Africans have about twice as many each time. The standard error is about 7 % of each number.

## The question

Neighbouring records say much the same, so a genome with 10 million of them holds far fewer independent ones. For a trait with very many causal records that number decides how well a score can
do: what counts is people times heritability for each piece. It also says how much a fit can know about its own prior. We had assumed 60,000 for every kind of data. That is right for Europeans
and frequent records only.

## What came out

Pieces in the 22 autosomes, with standard errors:

| People | Number | Records from 5 % | Records from 1 % | Seen at least 5 times |
|---|---|---|---|---|
| Europeans | 525 | 62,900 (4,600) | 101,700 (7,300) | 137,900 (9,700) |
| Africans | 686 | 137,900 (10,000) | 245,300 (18,000) | 356,700 (26,000) |
| All ancestries together | 2,590 | 102,700 (8,000) | 207,800 (15,000) | 643,600 (42,000) |

- **Rare records add pieces, but far fewer than records.** Each is linked with few others.
- **The last column can't be compared between rows.** Seen five times means .5 % of the Europeans, .4 % of the Africans and .1 % of everybody.

## What was measured

Phased genotypes of the 1000 Genomes high-coverage panel, people without a parent in it. 40 windows of 5 Mb were drawn at random over the autosomes, 7 % of them in all. Ten principal components,
from the records from 5 % on in the same windows, were taken out of every record. With P records in the genome and r the correlation of two of them,

    pieces = P^2 / (sum of r^2 over all pairs, each record with itself included),

where only pairs inside a window are counted and what chance adds to r^2 with so few people is subtracted. If the records came in blocks of equal size, identical inside and unrelated between,
this would be the number of blocks. The standard errors come from leaving out one window at a time.

## What this can't show

- Pairs further apart than their window, so the numbers are somewhat too high.
- How another draw of people comes out. The standard errors don't include that.
- Imputed records. They carry less information than genotypes that were read, and errors that neighbours can share.
- Ten components don't take out all the ancestry in the last row.

## The command

The program is at `eb94b166`, which isn't in main: `git fetch origin tag experiment/independent_pieces/eb94b166`.

    uv run --with cyvcf2 python -m benchmarks.independent_pieces --panels PANELS --people PED --out OUT.tsv --windows 40 --workers 4

`PANELS` holds the panel's file and index for each chromosome, named like those of chromosome 22 in `fetch.FILES`, and `PED` is its pedigree, also from there. It took about 15 minutes on 4 cores
with less than 32 GB. `OUT.tsv` also says how sharply a fit knows the variance of a trait's effects, for four sizes; nothing uses that yet.
