# Can the genome be cut where LD ends?

**Answer.** In some places. Where a stretch has recombination hotspots, cuts at the best places leave under .1 % of the records with a near copy (correlation above .9) in another piece, once the pieces hold about 4,000 records. Another stretch of the same chromosome has no such places: there 14 % of the records keep one at that size, and 8 % at twice the size.

## The question

If the genome falls into pieces that have nothing to do with each other, each piece can be fitted, stored or weighed by itself. LD falls at recombination hotspots, so the cuts belong there. How
much is still linked across the best cuts, and does it matter where they are put?

## What came out

Share of the records that have a partner in another piece with a correlation above .5 / above .9, all ancestries together. "Records per piece" is the size of equal pieces; the best cuts may make
pieces of different sizes, as long as all the pieces together hold no more pairs of records than the equal ones.

| Stretch | Records per piece | Equal pieces | Best cuts, none wider | Best cuts |
|---|---|---|---|---|
| 1.2 Mb, 3.1 cM | 2,048 | .441 / .110 | .349 / .063 | .166 / .006 |
| | 4,096 | .184 / .049 | .089 / .002 | .032 / .0002 |
| | 8,192 | .084 / .011 | .021 / .0003 | the same |
| 1.3 Mb, 5.3 cM | 2,048 | .235 / .045 | .131 / .007 | .090 / .002 |
| | 4,096 | .116 / .027 | .058 / .002 | .007 / .0001 |
| | 8,192 | .032 / .005 | .023 / .002 | the same |
| 1.6 Mb, 2.0 cM | 2,048 | .671 / .332 | .683 / .346 | .744 / .268 |
| | 4,096 | .634 / .278 | .613 / .223 | .649 / .142 |
| | 8,192 | .570 / .184 | .481 / .083 | the same |

- **The best places are worth more than twice the size.** In the first two stretches the best cuts at 2,048 leave fewer near copies apart than equal pieces at 4,096.
- **The third stretch can't be cut cleanly.** It has the least recombination. In Africans alone .115 of its records keep a partner above .9 at 4,096, in Europeans alone .097.
- **One strong pair crosses almost every cut.** In the second stretch the strongest correlation across each of the best cuts at 4,096 is .49, .70, .80, .81 and .92. Across equal cuts it is
  practically always 1.
- **The recombination map alone doesn't replace measured LD.** Cuts placed by it at 4,096 leave .064 / .002 and .017 / .002 in the first two stretches, two to three times the share above .5 that
  the best cuts leave, but far less than equal pieces.

So a method that treats pieces as independent needs a way to deal with strong pairs across a cut, or has to leave such stretches whole.

## What was measured

10,000 people of several ancestries, made as mosaics of the 1000 Genomes haplotypes, and three stretches of 20,000 neighbouring records on chromosome 22. Age, sex and ancestry
shares were taken out of every record. The best cuts have the least summed r^2 across them, less what chance gives; pairs more than 8,192 records apart don't count. "None wider" is the rule the
engine used then: the same sum, no piece above the given size.

## What this can't show

- Other chromosomes. Three stretches say that both kinds exist, not how common each is.
- Whether a fit suffers from the pairs left apart. That depends on what the pieces are used for.
- Imputed records, whose errors neighbours can share.
- The first stretch, the Europeans and the strongest correlation at each cut were measured before a repair of how chance is taken off. In the second stretch, measured both ways, the shares at the
  best cuts changed by at most .005.

## The command

The program is at `cd9aaa30`, which isn't in main: `git fetch origin tag experiment/ld_pieces/cd9aaa30`.

    uv run python -m benchmarks.ld_pieces COHORT mixed --first 20000 --people 10000 --records 20000 --widths 2048 4096 8192 --only-cuts

`COHORT` is a folder made by `benchmarks.prior_study.cohort`. The stretches begin at records 0, 20,000 and 40,000. Each took under 2 minutes on 4 cores with less than 32 GB.
