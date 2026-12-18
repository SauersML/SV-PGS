# Can diseases learn from each other where in the genome effects lie?

<!-- version -->
*Made with fe86a9f5 (2026-12-16), the newest of 3 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*The question, the design, the guesses and the rule were written down before the first fit (277c9015).*

**Question.** A score for a disease with few cases hardly knows where to look. If a hundred diseases are measured on the same people,
the others may say which places of the genome matter at all. How much would a disease with 50, 200, 500 or 2,000 cases gain if it knew
that, how much of it can really be learned from the others, and does it hurt where nothing is shared?

**Answer.** Not enough to build it: with the true popularity of every place known, r2 doubles at 200 cases (.005 to .010, standard error
.0016) but rises only 1.2 times at 2,000, where the rule asked for 1.5. What can be learned from the other diseases is a fifth of that gain at 200
cases and a third at 500, and nothing learns it much better.

Only the *place* is shared here, never the size or the sign of an effect. That is the difference to methods that use the correlation of
effects between traits.

## The trap

All diseases use the same people. If chance makes an allele more frequent among the cases of one disease, it does so for every disease
that these people have as well. The other diseases then point to the very places where this one was lucky.

For two diseases with a correlation r among the people, the scores of a variant without any effect have the correlation r too. Given
one of them, z, the expected square of the other is 1 + r^2 (z^2 - 1) instead of 1. The cure needs no new data: the other disease's score
less its regression on this one's is independent of this one's chance errors. It is the score of the other disease with this one as a
covariate, and it keeps 1 / (1 - r^2) of the information.

## Design

- **People and records:** the cohort `wide`, 99,999 people in training and 20,001 held out, 10,000 records in 5 Mb with all structural
  variants. Ten copies of it stand for a sixtieth of a genome: in each copy the people are shuffled within their ancestry group.
- **Places:** 100 neighbouring records, about 50 kb. A disease is active in a tenth of the 1,000 places, and two records of an active
  place have an effect on average, SVs three times as often and with twice the variance.
- **Diseases:** 100, ten each with 50, 200, 500 and 2,000 cases, the others with 1,000 to 30,000. Heritability on the liability scale 0.008 over the ten copies, as
  much as a sixtieth of a genome has of 0.5, and five times that.
- **What is shared:** six scenarios, described at the top of the script (see [Again](#again)): nothing; nothing, but related diseases occur
  together very often; a tenth of the places with half of the effects; with nine tenths of them; places of ten groups of diseases; the same
  records and not only the same places.
- **Scores:** exact posterior means under the law the effects were drawn from. The scores differ only in what they are told about the
  places: nothing, the true popularity of each place (**the ceiling**), or the popularity learned from the other diseases, with and without
  the cure above. What it costs to learn the rest of the prior is not in here.
- **Measure:** r2 with the true genetic value within the ancestry groups, in the held-out people; the slope of that value on the score.

## Results

Ten genomes, heritability .008, `some` (a tenth of the places holds half of the effects). Mean r2 over the diseases with so many cases; the gain with its standard error over genomes.

| Cases | nothing known | true popularity (ceiling) | gain | factor | learned, first way | learned, second way |
|---|---|---|---|---|---|---|
| 50 | .0018 | .0031 | .0013 (.0002) | 1.7 | .0019 | .0021 |
| 200 | .0052 | .0100 | .0048 (.0016) | 2.0 | .0054 | .0061 |
| 500 | .0094 | .0160 | .0065 (.0007) | 1.7 | .0110 | .0116 |
| 2,000 | .0604 | .0720 | .0116 (.0028) | **1.2** | .0558 | .0613 |

- **The first way to learn the places failed.** It took the evidence of a place straight from the scores of its records. A place in strong LD with its
  neighbours shows their effects too, and it does so in every disease. The diseases then agree on the places with strong LD, whether they share anything or not. Where
  nothing is shared, r2 fell by .007 at 2,000 cases and by .017 above 5,000, and the slopes were .3 to .8 instead of 1. The code is that of f3bba224.
- **The second way** takes the evidence from each disease's own fit, which has the neighbours in it (`others`). It gained .0009 (.0005) at 200 and .0022 (.0006)
  at 500 cases, a fifth and a third of the ceiling's gain, and next to nothing at 2,000. Where nothing is shared it lost .0014 at 2,000 cases, and .0037 where
  related diseases occur together very often; cleaned of the shared chance errors (`others_cleaned`) .0012 and .0004. With 10 or 30 other diseases in place of 99
  it gained less, and with places cut at other borders about the same for few cases.
- **Nothing learns the places much better.** `joint` learns them together with all effects under the true law. It gained .0005 (.0009) at 200 and .0021 (.0008) at 500 cases.
- **A gain that has nothing to do with places.** One likelihood for all diseases, with the correlation of their chance errors (`together`), helps the common ones even if they
  share no effect: .280 to .292 above 5,000 cases, and .266 to .393 where related diseases occur together very often. At 200 cases it was .0040 to .0047 there and nothing elsewhere.
- **The trap of the shared people is the smaller one.** Two diseases correlate by .002 (median) and .18 at most, by up to .57 where related ones
  occur together very often. There the cure saved .004 at 2,000 cases and .018 above 5,000; elsewhere less than .001.
- **Not measured at .008:** `strong`, `groups` and `same_records` over ten genomes. The runs ended at their time limit before them. One genome of the second way lacks `none_together`.
- **Wrong guesses.** A copy has about 1,600 independent records and not 600. The formula takes effects as Gaussian; they are sparse, and the few strong ones carry what can be found. So
  2,000 cases reach .059 without any help, not .016, and that is why knowing the places adds so little there.

## Guesses

From the formula for one Gaussian effect per independent piece: with S = heritability x the number of people that would say as much about
a quantitative trait, and a share w of the heritability in m independent pieces, r2 is the sum of w x / (1 + x), x = S w / m. I take 600
independent pieces per copy.

| Heritability | Cases | S | nothing known | ceiling, `some` | ceiling, `strong` |
|---|---|---|---|---|---|
| .008 | 50 | 5 | .0008 | .0024 | .007 |
| .008 | 200 | 16 | .0027 | .007 | .021 |
| .008 | 500 | 33 | .0055 | .015 | .042 |
| .008 | 2,000 | 96 | .016 | .041 | .11 |
| .04 | 50 | 25 | .004 | .011 | .033 |
| .04 | 200 | 80 | .013 | .035 | .096 |
| .04 | 500 | 167 | .027 | .069 | .18 |
| .04 | 2,000 | 478 | .074 | .16 | .38 |

- Learned from the others: half of the ceiling's gain in `some` at .008 and most of it at .04; nine tenths of it in `strong`.
- `groups`: almost nothing, because the method here takes all diseases for equally related. Its ceiling is close to that of `strong`.
- `same_records`: with the records known, about twice the ceiling of `some`.
- Nothing shared: a loss below .0005 with the cure. Without it nothing to see where the diseases' correlation is small, which it is for rare ones even if
  they occur together often, and slopes up to a tenth too low for common diseases in `none_together`.

## Rule

It is worth building if, at a heritability of .008,

1. the ceiling in `some` is at least 1.5 times the r2 without it for 200, 500 and 2,000 cases,
2. what is learned from the others brings at least a third of that gain,
3. where nothing is shared, r2 falls by at most .001 for every number of cases and the slope moves by less than .02.

If 1 fails, the page says so and nothing is built.

## Again

The script has its answer and is no longer on main:

    git checkout 8d12be57d53655d2c8a021522ee71f80ef19cabf
    python -m benchmarks.prior_study.shared_places --cohort COHORT --seeds 0 1 2 3 4 5 6 7 8 9 --out fits.tsv

COHORT is the folder `wide/chr22` that `benchmarks.prior_study.cohort` makes. fe86a9f5 made the second way and everything at .008 that both rounds have; f3bba224 made the first way, whose rows are
`others_from_scores` here, and the rows at .04. A scenario takes about 20 minutes on 16 processors and 12 GB.
