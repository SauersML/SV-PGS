# Can diseases learn from each other where in the genome effects lie?

*Nothing has been fitted yet. The question, the design, the guesses and the rule were written down first.*

**Question.** A score for a disease with few cases hardly knows where to look. If a hundred diseases are measured on the same people,
the others may say which places of the genome matter at all. How much would a disease with 50, 200, 500 or 2,000 cases gain if it knew
that, how much of it can really be learned from the others, and does it hurt where nothing is shared?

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
- **What is shared:** six scenarios, described in `benchmarks/prior_study/shared_places.py`: nothing; nothing, but related diseases occur
  together very often; a tenth of the places with half of the effects; with nine tenths of them; places of ten groups of diseases; the same
  records and not only the same places.
- **Scores:** exact posterior means under the law the effects were drawn from. The scores differ only in what they are told about the
  places: nothing, the true popularity of each place (**the ceiling**), or the popularity learned from the other diseases, with and without
  the cure above. What it costs to learn the rest of the prior is not in here.
- **Measure:** r2 with the true genetic value within the ancestry groups, in the held-out people; the slope of that value on the score.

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
