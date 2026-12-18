# Do variants that break the same gene help each other when the trait is a yes or a no?

<!-- version -->
*Made with 59accff7 (2026-12-16). Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** Nothing goes wrong with yes/no traits, and 10,000 people are too few to see a gain. All 192 fits converged. Where nothing is shared, gene columns cost nothing. Where 0.7 of
the effect is shared, both parts do as well as own effects only, within the error.

The question, the model and the simulated people are those of [`gene_sharing`](../gene_sharing/README.md). Here the same effects act on a liability, and what is
seen is who has the disease: 10% of the people (1,000 of the 10,000 in training) or 2% (200). Nothing is shared (rho 0) or 0.7 of the effect, 16 traits each, at the
strength that 100,000 people would give a real trait. All fits have the true prior, turned from the liability into log odds. r2 is with the true genetic value in log odds.

## What was expected, written before a fit was read

A yes or no says less than a number: 10,000 people say as much about the liability as 3,400 with a quantitative trait at 10% cases, and as
1,200 at 2%. So of what `gene_sharing` calculates for its first set of genes about a third should be left at 10% and an eighth at 2%, a little more because weak signals
saturate less:

- **rho 0.7:** both parts beat own effects only by about 0.02 at 10% and 0.01 at 2%, in r2 of these variants' part. With 16 traits the standard error is about as large, so
  neither will be shown.
- **rho 0:** both and own effects only are the same.
- **So this says whether anything goes wrong with yes/no traits,** not how much they gain. For that it takes more traits or more people.

## What came out

r2 of these variants' part, true prior, 16 traits per row, standard errors paired by trait:

| Cases | rho | Own effects only | Genes only | Both | Both less own | Expected |
|---|---|---|---|---|---|---|
| 10% | 0 | .070 | .054 | .070 | .000 (.000) | 0 |
| 10% | 0.7 | .045 | .042 | .047 | +.002 (.010) | about +.02 |
| 2% | 0 | .058 | .047 | .058 | .000 (.000) | 0 |
| 2% | 0.7 | .016 | .016 | .017 | +.001 (.003) | about +.01 |

- **The gain is smaller than expected, at 2% cases by more than twice the standard error.** The expectation started from what new traits would give. These 16 are the same as the first 16 of
  `gene_sharing`, seen as a yes or a no, and those are unlucky for sharing: with the quantitative trait both beat own by .033 (.023) on them, where new traits should give .079. A third and an
  eighth of .033 are .011 and .004, and that fits what was measured. This was worked out afterwards, so it explains the miss and doesn't test anything.
- **Carriers gain nothing that could be seen either:** both less own is -.012 (.015) of their variance at 10% cases and -.007 (.008) at 2% (`carriers.tsv`).
- **Not shown:** that sharing helps for yes/no traits. If the gain is a third and an eighth of the quantitative one, about sixty traits like these would show it at two standard errors.
