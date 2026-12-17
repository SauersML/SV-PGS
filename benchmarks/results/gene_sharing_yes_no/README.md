# Do variants that break the same gene help each other when the trait is a yes or a no?

*The fits are done. What follows was written before one was read.*

The question, the model and the simulated people are those of [`gene_sharing`](../gene_sharing/README.md). Here the same effects act on a liability, and what is
seen is who has the disease: 10% of the people (1,000 of the 10,000 in training) or 2% (200). Nothing is shared (rho 0) or 0.7 of the effect, 16 traits each, at the
strength that 100,000 people would give a real trait. All fits have the true prior, turned from the liability into log odds. r2 is with the true genetic value in log odds.

**What is expected.** A yes or no says less than a number: 10,000 people say as much about the liability as 3,400 with a quantitative trait at 10% cases, and as
1,200 at 2%. So of what `gene_sharing` calculates for its first set of genes about a third should be left at 10% and an eighth at 2%, a little more because weak signals
saturate less:

- **rho 0.7:** both parts beat own effects only by about 0.02 at 10% and 0.01 at 2%, in r2 of these variants' part. With 16 traits the standard error is about as large, so
  neither will be shown.
- **rho 0:** both and own effects only are the same.
- **So this says whether anything goes wrong with yes/no traits,** not how much they gain. For that it takes more traits or more people.
