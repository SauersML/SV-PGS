# Does a whole genome show which prior a trait has?

**No result yet. Question, design and forecast were written before any run.**

## Question

In a single region of 2 Mb the exact evidence of the true prior is only .6 to 2.6 nats above that of a fitted one, although their scores differ by up to .15 in r2. A genome has more than a thousand such regions under one prior.

1. How many regions does it take until the exact evidence shows the right prior?
2. The fit doesn't use the exact evidence but the mean field's bound. Its error in each region may lean to one side. Then more regions make a wrong choice surer instead of rarer. Do they?
3. Does the determinant of the linked effects repair that?

## Design

- **Pieces:** the regions of `evolved_traits` (European people, 10,000 in training, 5,000 held out), each cut into four pieces of about half a megabase. The people of each piece are put in an order of their own, so pieces are independent.
- **Traits:** effects drawn from a known prior: one variance for all records; 3 % or .3 % of the records acting; or a log-normal over the variances with w^2 = 4.5. The variance per allele goes with (2p(1 - p))^-.5.
- **Strength:** the genetic variance of a piece times the number of people is 43, 8.6 or .86. A trait with heritability .5 has that much in half a megabase at 500,000, 100,000 and 10,000 people.
- **Candidates:** 19 priors (eight widths of the log-normal, five shares of acting records, three of them also with the powers 0 and -1), each at 16 levels. The level is the same in all pieces.
- **Exact evidence:** Gibbs chains at all levels, which exchange their states; the evidence is the integral of its slope from level 0, where it is known. For one variance it is a determinant, which checks the chains in every data set.
- **The bound** of a mean field for the same priors and data, the better of two orders; and the bound with -1/2 log of the determinant of the linked effects.
- The noise is known, and the same for every prior. That pieces correlate a little by chance among 10,000 people is left out.

## Forecast

- Exact evidence at 500,000 people: .3 to 1.5 nats a piece between few and many acting records, so 5 to 20 pieces decide. Neighbouring priors (w^2 of 3 and 4.5) need more than 100.
- Exact evidence at 10,000 people: under .02 nats a piece. A whole genome (5,800 pieces) just separates few from many acting records, and no neighbours.
- The bound leans towards few acting records by .1 to 1 nat a piece. Where every record acts, that is more than the exact evidence has against it, so with many regions the choice becomes surely wrong. Where few act it is right.
- With the determinant: right in both from 20 to 50 pieces on, with a small lean towards one variance.
