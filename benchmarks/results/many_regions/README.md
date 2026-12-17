# Does a whole genome show which prior a trait has?

**No result yet. Question, design and forecast were written before any run.** After a trial of four data sets, which checked the program and its cost, the pieces were made smaller (a quarter of a megabase instead of half) and the priors fewer (12 instead of 19). The forecast is unchanged and still counts per half megabase. Then, still before any run, a true prior with .03 % of the records acting took the place of one with 3 %: by the numbers printed for people's traits ([`published_prior.py`](../../prior_study/published_prior.py)) a common disease has about .03 %, and .3 % is as much as in the most polygenic trait.

## Question

In a single region of 2 Mb the exact evidence of the true prior is only .6 to 2.6 nats above that of a fitted one, although their scores differ by up to .15 in r2. A genome has more than a thousand such regions under one prior.

1. How many regions does it take until the exact evidence shows the right prior?
2. The fit doesn't use the exact evidence but the mean field's bound. Its error in each region may lean to one side. Then more regions make a wrong choice surer instead of rarer. Do they?
3. Does the determinant of the linked effects repair that?

## Design

- **Pieces:** the regions of `evolved_traits` (European people, 10,000 in training, 5,000 held out), each cut into eight pieces of about a quarter of a megabase, 1,400 records each. The people of each piece are put in an order of their own, so pieces are independent.
- **Traits:** effects drawn from a known prior: one variance for all records; .3 % or .03 % of the records acting; or a log-normal over the variances with w^2 = 4.5. The variance per allele goes with (2p(1 - p))^-.5.
- **Strength:** the genetic variance of a piece times the number of people is 21.5, 4.3 or .43. A trait with heritability .5 has that much in a quarter of a megabase at 500,000, 100,000 and 10,000 people.
- **Candidates:** 12 priors (four widths of the log-normal, four shares of acting records, and one of each kind also with the powers 0 and -1), each at 16 levels. The level is the same in all pieces.
- **Exact evidence:** Gibbs chains at all levels, which exchange their states; the evidence is the integral of its slope from level 0, where it is known. For one variance it is a determinant, which checks the chains in every data set.
- **The bound** of a mean field for the same priors and data, the better of two orders; and the bound with -1/2 log of the determinant of the linked effects.
- The noise is known, and the same for every prior. That pieces correlate a little by chance among 10,000 people is left out.

## Forecast

- Exact evidence at 500,000 people: .3 to 1.5 nats per half megabase between few and many acting records, so 5 to 20 of them decide. Neighbouring priors (w^2 of 3 and 4.5) need more than 100.
- Exact evidence at 10,000 people: under .02 nats per half megabase. A whole genome (5,800 of them) just separates few from many acting records, and no neighbours.
- The bound leans towards few acting records by .1 to 1 nat per half megabase. Where every record acts, that is more than the exact evidence has against it, so with many regions the choice becomes surely wrong. Where few act it is right.
- With .03 % acting (added later, before any run): 1 to 4 nats per half megabase against one variance at 500,000 people, .1 to .5 at 100,000. The bound chooses rightly there.
- With the determinant: right in both from 10 to 25 megabases on, with a small lean towards one variance.
