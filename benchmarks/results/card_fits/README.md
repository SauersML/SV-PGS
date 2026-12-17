# Is a whole fit cheaper with a graphics card?

*No fit on a card has ended yet. The question, the rule, the prices and the expectations were written before that. How the rule changed stands under it.*

**Question.** The code for graphics cards is large. Whole-genome fits have run on cards, but none that we know of was compared with the same fit without
one. Does a card make a whole fit fast enough to pay for itself?

**Answer.** Not known yet.

**Compared.** The same fit on two machines that cost the same per hour, one with a V100 and one with processors only, at the same commit. The data are the
cohort `100k` with 100,000 people and 100,000 records.

- **32 yes/no traits together.** This is the main case, and it decides.
- Four yes/no traits together. They decide only if the 32 can't be measured.

The traits have the cohort's genetic value and noise of their own; 50, 20, 10 and 2% of the people are cases, in turn. Each fit includes the full search
for other solutions. The V100's fit has 6 cores beside the card, since a rented V100 or A100 comes with at most 12 virtual processors, two to a core. The
other fit has 36 cores.

## How it will be judged

**The code stays only if a fit with a card is at least 1.5 times as fast as on the processors for the same money.** At the same price per hour, a fit that is
faster is cheaper by the same factor. If the code doesn't stay, all of it goes, also that for several cards.

An A100 is the card that the study rents, and by the makers' figures it has 1.7 times a V100's memory bandwidth and 1.4 times its peak rate. So it should
be at most 1.7 times as fast. Its machine costs as much as 43 cores.

- V100 less than 0.88 times as fast as the 36 cores: the A100 can't reach 1.5 either, and the answer is no.
- V100 from 0.88 to 1.5 times: one fit on an A100 against 43 cores decides.
- V100 1.5 times or more: the code stays, if the fit also costs no more than on 16 cores. Fewer cores can be cheaper for each fit, since they are used better.

If a fit doesn't end in its time, the same rounds are compared, and the page says so.

**When a run doesn't count:**

- The two sides end with r2 that differ by more than the 1e-5 that the tests ask of a card.
- Slow workers held it up. Every sweep is timed, and the run is made again in either of two cases:
  - Its median sweep of all traits together on 36 cores takes longer than it took 15 threads elsewhere: 10.4 s for 32 traits and 1.6 s for four. These
    limits are scaled up to the 100,000 records from sweeps of 4,096 on an EPYC 9534 (414 to 425 and 64 to 66 ms).
  - The sweeps that take more than twice the fastest tenth of their kind cost, beyond that tenth, more than 5% of the whole fit. The first sweep of each
    kind is left out, since it also compiles.

*The rule changed five times on 16 December 2026 (US Central time), always before a fit on a card had ended. At first the code would also have stayed if
a fit was twice as fast at any price, or cost a third less. From 18:56 only the cost of a fit counted, against 16 cores: at list prices first, from 19:02 at
the study's spot prices (3.4 times as fast with an A100). At 18:59 fits with 100,000 people were added. A check for slow workers came at 19:02 and got its
reference from outside the run at 19:06. At 19:25 equal cost replaced the 16 cores, at list prices, and the main case became 32 traits with 100,000
people. By then one fit on processors alone had ended (one quantitative trait, 30,000 people). It isn't part of the comparison any more.*

## The prices

US dollars an hour, list prices for us-central1, looked up on 16 December 2026. Those of the A100 and of N2D also stand in `launcher/workspace/spend.py`.

| | Price | Cores of an N2D machine for the same money |
|---|---|---|
| One core, two virtual processors (n2d-standard-32 costs 1.352) | 0.0845 | 1 |
| V100: the card 2.48, an N1 machine with 12 virtual processors about 0.60 | 3.08 | 36 |
| A100: a2-highgpu-1g, 12 virtual processors | 3.673 | 43 |

At spot prices the A100 costs as much as 54 cores, so a no at list prices is a no there too.

## What was expected

Written for 16 cores, before the change to equal cost:

- **Four yes/no traits: about twice as fast, 32 traits: three times or more.** Per 4,096 records, a sweep over the records took a V100 about 14 ms for
  three traits at 44,000 people. At 30,000 people it takes 15 threads 34 ms for four traits and 169 ms for 32. What grows with every trait and stays on
  the processors decides how much of that is left.

Added with the change:

- Against 36 cores the V100 should win at 32 traits, by less than 1.5 times, and lose at four. The work that stays on the processors has six times as many
  cores there.

## What this can't show

- A whole genome's records. All genotypes fit in the card's memory here, as those of the study's fits do on an A100. Where they don't, they have to be
  sent to the card in every sweep.
- A cheaper or a newer card.
- What the second virtual processor of each core adds. The runs have one thread for each core.
- What it costs when a spot machine is taken away in the middle of a fit.

## Making it again

The command follows with the rows.
