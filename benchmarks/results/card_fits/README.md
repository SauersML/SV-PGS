# Is a whole fit cheaper with a graphics card?

*No fit on a card has ended yet. The question, the rule, the prices and the expectations were written before that. How the rule changed stands under it.*

**Question.** The code for graphics cards is large. Whole-genome fits have run on cards, but none that we know of was compared with the same fit without
one. Does a card make a whole fit fast enough to pay for itself?

**Answer.** Not known yet.

**Compared.** The same fit on two machines that cost the same per hour, one with a V100 and one with processors only, at the same commit. The data are
the cohort `100k` with 100,000 people and 100,000 records. **Four yes/no traits are fitted together.** They have the cohort's genetic value and noise
of their own; 50, 20, 10 and 2% of the people are cases. Each fit includes the full search for other solutions. The V100's fit has 6 cores beside the
card, since a rented V100 or A100 comes with at most 12 virtual processors, two to a core. The other fit has 36 cores.

## How it is judged

**A fit with a card is compared with the processors for the same money, in seconds and in dollars.** At the same price per hour, a fit that is faster is
cheaper by the same factor. The goals are 1.5 times as fast with a V100 as on 36 cores, and 3 times with an A100 as on 43. An A100 has 1.7 times a V100's
memory bandwidth and 1.4 times its peak rate by the makers' figures, so faster parts alone don't reach the second goal from the first: more of the fit has to
move to the card.

A fit with a card should also cost no more than on 16 cores. Fewer cores can be cheaper for each fit, since they are used better.

If a fit doesn't end in its time, the same rounds are compared, and the page says so.

**When a run doesn't count:**

- The two sides end with r2 that differ by more than the 1e-5 that the tests ask of a card.
- Slow workers held it up. Every sweep is timed, and the run is made again in either of two cases:
  - Its median sweep of all traits together on 36 cores takes longer than the 1.6 s it took 15 threads elsewhere. This limit is scaled up to the
    100,000 records from sweeps of 4,096 on an EPYC 9534 (64 to 66 ms).
  - The sweeps that take more than twice the fastest tenth of their kind cost, beyond that tenth, more than 5% of the whole fit. The first sweep of each
    kind is left out, since it also compiles.

*The rule changed five times on 16 December 2026 (US Central time), always before a fit on a card had ended. At first the code would also have stayed if
a fit was twice as fast at any price, or cost a third less. From 18:56 only the cost of a fit counted, against 16 cores: at list prices first, from 19:02 at
the study's spot prices (3.4 times as fast with an A100). At 18:59 fits with 100,000 people were added. A check for slow workers came at 19:02 and got its
reference from outside the run at 19:06. At 19:25 equal cost replaced the 16 cores, at list prices, and the main case became 32 traits with 100,000
people. By then one fit on processors alone had ended (one quantitative trait, 30,000 people). It isn't part of the comparison any more.*

*What follows from the numbers changed as well, at 19:31 and again before a fit on a card had ended. Until then the code for cards was to go without a clear
win: 1.5 times with a V100 or an A100 at equal cost. Now it stays and is to become fast: many diseases for 100,000 people are mostly matrix products,
which suit a card, and what a fit still computes beside the card can be moved. The numbers here show how far that has come and which machine to rent.*

*At 19:42 the pair of fits with four traits was dropped, because the code for cards is being written anew for many diseases in one pass and one timed
fit of today's code is enough to compare it with. At 19:52 the pair with 32 traits went instead: today's code learns the prior of one trait after
another on the processors. One took about 320 s on 16 cores, so 32 need nearly three hours there and more on 6 cores, and most likely wouldn't end in
the four hours that a run on a card has. Of the 32 only the first 26 minutes on a card are measured, to see where they go. Both changes came before a
fit on a card had ended.*

*At 20:56, before either fit had started, every Numba thread got a processor of its own on both sides (`OMP_PROC_BIND=close`, `OMP_PLACES=threads`).
Without it two threads of a loop can share one: on 15 cores of an EPYC 7763 that slowed 4 of 8 runs of small loops, the worst to a third of its speed, and
none of 8 with it. A sweep alone is timed both ways before the fit on the processors.*

*At 22:38, still before either fit had started, the V100's fit was cut from at most 228 minutes to at most 48, because no card was free for so long. It most likely
won't end in that time. So the rule from above holds: the rounds that both sides finished are compared. The time of the V100's whole fit is then calculated:
how often the fit on the processors needed each part, times what the part took on the card. The page will say that this is a calculation.*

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
