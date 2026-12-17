# Is a whole fit cheaper with a graphics card?

*Nothing has been measured yet. The question, the rule, the prices and the expectations were written before the first result. How the rule changed
before that stands under it.*

**Question.** The code for graphics cards is large. Whole-genome fits have run on cards, but none that we know of was compared with the same fit without
one. Does a card make a whole fit fast enough to pay for itself?

**Answer.** Not known yet.

**Compared.** The same fit with one V100 and with 16 processor cores, at the same commit, on the cohort `100k` and its 100,000 records:

- four yes/no traits together, with 30,000 and with 100,000 people
- 32 yes/no traits together, with 30,000 people
- one quantitative trait, with 30,000 people

The yes/no traits have the cohort's genetic value and noise of their own; 50, 20, 10 and 2% of the people are cases, in turn. Each fit includes the
full search for other solutions. With 30,000 people, the card's machine also fits the one and the four traits with the card hidden.

## How it will be judged

The code stays only if a whole fit of many yes/no traits costs no more with a card than on 16 ordinary cores, at what the study pays. It rents one A100 for a
fit, and by default at spot prices: 2.204 dollars an hour with the A100, 0.654 for 16 cores. **So a fit with an A100 must be 3.4 times as fast.** If it isn't, all
of the code goes, also that for several cards. Being faster but dearer isn't enough: whoever wants more speed can rent more ordinary cores.

The V100 only stands in for the A100. By the makers' figures an A100 has 1.7 times its memory bandwidth and 1.4 times its peak rate, so it should be at
most 1.7 times as fast:

- V100 less than 2.0 times as fast as the 16 cores: the A100 can't reach 3.4, and the answer is no.
- 2.0 times or more: one fit on an A100 decides.

A "no" needs both numbers of people. A sweep on a card waits for its chain of updates and should hardly take longer with more people; on processors it
does (four traits: 34 ms for 4,096 records at 30,000 people, 64 to 66 at 100,000).

**When a run doesn't count:**

- The two sides end with r2 that differ by more than the 1e-5 that the tests ask of a card.
- Slow workers held it up. Every sweep is timed, and the run is made again in either of two cases:
  - Its median sweep of all traits together on processors takes more than twice what it took elsewhere. For the 100,000 records that is 1.7 s for four
    traits and 8.3 s for 32 with 30,000 people, and 3.2 s for four with 100,000. These limits are scaled up from sweeps of 4,096 records on 15 threads of an
    EPYC 9534 (34 to 35, 169, and 64 to 66 ms).
  - The sweeps that take more than twice the fastest tenth of their kind cost, beyond that tenth, more than 5% of the whole fit. The first sweep of each
    kind is left out, since it also compiles.

*The rule changed four times on 16 December 2026 (US Central time), always before the first result. At first the code would also have stayed if a fit
was twice as fast at any price, or cost a third less. From 18:56 only the cost counted, at list prices and with the best of three machines (2.3 times). At
18:59 the fits with 100,000 people were added. At 19:02 the study's own prices replaced the list prices, and a limit for slow workers was added. At 19:06 that limit got its reference from outside the run.*

## The prices

US dollars an hour for whole machines in us-central1, from `launcher/workspace/spend.py`, a copy of Google's price list of 15 October 2026. 16 cores
are 32 virtual processors.

| | One A100 (a2-highgpu-1g) | 16 cores (n2d-standard-32) | A fit must be faster by |
|---|---|---|---|
| Spot, which decides | 2.204 | 0.654 | 3.4 times |
| List | 3.673 | 1.352 | 2.7 times |

## What was expected

- **One quantitative trait: at most twice as fast.** In a fit on processors, 540 of 1,104 seconds went to reading the genotypes and to the solves for
  the means. With both at no cost, the other 564 would remain.
- **Four yes/no traits: about twice as fast, 32 traits: three times or more.** Per 4,096 records, a sweep over the records took a V100 about 14 ms for
  three traits at 44,000 people. At 30,000 people it takes 15 threads 34 ms for four traits and 169 ms for 32. What grows with every trait and stays on
  the processors decides how much of that is left.

## What this can't show

- A whole genome's records. All genotypes fit in the card's memory here, as those of the study's fits do on an A100. Where they don't, they have to be
  sent to the card in every sweep.
- A cheaper or a newer card.
- What a rented machine with an A100 does with its few cores: it has 6, and the card's fit here has 16.
- What it costs when a spot machine is taken away in the middle of a fit.

## Making it again

The command follows with the rows.
