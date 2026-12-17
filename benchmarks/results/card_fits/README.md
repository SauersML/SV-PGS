# Is a whole fit faster or cheaper with a graphics card?

*Nothing has been measured yet. The question, the rule, the prices and the expectations were written before the first result. The rule was changed
once, on 16 December 2026 at 18:56 US Central time, and the fits with 100,000 people were added at 18:59, both before the first result.*

**Question.** The code for graphics cards is large. Whole-genome fits have run on cards, but none that we know of was compared with
the same fit without one. Does one card make a whole fit fast enough to pay
for itself?

**Answer.** Not known yet.

**Compared.** The same fit with one V100 and with 16 processor cores, at the same commit: the first 30,000 training people of the cohort `100k` and its
100,000 records. Once with one quantitative trait, once with four yes/no traits together, once with 32. The yes/no traits have the cohort's genetic
value and noise of their own; 50, 20, 10 and 2% of the people are cases, in turn. Each fit includes the full search for other solutions. With one and
four traits the card's machine also runs the fit with the card hidden. The four yes/no traits are fitted once more with 100,000 people.

## How it will be judged

The code stays only if a whole fit of many yes/no traits costs no more on a machine with a card than on 16 ordinary cores, at the list prices below.
The best of the three card machines counts. If none reaches that, all of the code goes. Being faster but dearer isn't enough: whoever wants more
speed can rent more ordinary cores.

A time counts only if both sides end with the same r2, within the 1e-5 that the tests ask of a card.

The fits here run on a V100. By the makers' figures an A100 has 1.7 times its memory bandwidth and 1.4 times its peak rate, so it should be at most
1.7 times as fast. If the V100 is less than 1.6 times as fast as the cores, the A100 can't reach its 2.7 either, and the answer is no. Between 1.6 and
2.3 times, a fit on an A100 decides.

The size matters, and 30,000 people alone can't settle it. A sweep on a card waits for its chain of updates and hardly takes longer with more people; on
processors it does (four traits: 34 ms for 4,096 records at 30,000 people, 64 to 66 at 100,000). So a "no" needs the fits with 100,000 people as well,
and a "yes" one more fit whose records are as many as a whole genome's.

*Before the change the code would also have stayed if a fit was twice as fast at any price, or cost a third less.*

## The prices

US dollars an hour, on demand, in a US region, looked up on 16 December 2026. 16 cores are 32 virtual processors.

| Provider | With a card | 16 cores | A fit must be faster by at least |
|---|---|---|---|
| Amazon | p3.2xlarge, one V100: 3.06 | c6a.8xlarge: 1.224 | 2.5 times |
| Google | one V100, 2.48, and a host for it, about 0.57 | n2d-standard-32: 1.352 | 2.3 times |
| Google | a2-highgpu-1g, one A100: 3.673 | n2d-standard-32: 1.352 | 2.7 times |

The first card price of Google and the A100's are from its own pages ([cards](https://cloud.google.com/compute/gpus-pricing),
[A100 machines](https://cloud.google.com/products/compute/pricing/accelerator-optimized?region=us-central1)). The host's 0.57 is an estimate. The
others are from pages that track the list prices: [p3.2xlarge](https://calculator.holori.com/aws/ec2/p3.2xlarge/us-east-1),
[c6a.8xlarge](https://instances.vantage.sh/aws/ec2/c6a.8xlarge). n2d-standard-32 and the A100 also stand in `launcher/workspace/spend.py`, from a copy
of Google's price list of 15 October 2026.

The study's launcher rents one A100 for a fit, and by default at spot prices. Those are 2.204 with the A100 and 0.654 for the 16 cores (same file), so there a
fit must be 3.4 times as fast to cost the same.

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
- What a rented machine with a V100 does with its few cores: it has 4 to 6, and the card's fit here has 16.

## Making it again

The command follows with the rows.
