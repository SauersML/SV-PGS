# Is a whole fit faster or cheaper with a graphics card?

*Nothing has been measured yet. The question, the rule, the prices and the expectations were written before the first result.*

**Question.** The code for graphics cards is large, and it has only been timed step by step. Does one card make a whole fit enough faster or cheaper
to keep that code?

**Answer.** Not known yet.

**Compared.** The same fit with one V100 and with 16 processor cores, at the same commit: the first 30,000 training people of the cohort `100k` and its
100,000 records. Once with one quantitative trait, once with four yes/no traits together, once with 32. The yes/no traits have the cohort's genetic
value and noise of their own; 50, 20, 10 and 2% of the people are cases, in turn. Each fit includes the full search for other solutions. With one and
four traits the card's machine also runs the fit with the card hidden.

## How it will be judged

The code stays if one of these holds:

1. With many yes/no traits of the same people, a fit with one card is at least twice as fast as with 16 ordinary cores.
2. A fit with a card costs at least a third less, at public list prices for the two kinds of machine.

If neither holds, all of it goes. A time counts only if both sides end with the same r2, within the 1e-5 that the tests ask of a card.

## The prices

US dollars an hour, on demand, in a US region, looked up on 16 December 2026. 16 cores are 32 virtual processors.

| Provider | With a card | 16 cores | Card's price over the cores' | A card must be faster by, for rule 2 |
|---|---|---|---|---|
| Amazon | p3.2xlarge, one V100: 3.06 | c6a.8xlarge: 1.224 | 2.5 | 3.8 times |
| Google | one V100, 2.48, and a host for it, about 0.57 | n2d-standard-32: 1.352 | 2.3 | 3.4 times |
| Google | a2-highgpu-1g, one A100: 3.673 | n2d-standard-32: 1.352 | 2.7 | 4.1 times |

The two card prices of Google are from its own pages ([cards](https://cloud.google.com/compute/gpus-pricing),
[A100 machines](https://cloud.google.com/products/compute/pricing/accelerator-optimized?region=us-central1)). The host's 0.57 is an estimate. The
others are from pages that track the list prices: [p3.2xlarge](https://calculator.holori.com/aws/ec2/p3.2xlarge/us-east-1),
[c6a.8xlarge](https://instances.vantage.sh/aws/ec2/c6a.8xlarge), [n2d-standard-32](https://calculator.holori.com/gcp/vm/n2d-standard-32).

A card that is between 2 and 2.3 times as fast passes the first rule and still costs more for each fit.

## What was expected

- **One quantitative trait: at most twice as fast.** In a fit on processors, 540 of 1,104 seconds went to reading the genotypes and to the solves for
  the means. With both at no cost, the other 564 would remain.
- **Four yes/no traits: about twice as fast, 32 traits: three times or more.** Per 4,096 records, a sweep over the records took a V100 about 14 ms for
  three traits at 44,000 people. At 30,000 people it takes 15 threads 34 ms for four traits and 169 ms for 32. What grows with every trait and stays on
  the processors decides how much of that is left.

## What this can't show

- 100,000 people, or millions of records. Here all genotypes fit in the card's memory. Where they don't, they have to be sent to the card in every
  sweep, so these fits flatter it.
- A cheaper or a newer card.
- What a rented machine with a V100 does with its few cores: it has 4 to 6, and the card's fit here has 16.

## Making it again

The command follows with the rows.
