# How many passes over the genome does a learner of the effects' law need?

<!-- version -->
*Made with d74448e6 (2026-12-17). Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** About nine do what sixty did, on three simulated traits with 100,000 people and 100,000 records. One full pass and then 64 rounds in which only an eighth of the genome moves, another one each time, give a
mean r2 of .0005 more than 60 full rounds; the worst of six cases loses .0037. Five passes lose .0017 on average and .0086 in the worst case. There is one draw of each trait.

**Question.** The learner ([`learn_law`](../../averages/learn_law.py)) samples the effects with the law held, takes the slope of the exact evidence from the samples, and moves the law's numbers. A round over the whole genome is what costs time in a
large study, and the slopes of the parts that don't move can be kept while the law stays near. How few passes are enough?

**Compared.** Three traits of [`law_test`](../../law_test.py), draw 0 each, on its full cohort of 100,000 records, and five schedules from two starts: `few`, from which the learner is used, and `wide`, which begins far from any
of these laws and shows how well a schedule finds its way. Every learned law is judged by the r2 of the effects' means under it with the true genetic value of people outside the fit, from chains that are the same for all.
Fixed before the run: the cheapest schedule wins whose mean r2 is at most .001 below that of 60 full rounds, with no case more than .005 below.

| Schedule | Passes | Mean r2 less that of 60 rounds | From `few` alone | Worst of six | Seconds of learning |
|---|---|---|---|---|---|
| 60 full rounds | 60 | | | | 65 to 70 |
| 24 full rounds | 24 | −.0004 | −.0005 | −.0030 | 29 to 34 |
| 12 full rounds | 12 | −.0030 | −.0022 | −.0106 | 17 to 18 |
| **65 rounds, an eighth moves** | **9** | **+.0005** | **.0000** | **−.0037** | **23 to 26** |
| 33 rounds, an eighth moves | 5 | −.0017 | −.0011 | −.0086 | 14 to 16 |

A mean difference has a chance error of about .0005 from the chains that judge it.

- **From `few` nine passes come within .0045 of the true law**: r2 .703 against .708, .923 against .924, and .514 against .508. The last trait has imputed dosages and an effect on the true alleles, so
  the true law is no ceiling there.
- **From `wide` nine passes aren't always at rest.** In two traits the width of the acting records' law is still above that of 60 rounds. In the third, `measured_0`, 60 rounds don't reach the law found from `few` either: r2 .686 against .704. That
  one case also raises the mean of nine passes. Without it the mean is .0009 below 60 rounds instead of .0005 above.
- **The law's numbers agree less than the r2.** In `quantitative`, from `few`, the log odds that a record acts are −4.4 ± .8 after 60 rounds and −6.5 ± .9 after nine passes, with nearly the same r2. Who wants
  to report how many records act needs more rounds than a score does.
- **The time falls less than the passes here.** With an eighth of 67 stretches there are only eight or nine to move at once, on 16 processors. At a million records there are ten times as many. We haven't timed that.

## What this doesn't show

- Averages over traits: there is one draw of each, and each learned law comes from one chain.
- Yes/no traits, and larger numbers of records.
- Anything about how the package learns its law today, which is by a bound and not from samples.

## Again

`schedules.tsv` has a row for each learned law, with its four numbers, their errors and both judging chains. In commit d74448e6, on 16 processors (AMD EPYC 7763):

    uv run --with msprime python -m benchmarks.simulate 100k 1 SOURCE
    uv run python -m benchmarks.law_test cohort SOURCE COHORT
    uv run python -m benchmarks.law_test products COHORT
    uv run python -m benchmarks.averages.learn_law COHORT OUT measured_0 published_0 quantitative --starts few wide --rounds 60 65/8 33/8 24 12 --last 60

The traits were drawn by an earlier version of `law_test`; we haven't checked that a fresh draw gives the same numbers to the last bit.
