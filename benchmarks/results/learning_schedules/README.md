# How many passes over the genome does a learner of the effects' law need?

**Answer.** About nine do what sixty did, on three simulated traits with 100,000 people and 100,000 records. One full pass and then 64 rounds in which only an eighth of the genome moves, another one each time, give a
mean r2 of .0005 more than 60 full rounds; the worst of six cases loses .0037. Five passes lose .0017 on average and .0086 in the worst case. There is one draw of each trait.

**Question.** The learner ([`learn_law`](../../averages/learn_law.py)) samples the effects with the law held, takes the slope of the exact evidence from the samples, and moves the law's numbers. A round over the whole genome is what costs time in a
large study, and the slopes of the parts that don't move can be kept while the law stays near. How few passes are enough? Nothing here comes from the package's fit: the learner is the benchmark's own, and the package took over the answer, one full pass and then eighths.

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

## When has a learner arrived?

**Answer, for one measured trait:** by its scores. Whether a start still moves is asked of the scores that its reads give, not of how many standard errors the law's numbers went. From 65 rounds on that rule passed no law that the one before it
stopped rightly. It missed a bar that we had fixed, and stays all the same, for the reason below.

**Compared.** Laws stopped after 17 to 260 rounds of an eighth, each against its own fit after 520 rounds, eight seeds of one trait in the small made-up cohort of the tests (400 people in the fit, 100 outside). Both rules judge the same laws.
Fixed before the run: the rule by scores goes if (1) it passes a law that loses more than .002 of r2, or (2) the fits it stops have an r2 more than .001 lower on average, or .005 in one.

| Rounds | Laws that lose more than .002 | Passed by scores, those among them | Passed by the numbers, those among them |
|---|---|---|---|
| 17 | 5 of 8 | 3, 1 | 0, 0 |
| 32 | 4 of 8 | 6, 3 | 6, 3 |
| **65** | **0 of 8** | **5, 0** | **6, 0** |
| 130 | 1 of 8 | 5, 0 | 6, 1 |
| 260 | 1 of 8 | 6, 1 | 6, 1 |

- **Bar 1 is missed.** The rule by scores passed laws that lose more than .002: up to .0073 at 17 rounds and .0055 at 32.
- **Bar 2 is met.** Where a fit stops at the first yes from 65 rounds on, r2 is .0001 lower on average and .0012 at most.
- **Why the rule stays:** the rule before it misses bar 1 as well, from 65 rounds on the new one is never worse, and no fit stops at 17. The bar should have asked only about the numbers of rounds at which a fit can stop.
- A single loss of .002 to .003 isn't clearly one: the same comparison also gives gains of up to .0036, which can only be chance. The one passed law at 260 rounds loses .0027.

Since then the package has stopped going on after 65 rounds, so the rule decides what a fit says of itself and no longer when it ends, and for a measured trait it asks about the average over the starts with a limit of .01. This table doesn't test that limit.
**Yes/no traits aren't answered here:** the fits we had made for them had wrong correlations between rare records, and don't count.

## Do more rounds help a trait that hasn't settled?

**No.** Going on for as long again, up to three times, changed r2 by -.0043 (standard error .0029): 15 measured traits of 10,000 people and 10,000 records, two seeds each, from the starts `few` and `many`, at c3b61781.
With another second start it had been -.0090 (.0043).

## Which second start?

**`many`, where one record in five acts.** From `wide`, where nearly every record acts and sizes differ by many orders, a strong trait's law comes to the same place, but at one step a round along a flat ridge. Four
measured traits with 100,000 people and 100,000 records, before and after e244fca1, which put `many` in the place of `wide`:

| Trait | Rounds with `wide` | With `many` | r2 less that of the true law, both starts, with `wide` | With `many` |
|---|---|---|---|---|
| `measured_1` | 520 | 65 | -.000, -.002 | +.002, -.002 |
| `published_1` | 260 | 65 | -.001, -.001 | +.002, -.002 |
| `weak_0` | 65 | 65 | -.006, -.010 | -.004, -.007 |

A fourth trait without any effect settled in 65 rounds too; its score varies by .0001 of the trait. Yes/no traits weren't among these.

## May a law begin on a part of the genome?

**Not a measured trait's: a part can mislead it for good.** It used to begin on 96 pieces of a large genome, about 100,000 records, and then got 65 rounds with everything. Two made-up traits
([`strong_on_weak`](../../averages/strong_on_weak.py)) with 15 strong records among many weak ones, 100,000 people and a million records, r2 as the mean of two seeds:

| The 15 strong records | A part, then 65 rounds with everything | A part, then 100 or 150 | Everything from the start |
|---|---|---|---|
| all in the first part | .5250 | .5282 | **.5317** |
| none in it | .5281 | | **.5240** |

The rule from before the numbers allows .005 in either case and asks for the way that stays within it in both. So everything from the start costs .0041 where the part holds none of them. It also saves the 25 to 49 seconds that
the first part took of the learning (967ab1c5). The r2 are from a53f83ef with the products of 6424fcc7. **Yes/no traits still begin on a part:** nobody has measured it for them.

## How many reads after the law is learned?

**As many as the chains need: four, then eight, sixteen and at most 32 more, of which only the last stretch counts.** After each stretch a fit looks at what its chains explain of the trait. It ends when that
is off by no more than 2.5 % or a quarter of its own posterior deviation, whichever is more. Two things make it off: how far the pairs of chains lie apart, and how far all of them have come since the stretch
began, for then they may still be on their way. It's the same rule for every size of study.

Fixed numbers don't do. Four reads are enough for 100,000 people (below), but with 1,000 people and the true law the chains start far from the size that the data ask for. Made-up traits, 1,000 people, how far
the score's slope lies from the exact one (true law) or from that after 60 + 64 reads (learned law), as a root mean square:

| Traits | 0 + 4 | 2 + 8 | By the rule | Off by more than .05: 0 + 4, 2 + 8, rule | Reads by the rule, mean |
|---|---|---|---|---|---|
| 48, true law, heritability .2 | .050 | .021 | **.017** | 8, 1, 1 | 12.7 |
| 32, learned law, the same traits | .008 | .009 | **.008** | 0, 0, 0 | 10.0 |
| 16, learned law, one record in 20 acting | .014 | .015 | **.015** | 0, 0, 0 | 7.0 |

The first row is a second count of the same 48 on the commit that brought the rule (47579ae8); the count before it, on the main of that morning, gave .014 and none off by more than .05, and the reads are from
that one. The other rows are from it too. **Not measured yet:** how many reads the rule takes at 12,000 and at 100,000 people.

r2 is the same to .0004 in all of them. At a heritability of .05 the data hardly say how large the score should be: the slope then differs by more than .05 in 2 and 9 of 16 traits by the rule, 3 and 8 with
2 + 8 reads, and longer reading changes r2 by less than .002.

### Four reads at 100,000 people

A measured trait's chains used to have ten reads of the genotypes under the learned law, and the first two didn't count. With so many people they have settled under that law while they learned it,
so nothing has to be left out.

The bar was fixed before the numbers: r2 at most .001 lower than with 2 + 8 reads on average, .0015 at the end of the mean's 90% interval and .005 in any trait, and at
most .01 fewer people with their true score in the 90% intervals. 100,000 people, 16 chains in pairs, measured traits. Left: eight traits that no earlier trial had
used, with 100,000 records. Right: whole fits of one trait with a million records, the mean of two seeds.

| Left out + kept | r2, 100,000 records | Worst trait | People held | r2, a million | People held |
|---|---|---|---|---|---|
| 0 + 1 | -.0029 (.0026) | -.0187 | -.021 | -.0015 | -.016 |
| 0 + 2 | -.0016 (.0012) | -.0087 | -.007 | -.0007 | -.005 |
| **0 + 4** | **-.0001 (.0008)** | **-.0036** | **-.001** | **-.0003** | **-.000** |
| 2 + 4 | +.0003 (.0005) | -.0017 | -.003 | -.0004 | -.000 |
| 0 + 8 | -.0000 (.0003) | -.0020 | -.001 | -.0001 | -.001 |

- **What each kind of record explains** is read from the same draws. With 0 + 4 reads its mean lies .20 of its posterior's deviation from that of 2 + 8, and to neither side.
- **At a million records** ten reads took 187 and 190 seconds on 16 processors of an EPYC 7763, learning 188 in the second fit. Four take two fifths of that.
- **Shorter learning isn't enough.** On six other traits 33 rounds in place of 65 lose .0015 of r2 (.0006), 17 lose .0063 (.0011).
- **Not shown:** yes/no traits, whose reads are counted apart, and chains that go on from an earlier fit's. And today's pieces: all of these reads took turns between two ways to cut the genome
  into pieces, and since 75a15846 there is only one. Nobody has repeated the table since.

`reads_after_learning.tsv` has every trait. To repeat it, take commit 94d2ebee, which has both scripts:
`python -m benchmarks.reads_after_learning COHORT STORE MINUTES` for the eight traits and `python -m benchmarks.reads_after_learning_whole COHORT OUT 100000` for the million.

## What this doesn't show

- Averages over traits: there is one draw of each, and each learned law comes from one chain.
- Yes/no traits, and larger numbers of records.

## Again

`schedules.tsv` has a row for each learned law, with its four numbers, their errors and both judging chains. In commit d74448e6, on 16 processors (AMD EPYC 7763):

    uv run --with msprime python -m benchmarks.simulate 100k 1 SOURCE
    uv run python -m benchmarks.law_test cohort SOURCE COHORT
    uv run python -m benchmarks.law_test products COHORT
    uv run python -m benchmarks.averages.learn_law COHORT OUT measured_0 published_0 quantitative --starts few wide --rounds 60 65/8 33/8 24 12 --last 60

The traits were drawn by an earlier version of `law_test`; we haven't checked that a fresh draw gives the same numbers to the last bit.
