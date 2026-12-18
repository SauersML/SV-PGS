# What drives the time and memory of a fit, and can small fits predict a large one?

<!-- version -->
*Made with b833ed38 (2026-12-16), the newest of 6 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*Written before any fit of this folder. The two large fits in `predicted_runs.tsv` were running, and `seen` says what was known of them.
The rounds of `a` had ended a few minutes before, which was seen only afterwards; its search for other solutions was still running.*

**Answer.** The cost of simple steps can be predicted from small fits; the time of a whole fit cannot. What makes a large fit slow is how the search for the prior goes,
and that differs from trait to trait. The laws held in 31 of 48 checks (`check.tsv`, within 25%).

One step, at 10,000 people, 10,000 records and two cores, and the power with which it grows (`law.tsv`):

| | seconds | people | records | width of the LD | cores | checks held |
|---|---|---|---|---|---|---|
| reading and LD | 10 | 0.59 | 1.15 | 0.57 | -0.53 | 3 of 3 |
| the quickest factor of the LD | 0.20 | 0.25 | 1.14 | 1.45 | -0.29 | 3 of 3 |
| a product with the genotypes | 0.08 | 0.72 | 0.78 | none | -0.51 | 2 of 3 |
| a step with the factor | 0.19 | none | 0.74 | 0.58 | none | 3 of 3 |
| a sweep for the means | 0.06 | 0.44 | 1.35 | none | -0.47 | 1 of 3 |
| the prior, a round | 1.7 | -0.62 | 0.40 | none | -0.74 | 0 of 3 |
| one other solution | 0.4 | 1.7 | 1.9 | none | -0.86 | 0 of 3 |

- **The prior's law fails at every larger size**, by 1.4 to 2.8 times too little. It is also what broke the prediction for 100,000 people.
- **More cores help little at this size:** two traits took 145 and 103 s on one core, 72 and 89 s on two, 62 and 74 s on four, 52 and 70 s on eight, 76 and 67 s on sixteen. The accuracy was
  the same on any number of cores, to all five digits kept.
- **Six of 84 fits had not ended after 40 minutes**, while 72 took less than five. The laws cannot say so, because they are made of the fits that ended.

*Open again: seconds may be too long by chance.* After these fits it was found that threads which wait for each other can make a sweep many times slower, with
the same result to the bit. It shows here: at the same size a sweep for the means took 0.06 s in one fit and 1.3 s in another. So the failed laws for a sweep and for one other solution say
nothing certain about sizes. The six fits that didn't end are another matter. In five of them 67% to 90% of the 40 minutes went into the search for the prior. The sixth had one thread, so no
other to wait for; what it did in its last 38 minutes isn't known. Accuracy and counts (rounds, sweeps, forms) don't depend on any of this.

*What these numbers are not.* All fits here were forced onto the route over the LD band (`route`); by itself a fit chooses. They are from 2831ead6, and the ones by cores from b833ed38, before
later repairs of the search. The factor of the LD and the steps with it are gone since 8367a624, so those two rows describe older fits only. The largest size, 40,000 people and 40,000 records at once, has no finished fit. Nothing here was checked
beyond 40,000 records, so these laws give no time for a million.

**Question.** A fit reads the genotypes, then goes round between the means of the effects, the curvature of the evidence and the prior,
and at the end searches for other solutions. How do the seconds of each part grow with the people, the records, the width of the LD, the
share of causal records, the traits and the cores? If fits of a few minutes give that law, it says what a large fit will take. Where a large
fit takes longer than the law says, there is a cost that nobody knows.

**Two layers.** The seconds of a part are how often it does something times what doing it once costs. The cost of one time should depend on
sizes alone, and is fitted from the small fits. How often depends on the trait and on the path of the search, and is counted.

| Part | Counted | What one time should cost |
|---|---|---|
| reading and LD | once | people x records x width |
| curvature: the factor of the LD | forms | records x width^2, no people |
| curvature: its solves | forms x products x columns | records x width x columns, no people |
| curvature: products with the genotypes | products | people x records x columns |
| means | sweeps | records x width, and a smaller part people x records |
| prior | objectives | records, no people |
| search for other solutions | 65 solves and their sweeps | as for the means |

**What is expected to fail.** (1) The LD of more people is wider, because a correlation counts as LD from a limit that falls as 1/people, so
the parts "without people" grow with them all the same. (2) The factor of one and the same matrix has taken 12 to 33 s within a single fit.
(3) More signal needs more sweeps and more forms, so the counts grow with the people.

## Design

- **One cohort**, simulated as in `speed_100k`, with the same density of records: 40,000 people and 5,000 more to be scored, 40,000 records.
  Smaller sizes are its first people and its first records, so nothing but the size changes.
- **From one middle size, one knob at a time:** 10,000 people, 10,000 records, LD blocks at most 2,048 wide, 1% causal, one quantitative trait,
  two cores. People 2,500 to 40,000, records 2,500 to 40,000, width 512 to 8,192, causal share 0.1% to 10%, traits 1 to 8, cores 1 to 16.
  The heritability is 0.25 for each 100,000 records, so a causal record explains as much at every size: people x explained variance of one is
  2.5 at the middle size, and in the large fits 1.5 and 5.
- **Four random orders** in the search for other solutions instead of 64. What one costs is the question here.
- **Each fit gives three answers:** its accuracy in the people held out, its seconds by part with the counts, and whether it was accepted.
- **All of one knob on one machine**, one fit after the other, upwards for one trait and downwards for the next. Three traits each.

## The rule, fixed before the first fit

The law of a part is a product of powers of the knobs, by least squares on the logarithms, from the fits with at most 20,000 people and
20,000 records and one knob moved. It holds if it is within 25% of three sizes that had no part in it: 40,000 people, 40,000 records, and both at
once. For the large fits, a part outside `low` to `high` is a miss: the page then names the cause or says that it is unknown. Wrong predictions
stay in the table.

## Where the two predictions came from

**30,000 people: 900 s predicted, 894 s observed. This is a weaker success than it looks.**
- *Seen before:* the reading (108 s) and seven rounds, 172 of the 458 s of all rounds.
- *Copied, not derived:* how the rest of the path goes. The same trait had been fitted before by an older version (b68b8537), and the prediction
  took over its number of forms (11, one of them on about 940 columns) and its one long plan of the prior.
- *Counted:* the search for other solutions, 65 solves of 0.9 s and nine sweeps of 0.45 s each.
- *Errors that cancelled:* the rounds took 28 s more than predicted and the search for other solutions 44 s less.

So the 900 s show that the same trait takes the same path twice. They say little about a trait or a size that nobody has fitted.

**100,000 people: 3,730 s predicted (2,700 to 5,100), 13,658 s observed. The prediction failed, and the run was not what the package does by itself.**
Its script had forced the route over the LD band. Left alone, a fit of this size works on the genotypes, where one pass takes a quarter of the time (1.07 s against 4.4 s, 84a23460).
Reading and curvature came out as predicted. The prior and the search for other solutions took far longer, and the whole fit was done twice.

| band forced | predicted | observed |
|---|---|---|
| reading and LD | 260 | 260 |
| curvature | 1,750 (1,300 to 2,400) | 1,986 |
| prior | 650 (400 to 1,000) | 5,107 |
| search for other solutions | 810 (500 to 1,400) | 3,091 |
| the whole fit a second time, on the genotypes | not foreseen | 2,740 |

- *The prior* made nine plans instead of four or five, and they cost more: 283 s each without annotations, 1,135 s each with them, instead of 150 s.
- *The search for other solutions* made about 355 solves instead of 65. Why is unknown.
- *The second fit* is what the package does by itself. With reading it takes 3,057 s: 317 s up to the first round, 1,186 s of rounds (curvature 883, prior 235,
  means 67) and 1,554 s of search for other solutions. It opened none of the prior's penalty weights, and 8 of 16 were never tried, so its prior was cheap.

**Why the first fit was rejected.** Its search stopped without a certificate, because the trials could not be judged.
- *Without annotations* it stopped at a remaining gain of .49 nats; .0078 is allowed. Its last trials promised .026 nats and were known to .08 at best.
- *With annotations* all 8 states it tried had no certified value. At three small steps the evidence rose, but a line integral missed its tolerance. Then a plan promised 1,829 nats
  and went a hundred times too far.
- In both stages together 13 states had no certified value, 9 of them because of a line integral and 4 because of the determinant.
- *The second fit was no better.* It ended .83 nats below the best place of the rejected one; the two routes themselves differ by .23 at the same start. Its search for other solutions ended unresolved as well, and that
  alone would have rejected it.

The commit is older than several repairs of the search, so today's code may take another path. The fit had been predicted from four rounds, because no finished
fit of this size gave a path. Three assumptions carried it:
- *A sweep costs what it costs at 30,000 people.* That holds for a sweep over the stored LD. A sweep over the genotypes reads the people:
  0.60 s at 30,000 and 0.91 s at 100,000 (84a23460). The search for other solutions used the first kind of cost.
- *The prior's plans cost the same at both sizes*, because no people occur in them. This is the one that failed.
- *About 22 forms.* It was 30.

## Again

The script has left main with the experiment. `f1518758` still holds it, and `fits --help` lists the other knobs:

    git checkout f1518758
    uv run --with msprime==1.4.5 python -m benchmarks.time_law cohort WORK
    uv run python -m benchmarks.time_law fits WORK people > rows.tsv
    uv run python -m benchmarks.time_law tables benchmarks/results/time_law

## Why the same factor takes 1 s one time and 70 s another

**Our own threads wait for each other. When two of them share a processor, all the others compute in vain until those two are done. With each
thread on a processor of its own, the slow factors are gone.** This is the second thing that was expected to fail. The package no longer makes this factor
(since 8367a624), so it needs no such rule for its threads.

One band of three blocks of 3,333 records was factored again and again on 16 processors, one thing changed at a time (`factor.tsv`, summary in
`factor_arms.tsv`). The determinant was the same every time, so the quick ones did the whole work. On a full machine (EPYC 7763, load 74 to 121),
the settings taking turns, 12 factors in each cell and 24 in the last column; median and slowest in seconds:

| | nothing beside it | beside one busy program | beside two | a second factor at the same time |
|---|---|---|---|---|
| 15 threads, moved by the system as it likes | 4.0 (67) | 3.1 (72) | 14 (70) | 49 (70) |
| 15 threads, each on a processor of its own | 1.1 (1.5) | 1.3 (1.9) | 1.7 (2.0) | 12 (25) |
| 8 threads | 1.2 (1.7) | 1.2 (1.7) | 1.4 (3.0) | 2.1 (30) |

- *Where the time goes:* into LAPACK's Cholesky step, `spotrf`. In it the threads wait for each other many times a call, and they compute while they wait.
- *Who takes the processors:* mostly we do. In a factor of 26 s with nothing beside it, our threads together waited 28 s for a processor, while all other
  programs used 2.8 s on our 16. That two threads shared one is concluded from this, not seen directly.
- *What it is not* (second run, 9a2e9299): new memory, a parallel loop right before the factor, or how the waiting threads go to sleep. None of these removed
  the slow ones.
- *Quieter machines show less of it:* on an EPYC 7702 (first run, 8eabc60f, 25 factors in each setting) the median was 1.4 s, and still single factors took up to 11 s.
- *What stays:* two fits that each take all processors of the same machine still hold each other up, less than before. Give each its own processors.

**What a whole fit gained depended on the machine.** With 30,000 people and 100,000 records, two fits before and two after took 568 and 562 s against 563 and 576 s: no
gain, because on that machine the factors had been even before (6.7 to 7.0 s). Both pairs ran at the same time on the same machine. The scores are the same to the last bit. With 2,500 people on two processors it was no
gain either: one trait took 143 and 77 s without it, 144 and 74 s with it, taking turns on one machine. Two older fits with 30,000 people on full machines lost up to
277 s, and up to 616 of 2,595 s, measured against as many of their own quickest factors. Those are upper limits, because other programs ran there as well.

*Limits.* The band is made up. Its LD is so strong that the first attempt at each factor fails and a second one is made, so a factor here is two
attempts; the fits needed one. Only one width was measured.

*Again.* The factor and its script have left main, since the curvature no longer factors a band. The last commit that can keep the threads in place is `0df02630`:

    git checkout 0df02630
    uv run python -m benchmarks.factor_spread --rounds 25 > factor.tsv
