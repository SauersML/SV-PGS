# What does a published score add to a cohort's own people, and what if they were in its study?

**Answer.** The score's own accuracy, and nothing beyond it, where the study has ten times as many people. With 1,000 own people alone a measured trait gets an r2 of .077 (.015) with the true
genetic value of new people, with `--published-score` .553 (.012), and the score by itself .553 (.012). If a tenth of the people held out were in the study behind the score, the
accuracy looks .026 (.001) better than it is; if all of them were, .298 (.015). **The ranges are too narrow with a score:** the 90 % range holds the true value of .72 (.06) of new people.

**Question.** `sv-pgs fit --published-score` takes a score that others made and learns how much it counts, beside the effects of the own people. How much more accurate are the scores of new people, and
how wrong is the accuracy if the own people were in the score's study?

A tenth of a genome with a tenth of the people: 300 million base pairs, 400,000 records, 1,180 causal ones, a heritability of .5; 10,000 people in the published study, 1,000 own ones, 2,000 new ones. For each
independent piece of the genome that is as much as 100,000 and 10,000 people have on a whole one. Ten measured traits. The study is one of the same trait in people of the same ancestries, so its score fits
as well as one can. Numbers are means over the ten traits with their standard errors.

| score of new people | r2 with the true genetic value | r2 with the trait | the same, a tenth of those held out in the study | the same, all of them in it | slope of the truth on the score | share within the 90 % range |
|---|---|---|---|---|---|---|
| own people alone | .077 (.015) | .037 (.008) | .037 (.008) | .035 (.007) | 1.13 (.17) | .86 (.01) |
| the published score alone | .553 (.012) | .265 (.012) | .291 (.011) | .567 (.012) |  |  |
| **own people and the score** | .553 (.012) | .265 (.012) | .291 (.011) | .563 (.012) | .96 (.01) | .72 (.06) |
| the same, a tenth of the own people in its study | .553 (.012) | .265 (.012) | .291 (.012) | .563 (.013) | .92 (.01) | .65 (.05) |

- **Gain over the own people alone: .476 (.013). Over the score alone: -.0004 (.0011), so none that can be seen.** What the fit adds here is the scale: the score comes out in the trait's own unit.
- **People in both** make the accuracy look better, by about a tenth of its value for each tenth of those held out. In new people a tenth costs -.0002 (.0008), so nothing that can be seen, though the score's weight is
  .023 (.002) larger.
- **The ranges** hold between .39 and .92 of the true values with a score, trait by trait, and .86 (.01) without one. Why isn't known yet.
- 10 of ten fits without a score settled, 9 with one, 9 with one and a tenth of the people in both. The others count like all.

**What this doesn't say:** nothing about yes/no traits, about a score of a related trait, or about one from people of other ancestries.

## Made with

The package of f4c55a60 and the script of 138912ec, which has left main since; seed 20261218; made-up people, for whom `msprime` 1.4.5 is needed. About 4 hours on 16 cores. Every fit is a row of `traits.tsv`.

```
python -m benchmarks.published_gain cohort FOLDER
python -m benchmarks.published_gain fit FOLDER 0 10
```
