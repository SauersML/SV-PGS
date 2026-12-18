# Where does benefit from structural variants get lost between the raw calls and the score?

<!-- version -->
*Made with 41ce36a2 (2026-12-17), the newest of 9 versions here.*
<!-- /version -->

**Answer.** Mostly in the law of the effects that a trait learns, as far as is known; four places have no number yet. Where structural variants (SVs) hold a tenth of the genetic variance, 0.1 in r2 is all they can bring. A measured trait with weak SVs lost .016 (standard error .002) of it, and a yes/no trait with 200 cases .010 (.002). Both were measured before today's learner, which hasn't been compared with and without SVs. With 1% cases the whole score reached an r2 of .11 where .18 was possible, and how much of that is due to SVs is being measured. Rare SVs that hit the same gene have no shared effect, which costs at most .009. Not telling the fit what an SV does to a gene costs about .005 (.001) of the .1, if effects follow function as strongly as published.

**One scale.** Each loss is given as the r2 with the true genetic value that is lost where SVs hold a tenth of the genetic variance. What share they hold in real traits isn't known. Losses of the whole score, SVs or not, can't
be put on that scale and say so. The rows overlap, so they don't add up. All numbers are from simulated traits.

<!-- losses -->
| Place | What is lost | Lost at a share of 10% | Known by | State |
|---|---|---|---|---|
| The learned law, measured traits, weak SVs | SVs as strong as a small variant bring .022 of the .038 that they could | .016 (.002) | measured | before today's learner; the same comparison on it is planned for 70 regions |
| The learned law, yes/no traits with few cases | The law is learned from too few cases | .010 (.002) | measured | before today's learner; what is known of SVs from other traits instead of this trait's own few cases |
| Rare SVs that hit the same gene | Every SV has an effect of its own, though SVs that break the same gene share .87 of their effect on its expression | .009 | calculated | 12,000 people, 1% cases and the SVs' own part are being calculated |
| What an SV does to a gene | Until b3506cd7 a biobank run knew an SV's length and whether it touches an exon, not whether a copy is lost or gained, nor promoters, enhancers or how much a gene tolerates. Every fit knows these since | .005 (.001) | measured | on main since b3506cd7. The loss is the one before it, with the true law; how much of it the learned law wins back isn't measured yet |
| Scores in another ancestry | Part of an SV's effect goes to a neighbour that is nearly the same record in the people in training and says nothing elsewhere | .005 | calculated | a law that knows that SVs act nine times as strongly gives nearly all of it back |
| SVs called in only some of the people | Who wasn't called gets the mean of their ancestry group, or the imputed SV's value where there is one, not what the neighbours say of the SV | .004 | calculated | none planned; the step before the fit stays as it is |
| The X chromosome | All of its variants are left out, SVs and others, so the whole score loses about 3% of its r2 too | .001 | calculated | being built; a man's one copy will count as two |
| SVs that change what a neighbour does | Effects add up in the model | .001 | calculated | not worth building |
| How sure one person's genotype is | The fit takes one r2 for each record, not a doubt for each person | under .0005 | calculated | not worth building |
| Copy numbers | Nothing: the number of copies is used as a number, up to 254 | under .0005 | read | none needed |
| Filters on frequency and quality in the fit | Nothing: both are 0 unless a study sets them | under .0005 | read | none needed |
| The same with 1% cases among 100,000 people | The whole law: how many records act, and what SVs and annotations do | .073 of the whole score | measured | before the learning step of 591f4350; the SVs' part of it is being measured (`benchmarks/averages/sv_in_law.py`) |
| The learned law, measured traits, today's learner | Everything that the law gets wrong, SVs or not | .005 of the whole score | measured | published spreads for the SVs' and the frequency's number are being tried |
| SVs that never reach the fit | Records that fail a filter of the call set, breakends and records with several alleles | not known yet | open | being counted (`benchmarks/sv_sites.py`) |
| People from other files | An SV is found again only if its position is the same to the base and so is its end or its length, or its bases. One that was called with other ends, or has its bases in one file and is called `<DEL>` in the other, counts as missing | not known yet | open | being counted (`benchmarks/sv_sites.py`) |
| Repeats | The alleles of a repeat are records of their own, each with its own effect; the length isn't used as one number | not known yet | open | to be calculated on public repeats |
| One strong rare SV in a trait with few cases | The likelihood of strong rare effects is off by more than .1 nats for 98 of 100 such records at 1% cases | not known yet | open | a new form of the likelihood is being chosen; then one such SV is planted in each trait |
<!-- /losses -->

`losses.tsv` has for every row what a perfect treatment gives, what the package gives, the setting, the commit, and the results or the function that the number comes from.

## The report of effects by type

It isn't on this scale, because nothing in r2 is lost when a report is wrong.

- **Too little for SVs.** In 20 made-up traits with 10,000 people the report gave SVs .69 (.15) of their true genetic variance; with the true law it was .91 (.10). Deletions had .67, insertions .74 and duplications .88. That was at b08edabc,
  before the learning step of 591f4350, and 14 of 22 fits hadn't settled.
- **Too sure.** Before measured traits were sampled, the 90% intervals held the deletions' share of the genetic variance in 34% of 59 traits ([`variant_effects`](../variant_effects)). The report gives no intervals until they hold.

## What no treatment brings back

- **Errors in the calls.** Calls that agree with the truth with an r2 of .95 keep .87 of the gain, with .8 about half and with .5 a fifth ([`sv_pays`](../sv_pays)).
- **SVs that nobody in training carries.** They can't be learned.
- **SVs that were called in few people and have no good neighbours.** Where half of the SVs were imputed badly and all were called in 23% of the people, they brought .004 of a possible .058 ([`called_svs`](../called_svs)).

## How to make it again

    python -m benchmarks.summarize sv_losses

makes the table from `places.toml` and the results it names. `benchmarks/sv_losses.py` has every calculation.
