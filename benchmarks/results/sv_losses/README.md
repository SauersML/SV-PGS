# Where does benefit from structural variants get lost between the raw calls and the score?

<!-- version -->
*Made with 1ff43f65 (2026-12-17), the newest of 8 versions here.*
<!-- /version -->

**Answer.** With 100,000 people two places are worth most among those that have a number, and which one depends on the trait. Where structural variants (SVs) hold a tenth of the genetic variance, 0.1 in r2 is all they can bring. A
measured trait gains most, up to .009 (no error yet), if rare variants that hit the same gene share an effect; at 20% cases that is .004. A trait with fewer cases gains most if related traits are learned together: .003 at 20 and 5% cases and
.004 at 1%, if they share a quarter of their effects, and under half of that if they share a tenth. Main has a first step of it. SVs that were called in only some of the people cost a measured trait .004. A law of the effects that is
learned from one trait alone costs .001 or less. Four places have no number yet.

**How to read it.** Every number is a part of the whole score's r2 with the true genetic value, for a heritability of .23 (measured traits) or .11 on the liability scale (yes/no traits), and counts only what comes from SVs that hold a tenth
of the genetic variance. The first line says how much SVs bring there at all, so a small number at 1% cases can still be a large part of it. "Limit" is no gain: nothing is measured there, and the number is the most that could be lost under an assumed ceiling. One row is
for all variants and says so. A gain is what a perfect treatment adds to what main does today. Rows overlap, so they don't add up. They are ranked by the largest of their four gains, limits left out. In brackets is the
standard error; a gain without one is calculated, and assumptions can move it more than any error shown here, and `?` isn't known. All numbers are from simulated traits. What share SVs hold in real traits isn't known. The heritabilities are
medians of published traits.

<!-- losses -->
| | Place | What is lost | Measured trait | 20% cases | 5% cases | 1% cases | On main | Next |
|---|---|---|---|---|---|---|---|---|
| | *What SVs bring under the true law, each trait by itself* | | .0219 | .0058 | .0028 | .0009 | | |
| 1 | Rare variants that hit the same gene | Every variant has an effect of its own, though SVs that break the same gene share .87 of their effect on its expression | .0087 | .0035 | .0013 | .0002 | no | small variants that break the gene have to share too, SVs alone bring a quarter of it; being calculated with five times the genes, an error, and 20 and 5% cases of their own |
| 2 | Related traits | Traits that share effects are fitted one by one, and only their finished scores are added up. Learning all of them together would confirm effects that one trait can't show alone. Here a quarter of the effects is shared | .0015 | .0029 | .0035 | .0039 | in part | chains that fit all traits together. In that study, at its heritability of .48, they win 56% of what main leaves open at 20% cases and 68% at 1.1%, though two of ten families get nothing. At .11 relations are harder to find, so it may be less there; that level is run next. Not in the package yet |
|  | The same, a tenth shared | How much is left if related traits share less | .0008 | .0011 | .0014 | .0016 | in part | none of its own |
| 3 | SVs called in only some of the people | Who wasn't called gets the mean of their ancestry group, or the imputed SV's value where there is one, not what the neighbours say of the SV | .0037 | .0007 | .0002 | 0 | no | none planned; the step before the fit stays as it is |
| 4 | The X chromosome | All of its variants are left out, SVs and others, so the whole score loses about 3% of its r2 too | .0011 | .0002 | .0001 | 0 | no | being built; a man's one copy will count as two |
| 5 | SVs that change what a neighbour does | Effects add up in the model | .0009 | .0002 | .0001 | 0 | no | not worth building |
| 6 | The law of the effects, learned from one trait alone | How many SVs act and how strongly is learned from too little | .0002 | .0007 | limit .0008 | limit .0004 | no | one common law won back .019 (.009) of the whole score, .007 (.003) without the two weakest traits, but only because all eight follow the same true law. Real traits need a law of their own around a common one (`benchmarks/averages/join_laws.py`), which is being tested; .0015 to .003 of the whole score is calculated for it. At 1% cases the loss is measured once the fits of yes/no traits are repaired |
|  | The same for the whole score, all variants | Not only the SVs' part. It is the loss against the true law, so the most that a law shared by many traits could win, not what it would win | .0009 | .0032 | limit .0048 | limit .0034 | no | not worth building for measured traits. At 5 and 1% cases it is open until the fits of yes/no traits are repaired and have been run |
| 7 | How sure one person's genotype is | The fit takes one r2 for each record, not a doubt for each person | 0 | 0 | 0 | 0 | no | not worth building |
|  | Repeats | The alleles of a repeat are records of their own, each with its own effect; the length isn't used as one number | ? | ? | ? | ? | no | minutes of calculation on public repeats (`benchmarks/repeat_length.py`), waiting for a machine. Could reach the top three |
|  | SVs that never reach the fit | Records that fail a filter of the call set, breakends and records with several alleles | ? | ? | ? | ? | no | a count in public call sets (`benchmarks/sv_sites.py`), waiting for a machine. Reaches the top three if about a tenth of the SVs' variance is dropped |
|  | People from other files | An SV is found again only if its position is the same to the base and so is its end or its length, or its bases. One that was called with other ends, or has its bases in one file and is called `<DEL>` in the other, counts as missing | ? | ? | ? | ? | no | the same 3,202 people called twice (`benchmarks/sv_sites.py`), an hour, waiting for a machine. Could reach the top three, but only for people outside the study |
|  | One strong rare SV in a trait with few cases | The likelihood of strong rare effects is off by more than .1 nats for 98 of 100 such records at 1% cases | ? | ? | ? | ? | no | fits of traits with one such SV planted (`benchmarks/averages/planted_svs.py`), hours, after the likelihood's new form. Matters to the few carriers and hardly to r2, so it isn't run for this ranking |
|  | What an SV does to a gene | Until b3506cd7 a biobank run knew an SV's length and whether it touches an exon, not whether a copy is lost or gained, nor promoters, enhancers or how much a gene tolerates. Every fit knows these since | .0048 (.0008) | ? | ? | ? | yes | what the learned law gains from it is being measured. Alleles that replace other bases got the wrong stretch in b3506cd7; repaired in 9380c77e, whose tests aren't back yet |
|  | Scores in another ancestry | With one law for all records, part of an SV's effect goes to a neighbour that is nearly the same record in the people in training and says nothing elsewhere. A law that knows that SVs act more strongly gives nearly all of it back, and every trait learns that now | .0046 | .0008 | .0003 | 0 | yes | what is left with today's learned law isn't measured |
|  | Copy numbers | Nothing: the number of copies is used as a number, up to 254 | 0 | 0 | 0 | 0 | nothing to do | none needed |
|  | Filters on frequency and quality in the fit | Nothing: both are 0 unless a study sets them | 0 | 0 | 0 | 0 | nothing to do | none needed |
<!-- /losses -->

`losses.tsv` has for every row how the number was found, whether it was measured at this size or worked out from another, the commit, and the results or the function that it comes from. `rare_genes.tsv` is the
calculation behind the first row (`python -m benchmarks.gene_ceiling`).

The four places without a number stand in the order of what it takes to get one, the cheapest first.

## What was measured at other sizes

These are larger, because the traits had less to learn from. All but the last were measured before the learning step of 591f4350.

- **8,000 people, SVs as weak as small variants:** the fit gained .022 (.004) from SVs where .041 (.004) was possible. With SVs of 10 times that strength it gained all ([`sv_grid`](../sv_grid)).
- **10,000 people, 200 cases:** where SVs hold a tenth of the variance, .010 (.002) of the .038 that they could bring was lost ([`sv_pays`](../sv_pays)).
- **100,000 people, 1% cases, one piece of the genome:** withdrawn. An r2 of .107 where .18 was possible stood here, from b08edabc. Fits of yes/no traits on processors have had wrong tables since 07be93f8, so neither number
  counts. Both, and how much of the loss is due to SVs, are measured again after the repair (`benchmarks/averages/sv_in_law.py`).
- **100,000 people, eight weak measured traits, one piece of the genome:** the SVs' part of r2 was .350 where .400 was possible (0100921d). The row on the law is worked out from this one.

## The report of effects by type

It isn't on this scale, because nothing in r2 is lost when a report is wrong.

- **Too little for SVs.** In 20 made-up measured traits with 10,000 people the report gave SVs .69 (.15) of their true genetic variance; with the true law it was .91 (.10). Deletions had .67, insertions .74 and duplications .88. That was at b08edabc,
  before the learning step of 591f4350, and 14 of 22 fits hadn't settled.
- **Too sure.** Before measured traits were sampled, the 90% intervals held the deletions' share of the genetic variance in 34% of 59 traits ([`variant_effects`](../variant_effects)). The report gives no intervals until they hold.

## What no treatment brings back

- **Errors in the calls.** Calls that agree with the truth with an r2 of .95 keep .87 of the gain, with .8 about half and with .5 a fifth ([`sv_pays`](../sv_pays)).
- **SVs that nobody in training carries.** They can't be learned.
- **SVs that were called in few people and have no good neighbours.** Where half of the SVs were imputed badly and all were called in 23% of the people, they brought .004 of a possible .058 ([`called_svs`](../called_svs)).

## How to make it again

    python -m benchmarks.summarize sv_losses

makes the table from `places.toml` and the results it names. `benchmarks/sv_losses.py` has every calculation.
