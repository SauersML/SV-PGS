# Where does benefit from structural variants get lost between the raw calls and the score?

<!-- version -->
*Made with 536c2f70 (2026-12-18), the newest of 10 versions here.*
<!-- /version -->

**Answer.** With 100,000 people the largest gain depends on the trait. Where structural variants (SVs) hold a tenth of the genetic variance, 0.1 in r2 is all they can bring. A trait with cases gains most if related traits
are learned together: .003 to .004, if they share a quarter of their effects, and under half of that if they share a tenth. Main has a first step of it. For a measured trait that is .001, and an effect that rare
variants share when they hit the same gene is worth .002 in the SVs, .009 in all variants together. The X chromosome is worth .001. A law of the effects that is learned from one trait alone costs .001 or less. The biobank run's limits on frequency cost SVs next to nothing, but its .01 for small variants cost a measured trait's whole score .005, nearly all of it in variants that break a gene. Since 45cafc8a those have the SVs' limit, and by calculation .0002 is still lost.

**Corrected on 18 December:** this page had the shared effect within a gene in first place, with .008. That took all of the SVs' variance to lie in rare SVs that break a gene. By the published burden heritability those hold about a fifth of it.
The old number is now a limit. So are two other rows that rested on a worst case: SVs that were called in only some of the people, where no SV was taken to have an imputed partner, and SVs that change what a neighbour does.

Three places could be larger, but only their limit is known. If every repeat acted by its length, one number for the length would bring a measured trait up to .007; in a trial it was .006 with true genotypes and .001 with imputed ones. SVs that were called in under a quarter of the people cost it up to .004. And calls from short reads lack half of the common SVs that long reads
find, which is worth up to .012; nothing in a fit can bring those back. What passes a call set's own filters does reach the fit. Somebody outside the study who has no called SVs loses up to .010 with a model that was fitted with them. One place has no number yet.

**How to read it.** Every number is a part of the whole score's r2 with the true genetic value, for a heritability of .23 (measured traits) or .11 on the liability scale (yes/no traits), and counts only what comes from SVs that hold a tenth
of the genetic variance. The first line says how much SVs bring there at all, so a small number at 1% cases can still be a large part of it. "Limit" is no gain: it is the most that could be lost there under an assumption that nobody has tested. Three rows are
for all variants and say so. A gain is what a perfect treatment adds to what main does today; in a row with "yes" it is what was lost before. Rows overlap, so they don't add up. They are ranked by the largest of their four gains, limits left out. In brackets is the
standard error; a gain without one is calculated, and assumptions can move it more than any error shown here, and `?` isn't known. All numbers are from simulated traits. What share SVs hold in real traits isn't known. The heritabilities are
medians of published traits.

<!-- losses -->
| | Place | What is lost | Measured trait | 20% cases | 5% cases | 1% cases | On main | Next |
|---|---|---|---|---|---|---|---|---|
| | *What SVs bring under the true law, each trait by itself* | | .0219 | .0058 | .0028 | .0009 | | |
| 1 | Related traits | Traits that share effects are fitted one by one, and only their finished scores are added up. Learning all of them together would confirm effects that one trait can't show alone. Here a quarter of the effects is shared | .0015 | .0029 | .0035 | .0039 | in part | chains that fit all traits together. In that study, at its heritability of .48, they win 56% of what main leaves open at 20% cases and 68% at 1.1%, though two of ten families get nothing. At .11 relations are harder to find, so it may be less there; that level is run next. Not in the package yet |
|  | The same, a tenth shared | How much is left if related traits share less | .0008 | .0011 | .0014 | .0016 | in part | none of its own |
| 2 | Rare variants that hit the same gene | Every variant has an effect of its own, though SVs that break the same gene share .87 of their effect on its expression | .0016 (.0001) | .0009 (.0001) | .0003 (.0001) | .0001 | no | small variants that break the gene have to share too, SVs alone bring a fifth of it; being built |
|  | The same, if all of the SVs' variance lay in such SVs | The SVs' whole tenth of the genetic variance in rare SVs that break a gene | limit .0082 (.0005) | limit .0047 (.0005) | limit .0017 (.0003) | limit .0003 (.0001) | no | none of its own |
|  | The same for the whole score, all variants | Not only the SVs' part, a quarter of the variance of such genes | .0090 (.0004) | .0050 (.0004) | .0019 (.0002) | .0004 (.0001) | no | the same work. It pays mostly by small variants |
| 3 | The X chromosome | All of its variants are left out, SVs and others, so the whole score loses about 3% of its r2 too | .0011 | .0002 | .0001 | 0 | no | being built; a man's one copy will count as two |
| 4 | The law of the effects, learned from one trait alone | How many SVs act and how strongly is learned from too little | .0002 | .0007 | limit .0008 | limit .0004 | no | one common law won back .019 (.009) of the whole score, .007 (.003) without the two weakest traits, but only because all eight follow the same true law. Real traits need a law of their own around a common one (`benchmarks/averages/join_laws.py`), which is being tested; .0015 to .003 of the whole score is calculated for it. At 1% cases the loss is measured once the fits of yes/no traits are repaired |
|  | The same for the whole score, all variants | Not only the SVs' part. It is the loss against the true law, so the most that a law shared by many traits could win, not what it would win | .0009 | .0032 | limit .0048 | limit .0034 | no | not worth building for measured traits. At 5 and 1% cases it is open until the fits of yes/no traits are repaired and have been run |
| 5 | People whose SVs were called in another way | A model finds its SVs in somebody's files by position and end, length, ID or bases. One that was called with other ends, or that has its bases in one file and is called `<DEL>` in the other, counts as missing | .0002 | .0001 | 0 | 0 | no | not worth building: the small variants beside an SV tell nearly all that such a record would |
| 6 | Limits on frequency and quality in the fit | The package has none. Since bfbc9aee the biobank run's template leaves out SVs with a frequency under .0001 or an r2 under .1 | .0001 | 0 | 0 | 0 | no | to be lowered once the variants of a gene share an effect |
|  | The same for the whole score, all variants | The template leaves out small variants under .01, and until 45cafc8a nearly all that break a gene went with them. Since then those have the SVs' limit, and since ad8b9ce9 one letter that makes a stop, three in ten of them, is recognised too | .0052 (.0003) | .0022 (.0002) | .0010 (.0001) | .0004 | yes | none needed. .0002 is left for a measured trait, but .0017 in a run on plain files whose IDs don't end in the two alleles. All of it is calculated. The lower limit adds about 7,800 variants on chromosomes 1 to 22 by gnomAD's exomes, scaled from 243 on two of them |
| 7 | How sure one person's genotype is | The fit takes one r2 for each record, not a doubt for each person | 0 | 0 | 0 | 0 | no | not worth building |
|  | SVs called in only some of the people | Who wasn't called gets the mean of their ancestry group, or the imputed SV's value where there is one, not what the neighbours say of the SV | limit .0037 | limit .0007 | limit .0002 | 0 | no | none planned; the step before the fit stays as it is |
|  | SVs that change what a neighbour does | Effects add up in the model | limit .0009 | limit .0002 | limit .0001 | 0 | no | not worth building |
|  | Repeats | The alleles of a repeat are records of their own, each with its own effect; the length isn't used as one number | limit .0072 | limit .0020 | limit .0010 | limit .0003 | no | again once traits share a law, which would learn whether lengths matter and could take the cost away. Then only for repeats that were called: with imputed ones there is nothing to gain |
|  | Effects of haplotypes | Every record has an effect of its own. What the haplotype around a missing SV knows of it beyond the records nearby isn't used | limit .0008 | limit .0002 | limit .0001 | 0 | no | not worth building. To be measured again only if repeats with 2 to 4 alleles turn out to matter for a trait |
|  | Calls that fail the call set's filters | Common SVs that long reads found and for which a list of short-read calls has only one that fails. A call that passes reaches the fit, but for X and two records with more than 254 copies | limit .0008 | limit .0002 | limit .0001 | 0 | no | not worth building. Failed deletions are hardly ever real; insertions that fail because too many people have no genotype are in about half of the cases |
|  | SVs without a call | Short reads have no call, or only a loose end, for half of the common SVs that long reads find. Most of these lie in tandem repeats | limit .0115 | limit .0030 | limit .0015 | limit .0005 | no | nothing in the fit can bring them back. It takes calls from long reads, or imputing them from people who have some |
|  | People whose files have no SVs | A model that was fitted with SVs has their effects in them, and not in the small variants beside them. Somebody without called SVs gets the mean for each, and is scored worse than by a model that never saw an SV | limit .0135 (.0005) | limit .0036 (.0001) | limit .0017 (.0001) | limit .0006 | in part | small variants beside a missing variant speak for it (on main); a choice of their own for files from arrays, which have few of them |
|  | One strong rare SV in a trait with few cases | The likelihood of strong rare effects is off by more than .1 nats for 98 of 100 such records at 1% cases | ? | ? | ? | ? | no | fits of traits with one such SV planted (`benchmarks/averages/planted_svs.py`), hours, after the likelihood's new form. Matters to the few carriers and hardly to r2, so it isn't run for this ranking |
|  | What an SV does to a gene | Until b3506cd7 a biobank run knew an SV's length and whether it touches an exon, not whether a copy is lost or gained, nor promoters, enhancers or how much a gene tolerates. Every fit knows these since | .0048 (.0008) | ? | ? | ? | yes | why one trait loses by the annotations is being looked at. Alleles that replace other bases got the wrong stretch in b3506cd7; repaired in 9380c77e, whose tests pass |
|  | Scores in another ancestry | With one law for all records, part of an SV's effect goes to a neighbour that is nearly the same record in the people in training and says nothing elsewhere. A law that knows that SVs act more strongly gives nearly all of it back, and every trait learns that now | .0046 | .0008 | .0003 | 0 | yes | what is left with today's learned law isn't measured |
|  | Copy numbers | Nothing: the number of copies is used as a number, up to 254 | 0 | 0 | 0 | 0 | nothing to do | none needed |
<!-- /losses -->

`losses.tsv` has for every row how the number was found, whether it was measured at this size or worked out from another, the commit, and the results or the function that it comes from. `rare_genes.tsv` is the
calculation behind the rows on genes (`python -m benchmarks.gene_ceiling`), and `repeat_length.tsv` the one behind the row on repeats (the lines `LENGTH` of `python -m benchmarks.repeat_length`).

## Which SVs are missing before the fit

Deletions and insertions that assemblies of long reads found in 32 unrelated people (HGSVC2) are real. The table says what gnomAD v4.1, a list of short-read calls from 63,000 people, has at their places. Every SV counts by the standard
deviation of its genotype, as if all of them acted alike. *By chance* is the same for places moved by 20,000 and 200,000 bases. With so few people only SVs from about 1.5% frequency on are seen.

<!-- missing -->
| SVs that long reads found | Number | A call that is kept | *by chance* | Only calls that fail | *by chance* | Only a loose end, or nothing |
|---|---|---|---|---|---|---|
| all | 98,024 | .44 | *.02* | .04 | *.01* | .53 |
| deletions under 100 bases | 15,487 | .29 | *.01* | .06 | *.00* | .66 |
| of 100 to 999 | 17,417 | .50 | *.02* | .06 | *.03* | .44 |
| of 1,000 to 9,999 | 4,490 | .78 | *.12* | .02 | *.02* | .19 |
| of 10,000 and more | 481 | .80 | *.31* | .05 | *.03* | .15 |
| insertions under 100 bases | 20,034 | .48 | *.02* | .05 | *.00* | .48 |
| of 100 to 999 | 33,040 | .46 | *.02* | .02 | *.00* | .52 |
| of 1,000 to 9,999 | 6,731 | .12 | *.01* | .00 | *.00* | .88 |
| of 10,000 and more | 344 | .04 | *.01* | .00 | *.00* | .96 |
| in a tandem repeat | 68,439 | .38 | *.02* | .05 | *.01* | .57 |
| elsewhere | 29,585 | .59 | *.02* | .02 | *.01* | .40 |
| with a frequency 1 to 5% | 49,013 | .44 | *.02* | .03 | *.01* | .54 |
| with a frequency over 5% | 49,011 | .44 | *.02* | .04 | *.01* | .52 |
<!-- /missing -->

- **The reader loses almost nothing.** On chromosomes 1 to 22 all records that pass the list's own filters reach the fit, but for two with more than 254 copies (`dropped.tsv`). X and Y hold 4% of what all records would bring.
- **A failed call is seldom a lost SV.** The filters drop 920,000 of 2.15 million records. If those were right they would hold three times as much as the others, but of the common deletions with too many missing genotypes long reads
  found only .02, where they found .68 of those that pass. Insertions are the exception: .53 against .82 (`failed_calls.tsv`, frequencies over 5%).
- **A call at the place isn't always the same variant.** Only .20 of the SVs have one that is kept and whose frequency is within a factor of two. In tandem repeats, where many lengths lie at one place, it is .12, elsewhere .41.
- **Not seen here:** duplications as such, inversions, and rare SVs, which are most of all records.

`python -m benchmarks.sv_sites` made these from the public lists: `slim` and `dropped` for gnomAD's, then `real` for both together.

## What was measured at other sizes

These are larger, because the traits had less to learn from. All but the first and the last were measured before the learning step of 591f4350.

- **8,000 people, an SV that acts is as strong as a small variant that acts:** where SVs hold a tenth of the genetic variance, a fit that knows the true law gains .038 (.004) from them and one that learns it .028 (.003). The learned one is .010 (.002)
  behind, where it was .016 before. With acting SVs three times as strong, and fewer of them, the two gain .040 and .039, and SVs that do nothing cost .0006 (.0005). 49 studies, fits at 0e9b6f0e; the gain with the true law comes from
  [`sv_grid`](../sv_grid), from people drawn in the same way but not the same ones. A gain is the difference between two fits, so the true law's isn't an upper limit. The same fit with another seed moves by .002 to .003.
  `attainable.tsv` has these and the studies of evolved traits, with the people times the heritability of each: 170 to 440. A measured trait with 100,000 people has 23,000, spread over the whole genome. None of these studies is near that,
  so what a learned law costs there is in the table above, not here.
- **SVs aren't weak in those studies.** 11 of about 40 SVs act there and 100 of about 5,800 small variants. So an SV has 16 times the variance that another record can be expected to have, or 7.6 times where SVs hold a twentieth.
- **The published spread of the SVs' strength, given to the learner:** it gains .0023 (.0009) with many acting SVs, .0006 (.0005) with few strong ones, .0014 (.0005) in both together, and nothing (.0001, .0004) where no SV acts (`weak_svs.tsv`).
  In 864 other made-up traits (4358dbc75) the same spread gained .0023 (.0006) where an SV has nine times the variance of like records, and lost .0017 (.0007) where it has no more than they have. So it isn't used for single traits.
- **10,000 people, 200 cases:** where SVs hold a tenth of the variance, .010 (.002) of the .038 that they could bring was lost ([`sv_pays`](../sv_pays)).
- **100,000 people, 1% cases, one piece of the genome:** withdrawn. An r2 of .107 where the true law reaches .18 stood here, from b08edabc. Fits of yes/no traits on processors have had wrong tables since 07be93f8, so neither number
  counts. Both, and how much of the loss is due to SVs, are measured again after the repair (`benchmarks/averages/sv_in_law.py`).
- **100,000 people, eight weak measured traits, one piece of the genome:** the SVs' part of r2 was .350 with the learned law and .400 with the true one (0100921d). The row on the law is worked out from this one.

## The report of effects by type

It isn't on this scale, because nothing in r2 is lost when a report is wrong.

- **Too little for SVs where a trait says little.** In 37 made-up measured traits with 10,000 people the report gave SVs .83 (.05) of their true genetic variance, and deletions .74 (.08); under the true law it was .97 (.07) and .88 (.10). What
  they lack goes to small variants, mostly in weak traits. With 100,000 people no loss is seen in nine traits: 1.05 (.06), and 1.00 (.07) for deletions, under the true law 1.00 (.05) and .95 (.08). A loss of a tenth could still hide there
  ([`ranges_by_type`](../ranges_by_type)).
- **Too sure.** Before measured traits were sampled, the 90% intervals held the deletions' share of the genetic variance in 34% of 59 traits ([`variant_effects`](../variant_effects)). The report gives no intervals until they hold.

## What no treatment brings back

- **Errors in the calls.** Calls that agree with the truth with an r2 of .95 keep .87 of the gain, with .8 about half and with .5 a fifth ([`sv_pays`](../sv_pays)).
- **SVs that nobody in training carries.** They can't be learned.
- **SVs that were called in few people and have no good neighbours.** Where half of the SVs were imputed badly and all were called in 23% of the people, they brought .004 of a possible .058 ([`called_svs`](../called_svs)).

## How to make it again

    python -m benchmarks.summarize sv_losses

makes the table from `places.toml` and the results it names. `benchmarks/sv_losses.py` has every calculation.

The scripts behind the files here have left main. All of them are at one commit, and each says at its top what it needs:

    git checkout 752d542303
    python -m benchmarks.gene_ceiling --out rare_genes.tsv      the rows on genes
    python -m benchmarks.repeat_length PANEL                    the row on repeats: `repeat_length.tsv` has its lines `LENGTH`
    python -m benchmarks.sv_sites real LONG_READS GNOMAD        `long_reads.tsv` and `failed_calls.tsv`, after `slim`; `dropped` makes `dropped.tsv`

The rows on limits and those on people outside the study come from later ones:

    git checkout b4d9c4bb7a
    python -m benchmarks.gene_limits --out limits.tsv
    git checkout 4eb9673002
    python -m benchmarks.called_twice PANGENIE GATKSV PANEL PED --out called_twice.tsv
    git checkout 362a72e787
    python -m benchmarks.called_twice PANEL GATKSV PANEL PED --out panel.tsv      chromosome 22 alone; writes `panel.each.tsv` too
    python -m benchmarks.neighbours_told panel.each.tsv --out neighbours_told.tsv

The count of small variants that break a gene, and the fits with the published spread, after `sv_grid places` has made its places:

    git checkout 722f9e8a7d
    python -m benchmarks.gene_breaking chr21 chr22 --out gene_breaking.tsv
    git checkout 0e9b6f0e
    git checkout d5bfafdcee -- benchmarks/sv_grid.py
    git checkout 722f9e8a7d -- benchmarks/weak_svs.py
    python -m benchmarks.weak_svs FOLDER/panel PLACES 0 STUDY ...     `weak_svs.tsv`

The trial with the length of repeats needs two files from later commits:

    git checkout 752d542303
    git checkout 1c0169e4b1 -- benchmarks/repeat_length_scores.py benchmarks/estimated_genotypes.py
    python -m benchmarks.repeat_length_scores PANEL OUT --traits 100-499

`repeat_length_scores.tsv` has its lines `ARM`, and `repeat_length_imputed.tsv` those with `KNOWN`. It ran in four parts of 100 traits.

At the first of these, `benchmarks/averages/sv_in_law.py` and `benchmarks/averages/planted_svs.py` stand too. They learn laws for yes/no traits, have no result on this page yet, and come back when those fits are repaired.
