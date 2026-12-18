# Do variants that break the same gene in the same way help each other in a polygenic score?

<!-- version -->
*Made with ff92a7e3 (2026-12-16), the newest of 4 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

*The question, the design and the rule were written down before anything was simulated. A later change says when it was made, and why.*

**Question.** Most structural variants (SVs) are too rare to be measured one by one, and one that nobody in training carries gets no
effect at all. But several of them may take away a working copy of the same gene. Can a score learn what they share and still give each
SV an effect of its own?

**The model.** The effect of one allele of variant j is what it does through its genes plus what is its own:

    b_j = sum over genes g of  w_jg c_g  +  d_j

`w_jg` is known: how many working copies of gene g one allele takes away or adds. The shared effects `c_g` and the own effects `d_j` each
have a learned density. With all `c_g` at 0 this is today's score, with all `d_j` of these variants at 0 it is a burden score. In the fit
each gene is one more record, whose dosage is the number of lost copies, or of added ones. Afterwards `b_j` is given for every variant in
the table of `w`, also for those that nobody in training carried, with its two parts beside it.

**What the data can't say.** If the people in training carry only one variant that breaks a gene, its column and the gene's are the same.
The fit then knows the sum, and the prior alone divides it. The same holds for a variant without a carrier: only `c_g` speaks for it, and
the spread of the own effects belongs into its uncertainty.

## What is known

From searches on 16 December 2026, abstracts and excerpts only:

- **The model is known from tests.** [MiST](https://research.fredhutch.org/content/dam/research/hsu/software/MiST.html) and
  [its successors](https://pmc.ncbi.nlm.nih.gov/articles/PMC5069155) split a rare variant's effect into a part shared by the gene and a
  random part of its own, and test both.
- **Scores with rare variants use one side of it.** [RICE](https://www.medrxiv.org/content/10.1101/2024.11.05.24316779.full.pdf),
  [FuncRVP](https://www.biorxiv.org/content/10.1101/2024.07.22.604535.full.pdf) and
  [DeepRVAT](https://pmc.ncbi.nlm.nih.gov/articles/PMC11525182) add burden scores of genes to a common score.
  [RareEffect](https://medrxiv.org/content/10.1101/2024.06.23.24309366) estimates an effect for each variant of a gene, or on request one for
  all its loss-of-function variants together.
- **Not found:** a polygenic score that learns both parts in one fit, or one that does so with SVs. That is no proof that none exists.
- **The possible gain is small on average.** [Burden heritability](https://pmc.ncbi.nlm.nih.gov/articles/PMC10614218/) of rare coding variants
  is about 1.3% of a trait's variance. Who carries such a variant can gain much more, so carriers are scored apart.

## Design

- **People:** the 120,000 simulated people of `sv_gain`, 20,001 of them held out. Their 10,000 records of 5 Mb stay and carry a
  heritability of 0.05, as in `sv_gain`.
- **Genes:** 100 genes with rare variants that break or double them, drawn anew. Numbers and frequencies follow
  [gnomAD 2.1.1](https://gnomad.broadinstitute.org/downloads#v2-constraint): half of the genes have at most 11 loss-of-function variants, one
  in twenty has 55 or more, and a typical variant has 1.5 carriers in 100,000 people. A quarter of the variants are SVs. Each variant is found in
  one ancestry group only, and many have no carrier in training. Beside this main design stands one in which all groups share a fifth of
  the variants.
- **Shared part:** `b_j = sqrt(rho) c_g + sqrt(1 - rho) d_j`, both drawn from the same density with a tenth of them not 0, so a single
  variant's effect has the same variance whatever rho is. rho is 0, 0.3, 0.7 and 1. In a fifth case rho is 0.7 and an added copy acts
  against a lost one. In a sixth, rho is 0.7 and a variant's own part is not 0 only where its gene's is, as if it acted through the
  gene's expression; the fit takes the two parts for independent all the same.
- **Which rho is realistic?** In the measured gene expression of 730 people, variants that break the same gene share 0.79 (0.63 to 0.89) of their effects' variance if they are SVs, and 0.73
  (0.55 to 0.86) if they are small ([`gene_sharing_expression`](../gene_sharing_expression/README.md); the common direction of all genes left out, as it is here). A second way of counting gives 0.70
  and 0.57. So 0.7 is the case next to them. SVs in introns share 0.05 and don't belong into a gene's column. How much of this carries over to a disease isn't known. Added on 17 December 2026, when cases and rule were long fixed; it changes neither.
- **Strength:** the genes' people x explained variance, per gene with an effect, is 1 (about what 100,000 people give for a
  real trait) or 10 (easy). The realistic one is reported first, with what a variant's own part adds to genes only at each strength.
  10,000 people train, and 99,999 for some traits, because rare variants have more carriers then.
- **Traits:** quantitative, and yes/no with 1,000 and with 200 cases.
- **Three scores from the same people:** own effects only, genes only, both. Each with the true prior and with the learned one.
- **Scored** in all held-out people, by ancestry group, and in those who carry a variant that breaks one of the genes, apart for variants
  without a carrier in training.

**A second set of genes.** All traits of a design share one draw of 100 genes. Its few common genes weigh in every one of them, and more
traits don't average that out. For the main case, realistic strength and rho 0.7, a second set of genes is therefore drawn, with as many
traits as the first. Both are shown side by side. If the differences between the scores agree within two standard errors they are pooled.
If not, the spread between the two sets is the uncertainty that is given, not the one over traits. This was written on 16 December 2026
while the first fits were running, before anybody had read a gain.

## What the best scores can reach, calculated before the first trait

`predicted_law.tsv` holds the r2 that own effects only, genes only and both reach under the true prior, for the design above. `gene_prediction.py`
calculates them without a fit: rare variants of different genes are unlinked, so each posterior mean is an integral over one gene. The numbers were known
before a trait was drawn; ten times as many simulated traits have since made them more precise. `predicted.tsv` holds the same for the genes and traits that were drawn. Own / genes / both, in everybody:

| Strength, people in training | rho 0 | rho 0.3 | rho 0.7 | rho 1 |
|---|---|---|---|---|
| 1, 10,000 of all groups | .093 / .039 / .093 | .084 / .077 / .100 | .081 / .163 / .167 | .085 / .241 / .241 |
| 10, 10,000 of all groups | .323 / .096 / .323 | .294 / .245 / .368 | .283 / .466 / .506 | .291 / .691 / .691 |
| 1, 10,000 Europeans, scored in Africans | 0 / .011 / 0 | 0 / .036 / .039 | 0 / .105 / .108 | 0 / .179 / .179 |

- **At realistic strength nearly all of the gain is the gene's.** At rho 0.7 a variant's own part adds .004 to genes only. What it does is protect the score where
  nothing is shared: at rho 0 genes only get .039 and own effects .093.
- **Whom no one in training resembles gains most.** Every variant belongs to one ancestry group, so a score from Europeans has nothing to say
  about the others' variants unless genes are in it.
- **Own effects only don't notice sharing.** Their r2 is nearly the same at every rho.
- **The first 32 traits at strength 1 are unlucky for sharing.** With 10,000 people of all groups and rho 0.7, `predicted.tsv` has .103 / .135 / .142 for them where new traits
  would give .085 / .162 / .164 on average. So their gain over own effects only should come out near .04, not .08. It says so before the fits, and it is the traits' luck, not the method's.
- **Learning two densities from 100 genes** costs about 0.01 of the genes' part at rho 0, which is why the limit was changed.

**What the new traits should show, written on 16 December 2026 at 20:45,** before the best scores were calculated for them and before any fit on them. They
are described in the next section. In r2 of the genes' part, at strength 1 with 10,000 people of all groups and rho 0.7:

- **Both beat own effects only by .083 under the true prior,** the mean over 400 sets of 100 genes (`predicted_spread.tsv`). In r2 of the whole trait that is about .0016, because these variants hold a
  fiftieth of its genetic variance.
- **One set of genes moves that by .013** (standard deviation), and 128 traits add an error of .012. So one set should come out between .05 and .12, the two sets
  within .05 of each other, and both together between .06 and .11.
- **A learned prior should get .06 to .07 of it.** In the exact small calculation it got between .7 and .9 of the true prior's gain. This is a judgement.
- **At rho 0 a learned prior should lose about .01** of the genes' part, .0002 in r2 of the whole trait, far less than the limit below.
- **The two sets are judged together.** One set on its own is no answer.

**What the best scores reach on the new traits as drawn, first set of genes, written at 21:05 and before any fit on them was read.** Standard errors over the 128 traits, paired for differences; from
`predicted.tsv` in [`gene_columns`](../gene_columns/README.md), where these traits' fits go too.

| 10,000 of all groups, strength 1 | Own effects only | Genes only | Both | Both less own |
|---|---|---|---|---|
| rho 0, everybody | .113 | .060 | .113 | 0 |
| rho 0, carriers | .124 | .064 | .124 | 0 |
| rho 0.7, everybody | .085 | .160 | .164 | .079 (.010) |
| rho 0.7, carriers | .075 | .155 | .164 | .089 (.017) |

So these traits are neither lucky nor unlucky for sharing. With .7 to .9 of this gain a learned prior passes point 2 of the rule in this set.

**The second set of genes, written at 21:53 and before any fit on its new traits was read:**

| 10,000 of all groups, strength 1 | Own effects only | Genes only | Both | Both less own |
|---|---|---|---|---|
| rho 0, everybody | .101 | .052 | .101 | 0 |
| rho 0, carriers | .102 | .056 | .102 | 0 |
| rho 0.7, everybody | .076 | .164 | .168 | .092 (.014) |
| rho 0.7, carriers | .084 | .208 | .211 | .127 (.023) |

**Both sets together, rho 0.7:** both less own .085 (.009) in everybody and .108 (.014) in the carriers, under the true prior.

**The rest of the genome counts for little.** It stays in the noise here, while a fit can take part of it out. With all of it taken out (`predicted_rest_removed.tsv`) the best r2 at strength 1 rises by .003 to .008,
and at strength 10 by .003 to .010. That is the most a fit can gain from it.

**In closed form**, for unlinked variants with normal effects: let a gene have m equally frequent variants, l = people x variance one of them explains,
L(x) = x / (1 + x) and k = rho + (1 - rho) / m. Own effects only reach the share L(l) of these variants' variance, genes only k L(k m l), and both reach
k L(k m l) + (1 - 1/m) (1 - rho) L((1 - rho) l). So for weak genes, genes only beat own effects only once rho is above 1 / (1 + sqrt m), .17 for 23 variants.
Both are never worse than either. The proof is the module `SharedGeneEffect` of [Descent](https://github.com/SauersML/Descent).
That a sum over a gene and single variants are two ends of one model is known ([SKAT-O](https://doi.org/10.1093/biostatistics/kxs014)); this only says how much a score gains.

## Which traits decide

At the realistic strength, trained on 10,000 people of all groups, rho 0 and rho 0.7 are decided by new traits only: **seeds 1000 to 1127 for the
first set of genes, seeds 2000 to 2127 for the second.** The limit and the four points of the rule below stay as they were, and so does the way the two
sets of genes are read together. The other cases keep their 32 or 16 traits, and point 3 looks at them too.

This was changed on 16 December 2026, after the calculation above had shown that the first 32 traits are unlucky for sharing, and before anybody
had read the gain of a fit or started one with a learned prior. Had those 32 looked good, nobody would have asked for more. Adding traits to them
would therefore tilt the answer. So the first 32 are fitted as planned and shown on their own, beside what was calculated for them, but they don't
count. What the best scores should reach on the new traits is calculated from the traits as drawn, and stands here before one of their fits is
read. The new traits decide whatever that calculation says, and their number doesn't change again.

## The rule, fixed before the first trait

Differences are paired by trait, in r2 with the true genetic value, or with the liability for yes/no traits, over 32 traits per case at the
realistic strength and 16 at the strong one, and over the new traits where they decide.
Gene columns come into the package if all of this holds with the *learned* prior:

1. At rho = 0, both is not worse than own effects only by more than the limit below.
2. At rho = 0.7, both is better than own effects only by more than two standard errors, in everybody and in the carriers.
3. In no case is both worse than the better of the other two by more than the limit.
4. A whole fit takes at most 2% longer.

**The limit is 2 / (people x heritability of the whole trait)**, for yes/no traits with the number of people that would say as much about a
quantitative one. Here it is 0.0033 for 10,000 people and a heritability of 0.06. A first version said 0.001 and 0.002. It was changed on
16 December 2026, before any trait was drawn, because an exact calculation showed that it could fail with nothing wrong: learning the two
densities from 100 genes costs about 1 / (people x heritability), however well it's done. These traits have an eighth of a genome's
heritability, so the same cost weighs eight times as much here. For a heritability of 0.5 the limit is 0.0004.

If this holds with the true prior but not with the learned one, the learning is what has to be repaired, and the columns wait for that.

## What the fits give with the true prior

These are the first 32 traits per case at strength 1 and 16 at strength 10. **They don't decide**: the learned prior on the new traits does. What they show is what
is there to be gained, and that a fit finds it. In r2 of the genes' part, everybody, fit (calculated for the same traits):

| Trained on 10,000, strength | rho | Own effects only | Genes only | Both | Both less own |
|---|---|---|---|---|---|
| all groups, 1 | 0 | .127 (.126) | .073 (.071) | .127 (.126) | -.000 |
| | 0.3 | .113 (.112) | .088 (.086) | .110 (.113) | -.003, standard error .003 |
| | 0.7 | .105 (.103) | .140 (.135) | .144 (.142) | **+.039, standard error .016** |
| | 0.7, second genes | .071 (.070) | .097 (.094) | .101 (.098) | **+.030, standard error .014** |
| | 1 | .088 (.085) | .197 (.184) | .197 (.184) | +.110, standard error .023 |
| all groups, 10 | 0 | .353 (.345) | .138 (.133) | .353 (.345) | -.000 |
| | 0.3 | .312 (.305) | .234 (.227) | .365 (.357) | +.053, standard error .013 |
| | 0.7 | .282 (.281) | .465 (.459) | .506 (.499) | +.224, standard error .029 |
| | 1 | .276 (.279) | .725 (.721) | .726 (.721) | +.450, standard error .035 |
| Europeans, 1 | 0 | .101 (.100) | .034 (.032) | .101 (.100) | +.000 |
| | 0.3 | .083 (.081) | .059 (.052) | .090 (.087) | +.007, standard error .005 |
| | 0.7 | .066 (.066) | .146 (.142) | .152 (.152) | +.086, standard error .031 |
| | 0.7, second genes | .077 (.077) | .160 (.154) | .160 (.157) | +.083, standard error .025 |
| | 1 | .065 (.064) | .255 (.252) | .255 (.252) | +.190, standard error .042 |

- **The fits do what was calculated.** Where nothing is shared, gene columns cost nothing; where much is shared, both gain what they should. So the way a fit
  works out the effects loses nothing. What a learned prior loses is still open.
- **The two sets of genes agree** at rho 0.7, .039 and .030 (`sets.tsv`). Together both gain .035 (.011), or .0009 (.0004) in r2 of the whole trait: in everybody it is little, because these variants
  hold a fiftieth of the genetic variance.
- **A variant's own part adds little to genes only at strength 1,** .004 (.004) at rho 0.7, and .041 (.014) at strength 10. At rho 0 it is worth .054 (.015) at strength 1:
  genes only lose where nothing is shared, both don't.

**Who carries such a variant** (`carriers.tsv`), at rho 0.7 and strength 1, trained on all groups. `kept` is the share of these variants' variance that the score explains:

| | People | Own effects only | Both | Both less own |
|---|---|---|---|---|
| Carriers | 2,085 | .105 | .155 | +.050 (.025) |
| Carriers, second genes | 2,303 | .075 | .103 | +.028 (.013) |
| Carriers, both sets together | | | | +.039 (.014) |
| Only variants never seen in training | 644 | 0 | .119 | +.119 (.056) |
| The same, second genes | 734 | 0 | .037 | +.037 (.018) |
| The same, both sets together | | | | +.078 (.029) |

- **How far and in which direction.** These variants really move a carrier by .095 standard deviations of the trait (root mean square), and the score moves them by .037, .012 further
  than with own effects only. The direction is right in 62% of the carriers whom these variants move, and in 73% if each counts by how far.
- **Variants never seen** move people by .032 where the truth is .091, in the right direction in 53%, or 68% counted by how far. With own effects only these people get nothing.
- **By ancestry, never seen, first genes:** admixed Africans .185 (.094), admixed Americans .120 (.061), Europeans .101 (.042), East Asians .093 (.060), South Asians .058 (.031). Second genes: between
  .010 (.017) in Europeans and .059 (.038) in East Asians. Which group gains most is not settled by this.
- **At strength 10** both keep .576 (.053) in the carriers and .400 (.057) in the never seen, own effects only .341 and 0.

Of these 1,152 fits 12 didn't converge. They stay in the means, and the converged ones stand beside them in `summary.tsv`. The yes/no traits are in [`gene_sharing_yes_no`](../gene_sharing_yes_no/README.md).

## Calculate the best scores again

The script that calculated `predicted_law.tsv`, `predicted_spread.tsv` and `predicted.tsv` has done its work and is no longer on main. It and its test are at commit 20f2a112:

    git checkout 20f2a1122ccc5aeed7f63b0cd10a5b1e77c51b34
    uv run python -m benchmarks.prior_study.gene_prediction law --out predicted_law.tsv
    uv run python -m benchmarks.prior_study.gene_prediction spread --out predicted_spread.tsv
    uv run python -m benchmarks.prior_study.gene_prediction cohort --set '' GENES 0 32 --set ', second genes' SECOND_GENES 0 32 --out predicted.tsv

The first two need no data. GENES and SECOND_GENES are the two cohorts that `benchmarks/prior_study/genes.py` writes.

The tables of the fits come from `benchmarks/prior_study/gene_gain.py`, which is on main.
