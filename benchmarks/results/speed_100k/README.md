# How long does a whole fit of 100,000 people take, and where does the time go?

<!-- version -->
*Made with 7b27ce2f (2026-12-18), the newest of 50 versions here.*
<!-- /version -->

**Answer.** With 7b27ce2f a whole fit of one quantitative trait of 100,000 people with a million records takes 4.0 minutes. For 12,000 people it takes 2.8 minutes with a million records and 12.4 with 5 million.
These are one fit each on 16 cores of a busy EPYC 7763, and hold 10.1, 4.5 and 17.1 GB of memory. For 100,000 people with 5 million records the newest fit is that of 52df082f, 11.5 minutes (`results/limits`).

**With 12,000 people the score is weak and its intervals are too narrow.** r2 with the genetic part is .036 with a million records and .031 with 5 million, where 100,000 people give .326 with a million. The 90% intervals hold
.899 of the genetic values of new people with a million records, but only .835 with 5 million. With 100,000 people they hold .868.

**Earlier versions, by size.** On 16 cores of a busy EPYC 9534 a whole fit of one quantitative trait of 100,000 people took 41 minutes with 5 million records (c8c78b21), 16 with 2 million (a53f83ef), 5.6 to 5.8 with a
million and 1 with 100,000 (both 8508695d). The sizes above a million are one fit each. Of the 41 minutes, learning the law of the effects and sampling the posterior take 16 each, hashing the genotypes' files 4 and
reading them 2. At its highest the process holds 44 GB of memory with 5 million records, 19 with 2 million, 10.5 with a million and 3 with 100,000, and 2.8 of the 44 are mapped files that the system can take back. In all these fits the law settled at the first try. How far each part is from what the hardware
allows is in `results/limits`.

**Five times the records took 7.5 times as long.** The fit of 5 million took 2,471 seconds, and two of a million at the same version 327 and 333. Those had a quieter machine (load 12 to 30, not 47 to 85), and one fit can't
tell the load from real growth. The forecast made from the million before the run was 28 to 37 minutes, too low; the memory stayed just below its forecast. `results/limits` has both side by side. The 2 and the 5 million hold the million's records and
its trait with other records around them, so the same effects are harder to find: r2 with the genetic part is .327, .315 and .300. All r2 from a53f83ef on are provisional until the prior that 5896ce25 changed
has been checked.

**From 2d45d552 to 8508695d the fit became 1.6 times as fast.** In turns on one machine a million records took 346 seconds at 8508695d, 549 at 2d45d552 and 337 at 8508695d again. With 100,000 records it was 59 and
84, one fit each. r2 with the genetic part is .3263 and .3267, and .5113 and .5127. One of the steps between them is a repair of the tables of products within each piece. In turns on another machine c8c78b21, which has it, took
327 and 333 seconds for a million, and a53f83ef without it 453, with the same scores in every digit; with 100,000 records it was 59 and 78.

At 591f4350 five traits of the 100,000 records settled in 65 rounds. Three have r2 of the genetic part .707, .923 and .552, where the true law gives .707, .925 and .555, and one without any genetic part gets a score
that is next to nothing. The trait of all earlier fits here gets .514, where the last version that searched for its prior had .458 after 921 seconds (c5a4da47) and the fastest one .427 after 298 to 375
(17da1483). At b08edabc that trait and the weak one hadn't settled when the fit gave up, after 520 rounds and 182 seconds, with r2 .512 and .545. Each trait is one draw. A yes/no trait still
searched for its prior in these versions.

**f948bbdf takes 1.3 times as long as 2d45d552.** In turns on one machine a fit of a million records took 696 seconds at f948bbdf, 506 at 2d45d552 and 614 at f948bbdf again. With 100,000 records it was 101
and 79, one fit each. The scores are as good: r2 with the genetic part is .3265 and .3267, and .5120 and .5127. The sampling got faster, 271 and 242 seconds in place of 294, with 16 chains over two layouts of
the pieces in place of 32 over one. Learning the law got slower, 322 and 289 seconds in place of 121. It makes 65 rounds on the whole genome in place of 16, but more than half of the difference is the tables of products
within each piece: 980 in both versions, 145 and 127 seconds in place of 24, with 6 of the 15 threads at work in place of 13. That is what c8c78b21 repaired.

**967 and 593 seconds for a million records aren't one gain.** The first are 76b07aec on an EPYC 7763, the second 2d45d552 on an EPYC 9534, and both ran beside other programs. The same fit of 2d45d552 took 481, 506 and 549 seconds at lower loads. Learning took 370 and 133 seconds: the
newer version begins on a tenth of the genome, and it settled, which the older one had not after 65 rounds. The sampling makes the same reads with as many chains in both and took 491 and 338, so about a third of its
time went with the machine and with faster loops, and these fits can't tell the two apart.

**While the prior was searched for, no fit of 100,000 people converged.** With 100,000 records and one quantitative trait a whole fit took 6 minutes on 16 cores of a busy machine once the sweeps went
through pieces of 1,024 records, and 10 on a slower and busier one; the version before them took 35 on the first machine. At 1c515e1e it took 28 minutes, and 3.8 hours with the same scores at 8d4c36ac. What it lacked was the average over the trait's other solutions: 64 orders found 66 of them, and the average was still moving. With 30,000 people one simulated trait
with 1,000 causal records took 15 minutes to converge (f614e62c), and 28 on an older processor (8d4c36ac, with the same r2). Another draw of 1,000 causal records took 43 minutes on a third
processor. With 10,000 causal records the fit wasn't done after 55 minutes, and with 100 not after 52. All that finished were told to solve from the LD band, which the package no longer does. A
disease that 10% of the people have took 21 minutes, and one that 1% have got no score at all (84a23460, and again at 5b690bb7). At ddc6839d it gets one, after 91 minutes with 100,000 people.

**Where the 28 minutes go.** Reading the data takes 248 seconds, the rounds of the three searches 366 (40% of them the curvature of the evidence, 39% the effects' means, 21% the prior's own
work), and the search for other solutions 1,034. That last part makes 827 of the fit's 950 sweeps over the genotypes, each of 1.1 to 1.2 seconds, and it can't just be cut short: after 0, 4, 16,
32 and 64 orders r2 with the genetic part is .417, .421, .422, .423 and .425, while the weight of the heaviest solution falls from .996 after 4 to .894 after 64. Since b5d6f555 the data are read
faster too. Alone, with the file in memory, that step took 7.4 seconds for the same people and records, where it took 242 within the fit at 1c515e1e, and 4.0 for half of the records.

**Pieces make the whole fit six times faster.** Three fits took turns on one busy machine: 344 seconds with the pieces (17da1483), 2,092 without them (1d86522e), and 357 with them again. The search for
other solutions took 95, 1,758 and 105 seconds, the rest of the fit 249, 334 and 252. On a quieter machine of the same kind it was 313 seconds in all. The scores differ a little (r2 with the genetic
part .4271 and .4227), by less than another random seed makes them. None of these fits converged. The 10 minutes above are those of ddc6839d on an older
processor, 576 seconds; it searches the prior from one start, the other two from three. Versions from 156b8488 on weren't timed here: they search from three again and choose the weights by a repaired criterion.

**Between those two, on busy machines.** The six fits from efbcce2e to 892c1401 have the same people and trait. With the same random seed they make the same 943 sweeps and the same scores (r2 with the
genetic part .4227), so their seconds can be compared, but every one ran beside other programs. Two more random seeds at 892c1401 give .4293 and .4259: between two single fits a difference of .007 is
chance. Since the orders of the search for other solutions are solved side by side (6e4ae5e7), that search took 2,030 seconds in place of 1,180 on the same kind of processor (892c1401 against
fccbc62f, one fit each), the rest of the fit 13% longer, and the peak was 12.7 GB in place of 7.0. All six left penalty weights untried. Where the fit names them, all eight annotations' are among
them, so those fits didn't use the annotations.

**A curvature from few directions halves the rounds.** Prepared by a few directions of the people, made once in 51 seconds, the curvature of the evidence took 118 seconds in place of 440, and the
rounds 349 in place of 698 (8367a624 against 4dad22be, one fit each, one after the other on the same machine). The scores agree to 1e-7 of their standard deviation.

**Trying every penalty weight, and learning the frequency slope first, both raise r2 here and both cost time.** The same people and trait; no fit converged.

| Compared | r2 with the genetic part | Seconds, whole fit | Seconds, the prior's own work |
|---|---|---|---|
| no end before every weight was tried (6c3a1565 against de1bdd7f) | .4315 to .4573 | 1,668 to 5,377 | 24 to 3,613 |
| slope over allele frequency learned first (290714df against 7bcf469c) | .4315 to .4446 | 2,234 to 3,555 | 35 to 922 |
| the same with another seed for the fit's random numbers | .4333 to .4543 | 2,152 to 4,303 | 35 to 883 |

The first pair ran side by side on one machine, the slope's versions on two machines of the same type, so those seconds are rougher. The learned slope was -.448 with both seeds, and the simulation's is -.38, which was also
the centre of its prior, N(-.38, .5^2). The package has a narrower one by now, which wasn't measured here. All of this is one trait: it says what these changes cost at this size and not whether they help other traits. 6c3a1565 isn't in the
package. All four versions are older than the repair of V, the criterion by which the weights are chosen.

**Diseases with few cases end, slowly, and none converged.** The same 100,000 people and records at ddc6839d. The cases are the people with the highest values of the quantitative trait. Three fits ran beside each
other on one machine, each on 16 cores, with a peak of 11 to 19 GB.

| Cases | In the fit | Minutes | Of them the effects' means | r2 with the genetic part | Best logistic ridge |
|---|---|---|---|---|---|
| .5% | 509 | 75 | 70 | .064 | .050 |
| 1% | 1,015 | 91 | 73 | .101 | .082 |
| 3% | 3,012 | 18 | 13 | .142 | .140 |

Set beforehand: every fit ends within five hours, and none is below ridge regression. Both held. Ridge was told a heritability of .05, .1 and .2, and the best of the three counts, which favours it. This is one draw of one trait, so it says
what such a disease costs and not which method predicts better. A small fit made first to try the program went the other way: with 214 cases among 2,000 people r2 was .002, and ridge had .022.
This version searches the prior from one start. Later ones use three, so these times are too short for them.

**Genotypes or band.** Until 6382431a the package timed one sweep over the people's genotypes and one over the band, and took the faster way. At 84a23460 and 16 cores a sweep took .5 seconds over the
genotypes of 30,000 people and 10.2 over the band; with 100,000 people it was 1.1 against 4.4. The fits marked in the notes left out that choice, so their seconds say what the band costs. Now every
fit goes over the genotypes. The 3.8 hours were two fits: the first, on the band, ended uncertified and was refused, and the second began again from the start over the genotypes. Another fit of
100,000 people was in its second search when it was stopped after 3.5 hours on 64 cores (61903549), and it lacked two of the changes named below.

From e76de5bb on, a fit began with one variance for all effects, and only from 3881309b on does a quantitative trait get a second start. The two commits measured in between (67d3b701, 71a71c53)
end uncertified, and on the trait that took 15 minutes r2 with the genetic part is .215 instead of .259. Those rows say "no" under `converged`, and their time isn't that of a finished fit.

Of the 15 minutes on the band, 8 are the rounds of the three searches (44% of them the curvature of the evidence, 21% the effects' means, 35% the prior's own work and the
rest), 2 are reading the data, and 5 are what follows, nearly all of it the search for other modes. With 4 orders in place of 64 that last part is short and the
fit takes 13 minutes, but it is a worse fit: its scores differ from the full one's by .16 of their standard deviation, and r2 with the genetic part is .242, not .259.

**The seconds of the other rows of `100k` don't hold for main.** They are older than one or more of three changes: the sweep over the genotypes that reads the
int8 codes on every core (a3e7abe5), the threaded solve with the band's factor (0c052506) and the processor that a fit leaves free (ff9871f4). Of the rows of `100k` and `linked`, those of f614e62c, 8d4c36ac, 84a23460, 5b690bb7, 67d3b701, 71a71c53, dbd8cb3e, 9ee16522 and 1c515e1e have all.
Only 1c515e1e also has fc62f468, which lets a kernel's threads sleep while they wait for each other. Before it a fit on a busy machine could take much longer than on a quiet one.

**Goal.** A whole fit of one quantitative trait of 100,000 people that converges in 10 minutes on 16 cores, then in 3. With 100,000 records both are reached for traits whose law settles. With a million the first is reached at 2d45d552 and from a53f83ef on, in all fits, and the second in none. With 2 and 5 million neither is.

**Compared.** Fits at different commits over one simulated cohort, `100k`: 100,000 records on 35 Mb, 1,000 of them causal, one draw. Its heritability is .05, but the covariates take
out the differences between the ancestries, and .016 is left beyond them: a perfect score would have r2 .020 with the trait. Some fits take only its first 30,000 people. The other traits (`causal` other than 1,000, `cases`, or a note that says so) belong to the same people and
have the same heritability. `linked` is another cohort of 30,000 with a stretch of 6 Mb in strong long-range LD, as beside a centromere. `2k` is a small cohort like it, to try the command. `panel` has a million
records from real haplotypes, six chromosomes of the public 1000 Genomes panel, and its trait 5,000 causal ones. Five rows are about memory alone, from the cohort `wide` of the prior study: their prior was given, so they had nothing to search.

**How to read it.** The fits stopped after different numbers of rounds, so their totals can't be compared. In five rounds main (0693bad7) took 1,497 seconds and
another outer loop (5b0175a8) 1,633; main's 6,011 seconds are 16 rounds. Two loops needn't be equally far after five rounds either.
`seconds_rounds` leaves out reading the data (`seconds_stage0`) and whatever came after the last finished round (`seconds_after`).
`converged` is about the whole fit: a fit that was stopped has "no", also where its searches had converged.
In c6063aeb all three searches converged too, but it had made only 25 of up to 65 solves of the search for other modes when it was stopped after 65 minutes of them.

## What this doesn't show

- What more than 5 million records cost, or another draw of a million. The 2 and the 5 million are one fit each, on machines with different loads.
- Fits with real LD. Beside 122 unrelated people of European ancestry from 1000 Genomes, over 114 windows of 2 Mb and variants with a frequency of 5% or more, as many simulated ones have
  slightly too much LD within 50 kb (mean r2 .208 where the people have .190, 20 to 50 kb apart), as much at 50 to 100 kb (.108 and .114) and too little beyond (.043 and .062 at 100 to
  200 kb, .009 and .023 at 200 to 500 kb). They have 878 such variants a megabase where the people have 2,147. `benchmarks/ld_reach.py` makes this comparison.
- Small differences. Nearly every row is one fit, the processors differ, and other programs ran on the same machines: the factor of one LD matrix took
  between 7 and 39 seconds within single fits.
- Several traits in one fit, or whether a trait that takes long does so in every draw: each kind of trait is one or two draws.
- How good the scores are. The finished fits were scored on 10,000 other people, but one trait of a kind decides nothing.

## Make a row again

```
uv run --with msprime==1.4.5 python -m benchmarks.speed fit 2k WORK
uv run --with msprime==1.4.5 python -m benchmarks.speed fit 100k WORK --people 30000 --commit COMMIT --minutes 105
uv run --with msprime==1.4.5 python -m benchmarks.speed fit 100k WORK --people 30000 --traits 8 --cases 0.01 --orders 4
OPENBLAS_NUM_THREADS=1 uv run python -m benchmarks.speed size svpgs COHORT SVPGS.npy --people 12000
uv run python -m benchmarks.summarize
```

The first is the small version: one to two minutes on 8 to 16 cores. It converged up to 84a23460. At e76de5bb its scores are better, but it isn't certified: the evidence
has no value yet for a prior that has narrowed to one variance. The second makes a row of the table; without `--people` it takes all
100,000. It needs Linux and 16 cores. With LD blocks of this width the fits took up to 41 GB of memory, and simulating the cohort takes 8 to 10 minutes, 39 GB of memory and 11 GB of disk. Both
check the cohort's checksum before they fit. The third fits eight diseases together, each with causal records of its own and 1% cases; without `--cases` the
traits are quantitative. `--orders 4` cuts the search for other modes from 64 orders to 4. The fourth fits the trait `quantitative` of a kept `panel` cohort (COHORT, made as below) and prints one line with
the seconds, the memory and r2; SVPGS.npy gets the scores. Without `--people` it takes all 100,000. The last makes `summary.tsv`. For the rows with a note on the seed, 1 or 2 was added to what `fit_model.cohort_seed`
returns.

`speed.py` never forces the band, so it doesn't repeat the rows whose note says that it was forced.

A commit that isn't in main has a tag: `git fetch origin tag experiment/speed_100k/COMMIT`. Rows whose note names `--blas-threads` were started with that
option by their commit's own `benchmarks/scale_fit.py`; `speed.py` runs them with the factor on one thread. The rows of `wide` come from
`benchmarks/prior_study`. Those of `panel` are the trait `quantitative` of the cohort that `python -m benchmarks.panel_parts PARTS WORK chr17 chr18 chr19 chr20 chr21 chr22` and `python -m benchmarks.panel_cohort PARTS OUT` make in 22 minutes on 16 cores (15 GB). `python -m benchmarks.panel_cohort PARTS WIDER --around OUT --records 5000000` adds records to it up to 5 million, for the same people and the same trait, in 27 minutes (15 GB). The traits of `law_test` are those of `benchmarks/law_test.py`. Each is one
`fit_model.write_model` on the 100,000 training people. `sv-pgs fit` makes two fits since 16f2b948, one of them on four fifths of the people.
