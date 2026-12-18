# How far is each part of a fit from what the hardware can do?

<!-- version -->
*Made with 52df082f (2026-12-18), the newest of 11 versions here.*
<!-- /version -->

**Answer.** About seven times. A whole fit of a measured trait of 100,000 people with a million records takes 184 seconds where 16 processors of the same machine need about 25 to move its bytes and do its
arithmetic, by an estimate that is good to a factor of two. The largest parts above the limit are the genotypes times the residuals and the steps (51 seconds, 15 times), what happens between the
loops and around them, mostly on one thread (37 seconds), and the tables of the records' products (31 seconds, 9 times). The draws of the effects and the reading take 3 times their limits. With 5 million records a newer version takes 687 seconds, 7 times the limit. On a graphics card the
products are within 3 times their limit; the draws are 37 times above it for 100 traits and 310 times for one.

A part's limit is the longer of two times: its bytes over the bandwidth of where they come from, and its instructions over what the machine can do in a second. The ratio is the measured time over the limit.
The goal for each part of a read is a ratio of 3.

**What is measured and what is counted.** The seconds are measured, on busy machines and with the commit in `whole_fits.tsv` and `limits.tsv` behind each. The bytes and instructions are counted from the code and the size
of the genotypes in memory, by hand: 6.31 GB for a million records of 100,000 people, 60 % of the records with a minor allele below 1 %. The processor has counted one part so far, the genotypes times the residuals and the steps (below): 1.1e10 row additions for a million records, where 8e9 are taken here. The limits of whole fits use the
memory's bandwidth and the arithmetic that the same job measured on its machine, beside the other programs there; those of the other tables use `machines.tsv`.

**A row addition** is the unit of the products: one person's (or one shared row's) numbers for all chains, added to another row. For a million records it is taken as 4e9; the memory that the genotypes take says it lies between
2.1e9 and 6.3e9. A visit of a record in the draws reads its line of 1,024 products, 2 bytes each, and about 300 bytes of its own, and takes about 500 instructions of 32 bytes; for a yes/no trait about 1,200. A read makes eleven visits: ten passes and the trades
between neighbours. The limit of the genotypes from the disk is their unpacking, 10 s for a million records, which was measured by itself on 16 threads and is written as instructions. The sum of the parts of a read is not a whole read: the parts are medians.

## A whole fit of a measured trait, part by part

16 processors of an EPYC 9534 with 128 cores. 2d45d552 and 8508695d ran in turns at a load of 60 to 67, and so did a4d992b6 and 6cd1f14a, at 79 to 92. All fits settled at the first try. r2 with the genetic part is .3267, .3263, .3267 and .3261 for
a million records, and .5127 and .5113 for 100,000 with the first two. A million records need 9.8 to 10.2 GB. 6cd1f14a had three fits, of 179, 184 and 194 seconds, and the middle one is here; the others had one each:

<!-- fits measured 1000000 -->
| Part | 2d45d552, s | 8508695d, s | a4d992b6, s | 6cd1f14a, s | Processors busy, of 16 | Limit, s | Ratio |
|---|---|---|---|---|---|---|---|
| Reading and packing the genotypes | 52 | 25 | 19 | 21 | 5.9 | 8 | 2.7 |
| Sums with covariates and trait | 19 | 14 | 10 | 10 | 12.5 | 0.48 | 21 |
| Learning: tables of the records' products | 25 | 25 | 21 | 21 | 13.2 | 2.4 | 8.6 |
| Learning: draws | 33 | 23 | 19 | 19 | 7.6 | 4.8 | 3.9 |
| Learning: genotypes times residuals and steps | 26 | 49 | 33 | 33 | 14.1 | 2.1 | 16 |
| Learning: other loops | 5 | 9 | 3 | 3 | 6.8 | 0.55 | 6.1 |
| Learning: between the loops | 41 | 31 | 20 | 12 | 1.0 |  |  |
| Sampling: tables of the records' products | 0 | 12 | 10 | 10 | 12.7 | 1 | 9.5 |
| Sampling: draws | 177 | 23 | 24 | 10 | 9.1 | 3.7 | 2.7 |
| Sampling: genotypes times residuals and steps | 87 | 66 | 39 | 18 | 13.7 | 1.4 | 14 |
| Sampling: other loops | 8 | 14 | 4 | 2 | 7.4 | 0.42 | 4.4 |
| Sampling: between the loops | 48 | 22 | 15 | 5 | 1.1 |  |  |
| The rest: start, digest, files, the model | 28 | 26 | 17 | 20 |  |  |  |
| **Together** | **549** | **337** | **234** | **184** |  | **25** | **7.4** |
<!-- /fits measured 1000000 -->

100,000 records:

<!-- fits measured 100000 -->
| Part | 2d45d552, s | 8508695d, s | Processors busy, of 16 | Limit, s | Ratio |
|---|---|---|---|---|---|
| Reading and packing the genotypes | 7 | 3 | 7.7 | 0.86 | 3.4 |
| Sums with covariates and trait | 3 | 3 | 12.2 | 0.052 | 61 |
| Learning: tables of the records' products | 6 | 6 | 13.2 | 0.26 | 24 |
| Learning: draws | 6 | 2 | 7.1 | 0.47 | 4.7 |
| Learning: genotypes times residuals and steps | 8 | 7 | 12.3 | 0.17 | 43 |
| Learning: other loops | 1 | 1 | 5.1 | 0.04 | 29 |
| Learning: between the loops | 6 | 4 | 1.0 |  |  |
| Sampling: tables of the records' products | 0 | 6 | 13.3 | 0.11 | 53 |
| Sampling: draws | 16 | 2 | 13.1 | 1 | 2.2 |
| Sampling: genotypes times residuals and steps | 11 | 9 | 12.7 | 0.37 | 26 |
| Sampling: other loops | 1 | 2 | 4.1 | 0.084 | 18 |
| Sampling: between the loops | 6 | 4 | 0.6 |  |  |
| The rest: start, digest, files, the model | 13 | 8 |  |  |  |
| **Together** | **84** | **59** |  | **3.4** | **17** |
<!-- /fits measured 100000 -->

- **Processors busy** are the processor seconds of the fit during a part over the part's seconds, for the newest version. The draws of a chain have one thread, and the learning has 8 chains, so more than 8 can't be busy there. Between the
  loops one thread works alone.
- **About 8 seconds in each "between the loops"** at a million records are the measuring itself in 2d45d552 and 8508695d; for the later two that share wasn't measured.
- **Other programs make every part slower,** though they take no processors: while the fit learned and sampled, its threads waited 13 seconds in all for one. 2d45d552 takes 481 seconds at a load of 43 to 76,
  549 at 60 to 67 and 593 at 82 to 97. So a time counts only with the processor and the load beside it, and a gain only from two versions in turns on one machine.
- **6cd1f14a samples with four reads in place of ten.** That is most of its gain over a4d992b6. Its r2 is .0006 lower, in one trait with the same random numbers, which doesn't tell whether four reads predict worse.
- **The same threads in the draws and in the pass over the people saved nothing.** OpenMP ends a thread when a loop has fewer than the one before and makes it anew later. fdf71517 starts all 16 in both loops and leaves the pass's last one without a task;
  a3ad08e2 is the same version without that. In turns on one EPYC 9534 at a load of 57 to 59 the learning and the sampling took 130 and 138 seconds with it, 129 and 121 without. The numbers of the fits are the same. It is gone again.
- **The learning reads more since 8508695d:** 65 rounds on the whole genome in place of 16, each through an eighth of it. The sampling has 16 chains over two layouts of the pieces in place of 32 over one.
- It is one simulated trait and one draw of it.

### 5 million records: forecast and measured

One fit of c8c78b21 on an EPYC 9534, 16 processors, without a stop. The load was 47 at its start and 85 at its end. It settled at the first try, with r2 .300 with the genetic part (provisional, see `results/speed_100k`). The
forecast was written before the run, from a fit of a million at the same version, which had taken 334 seconds with the program's start at a load of 12 to 28: five times each part, and 5.35 times the learning's visits, since the
learning goes through 96, 768 and all 4,886 pieces, with 65 rounds each.

| | Forecast | Measured |
|---|---|---|
| Learning, s | 662 to 709 | 969 |
| Sampling, s | 652 | 974 |
| Hashing the genotypes' files, s | 50 | 244 |
| Reading them, and the sums with covariates and trait, s | 167 | 184 |
| All else, s | 139 | 100 |
| **Whole fit, minutes** | **28 to 29, at most 37 on a busier machine** | **41** |
| **The fit's own memory, GB** | **41.8** | **41.2** |

Set beforehand: missed above 40 minutes or with a peak above the fit's own forecast of 41.8 GB. The time is missed, the memory isn't, by 1.5 %. The process held 44.0 GB at its highest, but 2.8 of them were mapped
files, which the forecast doesn't count and the system can take back. The forecast had judged the genotypes .9 GB too small, which 7ea0f181 repairs.

**A second fit, of 52df082f, took 687 seconds, 11.5 minutes,** on the same type of machine at a load of 43 to 44, with r2 .2997 as before and 38.3 GB of its own. It settled at the first try. It reads the genotypes
4 times after the learning and not 10, so its sampling is shorter for that reason too. A million records took 142 seconds in the same job right before it, so five times the records took 4.85 times as long:

<!-- fits measured 5000000 -->
| Part | c8c78b21, s | 52df082f, s | Processors busy, of 16 | Limit, s | Ratio |
|---|---|---|---|---|---|
| Reading and packing the genotypes | 128 | 76 | 8.4 | 35 | 2.1 |
| Sums with covariates and trait | 57 | 41 | 11.4 | 2.1 | 19 |
| Learning: tables of the records' products | 146 | 98 | 11.9 | 11 | 9.2 |
| Learning: draws | 157 | 103 | 6.8 | 19 | 5.3 |
| Learning: genotypes times residuals and steps | 286 | 100 | 12.3 | 7.1 | 14 |
| Learning: other loops | 65 | 19 | 6.8 | 1.8 | 11 |
| Learning: between the loops | 314 | 53 | 1.0 |  |  |
| Sampling: tables of the records' products | 104 | 0 | 0.0 |  |  |
| Sampling: draws | 181 | 57 | 9.7 | 16 | 3.6 |
| Sampling: genotypes times residuals and steps | 397 | 49 | 12.8 | 5.6 | 8.7 |
| Sampling: other loops | 82 | 7 | 7.0 | 1.4 | 4.7 |
| Sampling: between the loops | 210 | 21 | 1.0 |  |  |
| The rest: start, digest, files, the model | 344 | 64 |  |  |  |
| **Together** | **2471** | **687** |  | **99** | **6.9** |
<!-- /fits measured 5000000 -->

What the first of the two fits, c8c78b21, showed:

- **The hashing waits,** with .2 processors busy: 33 GB in 237 seconds, just before the fit reads the same files. One thread reads a file, a piece after the other. Whether the network disk gives more to several at once wasn't
  measured here. A million's files took 10 seconds when they were read for the first time and 2 the second time.
- **Between the loops the learning takes 1.7 to 1.8 times as long as its visits make due,** 314 seconds and not 171 to 184. The largest part of it, the slopes of a piece's records (`effect_law.slopes_of`), grew from 3.4 seconds to 55,
  with 5.3 times the visits. Why wasn't measured. The measuring itself is part of these seconds: by the million's 8 it would be about 43 here.
- **The sampling's loops took 763 seconds, and 497 to 531 were due.** Fewer threads were at work: 8.0 of 16 in the draws, where the million had 13 to 14. In all its threads waited 424 seconds for a processor, and 1 to 2 with the million. So the
  other programs on the machine have a share in it, which one fit can't measure.
- **These parts have changed between the two fits:** the slopes add up in a compiled loop (add7302b), the law's step goes over all pieces at once (df61fd50), the covariates' directions are laid out once (0dc8d3d6), the
  steps of a piece and the products of the next are one pass over the people (6bfcb723), and the hashing reads several pieces of a file side by side (90c6ff35). Between the loops the learning now takes 53 seconds and
  not 314, and the hashing 7 and not 237. How much of the 7 is the files being in the machine's memory already wasn't measured.
- The limits count each visit and each table as for a million records. The genotypes take a sixth less memory per record here, so those of the products are a little too high.

## The pass over the people, counted

The products of a piece of 1,024 records and the steps of the piece before it are one pass over the people. Millions of instructions for one such pass, counted by the processor on one thread: real haplotypes, 100,000 people,
16 chains, single precision, a trait that everybody has with weight 1. What is needed is calculated from the vectors that a row takes:

| Part | 6bfcb723 | With the notes | Lists looked up | Sums in registers | Needed |
|---|---|---|---|---|---|
| Rows of the runs and their parts' tables | 172 | 106 | 97 | 85 | 67 |
| Lists of single people | 90 | 63 | 36 | 36 | 21 |
| Covariates and weights | 29 | 15 | 15 | 15 | 5 |
| People's columns in and out | 18 | 3 | 3 | 3 | 3 |
| Around these | 72 | 4 | 3 | 2 |  |
| **The whole pass** | **381** | **190** | **154** | **140** | **95** |

The tables of the parts were gone through for each of 48 stretches of people, though most of their entries are a record's commonest code and add nothing. Now the others are noted once a piece. On an EPYC 7763 at a load of 40, a pass took
6.95 ms on 15 threads before and 4.63 after (medians of four runs at two places of the genome), and 67 and 40 ms on one thread. All 11 million numbers of these passes are the same to the last bit.

Then what an entry of a list adds was looked up in a table, where it had been worked out with two branches and a loop, and a person went to the rows of four runs at once. On the same type of processor, now at a load of
96, a pass took 5.94 ms on 15 threads before and 3.86 after (medians of four runs), and 42 and 33 ms on one thread, again with the same numbers to the last bit.

Then the entries of the tables were noted record by record, so that a record's sum stays in the registers. That changes the order of a sum and so its last digits: by at most 3.7 in 10 million of the largest product on
these haplotypes. The product back does the same, and no kernel is told a power of the codes any more. How far sums of single precision lie from those of double, over the largest number, for 60,000 made-up people and
1,024 records, half of whose codes are uncertain in the last two rows (largest, and root mean square):

| Product back | Before | After |
|---|---|---|
| Certain genotypes | 7.5e-7, 7.0e-8 | 4.6e-7, 5.6e-8 |
| Uncertain ones, records held as codes | 3.4e-6, 6.0e-7 | 5.1e-7, 1.1e-7 |
| Uncertain ones, other records | 1.0e-6, 7.7e-8 | 4.1e-7, 6.4e-8 |

In the single pass all root mean squares fell too. The largest one fell or stayed but in one case, uncertain genotypes of records not held as codes: 3.7e-7 before, 4.5e-7 after. A product back in double with 8 columns took 8.0 and 7.6 ms before and 5.3
and 5.1 after (certain genotypes, 60,000 people, 1,024 records, 3 threads of a Xeon 8370C, two runs each in turn), one with half of the codes uncertain 34.7 and 33.8 ms before and 13.6 and 14.6 after.

Whole fits of a measured trait of 100,000 people with a million records, with the notes alone (a5c1a0d0) and with lists looked up and sums in registers too (52df082f), two pairs one after the other on 16 processors of an
EPYC 9534 that others used as well, at loads of 33 to 44. All four converged; r2 is .3268 before and .3270 after:

| Seconds | Times in a fit | With the notes | Lists and registers |
|---|---|---|---|
| Passes over the people in the learning, 8 chains | 9,990 | 24.3, 21.5 | 19.7, 18.5 |
| Passes over the people in the sampling, 16 chains | 3,924 | 14.4, 10.5 | 9.7, 9.0 |
| Products back in the learning | 2,940 | 4.3, 4.0 | 2.8, 2.8 |
| **The whole fit** |  | **179, 160** | **157, 147** |

Threads that wait for the last one of a pass took up to about a fifth of the processors' time in the passes of the learning then. So the people are no longer cut into 48 equal stretches: each stretch takes a twenty-fourth of the
blocks left, and the last ones are a block each. On 15 threads a pass takes 5 to 8 % less time than before (medians, 8 and 16 chains, two places of the genome, a busy machine). No whole fit has been timed with this cut.

## A visit of the draws of a measured trait

What a processor takes for one chain's visit of one record, the trades between neighbours included, in the loop alone at 52c9edae: 4 threads of a quiet EPYC 7763. The ranges are over 4 and 8 chains and three orders in which this
loop and two newer ones were loaded:

| Records in the piece | This loop, ns | One loop for all, ns | The same in whole numbers, ns |
|---|---|---|---|
| 1,024 | 287 to 305 | 290 to 345 | 311 to 392 |
| 763 | 238 to 251 | 240 to 301 | 228 to 292 |

The newer ones (385f5d27, 720de613) are gone again. Copies of one and the same newer loop took up to a third longer where another copy had been loaded before in the same process, and why isn't known. So two forms of a loop in one process
have to be timed in both orders.

**2.6 to 2.8 times the limit** at 1,024 records, on a quiet machine and for the loop alone. The tables on this page count 500 instructions of 32 bytes a visit, 100 ns, and the trades as an eleventh visit beside the ten passes of a
read. The times above have the trades in them and are divided by the ten passes, so the limit beside them is 110 ns.

Counted by hand from the code, perhaps a tenth off, the loop takes about 655 such instructions a visit without the trades. 384 of them go through the record's row of the table, whose 16-bit numbers are widened and converted
first. Multiplied in whole numbers the row would take about 195 and a visit about 470, but the loop of that kind in the table above was not faster. In the sampling of a whole fit with a million records a visit took about 1,150
instructions, the trades among them. Where the difference comes from isn't known yet.

## Eight traits together, 100,000 records

One read of the sampling, 32 chains a trait. The seconds are the middle of 36 and 50, from two runs. What the 256 chains hold for the people is 307 MB and stays in no cache, so all of it counts as memory traffic.

<!-- 8 measured 100000 processors -->
| Part | Chains | GB read | GB written | Vector instructions, billions | Limited by | Limit, s | Measured, s | Ratio | Times in a fit | Seconds in a fit | Next step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A read of the sampling, 8 traits | 256 | 73 | 28 | 181 | instructions | 2.3 | 43 | 19 |  | 43 | people in tiles that stay in the cache, both products in one pass |
<!-- /8 measured 100000 processors -->

## What a yes/no trait has in place of these, a million records

Its tables are at its own people's weights. The time of the draws is calculated from 2.0 microseconds a visit, measured on real haplotypes with .5 to 20 % cases, for 8 chains on 8 processors and 32 on 16. In 7 of 24
groups of records a visit took more than a hundred, because the likelihood was not written anew there as a fit does; they are left out.

Three whole fits, one for each share of cases, at da3e4c48 on an EPYC 7763, before the tables were made faster. Reading in, about 90 seconds, isn't in them. Only their times count: the learning of a yes/no trait's law had a fault then,
and their scores say nothing. Each needs 10.8 GB.

<!-- fits yes/no 1000000 -->
| Part | 1 % cases, s | 5 % cases, s | 20 % cases, s |
|---|---|---|---|
| Tables of the records' products, 3,228 calls | 1180 | 1030 | 1085 |
| The same across moved borders, 855 calls | 155 | 121 | 141 |
| Draws, 21,165 visits | 530 | 527 | 567 |
| Products with the genotypes | 122 | 97 | 109 |
| Residuals | 109 | 81 | 89 |
| The likelihood's terms at a record | 111 | 106 | 105 |
| What the covariates explain | 46 | 40 | 43 |
| The rest | 96 | 79 | 72 |
| **Together** | **2349** | **2081** | **2211** |
<!-- /fits yes/no 1000000 -->

What the limits of a yes/no trait are, by read:

<!-- yes/no 1000000 processors -->
| Part | Chains | GB read | GB written | Vector instructions, billions | Limited by | Limit, s | Measured, s | Ratio | Times in a fit | Seconds in a fit | Next step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tables at the people's weights, a trait |  | 6.3 | 1.1 | 240 | instructions | 3 | 75 | 25 | 3 | 225 | traits with nearly the same weights share them |
| Learning: draws of a read | 8 | 207 | 0 | 106 | instructions | 1.3 | 20 | 15 | 10 | 200 | one loop for all points (ee91532d), not timed yet |
| Sampling: draws of a read | 32 | 826 | 0 | 422 | instructions | 5.3 | 40 | 7.6 | 10 | 400 | the same |
<!-- /yes/no 1000000 processors -->

## Graphics cards, a read of ten passes

98,304 records of made-up people, one chain a trait, four pieces at once and a law of 136 nodes, where fits have about 20. The limits are the data sheet's, and the table's "instructions" are 8 numbers in single
precision or 64 in half. No whole fit of this size has been timed on a card. The seconds of the last three rows are calculated: tables and packing from the 7.44 s that both took together, the yes/no tables from one product.

<!-- measured 98304 v100 -->
| Part | Chains | GB read | GB written | Vector instructions, billions | Limited by | Limit, s | Measured, s | Ratio | Times in a fit | Seconds in a fit | Next step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Draws | 1 | 2 | 0 | 0.54 | bytes, memory | 0.0022 | 0.694 | 310 |  | 0.69 | columns that share a table read its rows together |
| Decoding | 1 | 2.5 | 20 | 0 | bytes, memory | 0.025 | 0.0713 | 2.9 |  | 0.071 | none |
| Way back X'r | 1 | 20 | 0 | 0.31 | bytes, memory | 0.022 | 0.0385 | 1.8 |  | 0.038 | none |
| Forward X d | 1 | 20 | 0 | 0.31 | bytes, memory | 0.022 | 0.0573 | 2.6 |  | 0.057 | none |
| Residuals | 1 | 0.067 | 0.029 | 0 | bytes, memory | 0.00011 | 0.0037 | 35 |  | 0.0037 | none |
| Draws | 100 | 2 | 0 | 54 | instructions | 0.062 | 2.27 | 37 |  | 2.3 | columns that share a table read its rows together |
| Decoding | 100 | 2.5 | 20 | 0 | bytes, memory | 0.025 | 0.0714 | 2.9 |  | 0.071 | none |
| Way back X'r | 100 | 20 | 0 | 31 | instructions | 0.035 | 0.0826 | 2.4 |  | 0.083 | none |
| Forward X d | 100 | 20 | 0 | 31 | instructions | 0.035 | 0.0531 | 1.5 |  | 0.053 | none |
| Residuals | 100 | 6.7 | 2.9 | 0 | bytes, memory | 0.011 | 0.0232 | 2.2 |  | 0.023 | none |
| Tables of everybody for two layouts, once a fit | 100 | 39 | 0 | 118 | instructions | 0.13 | 1.5 | 11 |  | 1.5 | each pair once, whole numbers without doubles |
| Genotypes packed and sent, kernels compiled, once a fit | 100 | 2.5 | 2.5 | 0 | bytes, memory | 0.0055 | 5.94 | 1082 |  | 5.9 | the three apart |
| Tables of 100 yes/no traits at their own weights | 100 | 0 | 0 | 15800 | instructions | 18 | 42.2 | 2.4 |  | 42 | arithmetic is the limit: another way to calculate |
<!-- /measured 98304 v100 -->

A million records on a newer card, the limit alone:

<!-- measured 1000000 a100 -->
| Part | Chains | GB read | GB written | Vector instructions, billions | Limited by | Limit, s | Measured, s | Ratio | Times in a fit | Seconds in a fit | Next step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A read | 8 | 6.3 | 0.06 | 57 | instructions | 0.047 |  |  |  |  | to be measured |
| A read | 32 | 6.3 | 0.25 | 226 | instructions | 0.19 |  |  |  |  | to be measured |
<!-- /measured 1000000 a100 -->

## Making it again

`whole_fits.tsv` holds the parts of whole fits, `parts.tsv` what was counted and measured of single parts, `machines.tsv` the speeds. `limits.tsv` and the tables above come from

    python -m benchmarks.summarize limits
