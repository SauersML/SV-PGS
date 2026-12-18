# How small and how fast do a fit's genotypes get without losing anything?

<!-- version -->
*Made with 9a0bc370 (2026-12-17), the newest of 6 versions here. Since d0c49a9b (2026-12-17) measured traits are fitted in another way, so nothing here says how the package does on them now.*
<!-- /version -->

**Answer.** That depends on how frequent the variants are. Of the 8 bits a byte gives each genotype, imputed genotypes need .1 to .7 for variants rarer than 1% and
1.9 to 2.7 for more frequent ones, in simulated sets of several sizes; where alleles are unknown at random they need .7 and 3.8. The gain is in memory. In time it
depends on the processor: with a quarter of the records from 1% up, products take .3 to .9 of the time a byte for every person takes on an EPYC 7763 and .9 to 1.6 on an EPYC 9534, a
sweep .7 to 1.1 and 1.0 to 1.2. Every bit of the results stays the same.

**Compared.** Simulated people with the dosages that Beagle gives them from a simulated reference panel. They are typed at every second record ("dense"), as in sequencing, or at one common
record in 5,000 bases ("sparse"), as on an array. A dosage has steps of 1/127 in both forms, so packing loses nothing.

A packed record has the smallest of three forms: a list of the people without its most frequent dosage; two bits a person for the dosages 0, 1 and 2, and a list of the others; or
a byte a person.

Bits per genotype, by frequency. One bit is 12.5 GB per million records of 100,000 people:

| Rarer allele | Dense | Sparse | Dense | Sparse | Dense | Sparse | No errors | Random errors |
|---|---|---|---|---|---|---|---|---|
| *people* | 4,000 | 4,000 | 100,000 | 100,000 | 50,000 | 50,000 | 100,000 | 100,000 |
| *panel* | 1,000 | 1,000 | 12,000 | 12,000 | 30,000 | 30,000 | | |
| below .1% | 0.16 | 0.46 | 0.04 | 0.10 | 0.03 | 0.08 | 0.02 | 0.01 |
| .1% to .5% | 0.30 | 0.60 | 0.16 | 0.27 | 0.16 | 0.27 | 0.14 | 1.39 |
| .5% to 1% | 0.56 | 0.90 | 0.49 | 0.64 | 0.48 | 0.65 | 0.45 | 7.99 |
| 1% to 5% | 1.52 | 1.92 | 1.38 | 1.53 | 1.35 | 1.52 | 1.35 | 3.53 |
| 5% and more | 3.70 | 3.44 | 2.79 | 2.81 | 2.59 | 2.74 | 2.00 | 4.09 |
| **all below 1%** | 0.40 | 0.72 | 0.13 | 0.21 | 0.08 | 0.16 | 0.06 | 0.72 |
| **all from 1% up** | 2.66 | 2.69 | 2.15 | 2.20 | 1.93 | 2.07 | 1.68 | 3.82 |

The last two columns are the same records from `benchmarks/simulate.py`, with both rates times 1.88, before and after its random errors: there each allele is unknown for each person alone, so
from 1% up 8% of the dosages have a fraction. After Beagle it is .4 to 5%. So the share of records from 1% up decides a set's size, and poor imputation adds to it. A fit counts
what its own records need before it begins, and stops there if the memory isn't enough.

Seconds per million records of 100,000 people, a quarter of them from 1% up, on 63 threads of an EPYC 7763: medians of several runs, in turns a byte, packed, packed, a byte. Both forms' memory
was spread over the whole machine, and other programs ran on it too. "Called" are the panel's own genotypes.

| | Columns | Dense, a byte | Dense, packed | Sparse, a byte | Sparse, packed | Called, a byte | Called, packed |
|---|---|---|---|---|---|---|---|
| `X v` | 1 | 3.9 | 1.1 | 4.0 | 1.2 | .79 | .33 |
| `X v` | 4 | 4.6 | 2.3 | 4.7 | 2.2 | .92 | .53 |
| `X v` | 100 | 9.7 | 6.2 | 9.7 | 6.0 | 1.8 | 1.0 |
| `X'u` | 1 | 1.6 | .86 | 1.7 | .91 | .25 | .13 |
| `X'u` | 4 | 2.0 | 1.4 | 2.1 | 1.5 | .30 | .21 |
| `X'u` | 100 | 12 | 11 | 13 | 11 | 1.4 | 1.3 |
| Sweep | 1 | 14 | 9.8 | 14 | 11 | 7.8 | 7.4 |
| Sweep | 4 | 19 | 22 | 22 | 25 | 10 | 9.2 |
| Sweep | 100 | 233 | 216 | 223 | 208 | 47 | 47 |

For a sweep, "columns" are the traits fitted side by side. With four of them the packed form is 12 to 13% slower for imputed people.

On an EPYC 9534, also with 63 threads and other programs beside them, bytes are much faster than above and packing saves no time. `X'u` and `X v` together, and a sweep, medians in
seconds per million records:

| | Columns | Dense, a byte | Dense, packed | Sparse, a byte | Sparse, packed | Called, a byte | Called, packed |
|---|---|---|---|---|---|---|---|
| `X'u` and `X v` | 1 | 1.26 | 1.14 | 1.26 | 1.34 | 0.19 | 0.31 |
| `X'u` and `X v` | 100 | 7.05 | 7.35 | 7.16 | 7.57 | 1.21 | 1.13 |
| Sweep | 1 | 5.5 | 6.45 | 6.49 | 6.66 | 5.41 | 5.74 |
| Sweep | 100 | 81.7 | 80.2 | 86 | 83.5 | 43.6 | 43.8 |

So one column takes 1.6 times as long for the panel's people, and a sweep for one trait 1.17 times as long for densely typed ones. Why the two processors differ this much is not known yet.

Packing happens once, when a fit begins, and takes 46 to 61 seconds per million records on the same threads (the panel's: 7 to 9). Copying the bytes took 20 to 27.

On the disk, 100 GB of dense or sparse dosages, 16 threads of an EPYC 7763. Compressed they are 3.8 and 4.5 GB, .3 and .4 bits per genotype:

| | Plain bytes | Compressed (zstd) |
|---|---|---|
| Writing, seconds per million records | 196 to 204 | 26 to 28 |
| Reading, seconds per million records | 64 to 81 | 9 to 12 |

## What this can't show

- What a real set takes. Its variants can have other frequencies, above all where only some of them were kept, and its imputation can leave more fractions. In people, variants below
  1% are fewer than in this simulation, by 1.4 times ([`simulated_ld`](../simulated_ld)).
- The times for another mixture. With more records from 1% up they are probably longer; that is not measured.
- Other stretches of the genome: all records come from one of 2 Mb with little recombination (.8 cM).
- The time of a whole fit. A sweep here only reads the genotypes; the prior's own work between two reads isn't in it.
- The disk's speed elsewhere. It was a shared network disk with other users on it.
- The exact size on the disk, which depends on the frequencies too. Those records came from an earlier simulation with too few common variants, 8,000 to 15,000 of them over and over, and may compress better than the others here.

`sizes.tsv` has the sizes, `random_errors.tsv` those with and without random errors (20,000 records), `times.tsv` every single product and sweep with a digest of its result, `second_processor.tsv` the turns on the EPYC 9534, `disk.tsv` every pass over the disk.

## Making it again

The people and the sizes, with PANEL and N from the table; needs Java and bgzip. The first size takes a minute on 4 cores (`--batch 4000 --threads 4 --memory-gb 16`), the largest cohort 28 minutes on 16 cores with 72 GB:

    git fetch origin tag experiment/packed_codes/5d61db29 && git checkout experiment/packed_codes/5d61db29
    with="--with msprime==1.4.5 --with cyvcf2"
    uv run $with python -m benchmarks.fetch FILES beagle maps
    uv run $with python -m benchmarks.imputed_people PEOPLE --beagle FILES/beagle.27Feb25.75f.jar --maps FILES/plink.GRCh38.map.zip \
        --panel PANEL --people N --megabases 2 --batch 10000 --threads 16 --memory-gb 36
    uv run $with python -m benchmarks.stored_size PEOPLE --table sizes.tsv

The disk, 13 minutes for each kind of typing:

    uv run python -m benchmarks.store_speed codes PEOPLE/codes_dense.npy FOLDER --gigabytes 100 --threads 16

The products, 6 minutes on 64 cores with 48 GB, and the sweep, 26 minutes. `experiment/packed_codes/b5826864` has the packed form for the products, `experiment/packed_codes/ace88a13`
for the sweep, and `experiment/packed_codes/befe79e7` holds a byte a person. Take `benchmarks/true_read.py` from the first two for the third as well:

    numactl --interleave=all python -m benchmarks.true_read PEOPLE --data dense --records 8192 --copies 12 --columns 1 4 100
    numactl --interleave=all python -m benchmarks.true_read PEOPLE --data dense --records 8192 --copies 12 --columns 1 --models 1 4 100

`--data called` takes `--copies 96`. The times on the EPYC 9534 come from another script, which is not in the repository yet. The commit and the processor in the tables were added afterwards.
