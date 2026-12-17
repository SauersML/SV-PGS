# How small and how fast do a fit's genotypes get without losing anything?

**Answer.** That depends on how frequent the variants are. Of 100,000 imputed people, a million records rarer than 1% take 2 to 3 GB in memory and a million more frequent ones 27, where
both took 100 before; all variants of the simulated panel together take 8 to 9, since three quarters of them are rarer than 1%. For that mixture, products take .3 to .9 of the time they took
with a byte for every person, a sweep .7 to 1.1 of it, and every bit of the results stays the same.

**Compared.** 100,000 people with the dosages that Beagle gives them from a simulated panel of 12,000, and the panel's own called genotypes. The people are typed at every second record
("dense"), as in sequencing, or at one common record in 5,000 bases ("sparse"), as on an array. A dosage has steps of 1/127 in both forms, so packing loses nothing.

A packed record has the smallest of three forms: a list of the people without its most frequent dosage; two bits a person for the dosages 0, 1 and 2, and a list of the others; or
a byte a person.

| GB per million records | A byte a person | Packed in memory | On the disk |
|---|---|---|---|
| 100,000 people, dense | 100 | 7.9 | 3.8 |
| 100,000 people, sparse | 100 | 8.6 | 4.5 |
| 12,000 called people | 12 | .76 | |

GB per million records of 100,000 people, by frequency:

| Rarer allele | Dense | Sparse | Random errors |
|---|---|---|---|
| below .1% | 0.5 | 1.2 | 0.2 |
| .1% to .5% | 2.0 | 3.4 | 16.1 |
| .5% to 1% | 6.1 | 8.1 | 97.8 |
| 1% to 5% | 17.2 | 19.1 | 43.6 |
| 5% and more | 34.9 | 35.1 | 51.1 |
| **all below 1%** | 1.6 | 2.6 | 9.0 |
| **all from 1% up** | 26.8 | 27.5 | 47.4 |

The last column is another simulated set, a million records from `benchmarks/simulate.py` with both rates times 1.88. Half of its records are from 1% up, against a quarter in the panel's, and all of
it takes 28 GB per million. There each allele is unknown at random, for each person alone, so from 1% up 8% of the dosages have a fraction. After Beagle it is .5 to 2.6%. So the share of
records from 1% up decides the size, and poor imputation adds to it. A fit counts what its own records need before it begins, and stops there if the memory isn't enough.

Seconds per million records on 63 threads of an EPYC 7763, medians of several runs, in turns a byte, packed, packed, a byte. Both forms' memory was spread over the whole machine, and other
programs ran on it too.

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

For a sweep, "columns" are the traits fitted side by side. With four of them the packed form is 12 to 13% slower at 100,000 people.

Packing happens once, when a fit begins, and takes 46 to 61 seconds per million records on the same threads (12,000 people: 7 to 9). Copying the bytes took 20 to 27.

On the disk, 100 GB of dense or sparse dosages, 16 threads of an EPYC 7763:

| | Plain bytes | Compressed (zstd) |
|---|---|---|
| Writing, seconds per million records | 196 to 204 | 26 to 28 |
| Reading, seconds per million records | 64 to 81 | 9 to 12 |

## What this can't show

- What a real set takes. Its variants can have other frequencies, above all where only some of them were kept, and its imputation can leave more fractions. In people, variants below
  1% are fewer than in this simulation, by 1.4 times ([`simulated_ld`](../simulated_ld)); counted so, the panel's take 9.6 GB (dense) and 10.3 GB (sparse) per million records.
- The times for another mixture. With more records from 1% up they are probably longer; that is not measured.
- Other stretches of the genome: all records come from one of 2 Mb with little recombination (.8 cM).
- The time of a whole fit. A sweep here only reads the genotypes; the prior's own work between two reads isn't in it.
- The disk's speed elsewhere. It was a shared network disk with other users on it.
- The exact size on the disk, which depends on the frequencies too. Those records came from an earlier simulation with too few common variants, 8,000 to 15,000 of them over and over, and may compress better than the others here.

`sizes.tsv` has the sizes, `random_errors.tsv` those of the other set (20,000 of its records), `times.tsv` every single product and sweep with a digest of its result, `disk.tsv` every pass over the disk.

## Making it again

The people and the sizes, 28 minutes on 16 cores with 72 GB; needs Java and bgzip:

    git fetch origin tag experiment/packed_codes/5d61db29 && git checkout experiment/packed_codes/5d61db29
    with="--with msprime==1.4.5 --with cyvcf2"
    uv run $with python -m benchmarks.fetch FILES beagle maps
    uv run $with python -m benchmarks.imputed_people PEOPLE --beagle FILES/beagle.27Feb25.75f.jar --maps FILES/plink.GRCh38.map.zip \
        --panel 12000 --people 100000 --megabases 2 --batch 10000 --threads 16 --memory-gb 36
    uv run $with python -m benchmarks.stored_size PEOPLE --table sizes.tsv

The disk, 13 minutes for each kind of typing:

    uv run python -m benchmarks.store_speed codes PEOPLE/codes_dense.npy FOLDER --gigabytes 100 --threads 16

The products, 6 minutes on 64 cores with 48 GB, and the sweep, 26 minutes. `experiment/packed_codes/b5826864` has the packed form for the products, `experiment/packed_codes/ace88a13`
for the sweep, and `experiment/packed_codes/befe79e7` holds a byte a person. Take `benchmarks/true_read.py` from the first two for the third as well:

    numactl --interleave=all python -m benchmarks.true_read PEOPLE --data dense --records 8192 --copies 12 --columns 1 4 100
    numactl --interleave=all python -m benchmarks.true_read PEOPLE --data dense --records 8192 --copies 12 --columns 1 --models 1 4 100

`--data called` takes `--copies 96`. The commit and the processor in the tables were added afterwards.
