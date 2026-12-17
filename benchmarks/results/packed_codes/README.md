# How small and how fast do a fit's genotypes get without losing anything?

**Answer.** A million records of 100,000 imputed people take 8 to 9 GB in memory instead of 100, and 4 to 5 GB on the disk. Products with them take .3 to .9 of the time that a
byte for every person took, a sweep .7 to 1.1 of it, and every bit of the results stays the same. The people are simulated and come from one stretch of 2 Mb. Counting its variants
below 1% as often as real people have them gives 10 GB instead of 8 to 9.

**Compared.** 100,000 people with the dosages that Beagle gives them from a simulated panel of 12,000, and the panel's own called genotypes. The people are typed at every second record
("dense"), as in sequencing, or at one common record in 5,000 bases ("sparse"), as on an array. A dosage has steps of 1/127 in both forms, so packing loses nothing.

A packed record has the smallest of three forms: a list of the people without its most frequent dosage; two bits a person for the dosages 0, 1 and 2, and a list of the others; or
a byte a person.

| GB per million records | A byte a person | Packed in memory | On the disk |
|---|---|---|---|
| 100,000 people, dense | 100 | 7.9 | 3.8 |
| 100,000 people, sparse | 100 | 8.6 | 4.5 |
| 12,000 called people | 12 | .76 | |

By frequency, dense:

| Rarer allele | Records per megabase | Packed, GB per million |
|---|---|---|
| below .1% | 4,188 | .5 |
| .1% to .5% | 2,328 | 2.1 |
| .5% to 1% | 735 | 6.1 |
| 1% to 5% | 1,109 | 17 |
| 5% and more | 1,320 | 35 |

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

- Real people. In this simulation, variants from 1% up are as frequent as in people, but below 1% there are 1.4 times as many ([`simulated_ld`](../simulated_ld)). Counted 1/1.4 times,
  they give 9.6 GB (dense) and 10.3 GB (sparse) per million records.
- Other stretches of the genome: all records come from one of 2 Mb with little recombination (.8 cM).
- The time of a whole fit. A sweep here only reads the genotypes; the prior's own work between two reads isn't in it.
- The disk's speed elsewhere. It was a shared network disk with other users on it.
- The exact size on the disk. Those records came from an earlier simulation with too few common variants, 8,000 to 15,000 of them over and over, and may compress better than the others here.

`sizes.tsv` has the sizes, `times.tsv` every single product and sweep with a digest of its result, `disk.tsv` every pass over the disk.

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
