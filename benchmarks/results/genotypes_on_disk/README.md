# How much longer does a fit read its genotypes when they lie on a disk?

<!-- version -->
*Made with 36eb5205 (2026-12-18), the newest of 2 versions here.*
<!-- /version -->

**Answer.** About a tenth: a read of all genotypes with the draws of the effects in between took 10% longer (standard error 3%) from a file on a network disk than from memory, for four measured traits at once.
Most of that is there even when the whole file is in the system's memory, so a faster disk alone would not save much. It needs the next records to be read ahead: without that the products take 2.4 times as long.
Every bit of the results is the same.

**Compared.** The same packed genotypes in memory and in files (`sv_pgs/shared_codes.py`), for 110,000 simulated people and 65,536 records. A whole read is what 16 chains for each of four measured traits do in one round:
ten passes over the effects of each piece of records, and the products that move the residuals before the next piece. The products alone are those of 64 columns. The file is read once while all of it is in the
system's memory, and once after every byte of it was dropped, by the system's own word for each page. The ways take turns, forwards and then backwards, six times. Seconds are means of 12; the difference
is the mean over the six turns, with its standard error:

| Genotypes | Whole read, s | Against memory | Products alone, s | Against memory |
|---|---|---|---|---|
| memory | 3.57 |  | 1.16 |  |
| file, all of it in memory | 3.84 | +8% (3%) | 1.22 | +5% (3%) |
| file, dropped, read ahead | 3.92 | +10% (3%) | 1.33 | +15% (4%) |
| file, dropped, not read ahead |  |  | 2.82 | +144% (14%) |

Single times are in `reads.tsv`. The disk gave 1.9 and 2.7 GB/s to 16 threads. These records take .46 GB of codes, which can lie on the disk, and .02 GB that say where they are, which stay in memory.

**What it takes to bring the genotypes in,** from the compressed store to the packed form, for 262,144 records of the same people. In seconds per million records, each the median of four times (`packing.tsv`):

| Version | Held in memory | Held in a file |
|---|---|---|
| d5b27305 | 80 | 91 |
| 36eb5205 | 36 | 43 |

The newer version reads the next records while it packs some, compares 64 people at a time, and counts each record in one pass. Both hold the same codes.

**Longer pieces.** At first a piece had 64 records for each thread, and only half of the processors were busy. Longer ones take less time and hold the same codes. Medians of three times for 262,144 records on 16 threads
(`pieces.tsv`):

| Records a piece | Seconds | Processors busy, of 16 |
|---|---|---|
| 1,024 | 10.2 | 7.8 |
| 2,048 | 7.7 | 8.6 |
| 4,096 | 6.7 | 9.6 |
| 8,192 | 6.1 | 10.7 |

The package then took 256 records for each thread, 4,096 here, for twice as many hold twice the memory. Since 47962234 the arrays that hold the codes are no longer written to directly, because something that still looked at
them could keep them from growing. That copy costs 4.3% (standard error 0.6%) when several threads make it, and 12.8% (2.7%) with one. With both changes packing takes 29.7% (1.7%) less time than in 4598b58c
(`copy.tsv`, eight times each, in turns).

**A group a thread.** Pieces that all threads share make each of them wait for the slowest, several times a piece. Since 3fa21020 a thread takes 512 records from the store to their packed form alone and then
takes the next ones. That takes 37.3% (standard error 1.6%) less time than in b0421df2 and gives the same codes. Medians of six times in turns, for 262,144 records on 16 threads of an EPYC 9534 (`groups.tsv`):

| Way | Seconds | Seconds per million records | Processors busy, of 16 |
|---|---|---|---|
| pieces that all threads share | 4.46 | 17.0 | 9.3 |
| a group a thread | 2.81 | 10.7 | 14.6 |

It isn't free: beside the codes it held 1.39 GB in its first turns, against 1.20 to 1.21 GB before. Its later turns held 1.03 to 1.16 GB, probably because the process keeps
memory that an earlier turn gave back, so the first ones count. That is more than the 1.35 GB allowed beforehand: the time passed and the memory didn't, and it still doesn't.

**What didn't help.** With all codes in pages of 2 MB a whole read took 1.3% longer (standard error 0.9%), and with none 0.4% longer (0.7%), so nothing was built for it (`pages.tsv`, 28 times each on 8 threads). Memory that is
kept from piece to piece took about a tenth off at 4,096 records a piece, less than the 15% asked for beforehand.

Laying the runs of a group one behind another, not at fixed places, brought the memory beside the codes from 1.55 to 1.65 GB down to 1.25 to 1.41 GB on an EPYC 7763.
It took 3.1% more time (standard error 0.6%) where 2% were allowed beforehand, so it was taken back out (`runs.tsv`, six times each in turns, 16 threads).

Asking a network disk for the coming groups ahead of time took 9.5% (standard error 2.4%) off a cold read, less than the 15% asked for beforehand, so it isn't built. The disk is a small part of that time.
Medians of three times each, in turns, on 16 threads of an EPYC 7763 (`cold.tsv`):

| Way | Seconds, cold | Seconds, in memory already |
|---|---|---|
| read the compressed bytes only | 0.27 | 0.08 |
| read and pack, as it is | 2.99 | 2.48 |
| read and pack, asking ahead | 2.71 | 2.39 |

The disk alone gave 2.3 to 3.3 GB a second. Cold means that this machine had dropped the bytes from its memory; the disk's own servers may still have held them. A local disk wasn't measured.

**Not shown.** A whole fit, or a yes/no trait. A file that is larger than the memory: this one fitted, so nothing had to give way for it. Why a file that is wholly in memory is slower than memory. The machine had other
work, 28 to 59 busy threads of 128, so single times scatter by a tenth.

**Again.** The people are mosaics of the public 1000 Genomes haplotypes. PARTS, WORK, OUT and FOLDER are empty folders, FOLDER on the disk in question. The two scripts are in 36eb5205 and no longer in main:

    git checkout 36eb5205
    uv run python -m benchmarks.panel_parts PARTS WORK 17 18 19 20 21 22
    uv run python -m benchmarks.panel_cohort PARTS OUT
    uv run python -m benchmarks.filed_genotypes FOLDER --store OUT/store --records 65536 --columns 64 --traits 4 --rounds 6
    uv run python -m benchmarks.reading_in OUT/store FOLDER --records 262144 --ways memory,file,file,memory

The older version was timed by its own copy of the last line's script, in a checkout of d5b27305 and in turns with the newer one. On 16 threads of an EPYC 7763 the last two lines and both turns of the older
version took less than 14 minutes; making the store takes longer and isn't counted. Bringing the genotypes in held at most 7.5 GB.

The later comparisons stand in tags with their scripts, and take the same store:

    git checkout experiment/genotypes_on_disk/4539e23d && uv run python -m benchmarks.packing_pieces OUT/store
    git checkout experiment/genotypes_on_disk/a664e784 && uv run python -m benchmarks.packing_ways OUT/store
    git checkout experiment/genotypes_on_disk/ce283f0d && uv run python -m benchmarks.huge_pages OUT/store
    git checkout experiment/genotypes_on_disk/29cf3743 && uv run python -m benchmarks.packing_groups OUT/store
    git checkout experiment/genotypes_on_disk/6e49046b && uv run python -m benchmarks.packing_runs OUT/store
    git checkout experiment/genotypes_on_disk/6e49046b && uv run python -m benchmarks.cold_reading OUT/store
