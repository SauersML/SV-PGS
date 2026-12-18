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
