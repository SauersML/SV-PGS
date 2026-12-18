# A biobank study: its input files and its config

```
export GOOGLE_PROJECT=<project that pays for the queries> WORKSPACE_CDR=<project>.<dataset of the health records>
uv run all-of-us workspace-run --config run_config.json
```

`uv run all-of-us queries --config run_config.json` says beforehand what the run's database queries cost in dollars, and runs none. A run
whose queries would cost more than `QUERY_CAP_USD` ($10 where the environment names no other amount) stops before the first one.

`GOOGLE_PROJECT` and `WORKSPACE_CDR` are set already inside the All of Us Researcher Workbench. The config is a JSON file; start
from [`run_config.template.json`](../launcher/workspace/run_config.template.json) and put a value in place of each `${...}`.
Every key without a default has to be there, even where its value is null, and an unknown key is refused.

`benchmarks/rehearsal.py` writes a whole study of made-up people in these formats, config included.

## People

Three tab-separated tables with a header line. Every person in the genotype files needs a row in the first two, or the run stops
at its first step.

| Key | Columns | |
|---|---|---|
| `crosswalk` | those named in `crosswalk_columns`: research ID, sequencing ID | from the names in the genotype files to those in the health records |
| `ancestry` | `research_id`, `ancestry_pred`, `pca_features` | the predicted group, and the principal components as a JSON list |
| `relatedness` | those named in `relatedness_columns`: first, second, kinship | pairs of related people by research ID; relatives go into the same fold |

## Imputed genotypes

`imputed_halves` is a list of `{"label", "batches", "batch_path"}`. A half is a part of the people that was imputed together, and
`batch_path` is a pattern such as `/data/A/{chromosome}/{batch}.bcf`, one VCF or BCF file per chromosome and batch. All files of
a chromosome have the same records in the same order, and all files of a batch the same people.

**Plain imputation output** (`strata_directory` and `bubble_split` null) needs FORMAT/DS and exactly one of INFO/INFO, INFO/DR2 and
INFO/R2, the imputation's own r². Write each record's ID as CHROM:POS:REF:ALT or `.`: the fit then knows what a single changed letter does to a protein.

**Popped batches**, a graph panel's variants split into atomic alleles, have FORMAT GT:DS:GP and, on each record, INFO/ID (the
allele's name) and INFO/INFO. GP has three values with sum 1, and DS = GP₁ + 2 GP₂, both to the third decimal. SVs also have
INFO/SVLEN, and their bases are written out in REF and ALT. Two keys describe the records:

- `strata_directory` has three files per chromosome:
  - `chr1.strata.tsv.gz`, one line per record in file order, with the header
    `#idx pos id refalt_md5 ref_len alt_len class n_paths n_paths_total cx`, separated by tabs. `idx` counts up by one,
    `refalt_md5` is the first 16 hexadecimal digits of the MD5 of REF, a tab and ALT. `n_paths` of the bubble's `n_paths_total`
    alleles contain this one; both are 1 for a record outside every bubble. `cx` says how complex the place is, as a number or
    a word.
  - `chr1.json` with `sites_md5`, the MD5 of all lines `CHROM POS REF ALT` (tabs between, a line feed after each), and `ids_md5`,
    that of all INFO/ID, one per line.
  - `_done/chr1.json`, whose existence says that the other two are complete.
- `bubble_split` is a pattern over `{chromosome}` for a VCF of the panel's bubbles before they were split: one record per path,
  a bubble's paths after each other at its position, and in INFO/ID the names of the atomic alleles on that path, with `:` between.

`genetic_map` may be null only if every record has INFO/CM. `truth_calls` is a pattern for hard calls from long reads on the same
records, with research IDs as sample names, or null.

## Structural variants called from short reads

`direct_sv` is null or `{"gatksv_calls": "/data/sv/{chromosome}.vcf.gz"}`: a GATK-SV call set with research IDs as sample names.

## Public files

| Key | File |
|---|---|
| `genetic_map` | [plink.GRCh38.map.zip](https://bochet.gcc.biostat.washington.edu/beagle/genetic_maps/plink.GRCh38.map.zip), unzipped: `<folder>/no_chr_in_chrom_field/plink.{chromosome}.GRCh38.map` |
| `gene_annotation` | [gencode.v38.basic.annotation.gtf.gz](https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_38/gencode.v38.basic.annotation.gtf.gz) |
| `tandem_repeats` | [GRCh38_AllTandemRepeatsandHomopolymers_slop5.bed.gz](https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release/genome-stratifications/v3.1/GRCh38/LowComplexity/GRCh38_AllTandemRepeatsandHomopolymers_slop5.bed.gz) |

All are for GRCh38, with `chr` before the chromosome's number.

What each variant does to genes needs no file and no key in the config. The fit reads it from `sv_pgs/known_genes.npz`, a table for GRCh38 that comes
with the package, so the machine needs no way to the internet. It is made from

| What | File | Version | Terms | SHA-256 |
|---|---|---|---|---|
| genes | [gencode.v49.basic.annotation.gtf.gz](https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_49/gencode.v49.basic.annotation.gtf.gz) | GENCODE 49, September 2025 | open access | `5ad879da17040b5b032e694b1a766413bcc262d0a6a78bed3e81294320ab7c88` |
| how well each gene tolerates a loss | [gnomad.v4.1.constraint_metrics.tsv](https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1/constraint/gnomad.v4.1.constraint_metrics.tsv) | gnomAD 4.1, April 2024 | gnomAD's primary data are CC0; its terms don't name this table | `68d8abdb7fc48f570869b02dfaa74b9fecaece7fcc5f301ddca40ec1ce12da00` |
| promoters and enhancers | [GRCh38-cCREs.bed](https://downloads.wenglab.org/V3/GRCh38-cCREs.bed) | ENCODE candidate regulatory elements, registry 3 | free to use and publish without restrictions | `d53dd192912eee5ac8f37ab39daf0dde3e81d8b95d2d9b4d54edceb971872ebc` |

The coding sequences in it are from UCSC's hg38, one file for each chromosome ([chr1.fa.gz](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr1.fa.gz) and so on, free for any use), whose
SHA-256 stand in the table under `sources`. With these files in the folder `TABLES`, under the names that they have there, `python -m sv_pgs.known_genes TABLES OUT` makes the same table again.
A workspace's store doesn't say which base an SNV puts in, so there one replaced base of a coding sequence is a `coding base`, whether or not it changes the protein.

## Diseases and measured traits

`diseases` and `traits` name definitions in [`all_of_us/trait_definitions.py`](../all_of_us/trait_definitions.py): which codes, drugs and
readings make a case, a control or a value. They are read from tables in the OMOP common data model.

A disease that isn't there is an entry of its own in `diseases`:

```json
{"name": "tension_headache", "snomed_codes": ["398057008"], "sex": "female"}
```

`sex` is only for a disease that one sex has. The name takes lower-case letters, digits and `_`, and it can't be one that a disease or
a measured trait already has. A person with one of the codes, or a more special one, on two dates is a case. A code that the
database's `concept` table lacks stops the run, which then names it.

A measured trait that the package names gets one value for each person from all of their readings. What became of the readings stands in the trait's
`.tsv.metadata.json`, where small numbers of people are hidden:

- A reading in another known unit is converted. One in a unit that the package doesn't know is left out, and `unrecognized_unit_person_counts` says how many
  people have such readings, by the unit's label.
- Zero, a negative number and "less than" or "more than" are left out. `excluded_row_counts` counts them by reason.
- An impossible value under a right unit, such as 9,999,999, stays in and hardly moves the person's value: these traits have no range of plausible values. The
  same holds for a reading whose unit's label is wrong. `n_persons_with_gross_errors` and `gross_error_share` estimate how many people and
  which share of the readings that concerns. In a made-up LDL table, 706 readings were counted where 670 had been made wrong.
- `mean_target_reliability` says how good the people's values are, and `repeatability` how well two ordinary readings of one person agree.

This was tested on made-up readings, not yet on real health records. A measured trait can also come from a table of your own, as an entry in `traits`:

```json
{"name": "my_ldl", "table": "/data/my_ldl.tsv"}
```

The table is tab-separated, with the columns `research_id`, `value`, `age` (in years, when the value was measured) and `sex` (`female` or `male`; anything
else counts as not recorded), and others if you like. It has one line for each person who has a value; the others aren't in it. The path is the one that
the machine of the run sees: a table in the ops bucket is under `/mnt/disks/ops/`. The name follows the rules above.

The values are taken as they are, so prepare them first:

- Bring all to one unit and take out impossible ones. A single 9,999,999 among LDL values hides everything else.
- Give a person with several readings their mean, and their mean age. Treated people aren't corrected either.
- Give a skewed value, such as triglycerides, as its logarithm.
- Don't give yes/no values: zeros and ones would be fitted as a measurement. Define a disease for those.

    uv run all-of-us table my_ldl.tsv

checks a table. It names the wrong lines, never a person or a value, and says how many people count as people without a recorded sex. A run checks its tables too, before it does anything else, and stops at a wrong one.
Its log says how many people with genotypes have a value: far fewer than you expect means that the IDs are written in another way. Nothing asks the
health records for such a trait.

## Choices

| Key | |
|---|---|
| `run_directory` | everything that the run writes. A second start with the same config goes on where the first one stopped |
| `marker_directory` | a folder that gets an empty file whenever a step starts or ends, to follow a run from outside, or null |
| `fold_count`, `seed` | the folds of the held-out comparison |
| `cross_fit` | true (the default): a model per fold and one on everybody, for each trait and arm. False: one model, tested on one fold |
| `calibration_fraction` | the share of families kept back to turn a disease's score into a probability |
| `disease_likelihood` | has to be named, because the cost depends on it. `bernoulli`, the template's choice, models each person's probability of having a disease, with effects on the log-odds scale; `gaussian_working` fits no and yes as the numbers 0 and 1, like a measured trait. [A comparison](../benchmarks/results/likelihood/README.md) says what each is better at. The hours and costs known so far are for `gaussian_working`; for `bernoulli`, which takes longer, none are measured at a biobank's size yet |
| `fit_minimum_minor_allele_frequency`, `fit_minimum_r2` | the small variants that the fit reads: those with at least this frequency of the rarer allele, and at least this r² between the imputed and the true genotype. The template's .01 and .3 have left about 8 of 128 million imputed records in a whole genome. Small variants that break a gene are read from the frequency of the structural ones on, because nearly all of them are rare. By public frequencies that adds some thousands of records ([what it is worth](../benchmarks/results/sv_losses), calculated and not yet measured in a fit). 0, the default of both, hands every record to the fit, which then needs many times the memory and the hours |
| `fit_minimum_sv_minor_allele_frequency`, `fit_minimum_sv_r2` | the same for structural variants, which most often are rare. The template's .0001 is 20 copies among 100,000 people. Below its r² of .1 an SV brings next to nothing: at .5 a fifth of the gain is left ([measured](../benchmarks/results/sv_pays)). The fit's log says how many of each kind it keeps |
| `fit_memory_gb` | `{"host": GB, "card": GB}`, what a fit may take of the machine's memory, and what it plans with of each graphics card's. `all-of-us memory --config run_config.json` says what the fits need, once the steps before the fit are finished. No fit starts without it. It changes no model, only how many are fitted at once, so a run can go on on a machine with more or less memory: finished models stay |
| `codec` | `zstd` or `raw`, how the store keeps its genotypes |
| `panel` | null, or a test planned in advance: `{"primary_fold", "weights"}` with a weight for each of its diseases and traits. The run can have others too. If it lacks one of the panel's, the test isn't made and the report says so, so `"diseases": []` and `"traits": ["ldl_cholesterol"]` are enough for a run of one trait |
| `left_out_people` | null (the default), or the path of a list of research IDs, one a line or in a table's column `research_id`. The report's main number, the gain over all traits, leaves these people out, and the number for everybody stands beside it. Without a list there is no main number, and the report says so. Only the report reads the list, so it can be named when everything else is finished: a second start makes only the report and the export again. No ID and no count of them is written anywhere. With a run for each trait, `all-of-us main-number` gives the number over all of them ([the launcher's README](../launcher/workspace/README.md)) |
| `export` | the report files that may leave the workspace, by name |

The other keys with a default are described in `WorkspaceConfig` in [`all_of_us/config.py`](../all_of_us/config.py).
