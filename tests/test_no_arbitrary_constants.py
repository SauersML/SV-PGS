"""No hand-chosen constants anywhere in the package.

Every numeric literal in ``sv_pgs/`` is either exempt by its form or registered
below with the reason it is not a choice:

- exempt: 0, 1, -1, 2 and halves; indices and slices; square, cube and
  inverse exponents; ``axis=``-style arguments; values that only appear inside
  a formatted string (display, never results); the version tables, whose numbers
  name what a step or unit writes and enter no result;
- registered: a specification or file format, a mathematical constant, a
  definition, a derivation, the configuration of an external run whose output
  we must match, or a unit, each with its citation;
- pending: a known arbitrary constant with what replaces it. Each one still in
  the code is debt, listed by the strict xfail below until the last is gone.

Any other literal is an arbitrary constant: derive it, learn it, measure it at
runtime, or delete the feature that needed it. Removing a pending constant
never fails a test (drop its entry when convenient); a registered entry whose
value no longer occurs does fail, so the citations never outlive the code.
"""
from __future__ import annotations

import ast

import pytest

from tests.sources import SOURCES


EXEMPT_VALUES = frozenset({0, 1, -1, 2, 0.5, -0.5})
EXEMPT_EXPONENTS = frozenset({2, 3, -1, -2, 0.5, -0.5, 1.5, -1.5})
EXEMPT_KEYWORDS = frozenset({"axis", "ndim", "ord", "stacklevel", "maxsplit", "indent"})
VERSION_TABLES = frozenset({"STEP_VERSIONS", "UNIT_VERSIONS"})

CLASSES = frozenset({"spec", "math", "definitional", "derived", "external-config", "unit"})

# (module path relative to sv_pgs/, symbol) -> (class, allowed values, citation)
REGISTRY: dict[tuple[str, str], tuple[str, frozenset[object], str]] = {
    ('phenotypes.py', 'DISEASE_DEFINITIONS.lab_criteria'): ('spec', frozenset({160.0, 6.5, 60.0, 90, 30.0}), 'JNC 7 stage 2 hypertension (systolic >= 160 mmHg; Chobanian et al. 2003, JAMA 289:2560); NCEP ATP III high LDL cholesterol (>= 160 mg/dL; Circulation 2002, 106:3143); ADA Standards of Care (HbA1c >= 6.5%); KDIGO 2012 CKD (GFR < 60 or ACR >= 30 mg/g for > 90 days)'),
    ('phenotypes.py', 'DISEASE_DEFINITIONS.minimum_case_age_years'): ('spec', frozenset({40.0}), 'GOLD report: COPD diagnosis from age 40'),
    ('phenotypes.py', 'PREGNANCY_WINDOW_DAYS_BEFORE'): ('spec', frozenset({294}), '42 weeks, where post-term begins; ACOG Committee Opinion 736 (2018): postpartum through 12 weeks'),
    ('phenotypes.py', 'PREGNANCY_WINDOW_DAYS_AFTER'): ('spec', frozenset({294, 84}), '42 weeks, where post-term begins; ACOG Committee Opinion 736 (2018): postpartum through 12 weeks'),
    ('phenotypes.py', 'SELF_REPORT_TYPE_CONCEPT_ID'): ('spec', frozenset({32865}), 'OMOP / All of Us PPI concept ids'),
    ('phenotypes.py', 'MEASUREMENT_DEFINITIONS.physical_measurement_concept_ids'): ('spec', frozenset({903133, 903118, 903115, 903126}), 'OMOP / All of Us PPI concept ids'),
    ('phenotypes.py', 'MEASUREMENT_DEFINITIONS.unit_conversions'): ('unit', frozenset({2.54000508, 2.54, 100.0, 30.48, 30.480061, 0.09148, 2.152, 0.1, 10.0, 1.215}), 'inch, foot and US survey inch/foot to cm; creatinine 1 mg/mmol = 8.84 mg/g; NGSP-IFCC master equation (ngsp.org); 1 g/L = 0.1 g/dL; 1 mg/dL = 10 mg/L; magnesium 24.305 g/mol, divalent: 1 mEq/L = 1.215 mg/dL'),
    ('phenotypes.py', '_BLOOD_CELL_SUBTYPE_COUNTS'): ('unit', frozenset({0.001}), '1 cell/uL = 0.001 thousand/uL'),
    ('phenotypes.py', 'MEASUREMENT_DEFINITIONS.minimum_age_years'): ('spec', frozenset({20.0}), 'CDC 2000 growth charts end at age 20'),
    ('phenotypes.py', 'MEASUREMENT_DEFINITIONS.excluded_source_concept_ids'): ('spec', frozenset({903109, 903114, 903130, 903110, 903129, 903106, 903112, 903105, 903108}), 'OMOP / All of Us PPI concept ids'),
    ('phenotypes.py', 'LAB_ANALYTE_DEFINITIONS.unit_conversions'): ('unit', frozenset({8.84}), 'inch, foot and US survey inch/foot to cm; creatinine 1 mg/mmol = 8.84 mg/g; NGSP-IFCC master equation (ngsp.org)'),
    ('phenotypes.py', 'CKD_EPI_2021_SEX_COEFFICIENTS'): ('spec', frozenset({0.7, -0.241, 1.012, 0.9, -0.302}), 'CKD-EPI 2021 creatinine equation (Inker et al. 2021, NEJM 385:1737)'),
    ('phenotypes.py', 'CKD_EPI_2021_SCALE'): ('spec', frozenset({142.0}), 'CKD-EPI 2021 creatinine equation (Inker et al. 2021, NEJM 385:1737)'),
    ('phenotypes.py', 'CKD_EPI_2021_UPPER_EXPONENT'): ('spec', frozenset({-1.2}), 'CKD-EPI 2021 creatinine equation (Inker et al. 2021, NEJM 385:1737)'),
    ('phenotypes.py', 'CKD_EPI_2021_AGE_FACTOR'): ('spec', frozenset({0.9938}), 'CKD-EPI 2021 creatinine equation (Inker et al. 2021, NEJM 385:1737)'),
    ('phenotypes.py', 'measurement_targets'): ('definitional', frozenset({0.25, 0.75}), 'quartiles of a metadata summary'),
    ('phenotypes.py', 'MINIMUM_REPORTED_PARTICIPANTS'): ('spec', frozenset({21}), 'All of Us Data and Statistics Dissemination Policy: no count of 1 to 20'),
    ('phenotypes.py', '_age_on'): ('derived', frozenset({7, 365.25}), 'only the birth year is released, so July 1 (month 7) is the unbiased birthday; 365.25-day Julian year'),
    ('pipeline.py', 'PART'): ('definitional', frozenset({4}), 'the exit status by which a job tells run_step.sh that it made its part; 0 to 3 have other meanings'),
    ('data.py', '_ALIGNMENT_FIELD'): ('spec', frozenset({0xD935}), 'the ZIP extra field of Android zipalign, listed in the Info-ZIP extra field registry'),
    ('cli.py', 'run'): ('spec', frozenset({130}), 'POSIX exit status 128 + SIGINT'),
    ('cli.py', 'FAILED_FITS'): ('definitional', frozenset({3}), 'the first exit status that is free: 0 is success, 1 an uncaught error, 2 a usage error (argparse)'),
    ('effects_by_type.py', 'LEVEL'): ('definitional', frozenset({0.9}), "what the report on effects by type counts and compares (benchmarks/results/variant_effects); no fit reads it"),
    ('effects_by_type.py', 'PARTNERS'): ('definitional', frozenset({20}), "what the report on effects by type counts and compares (benchmarks/results/variant_effects); no fit reads it"),
    ('effects_by_type.py', 'FREQUENCY_EDGES'): ('definitional', frozenset({0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2}), "what the report on effects by type counts and compares (benchmarks/results/variant_effects); no fit reads it"),
    ('effects_by_type.py', 'LENGTH_EDGES'): ('definitional', frozenset({10, 12}), "what the report on effects by type counts and compares (benchmarks/results/variant_effects); no fit reads it"),
    ('effects_by_type.py', 'SIZES'): ('definitional', frozenset({0.01, 0.03, 0.1}), "what the report on effects by type counts and compares (benchmarks/results/variant_effects); no fit reads it"),
    ('effects_by_type.py', 'HELD'): ('definitional', frozenset({0.8, 0.95}), "what the report on effects by type counts and compares (benchmarks/results/variant_effects); no fit reads it"),
    ('effects_by_type.py', 'LOG_SQUARES'): ('derived', frozenset({-80.0, 20.0, 5_001}), 'squared effects from e^-80 to e^20, 100 / 5,000 = 2% apart: variants within 2% count as equal'),
    ('effects_by_type.py', 'Tally.effective'): ('math', frozenset({3.0}), "a normal variable's fourth moment over its squared second"),
    ('effects_by_type.py', 'verdict'): ('definitional', frozenset({4.0}), "what the report on effects by type counts and compares (benchmarks/results/variant_effects); no fit reads it"),
    ('phenotype_measurement.py', 'READING_ROUNDINGS'): ('derived', frozenset({8}), "a recorded value's rounded float64 operations before the model (unit conversion, a same-day mean's sum and division), each at most half an ulp, with margin; Higham 2002 section 2.2"),
    ('fit.py', '_fit_models'): ('unit', frozenset({3600.0}), 'seconds per hour'),
    ('measurement.py', '_group_code_moments'): ('definitional', frozenset({256}), 'the 256 values of an 8-bit store code, the square lookup table'),
    ('tilted_laws.py', '_spend_pass'): ('definitional', frozenset({10}), "a log line at every tenth of a plan's passes; no fit reads it"),
    ('phase_timer.py', 'GB'): ('unit', frozenset({1e9}), 'bytes per GB'),
    ('bucket.py', 'COMPOSE_SOURCES'): ('spec', frozenset({32}), "Cloud Storage's compose: at most 32 source objects into one (cloud.google.com/storage/docs/composite-objects)"),
    ('bucket.py', 'DOWNLOAD_SECONDS'): ('external-config', frozenset({3600.0}), "Google's client: how long it resumes one broken read, an hour for its own 120 s; no result depends on it"),
    ('report.py', 'NULL_VARIANCE'): ('spec', frozenset({1e-12}), "the threshold of the pre-registered test of SV gain (benchmarks/bench_real/SV_GAIN_PRESPEC.txt); it names a fit without signal and enters no table"),
    ('score.py', '_prediction_budget'): ('derived', frozenset({4}), "four plan arrays at peak (concatenation, unique work, union, positions), and four caller arrays per scoring column (linear variances, linear predictor, predictive mean, predictive variance)"),
    ('score.py', 'score_batches'): ('derived', frozenset({4}), "the host shared four ways: the loaded models, the scorer's per-model plan positions, its accumulators, and its read-ahead buffers"),
    ('gatksv_store_rows.py', 'PHRED_SCALE'): ('definitional', frozenset({10.0}), 'the phred scale of a genotype quality: Q = -10 log10 P(miscall) (Ewing and Green 1998, Genome Res 8:186)'),
    ('direct_sv.py', '_MERGED_COPIES'): ('derived', frozenset({3}), "byte accounting of a merged code block: the imputed rows read, the direct rows read and the block itself, one byte per entry each"),
    ('effects.py', 'LENGTH_DECADE'): ('definitional', frozenset({10}), 'decades of SV length from the 50 bp SV definition: the effects summary display bins, never a fit input'),
    ('held_out.py', 'BOOTSTRAP_RESAMPLES'): ('spec', frozenset({2000}), 'Efron and Tibshirani, An Introduction to the Bootstrap (1993), section 19.3: 1,000 to 2,000 resamples for a percentile interval'),
    ('effects.py', 'CONFIDENCE_LEVEL'): ('definitional', frozenset({0.95}), 'the two-sided 95% interval every reported interval is'),
    ('effects.py', 'JACKKNIFE_BLOCKS'): ('spec', frozenset({200}), "LD score regression's 200-block jackknife (Bulik-Sullivan et al. 2015, Nat Genet 47:291)"),
    ('effects.py', 'FREQUENCY_EDGES'): ('definitional', frozenset({0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2}), 'minor allele frequency display bins of the effects summary at 1-2-5 steps per decade up to 0.5, never a fit input'),
    ('held_out.py', 'STACKING_SPLITS'): ('spec', frozenset({5}), 'five-fold cross-fitting of the stacking weights, as in Hastie, Tibshirani and Friedman, The Elements of Statistical Learning (2009), section 7.10.1'),
    ('shared_codes.py', 'RUN'): ('derived', frozenset({32}), 'records whose rows are looked up at once: longer runs have more different rows, shorter ones a byte a person more often; it changes memory and time alone'),
    ('shared_codes.py', 'PART'): ('derived', frozenset({8}), 'records with at most 3^8 = 6,561 rows of whole genotypes, whose numbers fit in 2 bytes; it changes memory and time alone'),
    ('shared_codes.py', 'GROUP'): ('derived', frozenset({512}), 'records whose lists stand together, a block of people at a time; it changes memory and time alone'),
    ('shared_codes.py', 'PEOPLE'): ('derived', frozenset({1024}), 'people whose part of 64 float64 columns is 512 KiB, half a second-level cache of 1 MiB; it changes memory and time alone'),
    ('shared_codes.py', 'WARP'): ('spec', frozenset({32}), 'threads of a warp on an NVIDIA card (CUDA C++ Programming Guide)'),
    ('shared_codes.py', 'WORD'): ('definitional', frozenset({16}), 'places of 2 bits in a word of 32'),
    ('shared_codes.py', '_TABLES'): ('derived', frozenset({4}), 'tables counted in by turns, so that no count waits for the one before; it changes the time alone'),
    ('shared_codes.py', '_SPREAD'): ('math', frozenset({0x9E3779B97F4A7C15}), '2^64 over the golden ratio, to the nearest odd number (Knuth, The Art of Computer Programming, volume 3, section 6.4)'),
    ('shared_codes.py', '_HALF_WORD'): ('definitional', frozenset({32}), 'half the bits of a word of 64'),
    ('shared_crosses.py', '_SHARE_BITS'): ('derived', frozenset({16}), 'a code of 8 bits times a share has 24, so with an offset it is exact in 32, and a person with a 65,536th of the largest weight still counts'),
    ('shared_crosses.py', '_NEXT'): ('math', frozenset({5.0}), 'the golden section (sqrt(5) - 1) / 2, whose multiples lie most evenly between 0 and 1 (Knuth, The Art of Computer Programming, volume 3, section 6.4)'),
    ('shared_rows.py', '_WIDTHS'): ('derived', frozenset({64, 32, 16, 8, 4}), 'columns multiplied at once: whole 64-byte cache lines of float64, or half a line; a column has the same bits in each, so it changes the time alone'),
    ('shared_rows.py', '_TASKS'): ('derived', frozenset({24}), 'about how many sums of its own a product back is cut into: enough that most of 64 threads find work, and few enough that adding them up costs little beside making them; it orders the terms of a sum and changes nothing else'),
    ('shared_rows.py', '_ROOM'): ('derived', frozenset({65_536}), 'rows of 64 columns, 34 MB: the sums of about fifty groups of 512 records, one task each; it orders the terms of a sum and changes nothing else'),
    ('host_kernels.py', '_ROWS'): ('derived', frozenset({64}), 'rows of a task, whole tiles of the BLAS kernels and few enough to keep every worker busy; it changes the time and the last digits alone'),
    ('packed_genotypes.py', '_THREADS'): ('spec', frozenset({256}), 'a launch\'s threads: eight warps of 32; no result depends on it'),
    ('host_kernels.py', '_LINE'): ('spec', frozenset({8}), 'bytes in a 64-bit word, and float64 values in a 64-byte cache line'),
    ('host_kernels.py', 'one_processor_free'): ('derived', frozenset({4}), 'the processors from which leaving one free costs at most a quarter of the speed, against a wait of 12 to 20 times beside one busy process; it changes the time alone'),
    ('host_kernels.py', '_block_side'): ('derived', frozenset({1024, 18}), 'bytes per KiB, the unit of sysfs cache sizes; 2^18 bytes, a small second-level cache, where none is listed: it changes the time alone'),
    ('product_statistics.py', 'BLOCK_RECORDS'): ('derived', frozenset({8192}), 'the records of a block: the fastest of the widths timed (512 to 8,192, 100,000 people); the fit sweeps by blocks, whose order moves its last digits alone'),
    ('product_statistics.py', 'PROBES'): ('derived', frozenset({32}), 'random columns of the estimate of ||G e_j||^2: relative standard error of their sum at most sqrt(2 / 32), and it moves the start of the empirical Bayes alone'),
    ('code_products.py', 'DIGIT_BITS'): ('derived', frozenset({7}), 'the widest balanced digit that fits int8 with room for the sign'),
    ('code_products.py', 'OPERAND_DIGITS'): ('derived', frozenset({8}), '7 x 8 - 2 >= 53 fp64 mantissa bits (math-epeb)'),
    ('code_products.py', 'INT32_EXACT_DIGIT_ROWS'): ('definitional', frozenset({31}), 'int32 range 2^31 - 1'),
    ('code_products.py', '_FLOAT64_BYTES'): ('derived', frozenset({8}), "byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays"),
    ('code_products.py', '_INT32_BYTES'): ('derived', frozenset({4}), "byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays"),
    ('code_products.py', '_digit_working_bytes'): ('derived', frozenset({4}), "byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays"),
    ('code_products.py', 'INT8_GEMM_ALIGNMENT'): ('spec', frozenset({4}), 'cuBLAS int8 GEMM leading dimensions must be multiples of 4'),
    ('code_products.py', 'CodeBlockTile._codes_times'): ('derived', frozenset({4}), "byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays"),
    ('code_products.py', 'CodeBlockTile._codes_times_block'): ('derived', frozenset({3}), "byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays"),
    ('code_products.py', 'CodeBlockTile._digit_products'): ('derived', frozenset({4}), "byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays"),
    ('code_products.py', 'CodeBlockTile._codes_times_operand'): ('derived', frozenset({3}), "byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays"),
    ('code_products.py', 'CodeBlockTile._codes_transposed_times'): ('derived', frozenset({3, 6}), "byte accounting of a sample: three float64 recombination terms, and for the squares its codes, their int16 squares, the shifted copy of these and an int8 digit"),
    ('code_products.py', 'CodeBlockTile._squared_codes_times_operand'): ('derived', frozenset({4, 3}), "byte accounting of this module's arrays: itemsizes and the number of simultaneously live arrays"),
    ('cohort.py', 'SECOND_DEGREE_KINSHIP'): ('spec', frozenset({-3.5}), 'KING second-degree kinship bound 2^-3.5 (Manichaikul et al. 2010, Table 1)'),
    ('compute_budget.py', '_CGROUP_V1_UNLIMITED'): ('spec', frozenset({63}), 'Linux PAGE_COUNTER_MAX, (2^63 - 1) rounded down to a page (include/linux/page_counter.h)'),
    ('compute_budget.py', '_detect_available_host_ram_bytes'): ('unit', frozenset({1024}), '/proc/meminfo reports kB'),
    ('compute_budget.py', '_address_space_headroom_bytes'): ('unit', frozenset({1024}), '/proc/self/status reports VmSize in kB'),
    ('memory_broker.py', '_M_MMAP_MAX'): ('spec', frozenset({-4}), 'glibc malloc/malloc.h: M_MMAP_MAX is mallopt parameter -4 (M_TRIM_THRESHOLD -1); the values set, 0 mmap chunks and trim (size_t)-1, are derived in the module docstring (Host allocator)'),
    ('memory_broker.py', '_CUPY_ALLOCATION_ALIGNMENT'): ('spec', frozenset({512}), "CuPy's memory pool rounds every allocation to 512 bytes (cupy/cuda/memory.pyx, _round_size)"),
    ('draw_laws.py', '_PHILOX_MULTIPLIERS'): ('spec', frozenset({0xD2511F53, 0xCD9E8D57}), 'Philox4x32 round multipliers (Salmon, Moraes, Dror and Shaw 2011; Random123 philox.h)'),
    ('draw_laws.py', '_PHILOX_WEYL'): ('spec', frozenset({0x9E3779B9, 0xBB67AE85}), 'Philox4x32 Weyl key increments (Salmon et al. 2011; Random123 philox.h)'),
    ('draw_laws.py', '_PHILOX_ROUNDS'): ('spec', frozenset({10}), 'Philox4x32-10: the ten rounds Salmon et al. 2011 recommend (Crush-resistant with margin)'),
    ('draw_laws.py', '_WORD_BITS'): ('definitional', frozenset({32}), 'Philox4x32 words are 32 bits'),
    ('draw_laws.py', '_WORD_MASK'): ('definitional', frozenset({0xFFFFFFFF}), 'the low 32 bits of a uint64'),
    ('draw_laws.py', '_HIGH_SHIFT'): ('spec', frozenset({5}), 'genrand_res53 (Matsumoto and Nishimura, MT19937 reference): (a >> 5) 2^26 + (b >> 6), over 2^53'),
    ('draw_laws.py', '_LOW_SHIFT'): ('spec', frozenset({6}), 'genrand_res53 (Matsumoto and Nishimura, MT19937 reference): (a >> 5) 2^26 + (b >> 6), over 2^53'),
    ('draw_laws.py', '_LOW_BITS'): ('spec', frozenset({26}), 'genrand_res53 (Matsumoto and Nishimura, MT19937 reference): (a >> 5) 2^26 + (b >> 6), over 2^53'),
    ('draw_laws.py', '_MANTISSA_BITS'): ('definitional', frozenset({53}), 'the float64 significand is 53 bits'),
    ('dosage_store.py', 'CODES_PER_DOSAGE'): ('spec', frozenset({127}), '8-bit store format; a CRC32C is 4 bytes'),
    ('dosage_store.py', 'MAXIMUM_CODE'): ('spec', frozenset({254}), '8-bit store format; a CRC32C is 4 bytes'),
    ('dosage_store.py', 'MISSING_CODE'): ('spec', frozenset({255}), '8-bit store format; a CRC32C is 4 bytes'),
    ('dosage_store.py', 'MAXIMUM_DOSAGE_MILLI'): ('spec', frozenset({2000}), '8-bit store format; a CRC32C is 4 bytes'),
    ('dosage_store.py', 'ZSTD_LEVEL'): ('spec', frozenset({3}), 'libzstd ZSTD_CLEVEL_DEFAULT'),
    ('dosage_store.py', '_UNWRITTEN_CHUNK'): ('definitional', frozenset({64}), 'uint64 maximum as the unwritten-chunk sentinel'),
    ('dosage_store.py', '_SHARD_INDEX_ENTRY_BYTES'): ('spec', frozenset({16}), '8-bit store format; a CRC32C is 4 bytes'),
    ('dosage_store.py', '_CRC32C_BYTES'): ('spec', frozenset({4}), '8-bit store format; a CRC32C is 4 bytes'),
    ('dosage_store.py', 'encode_dosage_milli'): ('definitional', frozenset({500, 1000}), 'round-half-up integer division in milli units'),
    ('dosage_store.py', '_code_array_metadata'): ('spec', frozenset({3}), 'Zarr format version 3'),
    ('dosage_store.py', '_column_metadata'): ('spec', frozenset({3}), 'Zarr format version 3'),
    ('dosage_store.py', 'chromosome_number'): ('spec', frozenset({22}), 'human autosomes chr1-chr22'),
    ('dosage_store.py', 'DEFAULT_INNER_CHUNK_ROWS'): ('derived', frozenset({64}), 'minimax-regret chunk rows over read runs no shorter than the smallest Stage 0 tile, from the measured read-path cost fit'),
    ('engine_kernels.py', '_tilted_row_bytes'): ('derived', frozenset({3}), "byte accounting of a chunk's device copies: its three float64 inputs (log u, P, h)"),
    ('line_integrals.py', '_moving_line_sum'): ('derived', frozenset({3}), "byte accounting of a (row, step) pair on the device: its three float64 outputs (log Z, mean, variance) beside its inputs"),
    ('prior_curvature.py', '_derivative_chunk'): ('derived', frozenset({7}), "allocation rounding of a derivative chunk: three outputs (fields, mean-density, second-density), three gathered inputs (scale, precision, shift), and the improper flag, each at most one CuPy allocation quantum beyond the row-byte account"),
    ('engine_kernels.py', 'derivative_row_bytes'): ('derived', frozenset({8, 3}), "byte accounting of a derivative chunk's device row: its eight fields and three float64 inputs beside its two K outputs"),
    ('engine_kernels.py', 'variant_derivatives'): ('derived', frozenset({8}), "the eight per-row fields of prior_curvature._derivative_pieces (_DERIVATIVE_FIELDS)"),
    ('engine_kernels.py', '_objective_row_bytes'): ('derived', frozenset({6}), "byte accounting of a chunk's device arrays: three float64 inputs, two outputs and the |log Z| temporary per row"),
    ('fast_scoring.py', 'SIGNED_CODE_OFFSET'): ('spec', frozenset({127.0}), '8-bit store code offset'),
    ('fast_scoring.py', '_FLOAT64_BYTES'): ('definitional', frozenset({8}), 'float64 itemsize'),
    ('fast_scoring.py', '_TILE_ROWS'): ('derived', frozenset({32}), '32 rows x 64 samples of fp64 are 16 KB, half the L1 data cache of an x86-64 core; no result depends on it'),
    ('fast_scoring.py', '_TILE_SAMPLES'): ('derived', frozenset({64}), '32 rows x 64 samples of fp64 are 16 KB, half the L1 data cache of an x86-64 core; no result depends on it'),
    ('fast_scoring.py', '_ROWS_AT_ONCE'): ('derived', frozenset({4}), 'one load and one store of a running sum per 4 products; no result depends on it'),
    ('fast_scoring.py', '_WORKER_ROWS'): ('derived', frozenset({1024}), 'measured: 8 workers scored faster with more rows each from 64 to 1,024, and no faster at 2,048, 4,096 and 7,500; no result depends on it'),
    ('binary_likelihood.py', 'predictive_intercept_shift.xtol'): ('derived', frozenset({4.0}), "rtol = 4 eps is scipy's minimum; xtol = 4 eps min(p, 1 - p) since the logistic slope is at most 1/4"),
    ('binary_likelihood.py', 'predictive_intercept_shift.rtol'): ('derived', frozenset({4.0}), "rtol = 4 eps is scipy's minimum; xtol = 4 eps min(p, 1 - p) since the logistic slope is at most 1/4"),
    ('binary_likelihood.py', 'BernoulliSites.updated'): ('math', frozenset({0.25}), 'second-order gain of a precision change D in a Gaussian: (tr(D S) - log det(I + D S)) / 2 = tr((D S)^2) / 4'),
    ('shared_codes.py', 'SIGNED_CODE_OFFSET'): ('spec', frozenset({127}), '8-bit store code offset'),
    ('device_sweep.py', 'PANEL'): ('spec', frozenset({32}), 'the CUDA warp width (CUDA C++ Programming Guide, warpSize = 32): one lane per panel member, and the shuffles reduce across it'),
    ('device_sweep.py', 'MAX_THREADS'): ('spec', frozenset({1024}), "CUDA's maximum threads per block (CUDA C++ Programming Guide, maxThreadsPerBlock = 1024 for every compute capability >= 2.0), a power of two as the tree reduction needs"),
    ('fit_journal.py', 'SHARE'): ('derived', frozenset({0.01}), 'the share of a fit\'s time that keeping what it can go on from may take: a stop then costs about a hundred times what one writing takes. No result depends on it'),
    ('device_sweep.py', 'GRAM_COLUMNS'): ('derived', frozenset({16}), "panels whose columns are decoded together: a sixteenth of a decoding and a launch per panel, and three dense arrays of 512 columns, 1.2 GB at 100,000 people"),
    ('piece_sweeps.py', 'PIECE'): ('derived', frozenset({1024}), 'the records with one correlation for all orders and traits: 2 kB a record, which stays in a core\'s share of the third-level cache. The solution does not depend on it'),
    ('piece_sweeps.py', '_PRODUCTS'): ('derived', frozenset({10.0}), 'measured: a visit\'s products with the genotypes took 4 to 23 passes over its members at 100,000 people, 2.5 to 4.4 at 12,000. Another value changes the time: 3 took 2 to 3 % more, and solves ended no lower with either'),
    ('linked_effects.py', '_SIDE'): ('derived', frozenset({64}), 'the records eliminated at once, whose columns stay in a core\'s second-level cache; it changes the time alone'),
    ('piece_sweeps.py', '_SIDE'): ('derived', frozenset({64}), 'the rows and columns of a table written with their mirror image: 8 kB each, so both stay in the first-level cache; it changes the time alone'),
    ('piece_sweeps.py', '_SQUARE'): ('derived', frozenset({128}), 'the members whose first laws one task makes; it changes the time alone'),
    ('piece_sweeps.py', '(_LN2_HIGH, _LN2_LOW)'): ('math', frozenset({0.693147180369123816490, 1.90821492927058770002e-10}), 'log 2 split after 32 bits (fdlibm, e_exp.c)'),
    ('piece_sweeps.py', '_ROUNDS'): ('definitional', frozenset({1.5, 52}), 'the bits of a double after its first: from 2^52 on, doubles are whole numbers'),
    ('piece_sweeps.py', '_exponentials'): ('math', frozenset({6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0, 362880.0, 3628800.0, 39916800.0, 479001600.0, 6227020800.0, 1023, 52}), 'the factorials 3! to 13! of the exponential series, and the exponent bias and mantissa bits of a double (IEEE 754)'),
    ('piece_sweeps.py', '_walk'): ('definitional', frozenset({5}), 'the rows of scratch that _nodes and _law name'),
    ('piece_sweeps.py', '_look'): ('definitional', frozenset({5}), 'the rows of scratch that _nodes and _law name'),
    ('piece_sweeps.py', '_LENGTHS'): ('derived', frozenset({-6.0, 4.0}), 'from 1/64 of a standard deviation to 8, by factors of two: below, a step gains less than a solve\'s tolerance unless Newton\'s does; the sides of a law\'s modes lie closer than 8 unless one has under a 64th of its weight'),
    ('piece_sweeps.py', '_shorten'): ('definitional', frozenset({5}), 'the rows of scratch that _nodes and _law name'),
    ('piece_sweeps.py', '_begin_laws'): ('definitional', frozenset({5}), 'the rows of scratch that _nodes and _law name'),
    ('piece_sweeps.py', '_SAMPLES'): ('derived', frozenset({1024}), 'the samples of a task: 8 kB a column, so that a few columns stay in the first-level cache; it orders the terms of a sum and changes nothing else'),
    ('piece_sweeps.py', '(_KL, _SIZE, _MEAN, _VARIANCE, _SHIFT, _LEFT)'): ('definitional', frozenset({6}), 'the six quantities named'),
    ('piece_sweeps.py', '_law_with_mean'): ('derived', frozenset({4.0}), 'the roundings in a shift that a Newton step can no longer tell apart: the shift, the mean, the variance and their quotient, one each'),
    ('piece_sweeps.py', 'PieceSweeps._advance'): ('definitional', frozenset({4}), 'the sums of a walk: C, S, Q~ and the size of the terms of C'),
    ('piece_chains.py', 'LINKED'): ('derived', frozenset({0.3}), 'which trades are proposed. The chains have the same posterior with any value; it changes how soon they cross between linked records'),
    ('piece_chains.py', '_LANES'): ('derived', frozenset({8}), 'the single-precision numbers in the 256-bit registers of AVX2; it changes the time, and which of equal nodes a random number picks'),
    ('single_precision.py', '_ROUNDS'): ('definitional', frozenset({1.5, 23}), 'the bits of a single-precision number after its first (IEEE 754): from 2^23 on they are whole numbers'),
    ('single_precision.py', '(_PER_LN2, _LN2_HIGH, _LN2_LOW)'): ('math', frozenset({0.693359375}), '355/512, log 2 to 9 bits (Cephes, expf.c)'),
    ('single_precision.py', '_SERIES'): ('math', frozenset({6, 24, 120, 720, 5040}), 'the factorials 3! to 7! of the exponential series'),
    ('single_precision.py', '_exponentials'): ('definitional', frozenset({127, 23}), 'the exponent bias and mantissa bits of a single-precision number (IEEE 754)'),
    ('shared_rows.py', '_put_vector.generated'): ('definitional', frozenset({3, 4, 8, 32}), "the places of the source and its row among the arguments, the bits of a byte and those of LLVM's shuffle mask"),
    ('single_precision.py', 'WIDEST'): ('derived', frozenset({80.0}), 'below log 2^127 = 88 with room for a factor. Beyond it log(1 + q (e^y - 1)) is y + log q to single precision for every q from 1e-6 on'),
    ('single_precision.py', '_ROOT_HALF'): ('definitional', frozenset({0x3F3504F3}), 'the bits of 1 / sqrt(2) in single precision (IEEE 754)'),
    ('single_precision.py', '_LOGARITHM'): ('math', frozenset({7.0376836292e-2, -1.1514610310e-1, 1.1676998740e-1, -1.2420140846e-1, 1.4249322787e-1, -1.6668057665e-1, 2.0000714765e-1, -2.4999993993e-1, 3.3333331174e-1}), 'the logarithm from 1 / sqrt(2) to sqrt(2) (Cephes, logf.c)'),
    ('single_precision.py', '_growths'): ('definitional', frozenset({127, 23}), 'the exponent bias and mantissa bits of a single-precision number (IEEE 754)'),
    ('single_precision.py', '_logarithms'): ('definitional', frozenset({23}), 'the mantissa bits of a single-precision number (IEEE 754)'),
    ('law_learning.py', '_TOLD'): ('definitional', frozenset({6}), 'how many of the rounds are told in the log; no result reads it'),
    ('settled.py', '(LOSS, DRIFT)'): ('definitional', frozenset({0.002}), 'what settled means: the r2 that may be lost where one of two starts is right and the other is used, and the standard errors that a law may still move'),
    ('settled.py', 'ERRORS'): ('definitional', frozenset({3.0}), 'what settled means: chance alone puts two starts this many standard errors apart in about one trait of 700, for a normal error'),
    ('settled.py', 'NATS'): ('definitional', frozenset({3.0}), 'what settled means: a trait tells two laws apart from odds of twenty to one on, log 20 = 3.0'),
    ('settled.py', 'CHAINS'): ('derived', frozenset({4}), 'products between the errors of two starts with C chains have (C - 1)^2 degrees of freedom: nine tell their mean square within half of itself, four or one do not'),
    ('settled.py', '_apart'): ('math', frozenset({4.0}), "the variance of |d + e|^2 for a normal e of covariance S is 2 tr S^2 + 4 d'Sd"),
    ('yes_no_terms.py', 'NARROW'): ('derived', frozenset({0.2}), 'a node of .2 standard errors: over 48 laws and 10 records with few cases the likelihood as a parabola across it was off by at most .005 nats'),
    ('yes_no_terms.py', '(_CLOSE, _INNER)'): ('derived', frozenset({0.3}), 'even points one deviation apart sum a normal density to 1e-8; .3 of the size leaves room for the likelihood beside it, and .15 around zero lies below the narrowest wide node'),
    ('yes_no_terms.py', '(DEVIATIONS, BEYOND)'): ('derived', frozenset({5.0, 10.0}), 'a normal law has 6e-7 of its mass beyond five deviations; ten standard errors past the best effect a likelihood is e^-50 of its peak, or flat'),
    ('yes_no_terms.py', '_PARTS'): ('derived', frozenset({8}), 'steps of a fourth-order rule between two points: their error is far below what the sums over the points are off by'),
    ('yes_no_terms.py', '_points'): ('math', frozenset({6.0}), 'the weights of the classical Runge-Kutta rule'),
    ('yes_no_terms.py', '(_FLATTEST, _RAREST)'): ('derived', frozenset({1e-3, 1e-6}), 'the curve differs from the one at the bound by less than 1e-4 of itself within 30 standard errors, and a smaller c would lose digits of single precision'),
    ('yes_no_terms.py', '_shaped'): ('math', frozenset({3.0, 4.0, 6.0}), 'binomial coefficients, and the fourth derivative of the likelihood with its constant fitted anew'),
    ('yes_no_terms.py', 'Asked.about'): ('math', frozenset({6.0}), 'the fourth derivative of log(1 + e^x) is p (1 - p) (1 - 6 p (1 - p))'),
    ('yes_no_terms.py', 'terms_of'): ('definitional', frozenset({3, 4}), 'the third and fourth power of the codes, for the third and fourth derivative'),
    ('piece_chains.py', '_ones'): ('definitional', frozenset({0x5555555555555555, 0x3333333333333333, 0x0F0F0F0F0F0F0F0F, 0x0101010101010101, 4, 56}), 'the masks and shifts that count the ones of a word of 64 bits (Warren, Hacker\'s Delight, section 5-1)'),
    ('piece_chains.py', '_lay_out'): ('definitional', frozenset({5}), 'the rows of scratch that piece_sweeps._nodes names'),
    ('device_sweep.py', 'PIECE_COLUMNS'): ('definitional', frozenset({3}), 'the per-member ELBO pieces the host sweep returns: KL term, ||x||^2 v, and the KL pieces sizes'),
    ('code_products.py', '_CUDA_R_8I'): ('spec', frozenset({3}), 'cudaDataType and cublasComputeType_t values (library_types.h, cublas_api.h)'),
    ('code_products.py', '_CUDA_R_32I'): ('spec', frozenset({10}), 'cudaDataType and cublasComputeType_t values (library_types.h, cublas_api.h)'),
    ('code_products.py', '_CUBLAS_COMPUTE_32I'): ('spec', frozenset({72}), 'cudaDataType and cublasComputeType_t values (library_types.h, cublas_api.h)'),
    ('wide_sweeps.py', 'WHOLE'): ('definitional', frozenset({-21}), 'the kernels\' own cut, WHOLE in cuda/genotypes.cu: two pieces of eleven digits'),
    ('wide_sweeps.py', '_BESIDE'): ('derived', frozenset({4}), 'blocks between two moves of the residuals: with 20,000 people, 20,000 records and eight yes/no traits four needed 11.5 passes to within .001 where one needed 10.6, and the people\'s arrays cross the card\'s memory a quarter as often (benchmarks/results/wide_blocks)'),
    ('wide_sweeps.py', 'codes_bytes'): ('definitional', frozenset({3, 6}), 'the arrays with one entry a record: four of int32 and two of float32, and three of eight bytes'),
    ('compute_budget.py', 'LIBRARIES_BYTES'): ('derived', frozenset({215_000_000}), 'a third of the 645 MB outside the pool with which three fits side by side ran out of their count on an H100; it decides how many traits go side by side and nothing else'),
    ('band_solve.py', 'RANK'): ('derived', frozenset({150}), 'measured: so many independent directions had the 700 coefficients of a class density; it decides how many traits go side by side and nothing else'),
    ('card_sampler.py', '_LANES'): ('spec', frozenset({32}), 'the threads of a warp, each of which takes one size of the points; no result depends on it'),
    ('card_genotypes.py', 'PEOPLE_A_BLOCK'): ('derived', frozenset({5_000}), 'the 20,000 people of that measurement over its four blocks: what unrelated records correlate by chance goes with records over people'),
    ('card_sampler.py', '_ADDED'): ('derived', frozenset({0.003}), 'the variance of people\'s scores that pieces drawn at once may add: of four of 976 pieces, calculated and in the test of the closed form; it decides how many are drawn at once'),
    ('card_sampler.py', 'laid_out_bytes'): ('definitional', frozenset({6}), 'the arrays with one int32 a record: its place in its packed piece, its row, its way into the tile, its number, its place among the sums and where its partners begin'),
    ('card_sampler.py', 'sampler_bytes'): ('definitional', frozenset({3}), "a trait's weights, start and target by person, and what a column's sums hold beside the covariates"),
    ('card_sampler.py', '_THREADS'): ('spec', frozenset({256}), 'a launch\'s threads: eight warps of 32, a power of two as the kernels\' sums over a block need; no result depends on it'),
    ('card_sweep.py', '_THREADS'): ('spec', frozenset({256}), 'a launch\'s threads: eight warps of 32, a power of two as the kernels\' sums over a block need; no result depends on it'),
    ('card_sweep.py', '_DIRECTLY'): ('derived', frozenset({12}), 'where the two ways to multiply should take equally long on an A100: calculated from measured rates of memory and arithmetic, not measured itself. Both end at the same solution'),
    ('card_sweep.py', 'CardSweeps.seat'): ('definitional', frozenset({3, 4, 5}), 'a group\'s four sums, the three whole numbers kept of each disease, and the five numbers of a walked law'),
    ('card_sweep.py', 'CardSweeps._step'): ('spec', frozenset({32}), 'the CUDA warp width (CUDA C++ Programming Guide, warpSize = 32)'),
    ('card_genotypes.py', '(_VALUES, _SQUARES, _SQUARES_LOW, _CUBES, _FOURTHS)'): ('definitional', frozenset({3, 4}), 'what the kernel decode writes, numbered as in cuda/genotypes.cu'),
    ('card_tables.py', '_THREADS'): ('spec', frozenset({256}), 'a launch\'s threads: eight warps of 32, as everywhere; no result depends on it'),
    ('card_law.py', '_THREADS'): ('spec', frozenset({256}), 'a launch\'s threads: eight warps of 32, as everywhere; no result depends on it'),
    ('card_log_odds.py', '_THREADS'): ('spec', frozenset({256}), 'a launch\'s threads: eight warps of 32, as everywhere; no result depends on it'),
    ('card_sampler.py', 'likelihoods'): ('definitional', frozenset({6.0}), 'the fourth derivative of log(1 + e^eta) is p (1 - p) (1 - 6 p (1 - p))'),
    ('card_shares.py', 'CHUNK'): ('derived', frozenset({8192}), 'the people of one block of threads in a move, CHUNK in cuda/genotypes.cu: 32 for each of 256 threads; it orders the terms of a sum'),
    ('card_genotypes.py', '_PEAK'): ('definitional', frozenset({1024.0}), 'a column\'s peak in the units of its higher piece of 11 digits, as the kernels cut it (cuda/genotypes.cu)'),
    ('card_genotypes.py', '_MOST_DIRECTLY'): ('derived', frozenset({3}), 'eight columns: the values of a thread\'s 16 people in eight columns take 128 of its 255 registers; no result depends on it'),
    ('card_genotypes.py', '_THREADS'): ('spec', frozenset({256}), 'a launch\'s threads: eight warps of 32, a power of two as the kernels\' sums over a block need; no result depends on it'),
    ('card_genotypes.py', '_SINGLE_SUMS'): ('spec', frozenset({74}), 'cublasComputeType_t values (cublas_api.h)'),
    ('card_genotypes.py', 'People._seat'): ('definitional', frozenset({3}), 'a chunk\'s sums before those of the covariates: the residual\'s largest value and sum, and the curvature'),
    ('card_genotypes.py', 'CardGenotypes._covariates_due'): ('spec', frozenset({32}), 'the CUDA warp width (CUDA C++ Programming Guide, warpSize = 32)'),
    ('card_genotypes.py', 'CardGenotypes.arrange'): ('definitional', frozenset({4, 127.0, 128.0}), 'the signed code of a homozygote, whose dosages 0, 1, 2 are -127, 0, 127; the power of two next to it, by which other codes are divided exactly; and the shift\'s place in a record\'s way (cuda/genotypes.cu)'),
    ('phenotype_measurement.py', 'FIT_TOLERANCE'): ('derived', frozenset({4}), 'searches compare spans of four evidence values to EVIDENCE_TOLERANCE; fits short of their maxima by a quarter of it move a span by at most half'),
    ('phenotype_measurement.py', '_noise_tables'): ('definitional', frozenset({3}), "a table's three entries per point: the value, its slope and its bend (_component_tables)"),
    ('phenotype_measurement.py', '_certified_step'): ('math', frozenset({3, 6.0}), "moments m = 0, 1, 2; arcsin x >= x + x^3 / 6 for x >= 0, the first two terms of a series without a negative one"),
    ('phenotype_measurement.py', '(_DONE, _PAST_TABLES, _PAST_NODES, _NOT_FINITE)'): ('definitional', frozenset({4}), "the names of the four ways in which a person's sums end"),
    ('phenotype_measurement.py', 'TRIAL_NODES'): ('derived', frozenset({8.0}), "a trial step past this many times a person's nodes is shortened, never approximated: it changes the time alone"),
    ('phenotype_measurement.py', '_Model._refined'): ('derived', frozenset({0.25}), "the tables' part of the relative tolerance, as in level_posterior"),
    ('phenotype_measurement.py', 'fit_occasion_model'): ('derived', frozenset({0.25, 0.75}), "n^(1/2), n^(3/4) and all of the n people one after the other, each n^(1/4) times the one before; the smaller fits set only the cost"),
    ('phenotype_measurement.py', '_Model.converge'): ('derived', frozenset({16.0, 0.25, 0.75}), "the damping's factors and the parts of the predicted gain that change it: every step taken rises and the undamped one certifies the end, so they change the time alone"),
    ('phenotype_measurement.py', '_averaged'): ('math', frozenset({3.0}), "the standard logistic's variance, pi^2 / 3"),
    ('phenotype_measurement.py', '_LATTICE_MATRICES'): ('derived', frozenset({12}), "the noise lattice's rows x K float64 matrices live at once, counted in its comment"),
    ('phenotype_measurement.py', '_component_tables.interpolated'): ('math', frozenset({5.0, 32.0, 64.0}), "the quintic Hermite interpolant at a cell's middle: 1/2, 5/32 and 1/64 of the ends' values, slopes and bends"),
    ('phenotype_measurement.py', '_hermite'): ('math', frozenset({3.0, 4.0, 6.0, 7.0, 8.0, 10.0, 15.0}), 'the quintic Hermite basis: 10 x^3 - 15 x^4 + 6 x^5, x - 6 x^3 + 8 x^4 - 3 x^5 and -4 x^3 + 7 x^4 - 3 x^5'),
    ('phenotype_measurement.py', '_tail_holds'): ('derived', frozenset({3, 4.0}), 'moments m = 0, 1, 2; |T|^m N(T; 0, tau^2) has four monotone pieces for m > 0 (two for m = 0)'),
    ('phenotype_measurement.py', '_person_posterior'): ('derived', frozenset({3, 0.25}), "moments m = 0, 1, 2, a table's three entries per point and a cell's far three weights; the relative tolerance split: half to the trapezoid rule, a quarter to each truncated tail"),
    ('phenotype_measurement.py', 'level_posterior'): ('derived', frozenset({3, 4, 5.0, 0.25}), "the five numbers that a node holds beside those of each occasion and component; the relative tolerance split: half to the trapezoid rule, a quarter to each truncated tail (budget ln(4 / tolerance)), and at most a quarter more from the tables; a person's three summary entries"),
    ('phenotype_measurement.py', '_GOLDEN'): ('math', frozenset({3.0, 5.0}), 'golden-section ratio (3 - sqrt 5) / 2'),
    ('phenotype_measurement.py', '_FLOAT64_BYTES'): ('definitional', frozenset({8}), 'float64 itemsize'),
    ('progress.py', '_QUIET_SECONDS'): ('unit', frozenset({60.0}), 'one minute without a progress line; only the log reads it'),
    ('progress.py', 'spelled'): ('unit', frozenset({60}), 'seconds per minute and minutes per hour'),
    ('progress.py', '_sizes'): ('unit', frozenset({1024}), 'bytes in the kB of /proc/self/status (proc(5))'),
    ('related_traits.py', 'NORMAL_MEDIAN'): ('math', frozenset({0.4549}), "the median of a chi-square value with one degree of freedom, 0.45494"),
    ('related_traits.py', '_ROWS'): ('derived', frozenset({16}), '2^16 effects are added up at once; it changes the memory, the time and the last digits alone'),
    ('related_traits.py', 'seen'): ('derived', frozenset({60}), "halvings of a bracket that begins at 0: they leave 2^-60 of its upper end, less than a double's rounding there (2^-53)"),
    ('related_traits.py', '_sampled'): ('derived', frozenset({700.0}), 'the largest double is e^709.8: past e^700 the chance is under 1e-304, nothing in any sum it enters, and the exponential stays finite'),
    ('annotation_design.py', '_SPLINE_DEGREE'): ('math', frozenset({3}), "the cubic spline: the lowest degree whose integral of f''^2 is finite with f'' continuous, and whose roughness penalty's null space is exactly the linear functions (Wahba 1990, section 1.3)"),
    ('scale_mixture.py', 'ROUGHNESS_ORDER'):('spec', frozenset({3}), 'third-difference roughness: its null space is a normal log-density, the proper lambda = infinity limit'),
    ('tilted_laws.py', '_HELD_ARRAYS_PER_ROW_SET'): ('definitional', frozenset({9}), 'the p x K arrays one held _KernelRows set keeps: its six forms and the three derivatives once formed'),
    ('tilted_laws.py', '_ROW_INTERMEDIATES'): ('derived', frozenset({20}), "byte accounting: the (rows x K) float64 arrays alive at once in a chunk"),
    ('condensed_records.py', '_fewest'): ('math', frozenset({4.0}), 'Trefethen, Approximation Theory and Approximation Practice, Theorem 8.2: n Chebyshev points interpolate to 4 M rho^(1 - n) / (rho - 1)'),
    ('condensed_records.py', '_MOMENT_PARTS'): ('derived', frozenset({64}), 'the most sums that one pass adds up side by side, enough to keep every worker busy; it changes the time and the last digits alone'),
    ('condensed_records.py', '_moments'): ('derived', frozenset({1024}), 'another sum begins only for this many more records, so that few of them are not cut into sums shorter than their start; it changes the time and the last digits alone'),
    ('condensed_records.py', '_cover'): ('derived', frozenset({4}), 'two points an axis are the fewest that keep a linear function, so no grid of a box with two widths has fewer than four'),
    ('condensed_records.py', '_inside'): ('math', frozenset({4.0}), 'the logarithm of the same theorem\'s 4 M / tolerance, its order at M = 1'),
    ('condensed_records.py', '_signal_order'): ('derived', frozenset({0.25}), 'log Z rises with a = h^2 / P at a rate in (0, 1/2), middle 1/4, and its phase at height beta is in (0, beta / 2), middle beta / 4 (the module docstring)'),
    ('condensed_records.py', '_scale_height'): ('derived', frozenset({0.25}), 'the phases of log Z at height y in s spread over atan T + a T / 4 with T = tan(y / 2) (the module docstring)'),
    ('tilted_laws.py', '_LOOKED_UP'): ('derived', frozenset({0.75}), 'eps^(3/4) = 1.8e-12 nats a record, 2e-5 at ten million, under a hundredth of the tolerance a search is given'),
    ('looked_up_records.py', '_TOGETHER'): ('definitional', frozenset({64}), 'records of one cell multiplied together, eight vectors of eight; it orders the terms of a sum and changes nothing else'),
    ('looked_up_records.py', '_NEAR'): ('definitional', frozenset({2048}), 'records sorted by their cell together, whose rows of 20 design columns are 320 KiB, in a second-level cache; it orders the terms of a sum and changes nothing else'),
    ('looked_up_records.py', '_PLACES'): ('definitional', frozenset({64}), 'the most places looked up in one pass over the records; it changes no result'),
    ('looked_up_records.py', '_HELD'): ('definitional', frozenset({25}), 'the numbers held for the points at least, 256 MiB; what is not held is made again, so it changes no result'),
    ('looked_up_records.py', '_KEY_BITS'): ('definitional', frozenset({40}), 'bits of one whole number for a cell, which leaves 23 for its stretch and width'),
    ('looked_up_records.py', '_derive'): ('definitional', frozenset({3}), 'three rows to work in'),
    ('looked_up_records.py', '_polynomials'): ('definitional', frozenset({7, 8}), 'float64 values in a 64-byte cache line, to whose multiple a batch is filled with zeros'),
    ('looked_up_records.py', '_PARTS'): ('definitional', frozenset({256}), 'parts of the records summed apart, as many whatever the threads; it orders the terms of a sum and changes nothing else'),
    ('looked_up_records.py', '_TRACE'): ('definitional', frozenset({3}), 'the names of what a pass gives, which count the derivatives in s it takes'),
    ('looked_up_records.py', '_ROWS'): ('definitional', frozenset({8}), 'rows that _point_sums and _point_forms name (a to h); it orders the terms of a sum and changes nothing else'),
    ('looked_up_records.py', '_EXP_TAYLOR'): ('derived', frozenset({14}), 'Taylor terms of exp to r^13 / 13!, below 1e-17 of 1 from the next on where |r| <= log(2) / 2'),
    ('looked_up_records.py', '_ARTANH_TAYLOR'): ('derived', frozenset({11}), 'Taylor terms of 2 artanh f to f^20 / 21, below 1e-17 from the next on where f^2 <= 0.0295'),
    ('looked_up_records.py', '_FRACTION_BITS'): ('spec', frozenset({52}), 'IEEE 754 binary64: 52 fraction bits'),
    ('looked_up_records.py', '_EXPONENT_BIAS'): ('spec', frozenset({1023.0}), 'IEEE 754 binary64: the exponent is stored plus 1023'),
    ('looked_up_records.py', '_stretch'): ('math', frozenset({3, 15.0}), "the third derivative's 3! of Cauchy's estimate, and 5!! = 1 3 5 of Markov's inequality for a third derivative: the third derivative of p is at most n^2 (n^2 - 1) (n^2 - 4) / 5!! max |p| on [-1, 1] at degree n"),
    ('condensed_records.py', '_scale_order'): ('derived', frozenset({0.25}), 'log Z moves with s = log(u P) at a rate in (-1/2, a / 8), half its width (1 + a / 4) / 4, and its phases at height y are in (-y / 2, a tan(y / 2) / 4) (the module docstring)'),
    ('tilted_laws.py', '_ROWS_TOGETHER'): ('derived', frozenset({8}), 'the records whose products are written out as one sum: with a sum loaded and stored once for eight terms the arithmetic outweighs the memory; no result depends on it past its rounding'),
    ('tilted_laws.py', '_RECORD_PARTS'): ('derived', frozenset({64}), 'the parts a pass over records sums apart, a multiple of the usual processor counts: 64 sums of nodes x nodes are 9 MB at 135 nodes; no result depends on it past its rounding'),
    ('tilted_laws.py', '_responses'): ('derived', frozenset({6.0}), 'the recursion of _KernelRows.derivatives'),
    ('line_integrals.py', '_ARTANH_SERIES'): ('math', frozenset({11}), "log(m) = 2 artanh(f), f = (m - 1) / (m + 1): for |f| <= 0.172 the series' terms past f^21 / 21 are below 1e-17, under half an fp64 rounding of the sum"),
    ('tilted_laws.py', '_EXP_TAYLOR'): ('math', frozenset({14}), 'the Taylor terms of exp(r) to r^13 / 13!: for |r| <= log(2) / 2 the rest is below 1e-17, under half an fp64 rounding of the sum'),
    ('tilted_laws.py', '_FRACTION_BITS'): ('spec', frozenset({52}), 'IEEE 754 binary64: 52 fraction bits'),
    ('tilted_laws.py', '_EXPONENT_BIAS'): ('spec', frozenset({1023.0}), 'IEEE 754 binary64: the exponent field holds the exponent plus 1023'),
    ('line_integrals.py', '_KRONROD_NODES'): ('spec', frozenset({0.20778495500789848, 0.4058451513773972, 0.5860872354676911, 0.7415311855993945, 0.8648644233597691, 0.9491079123427585, 0.9914553711208126}), 'QUADPACK dqk15i (Piessens, de Doncker-Kapenga, Ueberhuber and Kahaner 1983): the 15-point Kronrod rule and its embedded 7-point Gauss rule'),
    ('line_integrals.py', '_KRONROD_WEIGHTS'): ('spec', frozenset({0.022935322010529224, 0.06309209262997856, 0.10479001032225019, 0.14065325971552592, 0.1690047266392679, 0.19035057806478542, 0.20443294007529889, 0.20948214108472782}), 'QUADPACK dqk15i (Piessens, de Doncker-Kapenga, Ueberhuber and Kahaner 1983): the 15-point Kronrod rule and its embedded 7-point Gauss rule'),
    ('line_integrals.py', '_GAUSS_WEIGHTS'): ('spec', frozenset({0.1294849661688697, 0.27970539148927664, 0.3818300505051189, 0.4179591836734694}), 'QUADPACK dqk15i (Piessens, de Doncker-Kapenga, Ueberhuber and Kahaner 1983): the 15-point Kronrod rule and its embedded 7-point Gauss rule'),
    ('line_integrals.py', '_QUADPACK_ERROR_SCALE'): ('spec', frozenset({200.0}), "QUADPACK's local error estimate: err = asc min(1, (200 |K - G| / asc)^1.5) (dqk15i)"),
    ('line_integrals.py', '_QUADPACK_ERROR_POWER'): ('spec', frozenset({1.5}), "QUADPACK's local error estimate: err = asc min(1, (200 |K - G| / asc)^1.5) (dqk15i)"),
    ('line_integrals.py', '_QUADPACK_RELATIVE_FLOOR'): ('spec', frozenset({50.0}), 'QUADPACK / scipy.integrate.quad: epsrel must exceed 50 x machine epsilon'),
    ('scale_mixture.py', 'kernel_floor'): ('derived', frozenset({0.25, 4.0}), '|log L| <= v|h^2 - P|/2 + (vP)^2/4, the second-order bound; its root in the stable form 2c/(b + sqrt(b^2 + 4ac))'),
    ('prior_search.py', '_stationarity.along'): ('derived', frozenset({3.0, 6.0}), 'a central difference of slopes known to E: truncation h^2 s / 6 against E / h, least at h = (3 E / s)^(1/3)'),
    ('prior_search.py', '_stationarity'): ('math', frozenset({4.0}), 'the quadratic formula for the slopes error scale t that meets the budget: gamma t^2 + beta t - room = 0, t = 2 room / (beta + sqrt(beta^2 + 4 gamma room))'),
    ('prior_search.py', '_Search._segment_reach'): ('math', frozenset({4.0}), 'the maximum of the quadratic model s f + c f^2 with c < 0 is s^2 / (4 |c|), at f = s / (2 |c|)'),
    ('prior_search.py', '_Search._decide'): ('derived', frozenset({0.25}), 'a certificate adds four pieces, so each has a quarter of the tolerance where they are equal: no place is asked for more before a trial leaves it'),
    ('prior_search.py', '_halved_reach'): ('math', frozenset({4.0}), 'the maximum of the quadratic model s f + c f^2 with c < 0 is s^2 / (4 |c|), at f = s / (2 |c|)'),
    ('prior_search.py', '_path_gain'): ('math', frozenset({12.0}), "the trapezoid rule's Euler-Maclaurin end correction: (g_start + g_end)'s / 2 + s'(B_end - B_start) s / 12, exact for a quartic along s"),
    ('prior_evidence.py', '_correction_slopes'): ('derived', frozenset({3.0, 6.0}), 'a central difference of values known to e: truncation h^2 s / 6 against e / h, least at h = (3 e / s)^(1/3)'),
    ('scale_mixture.py', '_legendre_functionals'): ('definitional', frozenset({3}), 'a quadratic (the Legendre P0..P2 span) needs three nodes'),
    ('tilted_laws.py', '_KernelRows.derivatives'): ('derived', frozenset({6.0}), 'the recursion A_(n+1) = r A_n - r(1 - r) A_n\', B_(n+1) = -r(1 - r) B_n\' for d^n log Z_k / d eta^n (_components\' docstring)'),
    ('scale_mixture.py', 'halved_lattice'): ('derived', frozenset({0.25}), 'halving midpoint cells of width h keeps the original boundaries: the first child midpoint is t0 - h/2 + (h/2)/2 = t0 - h/4'),
    ('prior_curvature.py', '_derivative_rows'): ('math', frozenset({3.0}), 'd Var / dh of a normal mixture: E[(mu - m)^3] + 3 E[c (mu - m)] (third central moment of a Gaussian mixture)'),
    ('effect_law.py', 'FREQUENCY_SLOPE'): ('spec', frozenset({0.15}), 'the width of the learned slope\'s own prior: the published methods\' difference (-.38 and -.58) and the spread between traits, .08 (Schoech et al. 2019, Zeng et al. 2021)'),
    ('annotation_design.py', 'RARE_VARIANCE'): ('spec', frozenset({0.012}), 'the variance 2 p (1 - p) of a genotype at p = .006, below which effects hardly depend on frequency in the simulations of Schoech et al. 2019'),
    ('effect_law.py', 'STRUCTURAL_SPREAD'): ('spec', frozenset({1.5}), 'the width of the prior on the log ratio of a structural variant\'s effect variance, from the published ratios (Nguyen et al. 2026: median 9, up to 61.5)'),
    ('prior_search.py', '_cubic_maximum'): ('math', frozenset({3.0}), 'the cubic a + b s + c s^2 + d s^3 through two values and slopes: c = (3 chord - 2 b - b1) / w, and its slope b + 2 c s + 3 d s^2'),
    ('full_data_fit.py', '_mode_mixture'): ('derived', frozenset({4.0}), "merging two components moves their average by at most half their distance: (sqrt(4 / K) / 2)^2 = 1 / K, the draws' resolution"),
    ('full_data_fit.py', '_over_variances'): ('derived', frozenset({4.0}), "merging two components moves their average by at most half their distance: (sqrt(4 / K) / 2)^2 = 1 / K, the draws' resolution"),
    ('full_data_fit.py', '_average_priors'): ('derived', frozenset({4.0}), "merging two components moves their average by at most half their distance: (sqrt(4 / K) / 2)^2 = 1 / K, the draws' resolution"),
    ('stage2_wiring.py', 'fit_places'): ('derived', frozenset({4}), "a quarter of each memory is for the curvatures and decides how many of them share a product: it changes the time and the last digits alone"),
    ('stage2_wiring.py', 'kept_orders'): ('derived', frozenset({3}), "a trait holds its solutions at the fitted prior and again over the variances of each of the two priors it is averaged over"),
    ('draw_laws.py', 'PRIOR_STREAM'): ('definitional', frozenset({3}), "the number of the random stream a draw's prior comes from, after those of the members, the components and the weights"),
    ('prior_average.py', 'HERITABILITY_STEP'): ('derived', frozenset({0.25}), "the trapezoid rule's error in the integral over log u is of the order exp(-pi^2 / step), and a record shared by two scales has its variance off by at most step^2 / 8"),
    ('binary_likelihood.py', 'LOGISTIC_VARIANCE'): ('math', frozenset({3.0}), 'the variance of the standard logistic law, pi^2 / 3'),
    ('tilted_laws.py', '_KernelRows.components'): ('math', frozenset({4.0}), "log Z_j's rounding bound: each node's term x_k = log pi_k - log(1 + vP)/2 + h^2 c/2 is four rounded operations on its pieces (tests/test_engine_verification._objective_rounding, the harness's own bound)"),
    ('mean_field.py', 'law_moments'): ('math', frozenset({3.0, 6.0}), 'central moments of a Gaussian mixture from its components: E[(d + sqrt(c) Z)^3] = d^3 + 3 d c, E[(d + sqrt(c) Z)^4] = d^4 + 6 d^2 c + 3 c^2'),
    ('mean_field.py', 'tilted_laws'): ('definitional', frozenset({5}), "what tilted_law returns: the log normalizer, the mean, the variance, the third and fourth central moments"),
    ('store_converter.py', 'IMPUTATION_ERROR_RATE'): ('external-config', frozenset({0.001}), 'GLIMPSE2 --err-imp of the aou2_50k imputation run; the removed background is an exact function of it'),
    ('store_converter.py', 'MAXIMUM_KEPT_PATHS'): ('external-config', frozenset({10}), 'pop-glimpse2 max_alleles of the aou2_50k imputation run'),
    ('store_converter.py', 'NO_LOCUS'): ('definitional', frozenset({4294967295}), 'uint32 maximum as the no-locus sentinel'),
    ('store_converter.py', 'background_milli'): ('definitional', frozenset({1000.0, 2000.0}), 'milli units of a diploid dosage'),
    ('store_converter.py', 'refalt_digest'): ('definitional', frozenset({16}), 'a 64-bit digest is 16 hex digits'),
    ('store_converter.py', '_gated_dosage_milli'): ('definitional', frozenset({3}), 'genotype probabilities of a diploid sample at a biallelic record'),
    ('store_converter.py', '_round_dosages'): ('definitional', frozenset({1000.0}), 'milli units of a diploid dosage'),
    ('store_converter.py', '_probability_gaps'): ('definitional', frozenset({1000.0}), 'milli units of a diploid dosage'),
    ('store_converter.py', 'TWO_DECIMAL_UNIT_MILLI'): ('spec', frozenset({10}), 'one unit of a value written to 2 decimals, in thousandths: Beagle 5 writes DS and GP to 2 decimals'),
    ('sv_pairs.py', 'MAXIMUM_BREAKPOINT_DISTANCE'): ('spec', frozenset({100}), 'GATK-SV re-clustering rule'),
    ('sv_pairs.py', 'MINIMUM_CORRELATION_SAMPLES'): ('math', frozenset({4}), 'Fisher z has standard error 1/sqrt(n - 3), so n > 3'),
    ('sv_pairs.py', '_fisher_z'): ('math', frozenset({3}), 'Fisher z has standard error 1/sqrt(n - 3), so n > 3'),
    ('own_process.py', '_MOST_FILES'): ('external-config', frozenset({253}), "Linux's SCM_MAX_FD, the most open files of a message"),
    ('gene_changes.py', 'NEAR_LAST_JUNCTION'): ('spec', frozenset({50}), 'the 50-nucleotide rule of nonsense-mediated decay: an RNA whose reading ends more than about 50 bases before its last exon junction is destroyed (Nagy and Maquat 1998, Trends Biochem Sci 23:198)'),
    ('gene_changes.py', '_small_change'): ('definitional', frozenset({3}), 'bases of a codon'),
    ('function_annotations.py', 'CONSTRAINED'): ('spec', frozenset({2.27}), 'phyloP of 241 mammals at a false discovery rate of 5% (Sullivan et al. 2023, Science 380:eabn2937)'),
    ('function_annotations.py', 'Reference.elements'): ('spec', frozenset({5}), 'the BED column with the class of an element'),
    ('function_annotations.py', 'Reference.duplications'): ('spec', frozenset({3}), 'the UCSC column with the end of a duplication'),
    ('function_annotations.py', 'changed_spans'): ('definitional', frozenset({3}), 'numbers of a line: variant, first and stop'),
    ('variant_typing.py', 'COMMUNITY_SV_MINIMUM_LENGTH'): ('spec', frozenset({50}), 'community SV definition, >= 50 bp; reporting label and external-record matching only'),
    ('variant_typing.py', '_core_kind_and_length'): ('external-config', frozenset({10.0, 0.1}), 'imputation strata near-pure rule max(10, 10%) (lrma-strata scripts/finalqc/strata_build.py classify)'),
    ('effect_law.py', 'SPREAD'): ('derived', frozenset({-4.5, 4.51}), 'the nodes of a log-normal, half a width apart: fewer than one record in 100,000 lies beyond the last, and even points half a deviation apart sum a normal density to all digits'),
    ('effect_law.py', 'nodes_of'): ('derived', frozenset({1e-12}), 'keeps the logarithms of a chance and of 1 less the chance finite; no data tell so small a chance from 0'),
    ('effect_law.py', 'chance_error'): ('math', frozenset({0.25}), 'the mean of two independent halves has a quarter of the variance of their difference'),
    ('effect_law.py', '_over_widths'): ('derived', frozenset({4, 1e-9}), "the four numbers of TRAIT that stand before the columns'; and 1e-9 keeps the logarithms of the share finite, which with a thousand columns comes so near 0 or 1 once in a million draws"),
    ('effect_law.py', 'factors'): ('definitional', frozenset({0.025, 0.975}), 'the ends of the 95% interval that is reported; no fit reads them'),
}

# (module path relative to sv_pgs/, symbol) -> (values, what replaces them)
PENDING: dict[tuple[str, str], tuple[frozenset[object], str]] = {
    ('gpu_guard.py', 'TRAIL'): (frozenset({128}), 'operations in a fault report: list those since the last wait that every device finished, which are the ones that can have failed'),
    ('prior_evidence.py', '_maximize_coefficients'): (frozenset({0.25, 0.75}), 'the trust-region gain-ratio thresholds and radius factors are the illustrative defaults of Algorithm 4.1 (any eta in [0, 1/4) converges): set the radius from the accuracy of the model itself (the cubic-term bound) instead'),
    ('prior_evidence.py', '_ascend_evidence'): (frozenset({0.25, 0.75}), 'the trust-region gain-ratio thresholds and radius factors are the illustrative defaults of Algorithm 4.1 (any eta in [0, 1/4) converges): set the radius from the accuracy of the model itself (the cubic-term bound) instead'),
    ('full_data_fit.py', 'EB_PASSES'): (frozenset({3_000}), "a work allowance for an empirical Bayes that never certifies (chr22 T2D's walk spent 10,252 sweeps), sized from the round's 75 minutes of EB at ~1 s a sweep less the mode mixture: derive it from the run's own time budget and measured seconds per sweep, or replace the walk's cause in prior_search"),
    ('prior_average.py', 'HERITABILITY_MEDIAN_ODDS'): (frozenset({0.1}), "the median of the prior on h / (1 - h), chosen among four priors by a rule set beforehand on simulated yes/no traits with few cases: learn it from the traits of a cohort"),
    ('prior_search.py', 'EB_STALL_TRIALS'): (frozenset({8}), "a no-progress budget for an empirical Bayes that walks outside every basin (the whole-genome arms reached plans 2-5 after 2-4 h of EB without a certified rise, about 45 minutes a trial), twice the longest run of trials without a certified rise in a CPU fixture fit that certified (4 [sim]): derive it from the run's time budget, or replace the walk's cause in prior_search"),
    ('fit_memory.py', 'OWN_PROCESS_BYTES'): (frozenset({28}), "256 MB: a guess until the first groups have said what theirs hold (their progress lines)"),
    ('phenotype_measurement.py', 'LATTICE_BYTES'): (frozenset({30}), "1 GiB for the noise density's tables, chosen by hand, and it bounds which fits are tried: derive the finest lattice from what the readings can tell apart instead"),
    ('phenotype_measurement.py', 'NODE_BYTES'): (frozenset({26}), "64 MiB for one person's level nodes, about a thousand times what a density that fits its readings needs, chosen by hand: refuse a density by what its nodes would add to the likelihood instead"),
    ('related_traits.py', '(SWEEPS, LEARNING_SWEEPS, BURN, ROUNDS, SEED)'): (frozenset({4_000, 200, 100, 30, 20261217}), "how long the sampler runs, chosen by hand: end it by its own Monte Carlo error, once that is small against the weights' posterior spread (the seed only names its random numbers)"),
    ('related_traits.py', 'combined'): (frozenset({0.25, 1e-9}), "the start, one relative with a weight of .5 that also counts in every later round, and the share by which two scores of the same trait are divided evenly are chosen by hand: take the first from the pairs' own measured correlations, and solve the two equations by their rank"),
    ('fit_memory.py', 'PROCESS_BYTES'): (frozenset({30}), "1 GB: measured (benchmarks.held_memory --plain); replaced once the process's own memory is read before a fit and its compiled kernels' is counted"),
    ('fit_memory.py', 'CURVATURE_COLUMNS'): (frozenset({189}), "the most of 2,449 measured solves; replaced once a curvature's columns are made in pieces and no longer held for every record"),
    ('fit_memory.py', 'CURVATURE_STRONG'): (frozenset({242}), "the most of 1,336 solves over the records; to be replaced by what fits with the solve over the people have"),
    ('fit_memory.py', 'CURVATURE_PRODUCTS'): (frozenset({12}), "three times the most of 2,449 solves over the records; to be replaced by what fits with the solve over the people take"),
    ('memory_broker.py', 'HOST_PIECE_BYTES'): (frozenset({25}), "32 MB, a quarter of the least memory a fit is tested with: where a sum is cut has to be one number for all, and no number is the right one"),
    ('memory_broker.py', 'DEVICE_PIECE_BYTES'): (frozenset({28}), "256 MB, so that a card has thousands of records at once: where a sum is cut has to be one number for all, and no number is the right one"),
    ('full_data_fit.py', 'MODE_ORDERS'): (frozenset({16}), "the random orders of a mode search, from one trait of 100,000 people: try orders until the average's own error, which the certificate reports, is below what the scorer needs"),
    ('posterior_chains.py', '(CHAINS, PASSES, BURN, READS)'): (frozenset({32, 10, 2, 8}), "how long a posterior is sampled, enough on small problems and real haplotypes: go on until the chains' own error, which the log states, is below what the scorer needs"),
    ('place_weights.py', 'STRETCH'): (frozenset({512}), "the records read at once before neighbours may share their weights, where r2 was flat from 256 to 2,048: let the places begin at single records"),
    ('tilted_laws.py', 'PLAN_PASSES'): (frozenset({50_000}), "a work allowance for one plan of an empirical Bayes, whose loops end in exact arithmetic but after no known number of rounds, seven times the most that a traced plan which ended by itself has taken (7,275 [sim]): bound each loop's rounds by what its next round can gain instead"),
    ('fit_model.py', 'DRAW_COUNT'): (frozenset({64}), 'the scorer fixes K = 64 posterior draws, which also sets every certificate tolerance at 1/(2K): derive K from the Monte Carlo accuracy the scorer needs'),
    ('phenotypes.py', 'EHR_DEPTH_LANDMARK_DAYS'): (frozenset({365}), 'latent-class EHR evidence model'),
    ('phenotypes.py', 'DISEASE_DEFINITIONS.minimum_control_age_years'): (frozenset({40.0, 50.0, 65.0}), 'latent-class EHR evidence model'),
    ('phenotypes.py', 'ADULT_AGE_YEARS'): (frozenset({18}), 'per-occasion measurement model with learned time-since-event smooths and a contamination component'),
    ('phenotypes.py', 'ACUTE_CARE_WINDOW_DAYS'): (frozenset({30}), 'per-occasion measurement model with learned time-since-event smooths and a contamination component'),
    ('phenotypes.py', 'HEMATOLOGIC_MALIGNANCY'): (frozenset({180}), 'per-occasion measurement model with learned time-since-event smooths and a contamination component'),
    ('phenotypes.py', 'CHEMOTHERAPY'): (frozenset({90}), 'per-occasion measurement model with learned time-since-event smooths and a contamination component'),
    ('phenotypes.py', 'TRANSFUSION'): (frozenset({120}), 'per-occasion measurement model with learned time-since-event smooths and a contamination component'),
    ('phenotypes.py', 'ANTIBACTERIAL_COURSE'): (frozenset({7, 14}), 'per-occasion measurement model with learned time-since-event smooths and a contamination component'),
    ('phenotypes.py', 'ACUTE_HEPATOBILIARY'): (frozenset({30}), 'per-occasion measurement model with learned time-since-event smooths and a contamination component'),
    ('phenotypes.py', 'DISEASE_DEFINITIONS.lab_criteria.plausible_range'): (frozenset({50.0, 300.0, 1500.0, 3.0, 20.0, 0.2, 0.1, 30000.0}), 'kept on the lab-criterion path only: the disease measurement model replaces it with a learned unit-confusion component'),
    ('phenotypes.py', 'MEASUREMENT_DEFINITIONS.treatment'): (frozenset({15.0, 10.0, 0.7, 0.8}), 'within-person learned treatment effect'),
    ('annotation_design.py', '_INTERIOR_KNOTS'): (frozenset({0.25, 0.75}), 'a rich basis with a learned roughness penalty instead of quartile knots'),
    ('sv_pairs.py', 'MINIMUM_PAIRING_Z'): (frozenset({5.0}), 'pairing: one event vs two in LD needs a prior on r2_B, not a z or clamp threshold'),
    ('law_learning.py', '(ROUNDS, SHARE)'): (frozenset({65, 8}), "nine passes over the genome, chosen by hand among schedules of the learner with a table of all pairs, where half as many lost r2 (benchmarks/results/learning_schedules): begin with as many as the steps' own error asks for"),
    ('law_learning.py', 'AGAIN'): (frozenset({3}), "how often a trait that hasn't settled gets as many rounds again, chosen by hand: end where the way of its laws says that more rounds won't settle it"),
    ('law_learning.py', 'PASSES'): (frozenset({10}), "how often a round draws the effects that move, chosen by hand: as often as makes the slopes' own error smallest for the time of a read"),
    ('law_learning.py', '_BEFORE'): (frozenset({8}), "the share of a round's passes before those that count, chosen by hand: end it by the sampler's own error"),
    ('law_learning.py', '_FIRST_TURN'): (frozenset({20}), "when a yes/no trait's likelihood is first written anew, chosen by hand: as soon as its log odds have left the last ones by more than the terms bear"),
    ('effect_law.py', '(PIECES, FEWEST)'): (frozenset({6, 25}), "how finely a stretch of records is cut for the information, chosen by hand: cut so that the information's own error is smallest, which its scatter between stretches says"),
    ('effect_law.py', 'ENOUGH'): (frozenset({400}), "the pieces of a whole cohort for the information, chosen by hand: as many as its own error asks for, as with PIECES"),
    ('effect_law.py', 'PRIOR_SPREAD'): (frozenset({2.5, 3.0, 0.7}), "how far traits lie apart in their own four numbers, chosen by hand: learn it from the traits of a cohort"),
    ('effect_law.py', 'ACTING'): (frozenset({0.0013}), "the middle of the prior for the share of records that act, from published numbers of real traits at one density of records: learn it from the traits of a cohort"),
    ('effect_law.py', 'WIDTHS'): (frozenset({0.01, 0.05, 4.0, 22}), "the lattice of a column's prior widths, chosen by hand: take its ends from what the information can tell apart, and its step from the error of the sum over it"),
    ('effect_law.py', 'posterior'): (frozenset({4, 10}), "a tenth of the sweeps over the widths goes before those that count, chosen by hand: end both by the sampler's own error (the four numbers of TRAIT stand before the columns')"),
    ('effect_law.py', 'start'): (frozenset({0.003, 0.05, 0.2, 0.95, 4.2}), "where the learning begins, three laws chosen by hand to lie on different sides of the answer: begin at one that the products' own fourth powers give"),
    ('effect_law.py', 'Update.__init__'): (frozenset({0.05}), "the middle of the prior for the small variance, a twentieth of the expected one, chosen by hand: learn it from the traits of a cohort"),
    ('effect_law.py', 'Update.take'): (frozenset({0.3, 0.7, 60}), "how the information is averaged over rounds and how many sweeps over the widths a step takes, chosen by hand: weigh the rounds by their own errors, and end the sweeps by theirs"),
    ('effect_law.py', 'Update.found'): (frozenset({2000}), "the sweeps over the widths for the posterior at the end, chosen by hand: end them by their own error"),
}


def _literal(node: ast.AST) -> object | None:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float, complex):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) in (int, float, complex)
    ):
        return -node.operand.value
    return None


class _LiteralFinder(ast.NodeVisitor):
    """Collects (line, symbol, value) for every literal not exempt by its form.

    A literal's symbol is its module- or class-level assignment target, its
    function's qualified name (``name(argument=)`` for a default), or ``<module>``,
    extended by the keyword it is passed as (``TARGET.keyword``).
    """

    def __init__(self) -> None:
        self.found: list[tuple[int, str, object]] = []
        self.scope: list[str] = []
        self.function_depth = 0
        self.symbol: str | None = None

    def _visit_as(self, node: ast.AST, symbol: str | None) -> None:
        saved = self.symbol
        self.symbol = symbol
        self.visit(node)
        self.symbol = saved

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        qualified = ".".join([*self.scope, node.name])
        arguments = node.args
        positional = arguments.posonlyargs + arguments.args
        for argument, default in zip(positional[len(positional) - len(arguments.defaults) :], arguments.defaults):
            self._visit_as(default, f"{qualified}({argument.arg}=)")
        for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults):
            if default is not None:
                self._visit_as(default, f"{qualified}({argument.arg}=)")
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.scope.append(node.name)
        self.function_depth += 1
        for statement in node.body:
            self._visit_as(statement, qualified)
        self.function_depth -= 1
        self.scope.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.scope.append(node.name)
        for statement in node.body:
            self.visit(statement)
        self.scope.pop()

    def _assigned(self, targets: list[ast.expr], value: ast.AST) -> None:
        if self.function_depth:
            self.visit(value)
        else:
            self._visit_as(value, ".".join([*self.scope, ",".join(ast.unparse(target) for target in targets)]))

    def visit_Assign(self, node: ast.Assign) -> None:
        if self.function_depth or self.scope or ast.unparse(node.targets[0]) not in VERSION_TABLES:
            self._assigned(node.targets, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._assigned([node.target], node.value)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        return

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.visit(node.value)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        self.visit(node.left)
        if isinstance(node.op, ast.Pow) and _literal(node.right) in EXEMPT_EXPONENTS:
            return
        self.visit(node.right)

    def visit_keyword(self, node: ast.keyword) -> None:
        if node.arg is None:
            self.visit(node.value)
        elif node.arg not in EXEMPT_KEYWORDS:
            self._visit_as(node.value, f"{self.symbol or '.'.join(self.scope) or '<module>'}.{node.arg}")

    def _record(self, node: ast.expr) -> None:
        value = _literal(node)
        if value not in EXEMPT_VALUES:
            self.found.append((node.lineno, self.symbol or ".".join(self.scope) or "<module>", value))

    def visit_Constant(self, node: ast.Constant) -> None:
        if _literal(node) is not None:
            self._record(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if _literal(node) is None:
            self.generic_visit(node)
        else:
            self._record(node)


def _literals() -> list[tuple[str, int, str, object]]:
    """Each literal under its module's file name: the tables above do not depend on the module's folder."""
    rows = []
    for path in SOURCES:
        finder = _LiteralFinder()
        finder.visit(ast.parse(path.read_text()))
        shared = finder.found and any(module == path.name for module, *_ in rows)
        assert not shared, f"two modules named {path.name} hold constants, and the tables tell modules apart by file name only"
        rows.extend((path.name, line, symbol, value) for line, symbol, value in finder.found)
    return rows


def _allowed(module: str, symbol: str) -> frozenset[object]:
    _, registered, _ = REGISTRY.get((module, symbol), ("", frozenset(), ""))
    pending, _ = PENDING.get((module, symbol), (frozenset(), ""))
    return registered | pending


def test_every_numeric_literal_in_the_package_is_exempt_registered_or_pending() -> None:
    arbitrary = [
        f"{module}:{line} {symbol} = {value!r}"
        for module, line, symbol, value in _literals()
        if value not in _allowed(module, symbol)
    ]
    assert not arbitrary, (
        "arbitrary constants (derive, learn, measure at runtime, or delete the feature; register only a spec, "
        "math, definition, derivation, external-run setting or unit, with its citation):\n  " + "\n  ".join(arbitrary)
    )


def _present() -> dict[tuple[str, str], set[object]]:
    present: dict[tuple[str, str], set[object]] = {}
    for module, _, symbol, value in _literals():
        present.setdefault((module, symbol), set()).add(value)
    return present


def test_every_registered_entry_is_classified_and_still_occurs() -> None:
    present = _present()
    for key, (category, values, citation) in REGISTRY.items():
        assert category in CLASSES, f"{key}: unknown class {category!r}"
        assert citation, f"{key}: a registered constant needs its citation"
        assert key not in PENDING, f"{key}: registered and pending at once"
        missing = set(values) - present.get(key, set())
        assert not missing, f"{key}: registered values {sorted(map(repr, missing))} no longer occur; drop them"


@pytest.mark.xfail(strict=True, reason="pending arbitrary constants remain; each names what replaces it")
def test_no_arbitrary_constant_is_pending() -> None:
    present = _present()
    remaining = {key: plan for key, (values, plan) in PENDING.items() if values & present.get(key, set())}
    assert not remaining, "\n  ".join(f"{module} {symbol}: {plan}" for (module, symbol), plan in remaining.items())
