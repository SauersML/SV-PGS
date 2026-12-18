"""A dress rehearsal of the biobank pipeline: a large made-up study in its own file formats, and a watch over its own command.

    python -m benchmarks.rehearsal study PARTS PUBLIC STUDY --people 10000 --records 100000 --chromosomes chr21 chr22
    python -m benchmarks.rehearsal watch STUDY [--database] -- all-of-us workspace-run --config STUDY/run_config.json

The people are mosaics of the public 1000 Genomes haplotypes in PARTS (``panel_parts``), in five groups, two of them mixed, with
parents and children among them. ``study`` gives them imputed dosages (``bcf``), a short-read SV call set, health records
(``made_up_records``) and diseases, and fills ``launcher/workspace/run_config.template.json``. PUBLIC gets the public files that the
config names. ``watch`` runs any command and writes ``steps.tsv``: each step's seconds, peak memory and disk, and how it ended. With
``--database`` it first starts the stand-in for BigQuery, which the phenotypes step asks. No file of a real study is read. A disease
that the package defines keeps its name and codes; those beyond are entries of the config. Who has a disease, and why, is made up."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from all_of_us import trait_definitions
from benchmarks import bcf, made_up_records
from benchmarks.compare_commits import family, resident_gb
from benchmarks.fetch import download, fetch
from benchmarks.panel_cohort import Chromosome, agreement, chosen_records, dosages, genotypes
from benchmarks.panel_people import CLASSES, SVS
from benchmarks.prior_study.cohort import GROUPS, SUPERPOPS, draw_people
from sv_pgs.function_annotations import touched
from sv_pgs.known_genes import FILE, CodingBases, read_known_genes
from sv_pgs.variant_typing import BASES

WORKSPACE = {"GOOGLE_PROJECT": "rehearsal", "WORKSPACE_CDR": made_up_records.DATASET}
"""What a workspace's environment names, here made up."""
TEMPLATE = Path(__file__).parents[1] / "launcher" / "workspace" / "run_config.template.json"
MEGABASES = {"chr17": 83, "chr18": 80, "chr19": 59, "chr20": 64, "chr21": 47, "chr22": 51}
GENOME = 3_088
STANDS_FOR = 100_000
"""People of the run this one stands for. A fit learns about a variant from the number of people times the variant's share of the trait,
so the records get the genome's heritability times STANDS_FOR / people times their chromosomes' share of the genome, at most all of it."""
SHARES = (0.001, 0.30)
"""The rarest and the most common disease's share of cases; the others lie evenly between them on the log scale."""
HERITABILITY = (0.1, 0.6)
"""Of the whole genome, on the liability scale: the range of most common diseases (Polderman et al. 2015; Speed et al. 2017)."""
CAUSAL_SHARE = (0.001, 0.05)
"""From a few hundred causal variants a genome to many thousand (Zeng et al. 2018; O'Connor et al. 2019)."""
SV_VARIANCE = (1.0, 3.0, 10.0)
"""A causal SV's variance relative to another causal record's with the same frequency."""
ALPHA = -0.38
MEASURED = ("white_blood_cell_count", "ldl_cholesterol", "systolic_blood_pressure", "egfr_ckd_epi_2021")
BATCHES = 10
HALVES = {"A": 0.6, "B": 0.4}
COMPONENTS = 16
RELATED_SHARE, SAME_GENOME = 0.02, 2
"""The share of people who are the child of another one here, and people with somebody else's genome under an ID of their own."""
LONGEST_IMPUTED = 100_000
"""Bases; a longer SV is only in the short-read call set."""
FOUND = {"sv_deletion": 0.75, "sv_duplication": 0.6, "sv_inversion": 0.5, "sv_insertion": 0.35, "sv_other_insertion": 0.35, "sv_complex": 0.0}
"""The share of SVs that short reads find at all. They miss most insertions (Chaisson et al. 2019; Ebert et al. 2021)."""
CALLED = {"sv_deletion": "DEL", "sv_duplication": "DUP", "sv_inversion": "INV", "sv_insertion": "INS", "sv_other_insertion": "INS"}
DROPPED_ALLELE, FALSE_ALLELE, NO_CALL, NOT_CALLED_PEOPLE = 0.04, 0.003, 0.03, 0.02
COPY_NUMBER_SITES = 0.1
"""Duplications that the call set gives as copy numbers, with a filter of their own."""
REPEATS = (
    "https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release/genome-stratifications/v3.1/GRCh38/LowComplexity/"
    "GRCh38_AllTandemRepeatsandHomopolymers_slop5.bed.gz"
)
GENES = "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_38/gencode.v38.basic.annotation.gtf.gz"
WRITTEN_AT_ONCE = 512
STEPS = ("attempt", "step", "state", "seconds", "peak_gb", "run_directory_gb")


def disease_table(names: list[str], level: float, rng: np.random.Generator) -> list[dict[str, float | str]]:
    """The made-up traits: share of cases (None where measured), heritability on these records, share of causal records and SV_VARIANCE."""
    shares = rng.permutation(np.geomspace(*SHARES, len(names)))
    return [
        {"name": name, "cases": None if measured else float(share), "heritability": float(rng.uniform(*HERITABILITY) * level),
         "causal": float(np.exp(rng.uniform(*np.log(CAUSAL_SHARE)))), "sv_variance": float(rng.choice(SV_VARIANCE))}
        for name, share, measured in [*zip(names, shares, [False] * len(names)), *((name, 0.0, True) for name in MEASURED)]
    ]


def disease_entries(count: int, rng: np.random.Generator) -> list[str | dict[str, object]]:
    """The config's ``diseases``: ``count`` of those that the package defines or, beyond them, made-up ones of two codes each, every
    fourth of one sex only."""
    known = [definition.canonical_name for definition in trait_definitions.DISEASE_DEFINITIONS]
    chosen = [known[index] for index in np.sort(rng.permutation(len(known))[:count])]
    return [*chosen, *(
        {"name": f"made_up_disease_{number:02d}", "snomed_codes": [f"99900{number:04d}{turn}" for turn in range(2)], **({"sex": ("female", "male")[number // 4 % 2]} if number % 4 == 0 else {})}
        for number in range(1, count - len(chosen) + 1)
    )]


def alleles(chromosome: Chromosome, rows: np.ndarray, coding: CodingBases) -> tuple[list[tuple[str, str]], np.ndarray]:
    """REF and ALT of the records ``rows``, of the right lengths but of made-up bases, and each one's SV length, 0 where it is none. A single letter of a ``coding``
    sequence is the genome's, as a run requires."""
    letters, result = {}, []
    places = chromosome.records["position"][rows] - 1
    codes_there = touched(*coding.parts.T, places, places + 1) > 0
    lengths = np.where(chromosome.kind[rows] >= SVS, np.maximum(chromosome.records["sv_length"][rows], 1), 0).astype(np.int64)
    for row, length, codes in zip(rows.tolist(), lengths.tolist(), codes_there.tolist()):
        position, kind = int(chromosome.records["position"][row]), CLASSES[chromosome.kind[row]]
        letters[position] = turn = letters.get(position, -1) + 1  # another letter for a second allele at one place
        removed, added = int(chromosome.records["ref_length"][row]), int(chromosome.records["alt_length"][row])
        if length:
            removed, added = (length + 1, 1) if kind == "sv_deletion" else (length, length) if kind == "sv_inversion" and length > 1 else (1, length + 1)
        ref = coding[position - 1] if codes and removed == added == 1 else "A"
        others = BASES.replace(ref, "")
        letter = others[turn % len(others)]
        result.append((ref * removed, letter * added if removed == added else ref + letter * (added - 1)))
    return result, lengths


def write_batches(root: Path, chromosome: Chromosome, name: str, names: list[str], batches: list[tuple[str, str, np.ndarray]], rng: np.random.Generator, pool: ThreadPoolExecutor) -> np.ndarray:
    """The chromosome's imputed batches, its strata sidecar and its bubbles; the rows that are among them."""
    rows = np.flatnonzero((chromosome.kind < SVS) | (chromosome.records["sv_length"] <= LONGEST_IMPUTED))
    changes, lengths = alleles(chromosome, rows, read_known_genes(FILE, name).bases)
    position = chromosome.records["position"][rows]
    _places, place, together = np.unique(position, return_inverse=True, return_counts=True)
    paths = together[place]
    identifiers = [f"{name}-{at}-{CLASSES[kind]}-{row}" for at, kind, row in zip(position.tolist(), chromosome.kind[rows].tolist(), rows.tolist())]
    for folder in ("strata/_done", "bubbles", *{f"imputed/{half}/{name}" for half, _batch, _members in batches}):
        (root / folder).mkdir(parents=True, exist_ok=True)
    files = [bcf.Batch(root / "imputed" / half / name / f"{batch}.bcf", name, [names[member] for member in members]) for half, batch, members in batches]
    for start in range(0, rows.size, WRITTEN_AT_ONCE):
        some = slice(start, start + WRITTEN_AT_ONCE)
        codes = chromosome_codes(chromosome, rows[some])
        *_paths, found = chromosome.paths
        truth = true_genotypes(chromosome, rows[some], min(4_096, found.size // 2))
        r2 = np.clip(agreement(codes, truth) * rng.uniform(0.95, 1.0, truth.shape[0]), 0.05, 1.0)
        sites = [
            bcf.site(int(at), ref, alt, identifier, float(quality), int(length) or None)
            for at, (ref, alt), identifier, quality, length in zip(position[some], changes[some], identifiers[some], r2, lengths[some])
        ]
        list(pool.map(lambda pair: pair[0].write(sites, codes[:, pair[1][2]]), zip(files, batches)))
    list(pool.map(bcf.Batch.close, files))

    sites, ids = hashlib.md5(), hashlib.md5()
    with gzip.open(root / "strata" / f"{name}.strata.tsv.gz", "wt", compresslevel=1) as handle:
        handle.write("#idx\tpos\tid\trefalt_md5\tref_len\talt_len\tclass\tn_paths\tn_paths_total\tcx\n")
        for index, (at, (ref, alt), identifier, total) in enumerate(zip(position.tolist(), changes, identifiers, paths.tolist())):
            digest = hashlib.md5(f"{ref}\t{alt}".encode()).hexdigest()[:16]
            handle.write(f"{index}\t{at}\t{identifier}\t{digest}\t{len(ref)}\t{len(alt)}\t{CLASSES[chromosome.kind[rows[index]]]}\t1\t{total}\t{int(total > 1)}\n")
            sites.update(f"{name}\t{at}\t{ref}\t{alt}\n".encode())
            ids.update(f"{identifier}\n".encode())
    (root / "strata" / f"{name}.json").write_text(json.dumps({"sites_md5": sites.hexdigest(), "ids_md5": ids.hexdigest()}))
    (root / "strata" / "_done" / f"{name}.json").write_text(json.dumps({"chrom": name}))
    with gzip.open(root / "bubbles" / f"{name}.bubble.split.vcf.gz", "wt") as handle:
        handle.write(f'##fileformat=VCFv4.2\n##INFO=<ID=ID,Number=A,Type=String,Description="Atomic alleles">\n##contig=<ID={name}>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n')
        for at, identifier in ((at, identifier) for at, identifier, total in zip(position.tolist(), identifiers, paths.tolist()) if total > 1):
            handle.write(f"{name}\t{at}\t.\tA\tC\t.\tPASS\tID={identifier}\n")
    return rows


def chromosome_codes(chromosome: Chromosome, rows: np.ndarray) -> np.ndarray:
    """The people's dosage codes at ``rows``."""
    starts, lows, highs, donors, found = chromosome.paths
    codes = np.empty((rows.size, found.size // 2), dtype=np.uint8)
    dosages(chromosome.place[rows], np.ascontiguousarray(chromosome.seen[rows].T), starts, lows, highs, donors, found, codes)
    return codes


def true_genotypes(chromosome: Chromosome, rows: np.ndarray, kept: int, traits=np.zeros(0, np.int64), records=np.zeros(0, np.int64), effects=np.zeros(0), genetic=np.zeros((0, 0))) -> np.ndarray:
    """The first ``kept`` people's genotypes at ``rows``; the effects of ``records`` (places in ``rows``) go to ``genetic`` [person, trait]."""
    starts, _lows, _highs, donors, found = chromosome.paths
    return genotypes(chromosome.place[rows], np.ascontiguousarray(chromosome.true[rows].T), starts, donors, found, kept, records, traits, effects, genetic)


def write_direct_calls(path: Path, chromosome: Chromosome, name: str, ids: np.ndarray, rng: np.random.Generator) -> dict[str, int]:
    """The short-read SV call set: the SVs that are found, with shifted ends and wrong and missing genotypes, some duplications as copy
    numbers, and records that its filters or its form keep out."""
    called = np.flatnonzero(rng.random(ids.size) >= NOT_CALLED_PEOPLE)
    counts = dict.fromkeys(("calls", "copy_numbers", "filtered", "breakends"), 0)
    entries: list[tuple[int, bytes]] = []
    structural = np.flatnonzero(chromosome.kind >= SVS)
    structural = structural[[rng.random() < FOUND[CLASSES[kind]] for kind in chromosome.kind[structural]]]
    cells, copies = np.array([b"0/0", b"0/1", b"1/1", b"./."]), np.array([b"./.:2:30", b"./.:3:30", b"./.:4:25", b"./.:.:."])
    for start in range(0, structural.size, WRITTEN_AT_ONCE):
        rows = structural[start : start + WRITTEN_AT_ONCE]
        for row, true in zip(rows.tolist(), true_genotypes(chromosome, rows, ids.size)[:, called]):
            kind = CALLED[CLASSES[chromosome.kind[row]]]
            length = max(50, round(float(chromosome.records["sv_length"][row]) * float(rng.normal(1.0, 0.03))))
            position = max(1, int(chromosome.records["position"][row]) + round(float(rng.normal(0.0, 10.0))))
            seen = rng.binomial(true, 1 - DROPPED_ALLELE) + rng.binomial(2 - true, FALSE_ALLELE)
            shown = np.where(rng.random(true.size) < NO_CALL, 3, seen)
            draw, end = rng.random(), position + 1 if kind == "INS" else position + length
            site = [name, str(position), f"call_{name}_{row}", "N", f"<{kind}>", ".", "PASS", f"SVTYPE={kind};SVLEN={length};END={end}", "GT"]
            if kind == "DUP" and draw < COPY_NUMBER_SITES:
                site[4], site[6:] = "<CN=0>,<CN=2>,<CN=3>,<CN=4>", ["MULTIALLELIC", f"SVTYPE=CNV;SVLEN={length};END={end}", "GT:CN:CNQ"]
                counts["copy_numbers"] += 1
            elif draw > 0.98:
                site[4], site[6], site[7] = f"N[{name}:{end}[", "UNRESOLVED", "SVTYPE=BND"
                counts["breakends"] += 1
            elif draw > 0.95:
                site[6] = "HIGH_NCR"
                counts["filtered"] += 1
            else:
                counts["calls"] += 1
            entries.append((position, "\t".join(site).encode() + b"\t" + b"\t".join((copies if len(site[8]) > 2 else cells)[shown].tolist())))
    header = ["##fileformat=VCFv4.2", f"##contig=<ID={name},length=250000000>", *(f'##FILTER=<ID={kind},Description="{kind}">' for kind in ("MULTIALLELIC", "UNRESOLVED", "HIGH_NCR"))]
    header += [f'##INFO=<ID={field},Number=1,Type={kind},Description="{field}">' for field, kind in (("SVTYPE", "String"), ("SVLEN", "Integer"), ("END", "Integer"))]
    header += [f'##FORMAT=<ID={field},Number=1,Type={kind},Description="{field}">' for field, kind in (("GT", "String"), ("CN", "Integer"), ("CNQ", "Integer"))]
    header.append("\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *ids[called].astype(str)]))
    path.parent.mkdir(exist_ok=True)
    with gzip.open(path, "wb", compresslevel=1) as handle:
        handle.write("\n".join(header).encode() + b"\n" + b"\n".join(line for _position, line in sorted(entries)) + b"\n")
    return counts


def write_study(given: argparse.Namespace) -> None:
    from benchmarks import simulate

    begun, root, people = time.time(), given.study.resolve(), given.people
    say = lambda *words: print(f"[{time.time() - begun:6.0f} s]", *words, flush=True)
    root.mkdir(parents=True)
    rng = np.random.default_rng([given.seed, 0])
    parts = [given.parts / f"{name}.npz" for name in given.chromosomes]
    founders = np.load(parts[0])["founders"]
    weights = np.array([founders[SUPERPOPS.index(place)] for place, _mean, _generations in GROUPS.values()])
    table, proportions, generations = draw_people(people, weights / weights.sum(), 0.0, rng)
    ids, names = 1_000_000 + np.arange(people), [f"S{index:07d}" for index in range(people)]

    # A child has one of its parent's genomes, a second ID both: each pair is two people whom nobody else here is paired with.
    pairs = rng.permutation(people)[: 2 * round(RELATED_SHARE * people)].reshape(-1, 2)
    kinship = np.where(np.arange(len(pairs)) < SAME_GENOME, 0.5, 0.25)
    for (first, second), kin in zip(pairs, kinship):
        for column in (table["group"], proportions, generations):
            column[second] = column[first]
        if kin == 0.5:
            table["sex"][second], table["age"][second] = table["sex"][first], table["age"][first]

    asked = disease_entries(given.diseases, rng)
    definitions = {definition.canonical_name: definition for definition in map(trait_definitions.disease_of, asked)}
    traits = disease_table(list(definitions), min(1.0, STANDS_FOR / people * sum(MEGABASES[name] for name in given.chromosomes) / GENOME), rng)
    rows, genetic, causal, counts = chosen_records(parts, given.records, given.seed), np.zeros((people, len(traits))), [0] * len(traits), {}
    cut = np.concatenate([[0], np.cumsum([round(share * people) for share in HALVES.values()])])
    batches = [
        (half, f"{index + 1:03d}", members) for half, first, last in zip(HALVES, cut[:-1], cut[1:])
        for index, members in enumerate(np.array_split(np.arange(first, last), given.batches))
    ]
    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        for name, part, own in zip(given.chromosomes, parts, rows):
            chromosome = Chromosome(part, int(name.removeprefix("chr")), own, proportions, generations, given.seed)
            for (first, second), kin in zip(pairs, kinship):
                for column in chromosome.paths:
                    column[2 * second : 2 * second + (2 if kin == 0.5 else 1)] = column[2 * first : 2 * first + (2 if kin == 0.5 else 1)]
            kept = write_batches(root, chromosome, name, names, batches, rng, pool)
            say(f"{name}: {kept.size:,} records imputed")
            counts[name] = {"records": int(kept.size), "svs": int((chromosome.kind[kept] >= SVS).sum()), **write_direct_calls(root / "direct" / f"{name}.vcf.gz", chromosome, name, ids, rng)}
            for block in chromosome.blocks():
                here, frequency = np.arange(block.start, block.stop), chromosome.frequency[block]
                spread = np.maximum(2 * frequency * (1 - frequency), 1 / people)
                entries, owners, effects = [], [], []
                for index, trait in enumerate(traits):
                    chosen = np.flatnonzero(rng.random(here.size) < float(trait["causal"]))
                    size = spread[chosen] ** ALPHA * np.where(chromosome.kind[here[chosen]] >= SVS, float(trait["sv_variance"]), 1.0)
                    entries.append(chosen)
                    owners.append(np.full(chosen.size, index))
                    effects.append(rng.normal(size=chosen.size) * np.sqrt(size))
                    causal[index] += int(chosen.size)
                true_genotypes(chromosome, here, 0, np.concatenate(owners), np.concatenate(entries), np.concatenate(effects), genetic)
            say(f"{name}: {counts[name]}")
            del chromosome

    female, age = table["sex"].astype(np.int64), table["age"]
    values, cases, levels = {}, {}, {}
    for index, trait in enumerate(traits):
        name, heritability = str(trait["name"]), float(trait["heritability"])
        spread = genetic[:, index].std()
        values[name] = np.sqrt(heritability) * (genetic[:, index] - genetic[:, index].mean()) / (spread if spread else 1.0)
        liability = simulate.liability(values[name], (age - 49.0) / np.sqrt(62.0**2 / 12), female, heritability, rng)
        trait["causal_records"] = causal[index]
        if trait["cases"] is None:
            levels[name] = (liability - liability.mean()) / liability.std()
            continue
        sex = definitions[name].required_sex
        able = np.ones(people, dtype=bool) if sex is None else female == (sex == "female")
        cases[name] = able & (liability > np.quantile(liability[able], 1 - float(trait["cases"])))
        trait["n_cases"] = int(cases[name].sum())
    # A disease that readings can prove is the usual reading itself, or the healthy would meet its criterion too. Those near the threshold still may.
    measured = {str(trait["name"]): trait for trait in traits if trait["cases"] is None}
    for trait in (trait for trait in traits if trait["cases"] is not None):
        name = str(trait["name"])
        for criterion in definitions[name].lab_criteria:
            if criterion.measurement in levels:
                usual, above = made_up_records.usual_value(criterion.measurement, levels[criterion.measurement], female, age), criterion.qualifies_at_or_above
                cases[name] = usual >= criterion.threshold if above else usual < criterion.threshold
                values[name] = values[criterion.measurement] * (1 if above else -1)
                trait |= {key: value for key, value in measured[criterion.measurement].items() if key != "name"}
                trait |= {"cases": float(cases[name].mean()), "n_cases": int(cases[name].sum()), "read_from": criterion.measurement}
    np.savez(root / "truth.npz", research_ids=ids.astype(str), **values)
    np.savez(root / "cases.npz", research_ids=ids.astype(str), **cases)
    (root / "traits.json").write_text(json.dumps(traits, indent=1))
    made_up_records.write_records(root / "omop.duckdb", ids, female, age, [(definitions[name], case) for name, case in cases.items()], levels, rng)
    say("health records")

    (root / "crosswalk.tsv").write_text("research_id\tsequencing_id\n" + "".join(f"{person}\t{name}\n" for person, name in zip(ids, names)))
    labels = [str(table["group_names"][index]).split("_")[0].lower() for index in table["group"]]
    # The leading components of a genome are ancestry; the rest of those a study hands out are noise.
    components = np.column_stack([proportions[:, :-1] + rng.normal(scale=0.01, size=(people, 4)), rng.normal(scale=0.05, size=(people, COMPONENTS - 4))])
    labelled = np.sort(rng.permutation(people)[given.unlabelled :])
    (root / "ancestry.tsv").write_text("research_id\tancestry_pred\tpca_features\n" + "".join(
        f"{ids[row]}\t{labels[row]}\t{json.dumps(components[row].round(5).tolist())}\n" for row in labelled))
    (root / "relatedness.tsv").write_text("i.s\tj.s\tkin\n" + "".join(f"{ids[first]}\t{ids[second]}\t{kin}\n" for (first, second), kin in zip(pairs, kinship)))
    write_config(given, root, asked)
    (root / "study.json").write_text(json.dumps({"people": people, "seed": given.seed, "pairs": len(pairs), "chromosomes": counts}, indent=1))
    say(json.dumps(counts), f"{sum(path.stat().st_size for path in root.rglob('*') if path.is_file()) / 1e9:.1f} GB")


def write_config(given: argparse.Namespace, root: Path, diseases: list[str | dict[str, object]]) -> None:
    """The run config: the template with the paths in place of its placeholders, and the study's own choices."""
    public = given.public.resolve()
    maps = fetch(public, ["maps"])["maps"]
    subprocess.run([sys.executable, "-m", "zipfile", "-e", str(maps), str(public / "maps")], check=True)
    files = {}
    for address in (REPEATS, GENES):
        files[address] = path = public / address.rpartition("/")[2]
        if not path.exists():
            download(address, path.with_name(path.name + ".partial"))
            path.with_name(path.name + ".partial").rename(path)
    config = json.loads(re.sub(r"\$\{[A-Z_0-9]+\}", "0", TEMPLATE.read_text()))
    config |= {
        "run_directory": str(root / "run"), "marker_directory": None, "chromosomes": given.chromosomes,
        "imputed_halves": [{"label": half, "batches": [f"{index + 1:03d}" for index in range(given.batches)], "batch_path": str(root / "imputed" / half / "{chromosome}" / "{batch}.bcf")} for half in HALVES],
        "strata_directory": str(root / "strata"), "bubble_split": str(root / "bubbles" / "{chromosome}.bubble.split.vcf.gz"),
        "genetic_map": str(next((public / "maps").rglob("no_chr_in_chrom_field")) / "plink.{chromosome}.GRCh38.map"),
        "tandem_repeats": str(files[REPEATS]), "gene_annotation": str(files[GENES]),
        "crosswalk": str(root / "crosswalk.tsv"), "crosswalk_columns": ["research_id", "sequencing_id"], "ancestry": str(root / "ancestry.tsv"),
        "relatedness": str(root / "relatedness.tsv"), "diseases": diseases, "traits": given.traits, "panel": None, "seed": given.seed,
        "fit_memory_gb": {"host": given.fit_memory_gb, "card": 1.0}, "direct_sv": {"gatksv_calls": str(root / "direct" / "{chromosome}.vcf.gz")},
    }
    (root / "run_config.json").write_text(json.dumps(config, indent=1))


def disk_gb(folder: Path) -> float:
    total = 0
    for place, _folders, files in os.walk(folder):
        for name in files:
            try:
                total += os.lstat(os.path.join(place, name)).st_blocks * 512
            except FileNotFoundError:  # it went meanwhile
                continue
    return total / 1e9


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("localhost", 0))
        return probe.getsockname()[1]


def database(study: Path) -> dict[str, str]:
    """The environment of a command that asks the study's made-up BigQuery, which answers as long as this process lives."""
    port, account = free_port(), study / "account.json"
    made_up_records.credentials(account, port)
    made_up_records.serve(study / "omop.duckdb", port)
    return {"BIGQUERY_EMULATOR_HOST": f"http://localhost:{port}", "GOOGLE_APPLICATION_CREDENTIALS": str(account)}


def watch(given: argparse.Namespace) -> int:
    """Run ``given.command`` and write what each of its steps took. Its exit status is the command's."""
    study = given.study.resolve()
    environment, run = dict(os.environ) | WORKSPACE | (database(study) if given.database else {}), study / "run"
    table = study / "steps.tsv"
    attempt = 1 + max((int(row["attempt"]) for row in csv.DictReader(table.open(), delimiter="\t")), default=0) if table.exists() else 1
    peak, ended, last = [0.0], threading.Event(), "it wrote nothing"

    def note(step: str, state: str, seconds: float | str) -> None:
        new = not table.exists()
        with table.open("a", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerows([STEPS] * new + [(attempt, step, state, seconds, round(peak[0], 2), round(disk_gb(run), 2))])
        peak[0] = 0.0

    started = time.time()
    process = subprocess.Popen(given.command, env=environment, stderr=subprocess.PIPE, text=True, errors="replace")

    def sample() -> None:
        while not ended.wait(2.0):
            peak[0] = max(peak[0], resident_gb(family(process.pid)))

    threading.Thread(target=sample, daemon=True).start()
    with (study / f"attempt{attempt}.log").open("w") as log:
        for line in process.stderr:
            log.write(line)
            log.flush()
            if not line.isspace():
                last = line.strip()
            if found := re.search(r"timing: step_(\w+) ([\d.]+) s state=(\w+)", line):
                note(found[1], found[3], found[2])
                print("STEP", *found.groups(), flush=True)
    status = process.wait()
    ended.set()
    note("all", f"exit {status}" + (f": {last}" if status else ""), round(time.time() - started, 1))
    print(table.read_text(), flush=True)
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    study = commands.add_parser("study")
    for name in ("parts", "public", "study"):
        study.add_argument(name, type=Path)
    study.add_argument("--people", type=int, default=10_000)
    study.add_argument("--records", type=int, default=100_000)
    study.add_argument("--chromosomes", nargs="+", choices=MEGABASES, default=["chr21", "chr22"])
    study.add_argument("--diseases", type=int, default=100)
    study.add_argument("--traits", nargs="*", choices=MEASURED, default=list(MEASURED), help="the measured traits that the config asks for; the records have all")
    study.add_argument("--batches", type=int, default=BATCHES, help="files of each half and chromosome")
    study.add_argument("--unlabelled", type=int, default=0, help="people without a predicted ancestry")
    study.add_argument("--fit-memory-gb", type=float, default=64.0)
    study.add_argument("--seed", type=int, default=1)
    watched = commands.add_parser("watch")
    watched.add_argument("study", type=Path)
    watched.add_argument("--database", action="store_true", help="start the made-up BigQuery, which the phenotypes step asks")
    words = sys.argv[1:]
    own = words.index("--") if "--" in words else len(words)
    given = parser.parse_args(words[:own])
    if given.action == "study":
        write_study(given)
        return 0
    given.command = words[own + 1 :]
    if not given.command:
        parser.error("watch needs a command after --")
    return watch(given)


if __name__ == "__main__":
    raise SystemExit(main())
