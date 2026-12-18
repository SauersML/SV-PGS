"""A cohort of any size from real haplotypes of several chromosomes, SVs among the records, with imputation's errors and many traits.

    python -m benchmarks.panel_cohort PARTS OUT [--training 100000] [--test 10000] [--records 1000000] [--traits 100]
        [--shares 0.002 0.01 0.03 0.1 0.3] [--heritabilities 0.1]
    python -m benchmarks.panel_cohort PARTS OUT --around COHORT --records 5000000

PARTS holds the donors' haplotypes of the public 1000 Genomes panel, one file a chromosome (``panel_parts``). A person is a
mosaic of them, as in ``prior_study.cohort``: five groups, two of them admixed. OUT gets ``store``, the dosages as a fit reads
them, and ``cohort`` with the tables of ``simulate``: records, people and traits. All SVs of the panel are among the records;
the others are a uniform draw.

A method sees dosages, not genotypes, with two kinds of error. Where a haplotype goes over from one donor to the next, imputation
doesn't know the place: the true one is uniform in a stretch, and the dosage there is the mean over it. So most dosages are
whole numbers, and the others lie together in the same people. And the panel itself is wrong about some repeats and SVs: a donor's
allele there is a random one with a probability that gives the class's r2 of ``simulate``. ``quality`` is each record's
r2 between dosage and genotype in the first people.

``quantitative`` is a measured trait, ``trait000`` and on are yes/no traits: the shares of cases take turns fastest, then the numbers
of causal records CAUSAL, then the heritabilities, of which the measured trait has the first. Causal records
are drawn as in ``simulate``, SVs more often and with larger effects. Everything is a function of the arguments.

``--around`` adds further records of the same chromosomes to a COHORT that is made: its people, records, dosages and traits stay as they are,
so fits of the two differ in the number of records alone. The larger of two such cohorts holds the smaller one.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from collections.abc import Iterator
from pathlib import Path

import numba
import numpy as np

from benchmarks import simulate
from benchmarks.contest import SV_NAMES
from benchmarks.panel_people import CLASSES, SVS
from benchmarks.prior_study.cohort import EFFECTIVE_POPULATION_SIZE, GROUPS, SUPERPOPS, draw_people
from benchmarks.prior_study.traits import study_table

HERITABILITY = 0.1
"""Of the measured trait and of each disease's liability unless others are asked for, for about an eighth of the genome."""
MEASURED_CAUSAL = 5_000
SHARES = (0.002, 0.01, 0.03, 0.1, 0.3)
"""Of cases, unless others are asked for."""
CAUSAL = (300, 3_000, 30_000)
UNSURE_CENTIMORGANS = 0.03
"""The mean length of the stretch in which imputation doesn't know where a haplotype changes its donor."""
PANEL_R2 = np.array([1.0, 1.0, 1.0, 0.75, 0.85, 0.80, 0.60, 0.80, 0.80, 0.60])
"""Of the panel's own genotypes with the truth, by class of ``CLASSES``."""
SV_WEIGHT, SV_SCALE = np.append(simulate.CAUSAL_WEIGHT, [6.0] * 3), np.append(simulate.EFFECT_SCALE, [2.0] * 3)
BLOCK, GROUP, MOST_SEGMENTS = 4_096, 64, 800
QUALITY_PEOPLE = 8_192
ROOM = simulate.CODES_PER_ALLELE


@numba.njit
def mosaic(seed, morgans, proportions, generations, columns, counts, unsure, starts, lows, highs, donors):
    """One haplotype's segments along a chromosome: where each really begins, the stretch in which imputation puts its beginning (in
    Morgans), and its donor. Li and Stephens within ancestry tracts, as ``prior_study.cohort.haplotype_path``."""
    np.random.seed(seed)
    tracts = np.random.poisson(generations * morgans) if generations else 0
    edges = np.sort(np.random.uniform(0.0, morgans, tracts))
    found, left = 0, 0.0
    for tract in range(tracts + 1):
        right = edges[tract] if tract < tracts else morgans
        draw, ancestry = np.random.random(), 0
        while ancestry < proportions.size - 1 and draw >= proportions[ancestry]:
            draw -= proportions[ancestry]
            ancestry += 1
        inner = np.sort(np.random.uniform(left, right, np.random.poisson(4.0 * EFFECTIVE_POPULATION_SIZE / counts[ancestry] * (right - left))))
        for index in range(-1, inner.size):
            if found == starts.size:
                return found + 1
            starts[found] = left if index < 0 else inner[index]
            donors[found] = columns[ancestry, np.random.randint(0, counts[ancestry])]
            found += 1
        left = right
    lows[0] = highs[0] = 0.0
    for index in range(1, found):
        after = starts[index + 1] if index + 1 < found else morgans
        # At most half of the way to either neighbour, so that no two stretches meet.
        width = min(np.random.exponential(unsure), 0.5 * (starts[index] - starts[index - 1]), 0.5 * (after - starts[index]))
        lows[index] = starts[index] - np.random.random() * width
        highs[index] = lows[index] + width
    return found


@numba.njit(parallel=True)
def mosaics(seed, morgans, proportions, generations, columns, counts, unsure, room):
    people = proportions.shape[0]
    starts, lows, highs = np.empty((2 * people, room)), np.empty((2 * people, room)), np.empty((2 * people, room))
    donors, found = np.empty((2 * people, room), dtype=np.int32), np.empty(2 * people, dtype=np.int64)
    for haplotype in numba.prange(2 * people):
        person = haplotype // 2
        found[haplotype] = mosaic(seed + haplotype, morgans, proportions[person], generations[person], columns, counts, unsure, starts[haplotype], lows[haplotype], highs[haplotype], donors[haplotype])
    return starts, lows, highs, donors, found


@numba.njit(parallel=True)
def dosages(place, seen, starts, lows, highs, donors, found, codes):
    """The people's dosage codes at the records at ``place`` (Morgans); ``seen`` has the donors' alleles in the panel, [donor, record]."""
    people, count = found.size // 2, place.size
    for group in numba.prange((people + GROUP - 1) // GROUP):
        first, last = group * GROUP, min((group + 1) * GROUP, people)
        rows = np.zeros((last - first, count), dtype=np.uint8)
        for haplotype in range(2 * first, 2 * last):
            row, segments = rows[haplotype // 2 - first], found[haplotype]
            low, high, donor = lows[haplotype], highs[haplotype], donors[haplotype]
            index = max(np.searchsorted(high[:segments], place[0], side="right") - 1, 0)
            record = 0
            while record < count:
                alleles = seen[donor[index]]
                stop = np.searchsorted(place, low[index + 1], side="left") if index + 1 < segments else count
                for column in range(record, stop):
                    row[column] += ROOM * alleles[column]
                record = max(record, stop)
                index += 1
                if index < segments:
                    after, width = seen[donor[index]], high[index] - low[index]
                    while record < count and place[record] < high[index]:
                        weight = (place[record] - low[index]) / width
                        row[record] += np.uint8(ROOM * ((1.0 - weight) * alleles[record] + weight * after[record]) + 0.5)
                        record += 1
        for record in range(count):
            for person in range(first, last):
                codes[record, person] = rows[person - first, record]


@numba.njit(parallel=True)
def genotypes(place, true, starts, donors, found, kept, records, traits, effects, genetic):
    """Adds the records' effects to the people's ``genetic`` values [person, trait], and gives the first people's genotypes."""
    people, count = found.size // 2, place.size
    first_people = np.empty((count, kept), dtype=np.uint8)
    for person in numba.prange(people):
        row = np.zeros(count, dtype=np.uint8)
        for haplotype in (2 * person, 2 * person + 1):
            segments, start = found[haplotype], starts[haplotype]
            index, record = np.searchsorted(start[:segments], place[0], side="right") - 1, 0
            while record < count:
                alleles = true[donors[haplotype, index]]
                stop = np.searchsorted(place, start[index + 1], side="left") if index + 1 < segments else count
                for column in range(record, stop):
                    row[column] += alleles[column]
                record, index = max(record, stop), index + 1
        for entry in range(records.size):
            genetic[person, traits[entry]] += effects[entry] * row[records[entry]]
        if person < kept:
            first_people[:, person] = row
    return first_people


@numba.njit(parallel=True)
def agreement(codes, truth):
    """Each record's r2 between dosage and genotype in the first people; 0 where one of them is the same in everybody."""
    result = np.zeros(truth.shape[0])
    for record in numba.prange(truth.shape[0]):
        left, right = codes[record, : truth.shape[1]].astype(np.float64), truth[record].astype(np.float64)
        left -= left.mean()
        right -= right.mean()
        spread = (left @ left) * (right @ right)
        result[record] = min((left @ right) ** 2 / spread, 1.0) if spread > 0 else 0.0  # rounding can leave a little over 1
    return result


class Chromosome:
    """One chromosome's chosen records, its donors' alleles in truth and in the panel, and the people's mosaics."""

    def __init__(self, path: Path, number: int, rows: np.ndarray, proportions: np.ndarray, generations: np.ndarray, seed: int, added: np.ndarray | None = None) -> None:
        """``added`` marks the rows that a larger cohort has beside the first one's. They take their random numbers last, so the first one's
        people and dosages stay."""
        part = np.load(path)
        added = np.zeros(rows.size, dtype=bool) if added is None else added
        rng = np.random.default_rng([seed, number])
        self.number, self.ancestry = number, part["ancestry"]
        self.true = np.unpackbits(part["haplotypes"][rows], axis=1, count=self.ancestry.size)
        fields = {name: part[name][rows] for name in ("pos", "ref_len", "alt_len", "len_change", "cm", "svtype", "cls", "in_gene", "in_exon", "log_tss_distance")}
        by_place = np.column_stack([self.true[:, self.ancestry == place].mean(axis=1) for place in range(len(SUPERPOPS))])
        self.frequency = by_place @ proportions.mean(axis=0)
        table = study_table(fields, self.frequency)
        names = np.where(fields["cls"] == 3, [SV_NAMES.get(name, "sv_complex") for name in table["class_names"]], table["class_names"])
        self.kind = np.array([CLASSES.index(name) for name in names])
        # The panel's own errors: a wrong donor's allele is a random one of the donor's population.
        self.seen = self.true.copy()

        def err(records: np.ndarray) -> None:
            for record in records:
                wrong = np.flatnonzero(rng.random(self.ancestry.size) >= np.sqrt(PANEL_R2[self.kind[record]]))
                self.seen[record, wrong] = rng.random(wrong.size) < by_place[record, self.ancestry[wrong]]

        unsure = PANEL_R2[self.kind] < 1
        err(np.flatnonzero(unsure & ~added))
        self.place = (fields["cm"] - fields["cm"][0]) / 100.0
        self.records = {
            "chromosome": np.full(rows.size, number), "position": fields["pos"], "centimorgans": fields["cm"], "kind": self.kind, "ref_length": fields["ref_len"], "alt_length": fields["alt_len"],
            "sv_length": table["sv_length"], "log_tss_distance": table["log_tss_distance"], "in_gene": table["in_gene"], "in_exon": table["in_exon"], "frequency": self.frequency,
        }
        homes = [np.flatnonzero(self.ancestry == place) for place in range(len(SUPERPOPS))]
        columns = np.zeros((len(homes), max(home.size for home in homes)), dtype=np.int64)
        for row, home in zip(columns, homes):
            row[: home.size] = home
        self.paths = mosaics(int(rng.integers(2**31)), float(self.place[-1]), proportions, generations, columns, np.array([home.size for home in homes]), UNSURE_CENTIMORGANS / 100.0, MOST_SEGMENTS)
        if self.paths[4].max() > MOST_SEGMENTS:
            raise SystemExit(f"chromosome {number}: a haplotype has more than {MOST_SEGMENTS} segments")
        err(np.flatnonzero(unsure & added))

    def blocks(self) -> Iterator[slice]:
        return (slice(start, min(start + BLOCK, self.place.size)) for start in range(0, self.place.size, BLOCK))

    def codes(self, block: slice) -> np.ndarray:
        _starts, lows, highs, donors, found = self.paths
        codes = np.empty((block.stop - block.start, found.size // 2), dtype=np.uint8)
        dosages(self.place[block], np.ascontiguousarray(self.seen[block].T), lows=lows, highs=highs, donors=donors, found=found, starts=_starts, codes=codes)
        return codes

    def add(self, block: slice, traits: np.ndarray, records: np.ndarray, effects: np.ndarray, genetic: np.ndarray) -> np.ndarray:
        starts, _lows, _highs, donors, found = self.paths
        return genotypes(self.place[block], np.ascontiguousarray(self.true[block].T), starts, donors, found, min(QUALITY_PEOPLE, found.size // 2), records, traits, effects, genetic)


def chosen_records(parts: list[Path], wanted: int, seed: int) -> list[np.ndarray]:
    """The rows of each chromosome: every SV, and of all the others together as many as are missing to ``wanted``."""
    structural = [np.load(part)["cls"] == 3 for part in parts]
    everywhere = np.concatenate(structural)
    others = np.flatnonzero(~everywhere)
    missing = wanted - int(everywhere.sum())
    if missing > others.size:
        raise SystemExit(f"the panel's chromosomes have {everywhere.size:,} records; {wanted:,} are wanted")
    kept = everywhere.copy()
    kept[np.random.default_rng([seed, 1]).choice(others, missing, replace=False)] = True
    return [np.flatnonzero(rows) for rows in np.split(kept, np.cumsum([rows.size for rows in structural])[:-1])]


def further_records(parts: list[Path], first: list[np.ndarray], wanted: int, seed: int) -> list[np.ndarray]:
    """The rows of each chromosome in a cohort of ``wanted`` records around the ``first`` ones: a uniform draw of the others between a
    chromosome's first and last, where its people are known. A larger draw holds every smaller one."""
    sizes = [np.load(part)["cls"].size for part in parts]
    starts = np.cumsum([0, *sizes])
    own = np.concatenate([start + rows for start, rows in zip(starts, first)])
    between = np.setdiff1d(np.concatenate([np.arange(start + rows[0], start + rows[-1]) for start, rows in zip(starts, first)]), own)
    if not own.size <= wanted <= own.size + between.size:
        raise SystemExit(f"the cohort has {own.size:,} records and the panel {between.size:,} more; {wanted:,} are wanted")
    kept = np.sort(np.append(own, np.random.default_rng([seed, 6]).permutation(between)[: wanted - own.size]))
    return [rows - start for start, rows in zip(starts, np.split(kept, np.searchsorted(kept, starts[1:-1])))]


def people_of(parts: list[Path], people: int, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """The people's table, their shares of the five ancestries and how long ago these met."""
    founders = np.load(parts[0])["founders"]
    weights = np.array([founders[SUPERPOPS.index(place)] for place, _mean, _generations in GROUPS.values()])
    return draw_people(people, weights / weights.sum(), 0.0, np.random.default_rng([seed, 2]))


def store_table(records: dict[str, np.ndarray], sums: np.ndarray, squares: np.ndarray):
    from sv_pgs.config import VariantClass
    from sv_pgs.copy_number import allele_count_decode
    from sv_pgs.dosage_store import VARIANT_CLASSES, VariantTable
    from sv_pgs.store_converter import overlap_group_first

    kinds = {
        "snv": VariantClass.SNV, "deletion": VariantClass.DELETION, "insertion": VariantClass.INSERTION, "str_vntr_repeat": VariantClass.STR_VNTR_REPEAT,
        "sv_deletion": VariantClass.DELETION, "sv_insertion": VariantClass.INSERTION_MEI, "sv_duplication": VariantClass.DUPLICATION, "sv_inversion": VariantClass.INVERSION,
        "sv_other_insertion": VariantClass.INSERTION, "sv_complex": VariantClass.OTHER_COMPLEX_SV,
    }
    count = records["kind"].size
    groups = np.zeros(count, dtype=np.int64)
    for chromosome in np.unique(records["chromosome"]):
        rows = np.flatnonzero(records["chromosome"] == chromosome)
        position = records["position"][rows]
        groups[rows] = rows[0] + overlap_group_first(position, position + records["ref_length"][rows])
    ids = [f"v{record}".encode() for record in range(count)]
    codes_per_unit, value_origin = allele_count_decode(count)
    return VariantTable(
        chromosome=records["chromosome"].astype(np.int8), position=records["position"], genetic_position_cm=records["centimorgans"],
        ref_length=records["ref_length"].astype(np.int32), alt_length=records["alt_length"].astype(np.int32),
        variant_class=np.array([VARIANT_CLASSES.index(kinds[name]) for name in CLASSES], dtype=np.uint8)[records["kind"]],
        codes_per_unit=codes_per_unit, value_origin=value_origin, group_first=groups, sum_code=sums, sum_code2=squares,
        annotations={"quality": records["quality"], "sv_length": records["sv_length"].astype(float), **{name: records[name] for name in ("log_tss_distance", "in_gene", "in_exon")}},
        annotation_legends={}, id_bytes=np.frombuffer(b"".join(ids), dtype=np.uint8), id_offsets=np.cumsum([0, *map(len, ids)]),
    )


def build(parts: list[Path], out: Path, training: int, test: int, wanted: int, diseases: int, shares: list[float], heritabilities: list[float], seed: int) -> dict:
    from sv_pgs.code_arrays import code_sums
    from sv_pgs.dosage_store import write_dosage_store
    from sv_pgs.example import made_up_alleles

    begun, people = time.time(), training + test
    say = lambda *words: print(f"[{time.time() - begun:6.0f} s]", *words, flush=True)
    table, proportions, generations = people_of(parts, people, seed)
    rows = chosen_records(parts, wanted, seed)
    chromosome = lambda index: Chromosome(parts[index], int(parts[index].stem.removeprefix("chr")), rows[index], proportions, generations, seed)

    # The causal records need every chromosome's table, and the tables their chromosome's donors: a first look without the people.
    kinds, exons, frequencies = [], [], []
    for index in range(len(parts)):
        made = Chromosome(parts[index], int(parts[index].stem.removeprefix("chr")), rows[index], proportions[:2], generations[:2], seed)
        kinds.append(made.kind)
        exons.append(made.records["in_exon"])
        # The people's mean ancestry, not that of the two.
        frequencies.append(np.column_stack([made.true[:, made.ancestry == place].mean(axis=1) for place in range(len(SUPERPOPS))]) @ proportions.mean(axis=0))
    kind, exon, frequency = np.concatenate(kinds), np.concatenate(exons), np.concatenate(frequencies)
    simulate.CAUSAL_WEIGHT, simulate.EFFECT_SCALE = SV_WEIGHT, SV_SCALE
    names = ["quantitative", *(f"trait{index:03d}" for index in range(diseases))]
    causal = [MEASURED_CAUSAL, *(CAUSAL[index // len(shares) % len(CAUSAL)] for index in range(diseases))]
    heritable = [heritabilities[0], *(heritabilities[index // (len(shares) * len(CAUSAL)) % len(heritabilities)] for index in range(diseases))]
    causal = [max(1, round(number * wanted / 1_000_000)) for number in causal]
    entries, owners, effects = [], [], []
    for index, number in enumerate(causal):
        chosen, effect = simulate.causal_effects(kind, exon, frequency, number, np.random.default_rng([seed, 3, index]))
        entries.append(chosen)
        owners.append(np.full(number, index))
        effects.append(effect)
    entries, owners, effects = np.concatenate(entries), np.concatenate(owners), np.concatenate(effects)
    # The SVs' part of each genetic value is one more trait.
    large = np.flatnonzero(kind[entries] >= SVS)
    entries, owners, effects = np.append(entries, entries[large]), np.append(owners, owners[large] + len(names)), np.append(effects, effects[large])
    order = np.argsort(entries, kind="stable")
    entries, owners, effects = entries[order], owners[order], effects[order]
    say(f"{wanted:,} records on {len(parts)} chromosomes, {sum(causal):,} effects of {len(names)} traits")

    genetic, sums, squares, quality = np.zeros((people, 2 * len(names))), np.zeros(wanted, dtype=np.int64), np.zeros(wanted, dtype=np.int64), np.zeros(wanted)
    whole = np.zeros(2 * simulate.CODES_PER_ALLELE + 1, dtype=np.int64)
    tables, panel, first = [], [], 0
    rng = np.random.default_rng([seed, 4])
    for index in range(len(parts)):
        here = chromosome(index)
        tables.append(here.records)
        say(f"chromosome {here.number}: {here.place.size:,} records, {100 * here.place[-1]:.0f} cM, at most {here.paths[4].max()} segments a haplotype")
        for block in here.blocks():
            codes, at = here.codes(block), slice(first + block.start, first + block.stop)
            mine = slice(*np.searchsorted(entries, [at.start, at.stop]))
            truth = here.add(block, owners[mine], entries[mine] - at.start, effects[mine], genetic)
            sums[at], squares[at] = code_sums(codes)
            quality[at] = agreement(codes, truth)
            whole += np.bincount(codes[:: 64, : 8 * GROUP].ravel(), minlength=whole.size)
            minor = np.minimum(here.frequency[block], 1 - here.frequency[block])
            common = np.flatnonzero((minor > 0.05) & (here.kind[block] == 0))
            panel.append(codes[np.sort(rng.choice(common, min(common.size, max(1, 5_000 * BLOCK // wanted)), replace=False))])
        first += here.place.size
        del here
    say("genotypes made once; traits and tables")

    records = {name: np.concatenate([part[name] for part in tables]) for name in tables[0]} | {"quality": quality}
    genetic, structural = np.hsplit(genetic, 2)
    effect = np.zeros(wanted)
    effect[entries[owners == 0]] = effects[owners == 0]
    folder = out / "cohort"
    folder.mkdir(parents=True)
    age, sex = (table["age"] - 49.0) / np.sqrt(62.0**2 / 12), table["sex"].astype(float)
    components = simulate.principal_components(np.concatenate(panel), simulate.PRINCIPAL_COMPONENTS, rng)
    traits, facts = {}, []
    for index, name in enumerate(names):
        values = np.sqrt(heritable[index]) / genetic[:, index].std() * (genetic[:, index] - genetic[:, index].mean())
        liability = simulate.liability(values, age, sex, heritable[index], np.random.default_rng([seed, 5, index]))
        share = None if index == 0 else shares[(index - 1) % len(shares)]
        traits[name] = liability if share is None else simulate.with_cases(liability, share)
        traits["genetic" if index == 0 else f"genetic_{name}"] = values if index == 0 else values.astype(np.float32)
        facts.append({"name": name, "causal": causal[index], "heritability": heritable[index], "cases": None if share is None else int(traits[name][:training].sum()),
                      "sv_share_of_genetic_variance": round(float(np.cov(structural[:, index], genetic[:, index])[0, 1] / genetic[:, index].var()), 4)})
    np.savez(folder / "records.npz", class_names=np.array(CLASSES), effect=effect, **records)
    np.savez(folder / "people.npz", covariates=np.column_stack([age, sex, components]), covariate_names=np.array(["age", "sex", *[f"pc{k + 1}" for k in range(simulate.PRINCIPAL_COMPONENTS)]]),
             training=np.arange(people) < training, group=table["group"])
    np.savez_compressed(folder / "traits.npz", **traits)
    summary = {
        "training": training, "test": test, "records": wanted, "heritability": heritable[0], "causal": causal[0], "seed": seed, "chromosomes": [part.stem for part in parts],
        "classes": dict(zip(CLASSES, np.bincount(kind, minlength=len(CLASSES)).tolist())), "share_of_dosages_between_whole_numbers": round(1 - float(whole[[0, 127, 254]].sum() / whole.sum()), 5),
        "minor_below_1_percent": int((np.minimum(frequency, 1 - frequency) < 0.01).sum()),
        "quality_by_class": {name: round(float(quality[kind == index].mean()), 3) for index, name in enumerate(CLASSES) if (kind == index).any()}, "traits": facts,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    say("made", json.dumps({name: value for name, value in summary.items() if name != "traits"}))

    def again() -> Iterator[np.ndarray]:
        for index in range(len(parts)):
            here = chromosome(index)
            for block in here.blocks():
                yield here.codes(block)
            say(f"written: chromosome {here.number}")

    variants = store_table(records, sums, squares)
    write_dosage_store(out / "store", people, variants, made_up_alleles(variants), again(), genome_build="made-up", codec="zstd")
    say("store written, and its sums are those of the first making")
    return summary


def extend(parts: list[Path], out: Path, around: Path, wanted: int) -> None:
    """The cohort ``around`` with further records of its chromosomes, ``wanted`` in all."""
    from sv_pgs.code_arrays import code_sums
    from sv_pgs.dosage_store import DosageStore, write_dosage_store
    from sv_pgs.example import made_up_alleles

    begun, summary = time.time(), json.loads((around / "cohort" / "summary.json").read_text())
    say = lambda *words: print(f"[{time.time() - begun:6.0f} s]", *words, flush=True)
    parts = [part for part in parts if part.stem in summary["chromosomes"]]
    people, seed = summary["training"] + summary["test"], summary["seed"]
    _table, proportions, generations = people_of(parts, people, seed)
    first = chosen_records(parts, summary["records"], seed)
    rows = further_records(parts, first, wanted, seed)
    added = [~np.isin(own, before) for own, before in zip(rows, first)]
    chromosome = lambda index: Chromosome(parts[index], int(parts[index].stem.removeprefix("chr")), rows[index], proportions, generations, seed, added[index])

    nobody, nothing, tables, sums, squares, quality = np.zeros(0, dtype=np.int64), np.zeros((people, 1)), [], [], [], []
    for index in range(len(parts)):
        here = chromosome(index)
        tables.append(here.records)
        for block in here.blocks():
            codes = here.codes(block)
            for made, found in zip((sums, squares), code_sums(codes), strict=True):
                made.append(found)
            quality.append(agreement(codes, here.add(block, nobody, nobody, np.zeros(0), nothing)))
        say(f"chromosome {here.number}: {here.place.size:,} records, {np.count_nonzero(added[index]):,} of them further ones")
        del here
    records, old = {name: np.concatenate([part[name] for part in tables]) for name in tables[0]} | {"quality": np.concatenate(quality)}, np.flatnonzero(~np.concatenate(added))
    sums, squares = np.concatenate(sums), np.concatenate(squares)
    with DosageStore.open(around / "store") as store:
        same = np.array_equal(store.variant_table.sum_code, sums[old]) and np.array_equal(store.variant_table.sum_code2, squares[old])
    if not same:
        raise SystemExit(f"the records of {around} don't have its dosages here: other files of the panel, or another version of this program")

    before, folder, effect = np.load(around / "cohort" / "records.npz"), out / "cohort", np.zeros(wanted)
    effect[old] = before["effect"]
    folder.mkdir(parents=True)
    np.savez(folder / "records.npz", class_names=np.array(CLASSES), effect=effect, **records)
    for name in ("people.npz", "traits.npz"):
        shutil.copyfile(around / "cohort" / name, folder / name)
    (folder / "summary.json").write_text(json.dumps({**{name: summary[name] for name in ("training", "test", "heritability", "causal", "seed", "chromosomes", "traits")}, "records": wanted, "of_the_first_cohort": old.size}, indent=1))

    def again() -> Iterator[np.ndarray]:
        for index in range(len(parts)):
            here = chromosome(index)
            for block in here.blocks():
                yield here.codes(block)
            del here  # before the next one is made: each takes gigabytes

    variants = store_table(records, sums, squares)
    write_dosage_store(out / "store", people, variants, made_up_alleles(variants), again(), genome_build="made-up", codec="zstd")
    say(f"made: {wanted:,} records, {old.size:,} of them with the first cohort's dosages")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--training", type=int, default=100_000)
    parser.add_argument("--test", type=int, default=10_000)
    parser.add_argument("--records", type=int, default=1_000_000)
    parser.add_argument("--traits", type=int, default=100)
    parser.add_argument("--shares", type=float, nargs="+", default=SHARES)
    parser.add_argument("--heritabilities", type=float, nargs="+", default=[HERITABILITY])
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--around", type=Path, help="a cohort of this program that gets further records, up to --records; its other arguments are kept")
    given = parser.parse_args()
    parts = sorted(given.parts.glob("chr[0-9]*[0-9].npz"), key=lambda path: int(path.stem.removeprefix("chr")))
    if given.around:
        extend(parts, given.out, given.around, given.records)
        return
    build(parts, given.out, given.training, given.test, given.records, given.traits, given.shares, given.heritabilities, given.seed)


if __name__ == "__main__":
    main()
