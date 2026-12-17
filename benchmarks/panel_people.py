"""People of real haplotypes for the studies of ``drivers``, in place of the coalescent's.

    uv run python -m benchmarks.panel_people FOLDER --workers 8

fetches the public phased 1000 Genomes panel of chromosome 22 to FOLDER/public and writes to FOLDER/panel the records of the
donors of ``prior_study.cohort``. ``Panel.people`` makes a study's people from them: mosaics of the donors' haplotypes of one
population each, along a stretch of the chromosome. An SV keeps its kind, its length and its real neighbours. A study has
people of its own, but all of them come from the same few hundred haplotypes of each population: a record's r2 with one other is
that of the panel, while many records together tell an SV better than they would in as many real people.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from benchmarks import simulate
from benchmarks.contest import SV_NAMES
from benchmarks.fetch import fetch
from benchmarks.prior_study.cohort import SUPERPOPS, donor_records, haplotype_path
from benchmarks.prior_study.traits import study_table

CLASSES = (*simulate.CLASSES, "sv_inversion", "sv_other_insertion", "sv_complex")
SVS = CLASSES.index("sv_deletion")
"""The first structural class."""
POPULATIONS = {"YRI": "AFR", "CEU": "EUR", "CHB": "EAS"}
"""Whose haplotypes stand for each population of the coalescent."""
FIELDS = ("kind", "ref_length", "alt_length", "sv_length", "log_tss_distance", "in_gene", "in_exon")


def prepare(folder: Path, workers: int) -> Path:
    """The panel's folder, made unless it is there."""
    out = folder / "panel"
    if out.exists():
        return out
    records, donors, founders = donor_records(fetch(folder / "public", ["vcf", "index", "ped", "repeats", "refseq"]), None, workers)
    haplotypes, ancestry = records.pop("haplotypes"), np.repeat([SUPERPOPS.index(founders[donor]) for donor in donors], 2)
    table = study_table(records, haplotypes.mean(axis=1))
    names = [SV_NAMES.get(name, "sv_complex") if structural else name for name, structural in zip(table["class_names"], records["cls"] == 3)]
    partial = folder / "panel.partial"
    partial.mkdir(exist_ok=True)
    np.save(partial / "haplotypes.npy", np.packbits(haplotypes, axis=1))
    np.savez(
        partial / "records.npz", position=records["pos"], centimorgans=records["cm"], kind=np.array([CLASSES.index(name) for name in names]), ref_length=records["ref_len"], alt_length=records["alt_len"],
        **{name: table[name] for name in ("sv_length", "log_tss_distance")}, **{name: records[name] for name in ("in_gene", "in_exon")},
        ancestry=ancestry, frequency=np.column_stack([haplotypes[:, ancestry == place].mean(axis=1) for place in range(len(SUPERPOPS))]),
    )
    partial.replace(out)
    return out


class Panel:
    """The donors' haplotypes, on disk as bits, and the records' fields."""

    def __init__(self, folder: Path) -> None:
        self.records = dict(np.load(folder / "records.npz"))
        self.ancestry, self.frequency = self.records.pop("ancestry"), self.records.pop("frequency")
        self.haplotypes = np.load(folder / "haplotypes.npy", mmap_mode="r")

    def people(self, counts: Mapping[str, int], length: int, wanted: int, sv_share: float, order: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """What ``simulate.chromosome`` gives, and the records' FIELDS: ``wanted`` records of a stretch of ``length`` bases, or of the whole
        chromosome if that is shorter. ``sv_share`` of them are SVs, or as many as the stretch has. Of the others, half have a minor allele
        frequency of 1% or more, as there. A record that comes out alike in everybody is left out."""
        rng, position = np.random.default_rng(seed), self.records["position"]
        places = [SUPERPOPS.index(POPULATIONS[name]) for name in counts]
        frequency = self.frequency[:, places] @ (np.array(list(counts.values())) / order.size)
        minor, structural = np.minimum(frequency, 1 - frequency), self.records["kind"] >= SVS
        seen, common = 2 * order.size * minor >= simulate.MINIMUM_MINOR_COUNT, ~structural & (minor >= 0.01)
        length = min(length, int(position[-1] - position[0]))
        stops, before = np.searchsorted(position, position + length, side="right"), np.concatenate([[0], np.cumsum(common)])
        first = int(rng.choice(np.flatnonzero((position + length <= position[-1]) & (before[stops] - before[:-1] >= wanted))))
        here = np.arange(first, stops[first])
        svs, rare, common = (here[chosen[here]] for chosen in (structural & seen, ~structural & seen & (minor < 0.01), common))
        svs = rng.choice(svs, min(round(sv_share * wanted), svs.size), replace=False)
        rare = rng.choice(rare, min((wanted - svs.size) // 2, rare.size), replace=False)
        rows = np.sort(np.concatenate([svs, rare, rng.choice(common, wanted - svs.size - rare.size, replace=False)]))

        alleles = self.mosaics(rows, counts, order, rng)
        varies = np.ptp(alleles, axis=1) > 0
        rows = rows[varies]
        return position[rows], self.records["centimorgans"][rows], np.ascontiguousarray(alleles[varies]), {name: self.records[name][rows] for name in FIELDS}

    def mosaics(self, rows: np.ndarray, counts: Mapping[str, int], order: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The alleles [rows, 2 x people] of as many people of each population as ``counts`` says, reordered by ``order``."""
        places = [SUPERPOPS.index(POPULATIONS[name]) for name in counts]
        donors = np.ascontiguousarray(np.unpackbits(self.haplotypes[rows], axis=1, count=self.ancestry.size).T)
        columns, centimorgans = [np.flatnonzero(self.ancestry == place) for place in range(len(SUPERPOPS))], self.records["centimorgans"][rows]
        alleles = np.zeros((2 * order.size, rows.size), dtype=np.uint8)
        for row, home in zip(alleles, np.repeat(np.repeat(places, list(counts.values()))[order], 2)):
            begins, chosen, _ancestry = haplotype_path(centimorgans, np.eye(len(SUPERPOPS))[home], 0.0, columns, rng)
            for begin, stop, donor in zip(begins, np.append(begins[1:], rows.size), chosen):
                row[begin:stop] = donors[donor, begin:stop]
        return alleles.T


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    panel = Panel(prepare(arguments.folder, arguments.workers))
    print(f"{panel.haplotypes.shape[0]} records of {panel.ancestry.size} haplotypes: {dict(zip(CLASSES, np.bincount(panel.records['kind'], minlength=len(CLASSES)).tolist()))}")


if __name__ == "__main__":
    main()
