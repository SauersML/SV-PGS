"""Fetch the public files that the benchmarks are made from, and check that they are the ones our results were made from.

    python -m benchmarks.fetch FOLDER              # all of them, about 0.5 GB
    python -m benchmarks.fetch FOLDER ped repeats  # some, by the names in FILES

No login is needed. The first time takes a while; it took us 14 minutes. A file that is there already is checked and not
fetched again. Every file is tried; one that is gone, or is no longer the same at its source, is named at the end, and
the command fails. The gene expression has a command of its own, ``bench_real.fetch_mage``.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

ATTEMPTS = 3
PANEL = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage"
PHASED = f"{PANEL}/working/20220422_3202_phased_SNV_INDEL_SV/1kGP_high_coverage_Illumina.chr22.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
UCSC = "http://hgdownload.soe.ucsc.edu/goldenPath/hg38/database"
"""Without TLS: some builds of Python lack the root of its certificate, and the checksum decides anyway."""


class File(NamedTuple):
    address: str
    version: str
    """When it last changed at its source."""
    size: int
    sha256: str
    member: str = ""
    """The one file that is unpacked from it, where it is a zip."""


FILES = {
    "vcf": File(PHASED, "2022-04-25", 445_701_977, "91aeaf0d1e805cf4223c5cbf12e22afc28db1709054c42bd668337219f8fddcc"),
    "index": File(f"{PHASED}.tbi", "2022-04-25", 37_411, "016cbb66398337629e4b06de238703a17bbfbc25f48f7f660876e8968e2da4de"),
    "ped": File(f"{PANEL}/20130606_g1k_3202_samples_ped_population.txt", "2020-05-25", 97_483, "4e164b717433fc9bfc16e29b20e5b4659b4216185b3275322d421fe3d323c132"),
    "repeats": File(f"{UCSC}/simpleRepeat.txt.gz", "2022-10-19", 29_804_554, "cd8a0d52fcdd254333572e1fd05ce9dea6a5b20396df188d917baae1967c4d3b"),
    "refseq": File(f"{UCSC}/ncbiRefSeqCurated.txt.gz", "2025-08-13", 4_801_131, "67090326b606658bdabdfe5f8dcb97b7943ac802c7945399522be7174ec021ca"),
    "beagle": File("https://faculty.washington.edu/browning/beagle/beagle.27Feb25.75f.jar", "2025-02-27", 316_844, "7319f4af9638be05c18dcc1bfb8fb41a58a09293507ebf0d54617d0e40df5a70"),
    "map": File("https://bochet.gcc.biostat.washington.edu/beagle/genetic_maps/plink.GRCh38.map.zip", "2025-11-03", 47_469_980, "521549889b9ce0236142a4fb7db45d3f00035ec645e01465490d55f5b8ef26d6",
                "chr_in_chrom_field/plink.chrchr22.GRCh38.map"),
}
"""The phased 1000 Genomes panel of chromosome 22 with its index, its pedigree, UCSC's tables of tandem repeats and genes,
and for ``bench_sim.measurement`` Beagle with its genetic map of the chromosome."""


def sha256(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download(address: str, target: Path) -> None:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(address, timeout=60) as answer, open(target, "wb") as sink:
                shutil.copyfileobj(answer, sink, 1 << 20)
                promised = int(answer.headers["Content-Length"] or target.stat().st_size)
            if (got := target.stat().st_size) < promised:
                raise ConnectionError(f"the connection ended after {got:,} of {promised:,} bytes")
            return
        except OSError:
            if attempt == ATTEMPTS:
                raise


def fetched(file: File, folder: Path) -> Path:
    """The path in ``folder`` of the file, or of what is unpacked from it. It has its name there only when it is whole and the right one."""
    path = folder / file.address.rpartition("/")[2]
    if not path.exists():
        partial = path.with_name(path.name + ".partial")
        try:
            download(file.address, partial)
        except OSError as error:
            raise ValueError(f"{file.address} can't be fetched: {error}. If you get it another way, put it into {folder}; it is checked there too.") from error
        if (found := sha256(partial)) != file.sha256:
            raise ValueError(f"{file.address} is no longer the file of {file.version} that the results were made from: {partial} has "
                             f"{partial.stat().st_size:,} bytes and SHA-256 {found}, not {file.size:,} bytes and {file.sha256}.")
        partial.replace(path)
    elif (found := sha256(path)) != file.sha256:
        raise ValueError(f"{path} is not the file the results were made from (SHA-256 {found}, not {file.sha256}). Move it away and run this again.")
    if not file.member:
        return path
    with zipfile.ZipFile(path) as archive:
        return Path(archive.extract(file.member, folder))


def fetch(folder: Path, names: Iterable[str] = FILES) -> dict[str, Path]:
    """The path of each named file in ``folder``, fetched where it isn't there."""
    folder.mkdir(parents=True, exist_ok=True)
    paths, problems = {}, []
    for name in names:
        try:
            paths[name] = fetched(FILES[name], folder)
            print(f"{name}: {paths[name]}", flush=True)
        except ValueError as problem:
            problems.append(f"{name}: {problem}")
    if problems:
        raise SystemExit("\n".join(problems))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("names", nargs="*", metavar="NAME", help=f"some of {', '.join(FILES)}; all of them if none is named")
    args = parser.parse_args()
    if unknown := set(args.names) - set(FILES):
        parser.error(f"no file is called {', '.join(sorted(unknown))}")
    fetch(args.folder, args.names or FILES)


if __name__ == "__main__":
    main()
