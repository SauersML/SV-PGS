"""The donors' haplotypes of several chromosomes of the public 1000 Genomes panel, SVs included, as bits, for ``panel_cohort``.

    python -m benchmarks.panel_parts OUT WORK CHROMOSOME...

OUT gets one file a chromosome; WORK holds the downloads. A chromosome that OUT has already is left alone.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from benchmarks.fetch import PHASED, fetch, sha256
from benchmarks.prior_study import cohort

WORKERS = 15


def main() -> None:
    out, work, chromosomes = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    tables, begun = fetch(work / "public", ["ped", "repeats", "refseq"]), time.time()

    def bring(name: str) -> tuple[Path, subprocess.Popen]:
        address = PHASED.replace("chr22", name)
        target = work / Path(address).name
        return target, subprocess.Popen(["curl", "-fsS", "--retry", "3", "-o", str(target), address, "-o", f"{target}.tbi", address + ".tbi"])

    wanted = [name for name in chromosomes if not (out / f"{name}.npz").exists()]
    if wanted:
        coming = {name: bring(name) for name in wanted}
        for name in wanted:
            path, transfer = coming[name]
            if transfer.wait():
                raise SystemExit(f"{name} was not fetched: curl ended with {transfer.returncode}")
            digest = sha256(path)
            print("FETCHED", json.dumps({"chromosome": name, "gb": round(path.stat().st_size / 1e9, 3), "sha256": digest, "seconds": round(time.time() - begun)}), flush=True)
            started = time.time()
            cohort.CHROMOSOME = name
            records, donors, founders = cohort.donor_records({**tables, "vcf": path}, None, WORKERS)
            haplotypes = records.pop("haplotypes")
            ancestry = np.repeat([cohort.SUPERPOPS.index(founders[donor]) for donor in donors], 2)
            if not np.all(np.diff(records["pos"]) >= 0) or not np.all(np.diff(records["cm"]) >= 0) or not np.isfinite(records["cm"]).all():
                raise SystemExit(f"{name}: positions or map positions are out of order")
            partial = out / f"{name}.partial.npz"
            np.savez(partial, haplotypes=np.packbits(haplotypes, axis=1), ancestry=ancestry, donors=np.array(donors), sha256=np.array(digest), founders=np.array([list(founders.values()).count(place) for place in cohort.SUPERPOPS]), **records)
            partial.replace(out / f"{name}.npz")
            classes = np.bincount(records["cls"], minlength=4).tolist()
            print("PART", json.dumps({"chromosome": name, "records": int(haplotypes.shape[0]), "haplotypes": int(haplotypes.shape[1]), "SNV, indel, repeat, SV": classes,
                                      "sv_types": dict(zip(*[values.tolist() for values in np.unique(records["svtype"][records["cls"] == 3], return_counts=True)])),
                                      "megabases": round(float(np.ptp(records["pos"])) / 1e6, 1), "centimorgans": round(float(np.ptp(records["cm"])), 1),
                                      "common": int((np.abs(haplotypes.mean(axis=1) - 0.5) <= 0.49).sum()), "seconds": round(time.time() - started)}), flush=True)


if __name__ == "__main__":
    main()
