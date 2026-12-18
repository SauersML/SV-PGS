"""What a fit gains from SVs in measured traits of 8,000 people: with the learned law, with the published spread of the SVs' strength in it, without SVs, and with another seed.

    python -m benchmarks.weak_svs FOLDER/panel PLACES HALF STUDY ...

The studies are those of ``sv_grid``, which makes PLACES. HALF, 0 or 1, is the half of the processors that it takes. ``results/sv_losses/weak_svs.tsv`` has the lines ``ROW``, one column for each fit, and the sizes from ``STUDY``.
"""
import dataclasses, json, os, sys, time, traceback
half = sorted(os.sched_getaffinity(0))[int(sys.argv[3])::2]
os.sched_setaffinity(0, half)
os.environ["SLURM_CPUS_PER_TASK"] = os.environ["NUMBA_NUM_THREADS"] = str(len(half))
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from benchmarks import drivers, sv_grid
from benchmarks.panel_people import Panel
from sv_pgs import effect_law

panel, places, numbers = Path(sys.argv[1]), pd.read_csv(sys.argv[2], sep="\t"), [int(value) for value in sys.argv[4:]]
WANTED = [(0.0, 0), (0.05, 1), (0.1, 1), (0.1, 3)]
begin = effect_law.Update.__init__


def published(self, name, level, columns, stretches, rounds, seed, acting=effect_law.ACTING, known=None):
    known = np.full((2, 4 + 2 * columns), np.nan)
    known[:, 5], known[:, 5 + columns] = (0.0, 1.0), (0.0, effect_law.STRUCTURAL_SPREAD)
    begin(self, name, level, columns, stretches, rounds, seed, acting, known)


for number in numbers:
    began = time.perf_counter()
    studies, structural = sv_grid.simulate(Panel(panel), places, number)
    kept = [place for place, trait in enumerate(sv_grid.traits()) if (trait.share, trait.times) in WANTED and trait.acting <= structural.sum()]
    chosen, first = [studies[place] for place in kept], studies[0]
    together = dataclasses.replace(first, traits=np.column_stack([study.traits for study in chosen]), genetic=np.column_stack([study.genetic for study in chosen]), effects=np.concatenate([study.effects for study in chosen]), likely={})
    print("STUDY", number, *sv_grid.CELLS[number // sv_grid.SETS], structural.size, int(structural.sum()), f"{time.perf_counter() - began:.0f} s", sep="\t", flush=True)
    for arm in ("learned", "published spread", "without SVs", "learned, another seed"):
        began = time.perf_counter()
        try:
            with drivers.at_most(1500), (patch.object(effect_law.Update, "__init__", published) if arm == "published spread" else patch.object(drivers, "SEED", drivers.SEED + 1) if arm == "learned, another seed" else nullcontext()):
                rows = drivers.package(together, arm == "without SVs")
        except (Exception, drivers.Stopped) as error:
            print("FAILED", number, arm, f"{type(error).__name__}: {error}"[:200], traceback.format_exc().splitlines()[-3][:200], sep="\t", flush=True)
            continue
        for place, row in zip(kept, rows):
            trait = sv_grid.traits()[place]
            print("ROW", number, place, trait.share, trait.times, trait.acting, arm, round(row["r2"], 5), round(row["slope"], 3), row["settled"], f"{time.perf_counter() - began:.0f}", json.dumps(row["law"], default=str)[:600], sep="\t", flush=True)
