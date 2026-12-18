"""``summary.tsv`` of benchmarks/results/shared_class, from its ``traits.tsv``; `python -m benchmarks.summarize` calls it.

A row is a mean over traits of what a way to learn the class brings in r2, less what another one does. Traits that learn together aren't
independent, so the errors are over blocks of ``BLOCK`` traits, the unit of the comparison that decides. Groups of 60 hold four blocks:
their errors are a little too small.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from statistics import fmean

from benchmarks.summarize import mean_error, pooled_ratio, read_table, table_text

TRAITS, BLOCK = 60, 15
GROUPS = {"of_1": 1, "of_5": 5, "of_15": 15, "of_60": 60}
WAYS = ("best", "given", "together", "own")
METHODS = (*WAYS, *GROUPS)
COLUMNS = ("world", "size", "heritability", "cohort", "trait", "kind", "with_effect", "class_part", *METHODS, *(f"{name}_far_less_near" for name in METHODS),
           *(f"{name}_{part}" for name in GROUPS for part in ("odds", "size")))
PAIRS = (*((name, "together") for name in METHODS if name != "together"), *((name, "of_1") for name in GROUPS if name != "of_1"), ("best", "given"))
SUMMARY = ("world", "size", "heritability", "kind", "what", "traits", "blocks", "mean", "se", "of_the_gain", "of_the_gain_se", "far_less_near")
"""``of_the_gain`` is the difference over that of ``given`` and ``together``, where the class differs. ``far_less_near`` is how much more
the first way's second chain has than its first, which begins with the class like the other records."""


def rows(folder: Path) -> Iterator[dict[str, object]]:
    settings: dict[tuple[str, ...], dict[tuple[str, int], list[dict[str, str]]]] = {}
    for trait in read_table(folder / "traits.tsv", COLUMNS):
        block = trait["cohort"], int(trait["trait"]) // BLOCK
        for kind in {trait["kind"], "all"} if trait["world"] == "half" else {trait["kind"]}:
            settings.setdefault((trait["world"], trait["size"], trait["heritability"], kind), {}).setdefault(block, []).append(trait)
    for setting, blocks in sorted(settings.items()):
        def means(first: str, second: str) -> list[float]:
            return [fmean(float(trait[first]) - float(trait[second]) for trait in block) for block in blocks.values()]

        for first, second in PAIRS:
            gained, line = means(first, second), dict(zip(SUMMARY, setting))
            line |= {"what": f"{first} - {second}", "traits": sum(map(len, blocks.values())), "blocks": len(blocks), "far_less_near": fmean(float(trait[f"{first}_far_less_near"]) for block in blocks.values() for trait in block)}
            line["mean"], line["se"] = mean_error(gained)
            if second == "together" and setting[3] != "alike":
                line["of_the_gain"], line["of_the_gain_se"] = pooled_ratio(gained, means("given", "together"))
            yield line


def tables(folder: Path) -> dict[str, str]:
    return {"summary.tsv": table_text(SUMMARY, rows(folder))}
