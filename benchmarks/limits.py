"""How far each part of a fit is above what the hardware allows: ``results/limits/limits.tsv`` and the tables of its page.

    python -m benchmarks.summarize limits

``parts.tsv`` has what a part moves and calculates at each call and how long it took, ``machines.tsv`` what a machine moves and calculates in a second.
A part's limit is the longer of the two times that follow, as if both could go on at once. ``whole_fits.tsv`` has the parts of whole fits, each with the speeds of the machine that it ran on."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

from benchmarks.summarize import Row, filled, read_table, table_text

PARTS = ("records", "trait", "machine", "part", "chains", "calls", "read_gb", "written_gb", "through", "instructions", "seconds", "commit", "processor", "next")
MACHINES = ("machine", "disk", "memory", "cache", "instructions", "what")
LIMITS = (*PARTS[:10], "limited_by", "limit", "seconds", "ratio", "limit_in_fit", "seconds_in_fit", "commit", "processor", "next")
SHOWN = ("Part", "Chains", "GB read", "GB written", "Vector instructions, billions", "Limited by", "Limit, s", "Measured, s", "Ratio", "Times in a fit", "Seconds in a fit", "Next step")
FITS = ("records", "trait", "fit", "commit", "processor", "load", "memory", "cache", "instructions_a_second", "part", "calls", "seconds", "busy", "gb", "through", "instructions")
DISK = 1.9
"""GB a second from the network disk that the fits' genotypes lie on, as measured (``machines.tsv``)."""


def number(value: float) -> str:
    """Two digits, or whole seconds."""
    return f"{value:.0f}" if value >= 10 else f"{value:.2g}"


def limited(folder: Path) -> Iterator[Row]:
    speeds = {row["machine"]: row for row in read_table(folder / "machines.tsv", MACHINES)}
    for row in read_table(folder / "parts.tsv", PARTS):
        speed, calls = speeds[row["machine"]], float(row["calls"] or 1)
        moving = (float(row["read_gb"]) + float(row["written_gb"])) / float(speed[row["through"]])
        calculating = float(row["instructions"]) / float(speed["instructions"])
        limit, seconds = max(moving, calculating), float(row["seconds"]) if row["seconds"] else None
        yield row | {
            "limited_by": f"bytes, {row['through']}" if moving >= calculating else "instructions", "limit": f"{limit:.3g}", "limit_in_fit": f"{limit * calls:.3g}",
            "ratio": "" if seconds is None else number(seconds / limit), "seconds_in_fit": "" if seconds is None else f"{seconds * calls:.4g}",
        }


def page_table(rows: Sequence[Row]) -> str:
    lines = [f"| {' | '.join(SHOWN)} |", "|---" * len(SHOWN) + "|"]
    for row in rows:
        cells = (row["part"], row["chains"], *(number(float(row[name])) for name in ("read_gb", "written_gb", "instructions")), row["limited_by"], number(float(row["limit"])),
                 row["seconds"], row["ratio"], row["calls"], row["seconds_in_fit"] and number(float(row["seconds_in_fit"])), row["next"])
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def limit_of(row: Row) -> float:
    """The limit of a part of a whole fit in seconds, 0 where nothing was counted: a part that one thread does between the loops has none."""
    if not row["gb"]:
        return 0.0
    return max(float(row["gb"]) / (DISK if row["through"] == "disk" else float(row[row["through"]])), float(row["instructions"]) / float(row["instructions_a_second"]))


def fit_table(rows: Sequence[Row]) -> str:
    """The parts of whole fits of one size, a column of seconds for each; then for the last fit how busy the processors were and how far each part is above its limit, where that was measured."""
    fits = list(dict.fromkeys(row["fit"] for row in rows))
    seconds, last = {(row["fit"], row["part"]): float(row["seconds"]) for row in rows}, [row for row in rows if row["fit"] == fits[-1]]
    limits, metered = [limit_of(row) for row in last], any(row["busy"] for row in last)
    titles = ["Part", *(f"{fit}, s" for fit in fits), *["Processors busy, of 16", "Limit, s", "Ratio"] * metered]
    lines = [f"| {' | '.join(titles)} |", "|---" * len(titles) + "|"]
    for row, limit in zip(last, limits):
        above = (row["busy"], number(limit), number(float(row["seconds"]) / limit)) if limit else (row["busy"], "", "")
        lines.append(f"| {' | '.join((row['part'], *(f'{seconds[fit, row["part"]]:.0f}' for fit in fits), *above[: 3 * metered]))} |")
    whole = [sum(spent for (own, _part), spent in seconds.items() if own == fit) for fit in fits]
    together = ("", f"**{number(sum(limits))}**", f"**{number(whole[-1] / sum(limits))}**") if metered else ()
    lines.append(f"| {' | '.join(('**Together**', *(f'**{spent:.0f}**' for spent in whole), *together))} |")
    return "\n".join(lines) + "\n"


def tables(folder: Path) -> dict[str, str]:
    rows, page = list(limited(folder)), (folder / "README.md").read_text(encoding="utf-8")
    groups: dict[str, list[Row]] = {}
    for row in rows:
        groups.setdefault(" ".join((row["trait"], row["records"], row["machine"])), []).append(row)
    for mark, own in groups.items():
        page = filled(page, mark, page_table(own))
    fits: dict[str, list[Row]] = {}
    for row in read_table(folder / "whole_fits.tsv", FITS):
        fits.setdefault(f"fits {row['trait']} {row['records']}", []).append(row)
    for mark, own in fits.items():
        page = filled(page, mark, fit_table(own))
    return {"limits.tsv": table_text(LIMITS, rows), "README.md": page}
