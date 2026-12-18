"""How far each part of a fit is above what the hardware allows: ``results/limits/limits.tsv`` and the tables of its page.

    python -m benchmarks.summarize limits

``parts.tsv`` has what a part moves and calculates at each call and how long it took, ``machines.tsv`` what a machine moves and calculates in a second.
A part's limit is the longer of the two times that follow, as if both could go on at once."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

from benchmarks.summarize import Row, filled, read_table, table_text

PARTS = ("records", "trait", "machine", "part", "chains", "calls", "read_gb", "written_gb", "through", "instructions", "seconds", "planned_calls", "planned_seconds", "commit", "processor", "next")
MACHINES = ("machine", "disk", "memory", "cache", "instructions", "what")
LIMITS = (*PARTS[:10], "limited_by", "limit", "seconds", "ratio", "limit_in_fit", "seconds_in_fit", "planned_in_fit", "commit", "processor", "next")
SHOWN = ("Part", "Chains", "GB read", "GB written", "Vector instructions, billions", "Limited by", "Limit, s", "Measured, s", "Ratio", "Times in a fit", "Seconds in a fit", "Next step")
PLANNED = "As planned, s (calculated)"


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
            "planned_in_fit": f"{float(row['planned_calls']) * float(row['planned_seconds']):.4g}" if row["planned_calls"] else "" if seconds is None else f"{seconds * calls:.4g}",
        }


def page_table(rows: Sequence[Row]) -> str:
    planned = any(row["planned_calls"] for row in rows)
    shown = (*SHOWN[:-1], *[PLANNED] * planned, SHOWN[-1])
    lines = [f"| {' | '.join(shown)} |", "|---" * len(shown) + "|"]
    for row in rows:
        cells = (row["part"], row["chains"], *(number(float(row[name])) for name in ("read_gb", "written_gb", "instructions")), row["limited_by"], number(float(row["limit"])),
                 row["seconds"], row["ratio"], row["calls"], row["seconds_in_fit"] and number(float(row["seconds_in_fit"])),
                 *[number(float(row["planned_in_fit"] or 0))] * planned, row["next"])
        lines.append(f"| {' | '.join(cells)} |")
    if rows[0]["trait"] == "measured" and all(row["seconds"] and row["calls"] for row in rows):
        limit, seconds, then = (sum(float(row[name]) for row in rows) for name in ("limit_in_fit", "seconds_in_fit", "planned_in_fit"))
        lines.append(f"| **Together, in a fit** | | | | | | **{number(limit)}** | | **{number(seconds / limit)}** | | **{number(seconds)}** |{f' **{number(then)}** |' * planned} |")
    return "\n".join(lines) + "\n"


def tables(folder: Path) -> dict[str, str]:
    rows, page = list(limited(folder)), (folder / "README.md").read_text(encoding="utf-8")
    groups: dict[str, list[Row]] = {}
    for row in rows:
        groups.setdefault(" ".join((row["trait"], row["records"], row["machine"])), []).append(row)
    for mark, own in groups.items():
        page = filled(page, mark, page_table(own))
    return {"limits.tsv": table_text(LIMITS, rows), "README.md": page}
