"""What a run's database queries cost, in dollars before any of them runs, and the limit that they stay under together.

BigQuery bills what a query reads. A dry run says how much that is at most, free of charge, and a query that would be billed more than the
maximum it carries is refused, uncharged (https://docs.cloud.google.com/bigquery/docs/best-practices-costs).

Over tables with row-level security a dry run says 0, and BigQuery hides what a query was billed as well. Its page on that names the errors
of exceeded limits, such as the maximum bytes billed, as something such tables still give away, so the maximum holds there too
(https://docs.cloud.google.com/bigquery/docs/best-practices-row-level-security)."""

from __future__ import annotations

import logging
import math
import os
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

from all_of_us.trait_definitions import DISEASE_DEFINITIONS, DiseaseDefinition, MeasurementDefinition
from all_of_us.trait_queries import codes_query, queries_of, query_config

if TYPE_CHECKING:
    from google.cloud import bigquery

LOGGER = logging.getLogger(__name__)
TIB = 1 << 40
"""The bytes in a tebibyte, 1024^4, the unit that BigQuery's price is for."""
USD_PER_TIB = 6.25
"""The list price of what a query reads (https://cloud.google.com/bigquery/pricing, us-central1, 18 December 2026). The first TiB of a month
is free, which isn't counted here, since other queries may have used it."""
QUERY_CAP_USD = 10.0
"""The most that a run's queries may cost together, where the environment's QUERY_CAP_USD names no other amount. Chosen by hand, until it is
known what the queries of a biobank cost."""
SMALLEST_MAXIMUM = 10 << 20
"""Bytes: BigQuery bills no query less, and takes no lower maximum for one."""


def usd(size: float) -> float:
    return size / TIB * USD_PER_TIB


def query_cap_usd() -> float:
    """The most that a run's queries may cost together: the environment's QUERY_CAP_USD, or this module's."""
    cap = float(os.environ.get("QUERY_CAP_USD") or QUERY_CAP_USD)
    if not 0 <= cap < math.inf:
        raise ValueError(f"QUERY_CAP_USD is {cap}: the most in dollars that the run's database queries may cost.")
    return cap


Sizes = Mapping[str, Sequence[int]]
"""The most bytes that each query of a disease or trait reads, by its name; 0 where BigQuery doesn't say."""


def sizes_of(client: bigquery.Client, definitions: Iterable[DiseaseDefinition | MeasurementDefinition]) -> Sizes:
    """How much the definitions' queries read, from dry runs, which run nothing and are free."""
    sizes: dict[str, list[int]] = {}
    for definition in definitions:
        own = isinstance(definition, DiseaseDefinition) and definition not in DISEASE_DEFINITIONS
        read = sizes[definition.canonical_name] = []
        for sql, parameters in ([codes_query(definition)] if own else []) + queries_of(definition):
            config = query_config(parameters)
            config.dry_run, config.use_query_cache = True, False
            read.append(client.query(sql, job_config=config).total_bytes_processed or 0)
    return sizes


def _unknown(sizes: Sizes) -> bool:
    return any(0 in read for read in sizes.values())


def cost_lines(sizes: Sizes) -> list[str]:
    """What each disease's and trait's queries cost, and all together."""
    lines = [
        f"BigQuery doesn't say what {name} reads; its queries stop at the limit" if 0 in read else f"{name}: at most ${usd(sum(read)):.2f}"
        for name, read in sizes.items()
    ]
    together = "no more than the limit" if _unknown(sizes) else f"at most ${usd(sum(map(sum, sizes.values()))):.2f}"
    return [*lines, f"together {together}; the limit is ${query_cap_usd():.2f} (QUERY_CAP_USD)"]


class LimitedClient:
    """A client whose queries are together billed no more than the run's cap.

    Each carries as its maximum what the finished ones have left of the cap. Where the size of one isn't known, its bill won't be either: then
    each carries an equal share of what is left, and counts as billed all of it where BigQuery doesn't say. Where all sizes are known, they
    are together no more than the cap, whether a bill is told or not."""

    def __init__(self, client: bigquery.Client, sizes: Sizes) -> None:
        """``sizes`` has every query to come. Stops where they are known to cost more than the cap, before any of them runs."""
        total, cap = usd(sum(map(sum, sizes.values()))), query_cap_usd()
        if total > cap:
            raise ValueError(
                f"the database queries of the run's diseases and traits can cost ${total:.2f}, more than the ${cap:.2f} they may, so none was run and nothing is charged. "
                f"Set QUERY_CAP_USD to {math.ceil(total)} to run them, or name fewer in the run config (all-of-us queries shows what each costs)."
            )
        self.client, self.cap, self.left, self.shared = client, cap, int(cap / USD_PER_TIB * TIB), _unknown(sizes)
        self.to_come = sum(map(len, sizes.values()))

    def query(self, sql: str, job_config: bigquery.QueryJobConfig) -> SimpleNamespace:
        """The query run to its end, and its rows as ``result`` of a client's job."""
        from google.api_core.exceptions import GoogleAPICallError

        most = self.left // max(self.to_come, 1) if self.shared else self.left
        self.to_come -= 1
        if most < SMALLEST_MAXIMUM:
            raise ValueError(self._refused(most, None))
        job_config.maximum_bytes_billed = most
        try:
            job = self.client.query(sql, job_config=job_config)
            rows = job.result()
        except GoogleAPICallError as error:
            if "limit for bytes billed" not in str(error):
                raise
            needed = re.search(r"(\d+) or higher required", str(error))
            raise ValueError(self._refused(most, int(needed[1]) if needed else None)) from error
        told = job.total_bytes_billed or 0
        self.left -= told or (most if self.shared and not job.cache_hit else 0)
        LOGGER.info("a database query was billed %s; at least $%.2f of the run's limit are left", f"${usd(told):.4f}" if told or job.cache_hit else "an amount that BigQuery hides", usd(self.left))
        return SimpleNamespace(result=lambda: rows)

    def _refused(self, most: int, needed: int | None) -> str:
        """Why a query that may be billed ``most`` bytes wasn't run, and a cap that is enough for it: from the bytes ``needed`` where BigQuery
        names them, else twice the cap. A share grows at least as fast as the cap does."""
        cap = self.cap
        enough = 2 * cap if needed is None else cap * needed / most if self.shared else cap + usd(needed - most)
        return (
            f"a database query needs {'more than' if needed is None else f'${usd(needed):.2f}, more than'} the ${usd(most):.2f} it may cost of the run's ${cap:.2f}, so it wasn't run and isn't charged. "
            f"Set QUERY_CAP_USD to {max(1, math.ceil(enough))}{' and try again' if needed is None else ''}; the tables that are finished are kept."
        )
