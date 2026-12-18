"""The limit on what a run's database queries are billed together (all_of_us/query_cost.py), against a client that bills what it is told."""
from types import SimpleNamespace

from google.api_core.exceptions import InternalServerError
from google.cloud import bigquery
import pytest

from all_of_us.query_cost import SMALLEST_MAXIMUM, TIB, LimitedClient, cost_lines, sizes_of
from all_of_us.trait_definitions import disease_named


class _Billing:
    """Bills each query the next of ``bills``, or refuses it as BigQuery does. With ``hidden`` it says neither sizes nor bills."""

    def __init__(self, *bills: int, hidden: bool = False, cached: bool = False, required: bool = True) -> None:
        self.bills, self.hidden, self.cached, self.required = list(bills), hidden, cached, required
        self.maxima: list[int] = []
        self.billed = 0

    def query(self, sql: str, job_config: bigquery.QueryJobConfig) -> SimpleNamespace:
        if job_config.dry_run:
            return SimpleNamespace(total_bytes_processed=0 if self.hidden else self.bills[0])
        self.maxima.append(job_config.maximum_bytes_billed)
        bill = self.bills.pop(0)

        def result() -> list:
            if bill > job_config.maximum_bytes_billed:
                raise InternalServerError(f"Query exceeded limit for bytes billed: {job_config.maximum_bytes_billed}." + f" {bill} or higher required." * self.required)
            self.billed += bill
            return [sql]

        return SimpleNamespace(result=result, total_bytes_billed=None if self.hidden else bill, cache_hit=self.cached)


def _asked(client: LimitedClient, times: int) -> list:
    return [client.query(f"query {number}", bigquery.QueryJobConfig()).result() for number in range(times)]


@pytest.fixture(autouse=True)
def _one_tebibyte(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUERY_CAP_USD", "6.25")


def test_a_query_carries_only_what_the_finished_ones_have_left() -> None:
    nearly = TIB - SMALLEST_MAXIMUM
    client = _Billing(nearly, SMALLEST_MAXIMUM)
    limited = LimitedClient(client, {"one": [nearly], "other": [SMALLEST_MAXIMUM]})
    assert _asked(limited, 2) == [["query 0"], ["query 1"]] and client.maxima == [TIB, SMALLEST_MAXIMUM] and limited.left == 0
    # What is left is less than BigQuery bills for any query: a third isn't sent.
    with pytest.raises(ValueError, match="needs more than the .* isn't charged. Set QUERY_CAP_USD to 13 and try again"):
        _asked(limited, 1)
    assert client.maxima == [TIB, SMALLEST_MAXIMUM]


def test_without_an_estimate_the_queries_run_and_stay_under_the_limit_together() -> None:
    """Neither a size nor a bill is told: each query has a share of its own, so what is billed unseen can't add up to more."""
    half = TIB // 2
    client = _Billing(half - 1, half, hidden=True)
    sizes = {"hypertension": [0], "gout": [0]}
    assert cost_lines(sizes)[0] == "BigQuery doesn't say what hypertension reads; its queries stop at the limit"
    _asked(LimitedClient(client, sizes), 2)
    assert client.maxima == [half, half] and client.billed <= TIB
    # One that needs more than its share is refused, uncharged, and the next keeps its own.
    client = _Billing(half + (10 << 20), half, hidden=True)
    limited = LimitedClient(client, sizes)
    with pytest.raises(ValueError, match=r"needs \$3.13, more than the \$3.12 it may cost of the run's \$6.25, so it wasn't run.* Set QUERY_CAP_USD to 7;"):
        _asked(limited, 1)
    _asked(limited, 1)
    assert client.billed == half


@pytest.mark.parametrize("hidden", [False, True])
def test_the_cap_that_a_refusal_names_is_enough(hidden: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    bills = [TIB // 8, 3 * TIB, TIB // 8]
    sizes = {"one": [0 if hidden else 1] * len(bills)}
    with pytest.raises(ValueError, match=r"needs \$18.75, more than") as refused:
        _asked(LimitedClient(_Billing(*bills, hidden=hidden), sizes), len(bills))
    monkeypatch.setenv("QUERY_CAP_USD", str(refused.value).split("Set QUERY_CAP_USD to ")[1].split(";")[0])
    client = _Billing(*bills, hidden=hidden)
    _asked(LimitedClient(client, sizes), 2)
    assert client.billed == sum(bills[:2])
    # Where BigQuery doesn't name the bytes, twice the cap is what to try.
    monkeypatch.setenv("QUERY_CAP_USD", "6.25")
    with pytest.raises(ValueError, match="Set QUERY_CAP_USD to 13 and try again"):
        _asked(LimitedClient(_Billing(*bills, hidden=hidden, required=False), sizes), len(bills))


def test_a_bill_that_is_told_leaves_the_others_more_than_their_share() -> None:
    client = _Billing(TIB // 4, TIB // 2)
    _asked(LimitedClient(client, {"one": [0], "other": [TIB // 2]}), 2)
    assert client.maxima == [TIB // 2, TIB - TIB // 4]


def test_an_answer_from_the_cache_costs_nothing_and_known_sizes_need_no_bill() -> None:
    for client, sizes in ((_Billing(0, 0, hidden=True, cached=True), {"one": [0, 0]}), (_Billing(TIB // 2, TIB // 2, hidden=True), {"one": [TIB // 2, TIB // 2]})):
        limited = LimitedClient(client, sizes)
        _asked(limited, 2)
        assert limited.left == TIB and client.billed <= TIB


def test_the_sizes_come_from_dry_runs_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WORKSPACE_CDR", "project.dataset")
    client = _Billing(TIB)
    assert sizes_of(client, [disease_named("atrial_fibrillation")]) == {"atrial_fibrillation": [TIB]} and not client.maxima
    with pytest.raises(ValueError, match="can cost \\$12.50, more than the \\$6.25"):
        LimitedClient(client, {"one": [TIB], "other": [TIB]})
