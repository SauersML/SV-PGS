"""A measurement that ends as a failure on purpose, so that its result is printed."""
import pytest

from tests.returned_states import measure


def test_returned(tmp_path) -> None:
    pytest.fail("\n".join(measure(tmp_path, (1, 5, 9, 13))), pytrace=False)
