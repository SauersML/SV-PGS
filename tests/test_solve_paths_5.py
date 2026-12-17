"""A measurement that ends as a failure on purpose, so that its result is printed."""
import pytest

from tests.solve_paths import measure


def test_paths() -> None:
    pytest.fail("\n".join(measure((13, 14, 15))), pytrace=False)
