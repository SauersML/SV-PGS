"""A measurement that ends as a failure on purpose, so that its result is printed."""
import pytest

from tests.solve_paths import measure


def test_paths() -> None:
    pytest.fail("\n".join(measure((19, 20, 21))), pytrace=False)
