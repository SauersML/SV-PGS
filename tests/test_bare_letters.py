"""Which of two letters is the variant: right wherever it is said, said wherever the file has a rule, and left open where it has none that settles it."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.bare_letters import chance_turned

RECORDS = 400
WRONG = 0.01


def _file(rng: np.random.Generator, how: str, own: np.ndarray, people: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The letters of a file, REF before ALT, how common its ALT alleles are, and which of its records count the allele that the model doesn't. Its people come from another group."""
    common = rng.beta(own * 200, (1 - own) * 200)
    variant = rng.binomial(2 * people, common) / (2 * people)
    if how == "one letter is the variant":
        turned = rng.random(own.size) < 0.5
        letters = np.where(turned, "BA", "AB")
    elif how == "the variant is ALT":
        turned = np.zeros(own.size, dtype=bool)
        letters = np.array(["".join(rng.permutation(list("ACGT"))[:2]) for _record in own])
    else:  # the rarer one comes first, which is ALT in a store, and is called 1
        turned, letters = common > 0.5, np.full(own.size, "21")
    return letters, np.where(turned, 1 - variant, variant), turned


@pytest.mark.parametrize("people", [1, 200])
@pytest.mark.parametrize("how", ["one letter is the variant", "the variant is ALT"])
def test_a_file_with_a_rule_tells_its_records(how: str, people: int) -> None:
    """All whose alleles are equally common, and nearly all others: one stays open that is much more common than it should be."""
    rng = np.random.default_rng(1)
    own = rng.uniform(0.02, 0.98, RECORDS)
    own[:20] = 0.5
    letters, theirs, turned = _file(rng, how, own, people)
    chance = chance_turned(letters, theirs, own, theirs, people)
    said = np.minimum(chance, 1 - chance) <= WRONG
    assert said[:20].all() and said.mean() > 0.95
    np.testing.assert_array_equal((chance > 0.5)[said], turned[said])


@pytest.mark.parametrize("people", [1, 200])
@pytest.mark.parametrize("most", [0.5, 0.98])
def test_where_the_rarer_allele_comes_first_one_that_half_of_them_have_stays_open(most: float, people: int) -> None:
    """Also where all variants are rare, so that each of them comes first and has the same number."""
    rng = np.random.default_rng(2)
    own = rng.uniform(0.02, most, RECORDS)
    own[:20] = 0.5
    letters, theirs, turned = _file(rng, "the rarer allele comes first", own, people)
    chance = chance_turned(letters, theirs, own, theirs, people)
    said = np.minimum(chance, 1 - chance) <= WRONG
    assert not said[:20].any() and np.count_nonzero((chance > 0.5)[said] != turned[said]) <= 2 * WRONG * RECORDS
    if people > 1:
        assert said[np.abs(own - 0.5) > 0.25].all()


def test_one_record_is_told_by_how_common_it_is() -> None:
    for own, theirs, told in ((0.1, 0.12, "as it is"), (0.1, 0.88, "turned"), (0.5, 0.45, "open")):
        (chance,) = chance_turned(np.array(["AB"]), np.array([theirs]), np.array([own]), np.array([theirs]), 500)
        assert told == ("as it is" if chance <= WRONG else "turned" if chance >= 1 - WRONG else "open"), (own, theirs, chance)
