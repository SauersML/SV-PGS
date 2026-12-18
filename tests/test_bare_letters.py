"""Which of two letters is the variant: right wherever it is said, said wherever the file has a rule, and left open where nothing settles it."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.bare_letters import apart, chance_turned

RECORDS = 400
WRONG = 0.01
LETTER, PLACE, RARER, NONE = "one letter is the variant", "the variant is ALT", "the rarer allele comes first", "no rule"


def seen_of(rng: np.random.Generator, how: str, own: np.ndarray, people: int, far: float) -> tuple[np.ndarray, np.ndarray]:
    """The chance that each record of a file is turned round, and whether it is. Its people are ``far`` from those of the fit, by F_ST, which its 5,000 SNVs show."""
    held = (1 - far) / far
    snvs = rng.uniform(0.02, 0.98, 5_000)
    known = apart(snvs, rng.binomial(2 * people, rng.beta(snvs * held, (1 - snvs) * held)) / (2 * people), people)
    common = rng.beta(own * held, (1 - own) * held)
    variant = rng.binomial(2 * people, common) / (2 * people)
    turned = {LETTER: rng.random(own.size) < 0.5, PLACE: np.zeros(own.size, dtype=bool), RARER: common > 0.5, NONE: rng.random(own.size) < 0.5}[how]
    letters = {
        LETTER: np.where(turned, "BA", "AB"), PLACE: np.array(["".join(rng.permutation(list("ACGT"))[:2]) for _record in own]),
        RARER: np.full(own.size, "21"),  # the first is ALT in a store, and is called 1
        NONE: np.where(rng.random(own.size) < 0.5, "BA", "AB"),
    }[how]
    theirs = np.where(turned, 1 - variant, variant)
    return chance_turned(letters, np.zeros(own.size, dtype=bool), own, theirs, people, known), turned


@pytest.mark.parametrize("far", [0.005, 0.15])
@pytest.mark.parametrize("people", [1, 20, 200])
@pytest.mark.parametrize("how", [LETTER, PLACE, RARER, NONE])
def test_a_letter_is_said_to_be_the_variant_only_where_it_is(how: str, people: int, far: float) -> None:
    """In people of the same ancestry and of another continent's, in one person and in many. The first 20 variants are on half of the chromosomes, so only a rule of the file can tell them."""
    rng = np.random.default_rng(1)
    own = rng.uniform(0.02, 0.98, RECORDS)
    own[:20] = 0.5
    chance, turned = seen_of(rng, how, own, people, far)
    said = np.minimum(chance, 1 - chance) <= WRONG
    assert np.count_nonzero((chance > 0.5)[said] != turned[said]) <= 2 * WRONG * RECORDS
    if how in (LETTER, PLACE):
        assert said[:20].all() and said.mean() > 0.9
    else:
        assert not said[:20].any()
    if far < 0.01 and people == 200:
        assert said[np.abs(own - 0.5) > 0.25].all()


@pytest.mark.parametrize("people", [1, 200])
def test_where_all_variants_are_rare_one_that_half_have_stays_open(people: int) -> None:
    """Each of them comes first and has the same number: because it is the variant, or because it is rarer."""
    rng = np.random.default_rng(2)
    own = rng.uniform(0.02, 0.3, RECORDS)
    own[:20] = 0.5
    chance, _turned = seen_of(rng, RARER, own, people, 0.005)
    assert (np.minimum(chance, 1 - chance)[:20] > WRONG).all() and (people == 1 or (chance[20:] < WRONG).all())


@pytest.mark.parametrize("own_letters", [False, True])
def test_the_letters_may_be_the_model_s(own_letters: bool) -> None:
    """The file with letters has the rarer allele first. So all of its variants that are rare tell nothing of one that half have, and one that is common among them has its other letter first."""
    rng = np.random.default_rng(5)
    common = np.append(rng.uniform(0.02, 0.3, RECORDS), [0.5, 0.9])
    turned = common > 0.5
    here, other = np.where(turned, 1 - common, common), common
    own, theirs = (here, other) if own_letters else (other, here)
    chance = chance_turned(np.full(own.size, "21"), np.full(own.size, own_letters), own, theirs, 500, 0.001)
    assert (chance[:RECORDS] < WRONG).all() and WRONG < chance[-2] < 1 - WRONG and chance[-1] > 1 - WRONG


def test_how_far_two_groups_lie_apart_is_seen_in_their_records() -> None:
    rng, own = np.random.default_rng(3), np.random.default_rng(4).uniform(0.02, 0.98, 20_000)
    for far in (0.002, 0.15):
        held = (1 - far) / far
        for people in (20, 200):
            theirs = rng.binomial(2 * people, rng.beta(own * held, (1 - own) * held)) / (2 * people)
            assert apart(own, theirs, people) == pytest.approx(far, rel=0.1, abs=0.001)
    assert apart(own[:0], own[:0], 20) > 0.99


def test_one_record_is_told_by_how_common_it_is() -> None:
    for own, theirs, far, told in ((0.1, 0.12, 0.001, "as it is"), (0.1, 0.88, 0.001, "turned"), (0.5, 0.45, 0.001, "open"), (0.4, 0.55, 0.15, "open")):
        (chance,) = chance_turned(np.array(["AB"]), np.array([False]), np.array([own]), np.array([theirs]), 500, far)
        assert told == ("as it is" if chance <= WRONG else "turned" if chance >= 1 - WRONG else "open"), (own, theirs, chance)
