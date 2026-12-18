"""Which of two letters is the structural variant, where a file has letters such as A and B in place of its alleles.

A model knows how common the variant was among the people it was fitted on. In the other file it is as common as the one letter or as the other, give or take how far the two groups of
people lie apart. They can have different ancestry, so that isn't taken for granted: the files' SNVs show it, and these records themselves. It tells each record by itself, except where both
letters are about as common, or the groups so far apart or so small that either can be.

There the other records tell it, if the file has a rule. The place can have one: the variant is always ALT, always REF, or the rarer allele comes first, as PLINK 1 writes it. So can the
letters: one of them is always the variant, or one always comes first, whatever it stands for. Each pair of such rules, or none, says how likely all records of the file are together, and
counts by that. So a file whose variants are all rare, and all come first, doesn't settle one that half of the people's chromosomes have: the rarer allele may come first there."""
from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln, logsumexp, ndtr

from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray

_EXCEPTION = 0.001
"""How often a record goes against the rule of its file, by an error somewhere. One that does weighs as much as ten that keep it, for each of those halves the chance that there is no rule."""
_FARTHEST = 0.999
"""How far two groups of people lie apart where nothing shows it, as the share of a frequency's variance that is between them: nearly every variant is then had by all of a group or by nobody. At 1
the likelihood of a frequency has no value."""


def apart(own: F64Array, theirs: F64Array, people: int) -> float:
    """How far two groups of people lie apart (F_ST), from how common an allele of each record is among the ``own`` and among ``theirs``, who are so many ``people``; and by one standard error more,
    for few records show little. Without any record nobody knows, and they can be as far apart as groups are."""
    if not own.size:
        return _FARTHEST
    difference, by_chance = theirs - own, 1.0 / (2 * people)
    seen = (float(difference @ difference) / float(own @ (1.0 - own)) - by_chance) / (1.0 - by_chance)
    return min(max(seen, 0.0) + by_chance * math.sqrt(2.0 / own.size), _FARTHEST)


def chance_turned(letters: NDArray, first: F64Array, own: F64Array, theirs: F64Array, people: int, at_least: float) -> F64Array:
    """For each record the chance that the other file counts the allele that the model's doesn't. ``letters`` are REF and ALT of the file that has letters, and ``first`` how common its ALT is, which
    PLINK calls the first allele; ``own`` is how common the ALT allele is among the people of the fit, between 0 and 1, and ``theirs`` in the other file, which has so many ``people``. The groups are ``at_least``
    so far ``apart``, by the records whose alleles are known. How common the rarer allele of these ones is, whichever it is, can show more, but a change from 40% to 60% is none in it."""
    copies = 2 * people
    far = max(at_least, apart(np.minimum(own, 1.0 - own), np.minimum(theirs, 1.0 - theirs), people))
    held = (1.0 - far) / far
    alt, ref, has, lacks = own * held, (1.0 - own) * held, theirs * copies, (1.0 - theirs) * copies
    # The logarithms of beta-binomial chances, without what both ways have in common: [as it is or turned round, record].
    seen = np.stack([gammaln(has + alt) + gammaln(lacks + ref), gammaln(has + ref) + gammaln(lacks + alt)])

    def kept(rule: NDArray) -> F64Array:
        return np.where(rule, math.log1p(-_EXCEPTION), math.log(_EXCEPTION))

    later: BoolArray = np.array([pair[1] > pair[0] for pair in letters.tolist()])
    variant_is_alt = np.array([True, False])[:, None]
    open_ = np.full(seen.shape, math.log(0.5))
    either = np.broadcast_to
    # Which allele is the rarer one was seen in other people than these, so near one half both can come first. Half an allele of each is added, for a single person has only one of most.
    near = (first * copies + 0.5) / (copies + 1.0)
    rarer = ndtr((0.5 - near) / np.sqrt(near * (1.0 - near) * (far + 1.0 / copies)))
    rarer_first = np.log(_EXCEPTION + (1.0 - 2.0 * _EXCEPTION) * rarer)
    places = np.stack([either(kept(variant_is_alt), seen.shape), either(kept(~variant_is_alt), seen.shape), either(rarer_first, seen.shape), open_])
    names = np.stack([kept(variant_is_alt == later), kept(variant_is_alt != later), either(kept(later), seen.shape), either(kept(~later), seen.shape), open_])
    both = seen + places[:, None] + names[None]  # [rule of the place, rule of the letters, as it is or turned round, record]
    whole = np.logaddexp(both[:, :, 0], both[:, :, 1])

    # Letters have a rule for each pair of them, and all pairs share the place's.
    pairs, pair = np.unique(["".join(sorted(two)) for two in letters.tolist()], return_inverse=True)
    pair_of: I64Array = pair.reshape(-1)
    by_pair = np.stack([whole[:, :, pair_of == number].sum(axis=2) for number in range(pairs.size)], axis=2)
    by_letters = logsumexp(by_pair, axis=1)
    by_place = by_letters.sum(axis=1)
    rules = (by_place - logsumexp(by_place))[:, None, None] + by_pair - by_letters[:, None]
    return np.exp(rules[:, :, pair_of] + both[:, :, 1] - whole).sum(axis=(0, 1))
