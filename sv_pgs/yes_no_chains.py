"""Samples from the posterior of yes/no traits' effects: the chains of ``piece_chains``, but for the likelihood.

A record's effect on a yes/no trait is drawn from the likelihood that it has by itself (``yes_no_terms``), at a noise of 1. What it is written about moves with the chains (``write_about``)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sv_pgs.host_kernels import in_turns, launch
from sv_pgs.memory_broker import HOST, current_broker
from sv_pgs.piece_chains import Gather, PieceChains, _Common, _Lies, _OneSet, _Ready, chains_bytes
from sv_pgs.piece_sweeps import _Genotypes
from sv_pgs.yes_no_terms import Asked, Reference, terms_of_many
from sv_pgs.yes_no_visits import OWN_TERMS, draw, own_numbers, shared_by_chains


def yes_no_bytes(chains: int, members: int, samples: int, nodes: int, numbers: int = 0) -> int:
    """``chains_bytes`` of ``chains`` of one yes/no trait, which a processor draws eight at a time."""
    return chains_bytes(chains, members, samples, nodes, numbers, np.dtype(np.float32).itemsize * own_numbers(nodes, numbers))


class _YesNoSet(_OneSet):
    """The chains of yes/no traits' ``fits`` as one set for a read."""

    def _drawn(self, fits: Sequence[Any], common: _Common, number: int, here: slice, genotypes: _Genotypes, ready: _Ready, products: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Each trait being fitted has its own chains. Gather across fits as well as
        # across the starts of each fit so each power reads the genotypes once.
        waiting = [(fit, trait) for fit in fits for trait in fit._waiting(here)]
        if waiting:
            members = fits[0]._pieces.members[here]
            many = terms_of_many(genotypes.codes, [fit._ask(trait)[0] for fit, trait in waiting])
            for (fit, trait), terms in zip(waiting, many, strict=True):
                fit._tell(trait, here, terms.of(genotypes.record, fit._sign[members]))
        return super()._drawn(fits, common, number, here, genotypes, ready, products)

    def _draw(
        self, fits: Sequence[Any], common: _Common, members: np.ndarray, record: np.ndarray, lies: _Lies, ready: _Ready, squares: np.ndarray, products: np.ndarray, steps: np.ndarray, found: np.ndarray,
        _rows: np.ndarray, _pairs: np.ndarray,
    ) -> None:
        terms, (signs, laws, effect, keys) = np.stack([own[:, members] for fit in fits for own in fit._own.values()]), ready
        for tasks, likelihoods in shared_by_chains(terms, squares, laws, common.owner, common.sizes, products, record, signs, effect):
            with in_turns(len(tasks)):
                launch(
                    draw, tasks, products, record, signs, lies.tables, common.among, lies.loads, common.lanes, lies.left, lies.linked, lies.ends, lies.partners, laws, likelihoods, common.owner, common.covered,
                    common.sizes, squares, fits[0]._before, fits[0]._passes, keys, effect, steps, found,
                )
            del likelihoods


class YesNoChains(PieceChains):
    """``PieceChains`` of yes/no traits. They have no pairs, since most effects follow from one uniform number: both chains would go the same way."""

    yes_no = True
    _bytes = staticmethod(yes_no_bytes)
    _set_of = staticmethod(_YesNoSet)

    def __init__(self, *given: Any, paired: bool = False, **options: Any) -> None:
        if paired:
            raise ValueError("a yes/no trait's chains come without pairs")
        super().__init__(*given, **options)
        members, broker = self.effect.shape[1], current_broker()
        self._about = {trait: model.reference for trait, model in zip(self.laws, self.models)}
        self._told = {trait: np.zeros(members, dtype=bool) for trait in self._about}  # the members whose records have said what they have to about it, in the pieces' order
        self._asked = dict[int, tuple[Asked, list[int]]]()  # and who is told with it, while there are others
        if broker is not None:
            of_member = np.dtype(np.float32).itemsize * len(OWN_TERMS) + np.dtype(np.float64).itemsize + np.dtype(bool).itemsize
            broker.reserve(HOST, len(self._about) * members * of_member, "the likelihoods that a yes/no trait's records have by themselves").release_with(self)
        self._own = {trait: np.zeros((len(OWN_TERMS), members), dtype=np.float32) for trait in self._about}

    def predictors(self, trait: int) -> np.ndarray:
        """The log odds of everybody in each chain of a ``trait`` as it stands [chains, n], with the covariates' best part."""
        return self._about[trait].predictors(self._residuals[self._chains_of(trait)[1]])

    def write_about(self, trait: int, reference: Reference) -> None:
        """From now on the likelihood of a ``trait`` is written about ``reference``. Its chains keep their effects, and so their log odds but for the covariates' part. What its records say there
        comes with the next read that moves them. Sums from before belong to another likelihood (``restart``)."""
        place, chains = self._chains_of(trait)
        covariates = self._covariates[:, self.models[place].adjusted.columns]
        reference = reference.in_steps(covariates)
        self._residuals[chains] = reference.residuals(covariates, self.predictors(trait))
        self.models[place] = self.models[place]._replace(root=np.sqrt(reference.weights), factor=reference.factor)
        self._about[trait], self._told[trait][:] = reference, False
        self._asked.clear()

    def held(self) -> dict[str, Any]:
        """What the records say about a trait's ``Reference`` they say again where the chains go on."""
        return super().held() | {"about": {trait: tuple(reference) for trait, reference in self._about.items()}}

    def go_on(self, residuals: np.ndarray, reads: int, about: Mapping[int, tuple[np.ndarray, ...]] | None = None, **held: Any) -> None:
        for trait, reference in (about or {}).items():
            self.write_about(trait, Reference(*reference))
        super().go_on(residuals, reads, **held)

    def begin(self, noise: np.ndarray, pieces: Sequence[int] | None = None, gather: Gather | None = None) -> None:
        if np.any(np.asarray(noise) != 1.0):
            raise ValueError("a yes/no trait's noise is in its weights")
        super().begin(noise, pieces, gather)

    def _waiting(self, here: slice) -> list[int]:
        """Ask once for each distinct reference still needed by this piece."""
        waiting, covered = [], set()
        for trait, told in self._told.items():
            if trait not in covered and not told[here].all():
                waiting.append(trait)
                covered.update(self._ask(trait)[1])
        return waiting

    def _ask(self, trait: int) -> tuple[Asked, list[int]]:
        """What a ``trait`` asks of the genotypes about its reference, and the traits with the same one."""
        if trait not in self._asked:
            columns, reference = self.models[self._chains_of(trait)[0]].adjusted.columns, self._about[trait]
            alike = [
                own for own, other in self._about.items()
                if np.array_equal(self.models[self._chains_of(own)[0]].adjusted.columns, columns) and all(map(np.array_equal, other, reference))
            ]
            self._asked[trait] = Asked.about(reference, self._covariates[:, columns]), alike
        return self._asked[trait]

    def _tell(self, trait: int, here: slice, found: Any) -> None:
        """What the records of a piece say of a ``trait`` about its reference, and so of all that have the same one, as the starts of a law do."""
        members = self._pieces.members[here]
        alike = self._asked[trait][1]
        for own in alike:
            self._squares[self._chains_of(own)[0]][members] = found.square
            for into, name in zip(self._own[own], OWN_TERMS, strict=True):
                into[members] = getattr(found, name)
            self._told[own][here] = True
        if all(self._told[own].all() for own in alike):
            del self._asked[trait]
