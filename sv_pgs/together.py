"""Several searches side by side that ask for the same kind of work and get it in one batch.

One trait's search is ordinary code: it plans, needs a read of all genotypes, thinks again. A read costs almost the same for one column as for
thirty, and a card needs a hundred to be worth starting. So the traits' searches run as coroutines. Where one needs such work it calls ``ask``
and stops there. When every search has stopped or ended, what they asked for is worked out together, and they go on with their own answers.

Only one search runs at any moment, always in the same order. So they may share caches and kernels as if they ran one after another, and what
goes into a batch depends on the searches alone, never on which was faster."""
from __future__ import annotations

import contextvars
import threading
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import numba

Request, Answer, Result = TypeVar("Request"), TypeVar("Answer"), TypeVar("Result")

_SEARCH: contextvars.ContextVar[_Search | None] = contextvars.ContextVar("together_search", default=None)


class _Stopped(BaseException):
    """Raised where a search waits when another one has failed, so that its open blocks close."""


class _Search(threading.Thread):
    """One search on a stack of its own. ``go`` lets it run until it asks for something or ends."""

    def __init__(self, work: Callable[[], Any]) -> None:
        super().__init__(daemon=True)
        self._work, self._context, self._workers = work, contextvars.copy_context(), numba.get_num_threads()
        self._turn, self._back, self._stopping = threading.Semaphore(0), threading.Semaphore(0), False
        self.asked: tuple[Callable[[list], Sequence], Any] | None = None
        self.given: Any = None
        self.refused: Exception | None = None
        self.result: Any = None
        self.failure: BaseException | None = None

    def run(self) -> None:
        numba.set_num_threads(self._workers)
        try:
            self.result = self._context.run(self._searching)
        except BaseException as failure:
            self.failure = failure
        self._back.release()

    def _searching(self) -> Any:
        _SEARCH.set(self)
        return self._work()

    def go(self) -> None:
        if self.ident is None:
            self.start()
        else:
            self._turn.release()
        self._back.acquire()

    def stop(self) -> None:
        if self.is_alive():
            self._stopping = True
            self._turn.release()
            self.join()

    def ask(self, answer: Callable[[list], Sequence], request: Any) -> Any:
        self.asked = answer, request
        self._back.release()
        self._turn.acquire()
        if self._stopping:
            raise _Stopped
        self.asked, given, refused = None, self.given, self.refused
        self.given = self.refused = None
        if refused is not None:
            raise refused
        return given


def ask(answer: Callable[[list[Request]], Sequence[Answer]], request: Request) -> Answer:
    """``answer([request])[0]``. In a search of ``side_by_side`` it is worked out together with what the others ask of an equal ``answer`` at
    the same time. ``answer`` runs outside the searches, so a request holds all it needs, also what stands in a context variable."""
    search = _SEARCH.get()
    return answer([request])[0] if search is None else search.ask(answer, request)


def side_by_side(searches: Sequence[Callable[[], Result]]) -> list[Result]:
    """Every search's result, in order. The first failure ends them all and is raised.

    An answer that fails for several requests is worked out for each alone, so that only the search it belongs to meets the failure, as it
    would by itself."""
    if len(searches) < 2:
        return [search() for search in searches]
    coroutines = [_Search(search) for search in searches]
    running = coroutines
    try:
        while running:
            for search in running:
                search.go()
                if search.failure is not None:
                    raise search.failure
            running = [search for search in running if search.asked is not None]
            batches: dict[Callable[[list], Sequence], list[_Search]] = {}
            for search in running:
                assert search.asked is not None
                batches.setdefault(search.asked[0], []).append(search)
            for answer, askers in batches.items():
                _work_out(answer, askers)
    finally:
        for search in coroutines:
            search.stop()
    return [search.result for search in coroutines]


def _work_out(answer: Callable[[list], Sequence], askers: list[_Search]) -> None:
    requests = [search.asked[1] for search in askers if search.asked is not None]
    try:
        for search, given in zip(askers, answer(requests), strict=True):
            search.given = given
    except Exception as failure:
        if len(askers) == 1:
            askers[0].refused = failure
            return
        for search in askers:
            _work_out(answer, [search])
