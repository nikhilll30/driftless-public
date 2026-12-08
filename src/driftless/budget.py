"""Optional execution-local guard checked immediately before paid submissions."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_guard: ContextVar[Callable[[], None] | None] = ContextVar("paid_call_guard", default=None)


class BudgetExceeded(RuntimeError):
    """Logged evaluation spend has reached the configured ceiling."""


def check_paid_call() -> None:
    guard = _guard.get()
    if guard is not None:
        guard()


@contextmanager
def paid_call_guard(guard: Callable[[], None]) -> Iterator[None]:
    token = _guard.set(guard)
    try:
        yield
    finally:
        _guard.reset(token)
