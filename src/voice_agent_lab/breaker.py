"""A circuit breaker: stop asking a service that keeps failing.

* **Closed**: requests go through. ``failure_threshold`` failures in a row open it.
* **Open**: requests are refused for ``reset_after_s``, so a caller does not wait
  on a service that is down.
* **Half open**: after that wait one trial request is let through. Success
  closes the breaker; failure opens it for another wait.

Take a :class:`Permit` with :meth:`CircuitBreaker.acquire` and report the result
on it. A report from before the breaker last opened or started a trial is
ignored, so a slow request cannot undo what newer ones have shown.

One breaker is meant to be shared by every call that uses the same service, and
is safe to use from several threads.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Literal

logger = logging.getLogger(__name__)

State = Literal["closed", "open", "half_open"]


class Permit:
    """Leave to make one request. Report ``success``, ``failure`` or ``release``."""

    def __init__(self, breaker: CircuitBreaker, generation: int, trial: bool) -> None:
        self._breaker = breaker
        self.generation = generation
        self.trial = trial

    def success(self) -> None:
        self._breaker._success(self)

    def failure(self) -> None:
        self._breaker._failure(self)

    def release(self) -> None:
        """The request ended with nothing learned. Harmless after a report."""
        self._breaker._release(self)


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 3,
        reset_after_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1 or reset_after_s <= 0:
            raise ValueError("failure_threshold and reset_after_s must be positive")
        self.failure_threshold = failure_threshold
        self.reset_after_s = reset_after_s
        self._clock = clock
        self._lock = threading.Lock()
        self._state: State = "closed"
        self._failures = 0
        self._generation = 0
        self._since = 0.0  # when it opened, or when the trial started

    @property
    def state(self) -> State:
        return self._state

    def acquire(self) -> Permit | None:
        """A permit for a new request, or ``None`` if it should not be made."""
        with self._lock:
            if self._state == "closed":
                return Permit(self, self._generation, trial=False)
            # half open and waited this long: the trial never reported, try another
            if self._clock() - self._since < self.reset_after_s:
                return None
            self._since = self._clock()
            self._move("half_open")
            return Permit(self, self._generation, trial=True)

    def permit(self) -> Permit:
        """For reporting on a connection that is already open and in use."""
        with self._lock:
            return Permit(self, self._generation, trial=False)

    def _success(self, permit: Permit) -> None:
        with self._lock:
            if permit.generation != self._generation or self._state == "open":
                return
            self._failures = 0
            if self._state == "half_open":
                self._state = "closed"
                logger.info("circuit closed")

    def _failure(self, permit: Permit) -> None:
        with self._lock:
            if permit.generation != self._generation or self._state == "open":
                return
            self._failures += 1
            if self._state == "half_open" or self._failures >= self.failure_threshold:
                self._since = self._clock()
                self._move("open")
                logger.warning("circuit opened after %d failures", self._failures)

    def _release(self, permit: Permit) -> None:
        with self._lock:
            if permit.trial and permit.generation == self._generation and self._state == "half_open":
                self._since = self._clock() - self.reset_after_s  # next request may try
                self._state = "open"

    def _move(self, state: State) -> None:
        self._state = state
        self._generation += 1
