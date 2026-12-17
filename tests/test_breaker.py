import threading

import pytest

from voice_agent_lab.breaker import CircuitBreaker


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def fail(breaker, times=1):
    for _ in range(times):
        breaker.acquire().failure()


def make(threshold=3, reset=30.0):
    clock = Clock()
    return CircuitBreaker(threshold, reset, clock), clock


def test_opens_after_consecutive_failures():
    breaker, _ = make()
    fail(breaker, 2)
    assert breaker.state == "closed"
    fail(breaker)
    assert breaker.state == "open"
    assert breaker.acquire() is None


def test_a_success_resets_the_count():
    breaker, _ = make()
    fail(breaker, 2)
    breaker.acquire().success()
    fail(breaker, 2)
    assert breaker.state == "closed"


def test_after_the_wait_one_trial_request_is_let_through():
    breaker, clock = make()
    fail(breaker, 3)
    clock.now = 29.9
    assert breaker.acquire() is None
    clock.now = 30
    assert breaker.acquire() is not None
    assert breaker.state == "half_open"
    assert breaker.acquire() is None


def test_a_successful_trial_closes_it():
    breaker, clock = make()
    fail(breaker, 3)
    clock.now = 30
    trial = breaker.acquire()
    trial.success()
    assert breaker.state == "closed"
    assert breaker.acquire() is not None


def test_a_failed_trial_opens_it_for_another_full_wait():
    breaker, clock = make()
    fail(breaker, 3)
    clock.now = 30
    breaker.acquire().failure()
    assert breaker.state == "open"
    clock.now = 59
    assert breaker.acquire() is None
    clock.now = 60
    assert breaker.acquire() is not None


def test_an_abandoned_trial_frees_the_slot_at_once():
    breaker, clock = make()
    fail(breaker, 3)
    clock.now = 30
    breaker.acquire().release()
    assert breaker.acquire() is not None


def test_a_trial_that_never_reports_does_not_block_forever():
    breaker, clock = make()
    fail(breaker, 3)
    clock.now = 30
    breaker.acquire()
    clock.now = 60
    assert breaker.acquire() is not None


def test_reports_from_before_it_opened_are_ignored():
    breaker, clock = make()
    early_success, early_failure = breaker.acquire(), breaker.acquire()
    fail(breaker, 3)
    early_success.success()
    assert breaker.state == "open"
    clock.now = 20
    early_failure.failure()  # must not restart the wait
    clock.now = 30
    assert breaker.acquire() is not None


def test_permit_for_a_request_already_running():
    breaker, clock = make(threshold=1)
    fail(breaker)
    clock.now = 30
    breaker.acquire().success()
    breaker.permit().failure()
    assert breaker.state == "open"


def test_counts_every_failure_from_many_threads():
    breaker, _ = make(threshold=800)
    threads = [threading.Thread(target=fail, args=(breaker, 100)) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert breaker.state == "open"


@pytest.mark.parametrize("threshold, reset", [(0, 30), (3, 0), (3, -1)])
def test_rejects_settings_that_make_no_sense(threshold, reset):
    with pytest.raises(ValueError):
        CircuitBreaker(threshold, reset)
