from __future__ import annotations

from scheduler.scheduler import _run_scheduled_job_safe, load_scheduler_config


def test_user_given_quiet_scheduler_hour_when_running_safely_then_the_job_is_skipped(monkeypatch):
    """User Given the local hour is within quiet hours When the safe runner executes Then it skips the job."""

    monkeypatch.setenv("SCHEDULER_CHARACTER", "kirby")
    config = load_scheduler_config()
    called = []

    def job_runner(*_args, **_kwargs):
        called.append(True)
        return {"status": "success"}

    result = _run_scheduled_job_safe(config, current_hour=2, job_runner=job_runner)

    assert result == {"status": "skipped", "reason": "quiet_hours"}
    assert called == []


def test_user_given_quiet_hours_end_when_running_safely_then_the_job_is_run(monkeypatch):
    """User Given quiet hours have ended When the safe runner executes Then it runs the job."""

    monkeypatch.setenv("SCHEDULER_CHARACTER", "kirby")
    config = load_scheduler_config()
    def job_runner(_config, *, rng):
        return {"status": "success"}

    result = _run_scheduled_job_safe(config, current_hour=6, job_runner=job_runner)

    assert result == {"status": "success"}
