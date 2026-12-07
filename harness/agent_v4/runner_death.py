"""Death detection helper for runner._track_status (supports both death_count and last_death)."""
from __future__ import annotations

import time


def track_death_status(runner, status: dict) -> None:
    if not isinstance(status, dict):
        return
    if not hasattr(runner, "_started_ms"):
        runner._started_ms = int(time.time() * 1000) - 5000
        runner._status_seen = False
        runner._prev_alive = None
        runner._death_pending = False

    count = status.get("death_count")
    inc = type(count) is int and runner.seen_deaths is not None and count > runner.seen_deaths
    if type(count) is int and runner.seen_deaths is None:
        runner.seen_deaths = count

    death = status.get("last_death")
    sig_new = False
    if isinstance(death, dict):
        ts = death.get("t") if death.get("t") is not None else death.get("time")
        ts_ms = ts * 1000 if isinstance(ts, (int, float)) and 0 < ts < 1e11 else ts
        sig = (ts, tuple(death.get("pos") or ()))
        if sig != runner.death_signature:
            fresh = isinstance(ts_ms, (int, float)) and ts_ms >= runner._started_ms
            # Only treat last_death signature change as a live death after baseline poll
            # (and never recount historical pre-run timestamps or when death_count is authoritative).
            if runner._status_seen and type(count) is not int and (fresh or ts is None) and not runner._death_pending:
                sig_new = True
            runner._death_pending = False
            runner.death_signature = sig
        runner.last_death = death

    alive = status.get("alive")
    dropped = (
        runner._status_seen
        and runner._prev_alive is True
        and alive is False
        and type(count) is not int
        and not inc
        and not sig_new
    )
    if inc or sig_new or dropped:
        runner._last_death_submerged = runner._previous_submerged or status.get("submerged") is True
        runner.death_count += (count - runner.seen_deaths) if inc else 1
        if type(count) is int:
            runner.seen_deaths = count
        runner._death_pending = bool(dropped)
        runner._invalidate()
        runner.event("death_detected", count=runner.death_count)

    runner._status_seen = True
    if alive is True:
        runner._prev_alive = True
        runner._death_pending = False
        if "submerged" in status:
            runner._previous_submerged = status["submerged"] is True
    elif alive is False:
        runner._prev_alive = False
