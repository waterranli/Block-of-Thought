"""Read-only official run monitor; only signals the explicitly verified Harness PID.

Never logs in, sends Minecraft actions, edits code, or touches isolated Gate jobs.
An operator can fix a paused run and start a new recorded segment.
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import time


def official_process(pid):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return (b"agent_v4.gate_cli" in args and b"--official" in args and
            b"survivaltest" in args and b"--expected-server" in args)


def _position(sample):
    pos = (sample.get("compact_state") or {}).get("player", {}).get("pos")
    if (not isinstance(pos, (tuple, list)) or len(pos) != 3 or
            any(type(v) not in (float, int) or not math.isfinite(v) for v in pos)):
        return None
    return pos


def repeated_failure(samples):
    """Three identical failures without moving are a verified loop, not luck."""
    if len(samples) < 3:
        return None
    recent = list(samples)[-3:]
    # Some bounded skills truthfully return ok=False when the requested item
    # was not gained, despite actually digging verified blocks or enlarging a
    # sealed refuge. That is progress, not a repeated zero-action failure.
    for row in recent:
        p=(row.get("skill_result") or {}).get("progress") or {}
        if (any(p.get(k,0)>0 for k in ("blocks_dug","dug_blocks",
               "placed_blocks","steps_completed","target_gain")) or
                p.get("night_prepared") or p.get("gained") or p.get("crafted")):
            return None
    first = recent[0]
    decision, result = first.get("parsed_decision") or {}, first.get("skill_result") or {}
    if result.get("ok") is not False or not result.get("error"):
        return None
    key = (decision.get("skill"), decision.get("args"), result.get("error"),
           (result.get("progress") or {}).get("detail"))
    start = _position(first)
    if start is None:
        return None
    for row in recent[1:]:
        d, r = row.get("parsed_decision") or {}, row.get("skill_result") or {}
        if (d.get("skill"), d.get("args"), r.get("error"),
                (r.get("progress") or {}).get("detail")) != key or r.get("ok") is not False:
            return None
        pos = _position(row)
        if pos is None or math.dist(pos, start) > 1.5:
            return None
    return {"reason": "repeated_failed_action", "skill": key[0],
            "error": key[2], "detail": key[3], "pos": list(start)}


def death_alert(events, *, ready_seen=False):
    """Alert only for deaths after this run's ready event, not old counters."""
    for event in events:
        if not isinstance(event, dict):
            continue
        if event.get("kind") == "ready":
            ready_seen = True
        elif event.get("kind") == "death_detected" and ready_seen:
            return {"reason":"bot_death","count":event.get("count",1)},ready_seen
    return None,ready_seen


def _read_new(path, offset):
    if not path.is_file():
        return [], offset
    with path.open("rb") as source:
        source.seek(offset)
        data = source.read()
        ended = source.tell()
    if not data.endswith(b"\n"):
        last = data.rfind(b"\n")
        if last < 0:
            return [], offset
        ended = offset + last + 1
        data = data[:last+1]
    rows = []
    for line in data.splitlines():
        try:
            rows.append(json.loads(line.decode("utf-8")))
        except (UnicodeError, ValueError, TypeError):
            continue
    return rows, ended


def monitor(run_dir, pid, *, interval=5):
    if not official_process(pid):
        raise RuntimeError("verified_official_pid_not_running")
    steps = deque(maxlen=3)
    offsets = {"events.jsonl": 0, "distill_steps.jsonl": 0}
    last_activity = time.monotonic()
    ready_seen = False
    while official_process(pid):
        event_rows, offsets["events.jsonl"] = _read_new(
            run_dir / "events.jsonl", offsets["events.jsonl"])
        step_rows, offsets["distill_steps.jsonl"] = _read_new(
            run_dir / "distill_steps.jsonl", offsets["distill_steps.jsonl"])
        if event_rows or step_rows:
            last_activity = time.monotonic()
        # A first death can destroy all carried supplies. Stop before an
        # exposed night respawn becomes a repeated death loop.
        reason, ready_seen = death_alert(event_rows, ready_seen=ready_seen)
        for row in step_rows:
            if isinstance(row, dict):
                steps.append(row)
                reason = reason or repeated_failure(steps)
        if reason is None and time.monotonic() - last_activity > 180:
            reason = {"reason": "no_observation_heartbeat", "seconds": 180}
        if reason:
            alert = {"timestamp": datetime.now(timezone.utc).isoformat(),
                     "pid": pid, "run": run_dir.name, **reason}
            (run_dir / "watchdog_alert.json").write_text(
                json.dumps(alert, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(alert, ensure_ascii=False), flush=True)
            if official_process(pid):
                os.kill(pid, signal.SIGINT)
            return alert
        time.sleep(interval)
    print("official_harness_exited", flush=True)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--interval", type=float, default=5)
    args = p.parse_args()
    if not args.run_dir.is_dir() or not 1 <= args.interval <= 30:
        p.error("invalid_run_directory_or_interval")
    monitor(args.run_dir, args.pid, interval=args.interval)


if __name__ == "__main__":
    main()
