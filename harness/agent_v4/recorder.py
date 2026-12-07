"""Append-only, auditable V4 decision/outcome records for later distillation."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import time
from collections import Counter
from pathlib import Path
import re
from threading import Lock
from typing import Any

from .policy import PROMPT_VERSION
from .advancement_guide import score_completed, scored_advancements

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
_PRIVATE_KEYS = ("password", "authorization", "api_key", "access_token", "secret")
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{12,}")


def _sanitize(value: Any):
    """Defend the trajectory log against accidental credential propagation."""
    if isinstance(value, dict):
        return {str(k): ("[REDACTED]" if any(x in str(k).lower() for x in _PRIVATE_KEYS)
                         else _sanitize(v)) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        items = sorted(value) if isinstance(value, set) else value
        return [_sanitize(x) for x in items]
    if isinstance(value, str):
        return _BEARER.sub("Bearer [REDACTED]", value)
    return value


def _adv_ids(value: Any) -> list[str]:
    if isinstance(value, dict):
        value = value.keys()
    return sorted({x for x in (value or []) if isinstance(x, str)})


def record_stage(recorder, kind, **fields):
    """Best-effort trace hook; observation must never alter a skill decision."""
    observe_event = getattr(recorder, "log_event", None)
    if observe_event:
        try:
            observe_event(kind, **fields)
        except (OSError, ValueError, TypeError):
            pass


def record_policy_decision(recorder, step_idx, policy, compact):
    started = time.monotonic()
    record_stage(recorder, "model_request_started", step_idx=step_idx)
    try:
        decision = policy.decide(compact)
    except Exception:
        record_stage(recorder, "model_request_finished", step_idx=step_idx,
                     error=getattr(policy, "last_error", "model_unavailable"),
                     latency_ms=round((time.monotonic() - started) * 1000))
        raise
    record_stage(recorder, "model_request_finished", step_idx=step_idx,
                 error=getattr(policy, "last_error", None),
                 latency_ms=round((time.monotonic() - started) * 1000))
    record_stage(recorder, "model_decision", step_idx=step_idx, decision=decision,
                 raw_model_output=getattr(policy, "last_raw_model_output", None),
                 usage=getattr(policy, "last_usage", {}),
                 error=getattr(policy, "last_error", None))
    return decision


def record_skill_dispatch(recorder, step_idx, dispatch, decision, raw, compact):
    record_stage(recorder, "skill_started", step_idx=step_idx, decision=decision)
    result = dispatch(decision, raw, compact)
    if isinstance(decision, dict) and decision.get("fallback") and isinstance(result, dict):
        result = {**result, "fallback": True,
                  "fallback_reason": str(decision.get("fallback_reason") or "unknown")[:180]}
    record_stage(recorder, "skill_finished", step_idx=step_idx, skill_result=result)
    return result


class DistillRecorder:
    """Each step is one JSONL row, written and flushed before returning."""

    def __init__(self, run_id: str, runs_root: str | Path = "runs",
                 *, prompt_version: str = PROMPT_VERSION):
        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
            raise ValueError("Invalid run_id: use 1..80 letters/numbers/_/- only")
        self.run_id = run_id
        self.path = Path(runs_root) / run_id / "distill_steps.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.prompt_version = prompt_version
        self._lock = Lock()
        self._previous_failed = False

    def log_event(self, kind: str, **fields):
        """Append observability-only lifecycle events; not distillation samples."""
        row = _sanitize({"kind": kind, "timestamp": datetime.now(timezone.utc).isoformat(), **fields})
        with self._lock:
            with (self.path.parent / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
                stream.flush()
        return row

    def log_step(self, *, step_idx: int, compact_state: dict,
                 raw_model_output: Any, parsed_decision: dict,
                 skill_result: dict, advancements_before: Any = (),
                 advancements_after: Any = (), advancement_gained: Any = None,
                 reflex_events: Any = (), recovered_from_error: bool | None = None,
                 timestamp: str | None = None, prompt_version: str | None = None) -> dict:
        before = _adv_ids(advancements_before)
        after = _adv_ids(advancements_after)
        gained = (_adv_ids(advancement_gained) if advancement_gained is not None
                  else sorted(set(after) - set(before)))
        with self._lock:
            if recovered_from_error is None:
                recovered_from_error = (self._previous_failed and skill_result.get("ok") is True
                                        and not skill_result.get("fallback"))
            entry = {
                "step_idx": int(step_idx),
                "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
                "prompt_version": prompt_version or self.prompt_version,
                "compact_state": compact_state,
                "raw_model_output": raw_model_output,
                "parsed_decision": parsed_decision,
                "skill_result": skill_result,
                "advancements_before": before,
                "advancements_after": after,
                "advancement_gained": gained,
                "reflex_events": list(reflex_events or ()),
                "recovered_from_error": bool(recovered_from_error),
            }
            clean = _sanitize(entry)
            line = json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
                stream.flush()
            self._previous_failed = skill_result.get("ok") is False or bool(skill_result.get("fallback"))
        return clean

    # The V4 runner may use recorder.log(...) as a concise call site.
    log = log_step


def verified_sleep(row):
    """Require a real successful sleep Skill response, not a planned action."""
    if not isinstance(row, dict):
        return False
    decision, result = row.get("parsed_decision"), row.get("skill_result")
    if not isinstance(decision, dict) or not isinstance(result, dict):
        return False
    args, progress = decision.get("args"), result.get("progress")
    return (isinstance(args, dict) and isinstance(progress, dict) and
            decision.get("skill") == "interact_world" and args.get("action") == "sleep" and
            result.get("skill") == "interact_world" and result.get("ok") is True and
            progress.get("slept") is True)


def assess_gate(gate, summary, trace_rows):
    """Explicit evidence-based acceptance; a smoke run is not a 10m pass."""
    gained = Counter()
    crafted = Counter()
    successful = set()
    for row in trace_rows:
        result = row.get("skill_result") or {}
        if not isinstance(result, dict):
            continue
        progress = result.get("progress") or {}
        if not isinstance(progress, dict):
            continue
        for item, count in (progress.get("gained") or {}).items():
            if isinstance(count, int) and count > 0:
                gained[item] += count
        for item, count in (progress.get("crafted") or {}).items():
            if isinstance(count, int) and count > 0:
                crafted[item] += count
        if result.get("ok") is True:
            successful.add(result.get("skill"))
    advancements = set(summary.get("advancements_final") or ())
    milestones = {
        "wood": any(k.endswith(("_log", "_stem")) for k in gained),
        "wooden_pickaxe": crafted["wooden_pickaxe"] > 0,
        "cobblestone": gained["cobblestone"] > 0 or gained["cobbled_deepslate"] > 0,
        "stone_pickaxe": crafted["stone_pickaxe"] > 0,
        "furnace": crafted["furnace"] > 0,
        "smelt_iron": (gained["iron_ingot"] > 0 and "smelt_item" in successful) or
                       "minecraft:story/smelt_iron" in advancements,
    }
    scored = scored_advancements()
    scored_gained = sorted(a for a in set(summary.get("advancements_gained") or ())
                           if a in scored and scored[a]["points"] > 0)
    duration_needed = 600 if gate == 1 else 1800
    long_enough = summary.get("duration_s", 0) >= duration_needed
    ready = summary.get("status", {}).get("alive") is True and (
        summary.get("status", {}).get("ready") is True)
    stuck_water = 0
    longest_water_stall = 0
    for row in trace_rows:
        player = (row.get("compact_state") or {}).get("player") or {}
        result = row.get("skill_result") or {}
        if (player.get("submerged") is True and
                result.get("error") in {
                    "interrupted_by_danger", "entered_water_abort",
                    "in_water_move_to_land_first"}):
            stuck_water += 1
            longest_water_stall = max(longest_water_stall, stuck_water)
        else:
            stuck_water = 0
    stone_progress = {"minecraft:story/mine_stone",
                      "minecraft:story/upgrade_tools"} <= advancements
    gameplay_target_met = len(scored_gained) >= 4 and summary.get("death_count", 0) <= 1
    passed = (long_enough and ready and stone_progress and
              summary.get("death_count", 0) <= 1 and longest_water_stall < 4
              if gate == 1 else long_enough and bool(trace_rows))
    return {"pass": passed, "duration_met": long_enough,
            "criteria": "gate1_gameplay" if gate == 1 else "full_duration_diagnostic",
            "gameplay_target_met": gameplay_target_met,
            "sleep_verified": any(verified_sleep(row) for row in trace_rows),
            "alive_ready": ready, "gate1_milestones": milestones,
            "gate1_stone_progress": stone_progress,
            "max_underwater_failure_streak": longest_water_stall,
            "scored_advancements_gained": scored_gained}



def summarize_run(runner, begin, max_actions, *, stop_reason=None):
    """Collect authoritative final service state after the uninterrupted gate loop."""
    try:
        status = runner.status()
    except Exception:
        status = {}
    try:
        items = (runner.mc.call("/inventory", method="GET").get("result") or {}).get("items") or []
        inventory = {r["name"]: r["count"] for r in items
                     if isinstance(r, dict) and isinstance(r.get("name"), str)}
    except Exception as exc:
        runner.errors["final_inventory_" + str(getattr(exc, "code", None) or type(exc).__name__)] += 1
        inventory = {}
    stop_reason = stop_reason or ("max_actions" if max_actions is not None and runner.step_count >= max_actions else "time_budget")
    runner.event("budget_reached" if stop_reason in ("max_actions","time_budget") else "run_stopped",
                 steps=runner.step_count)
    return {
        "run_id": runner.recorder.run_id, "duration_s": round(time.monotonic()-begin, 2),
        "steps": runner.step_count, "death_count": runner.death_count,
        "status": {k: status.get(k) for k in
                   ("pos", "health", "food", "alive", "ready",
                    "time_of_day", "world_time_ticks", "death_count")},
        "advancements_initial": sorted(runner.advancements_initial),
        "advancements_final": sorted(runner.advancements_final),
        "advancements_gained": sorted(runner.advancements_final-runner.advancements_initial),
        "score_est": score_completed(runner.advancements_final),
        "final_inventory": inventory,
        "errors": dict(runner.errors), "events": runner.events,
        "stop_reason": stop_reason}


def write_gate_report(gate, summary, dest):
    """Write the report from real, persisted gate evidence only."""
    gained = summary["advancements_gained"]
    acceptance = summary["acceptance"]
    report = [
        f"# Track B4 Gate {gate} 实机验收", "",
        f"- Run ID: {summary['run_id']}",
        f"- 时间: {summary['duration_s']} 秒；决策 {summary['steps']} 步",
        f"- 死亡: {summary['death_count']} 次；重生后继续行动",
        f"- 新Advancement: {len(gained)}（不作为诊断退出门槛）",
        f"- 新增列表: {', '.join(gained) if gained else '无'}",
        f"- 铁锭: {summary['final_inventory'].get('iron_ingot', 0)}",
        f"- 最终alive/ready: {summary['status'].get('alive')}/{summary['status'].get('ready')}",
        f"- 停止原因: {summary['stop_reason']}", "",
        f"- **{'短测验收' if gate == 1 else '30分钟诊断完成'}: {'PASS' if acceptance['pass'] else 'FAIL'}**",
        f"- 满时长: {acceptance['duration_met']}；存活就绪: {acceptance['alive_ready']}",
        f"- Gate1 阶段证据: {json.dumps(acceptance['gate1_milestones'], ensure_ascii=False)}",
        f"- Gate2 新计分 Advancement: {len(acceptance['scored_advancements_gained'])}",
        f"- 原目标（至少4项且死亡≤1）: {acceptance['gameplay_target_met']}",
        f"- 经 API 确认睡眠: {acceptance['sleep_verified']}", "",
        "仅记录真实API数据；诊断完成不代表玩法目标达成。",
    ]
    (Path(dest)/("M1_REPORT.md" if gate == 2 else "GATE1_REPORT.md")).write_text(
        "\n".join(report)+"\n", encoding="utf-8")
