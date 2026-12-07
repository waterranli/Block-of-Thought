"""Run V4/V5 against the *official* contest Bot without logging in or logging out.

Probe is read-only. Gameplay requires an explicit flag, server identity match,
and independent budgets for decisions, game-changing API calls and wall time.
This does not use the isolated-world Gate acceptance criteria.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import stat
import subprocess
import time
import uuid

from .obs_builder import build_compact_state
from .policy import PROMPT_VERSION
from .recorder import DistillRecorder, record_stage
from .runner import AgentV4Runner, DeathAwareTeacherPolicy
try:
    from shared.core import Minecraft, ServiceError, acquire_scenario_lock
except ImportError:
    from harness.shared.core import Minecraft, ServiceError, acquire_scenario_lock


ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_URL = "https://apiin.nmo.net.cn/api/v1"
MODEL_ROOT = Path("/root/lsm-workspace/minecraft-model")


def _current_git_commit() -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True, timeout=3, check=False)
        if result.returncode == 0:
            return result.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _git_dirty() -> bool | None:
    try:
        result = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                capture_output=True, text=True, timeout=3, check=False)
        return bool(result.stdout.strip()) if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def token_from_file(path: Path) -> str:
    if path.is_symlink():
        raise ValueError("token file must not be a symlink")
    mode = path.stat().st_mode
    if not stat.S_ISREG(mode) or mode & 0o077:
        raise ValueError("token file must be private (chmod 600)")
    token = path.read_text(encoding="utf-8").strip()
    if not token or any(ch.isspace() for ch in token):
        raise ValueError("token file has no valid single-line token")
    return token


def _shaft_state_path(runs_root: Path, server: str, username: str) -> Path:
    """Isolate verified shaft memory by official account across run restarts."""
    state_dir = runs_root / "_state"
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = uuid.uuid5(uuid.NAMESPACE_URL, f"minecraft://{server}/{username}").hex
    return state_dir / f"shaft-{key}.json"


def validate_official_status(status: dict, server: str, username: str) -> dict:
    if not isinstance(status, dict):
        raise ServiceError("invalid_status")
    if status.get("server") != server or status.get("username") != username:
        raise ServiceError("wrong_bot_or_world")
    if status.get("ready") is not True or status.get("alive") is not True:
        raise ServiceError("official_bot_not_ready")
    if status.get("busy") is not None:
        raise ServiceError("official_bot_busy")
    if status.get("gamemode") not in ("survival", 0):
        raise ServiceError("official_bot_not_survival")
    return {k: status.get(k) for k in
            ("server", "username", "gamemode", "ready", "alive", "dimension", "pos")}


class ActionBudget:
    def __init__(self, *, limit: int, deadline: float):
        self.limit = limit
        self.deadline = deadline
        self.used = 0

    def check(self):
        if time.monotonic() >= self.deadline:
            raise ServiceError("official_deadline_exceeded")
        if self.used >= self.limit:
            raise ServiceError("official_api_action_budget_exceeded")
        self.used += 1

    def exhausted(self) -> bool:
        return self.used >= self.limit or time.monotonic() >= self.deadline


def parser(*, competition=False) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V4 official contest server probe / bounded gameplay")
    p.add_argument("--mode", choices=("probe", "run"), default="probe")
    p.add_argument("--api-url", default=OFFICIAL_URL)
    p.add_argument("--token-file", type=Path,
                   default=Path("/root/.config/aia-minecraft/token"))
    p.add_argument("--expect-server", default=None if competition else "survivaltest", required=competition)
    p.add_argument("--expect-username", default=None if competition else "water", required=competition)
    p.add_argument("--goal", default="优先生存并推进原版Advancement")
    p.add_argument("--max-seconds", type=int, default=28800 if competition else 90)
    p.add_argument("--max-actions", type=int, default=100000 if competition else 1)
    p.add_argument("--max-api-actions", type=int, default=1000000 if competition else 8)
    p.add_argument("--confirm-live-actions", action="store_true")
    p.add_argument("--allow-long-run", action="store_true",
                   help="Explicitly allow a bounded 60-minute official simulation run")
    p.add_argument("--teacher-provider", choices=("local-qwen27b",) if competition else ("qoder", "official", "local-qwen"), default="local-qwen27b" if competition else "qoder")
    p.add_argument("--policy-mode", choices=("v5",) if competition else ("v4", "v5"), default="v5" if competition else "v4",
                   help="Use the V5 LLM-first policy when testing the ranliv5 branch")
    p.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    p.add_argument("--runs-root", type=Path, default=None if competition else ROOT / "runs", required=competition)
    return p


def main(argv=None, *, competition=False):
    p = parser(competition=competition)
    a = p.parse_args(argv)
    if a.api_url.rstrip("/") != OFFICIAL_URL:
        p.error("official runner only accepts the verified contest campus endpoint")
    if a.allow_long_run and (a.mode != "run" or not a.confirm_live_actions):
        p.error("--allow-long-run needs --mode run and --confirm-live-actions")
    if competition:
        if a.allow_long_run:
            p.error("competition mode has its own bounded deadline")
        if a.runs_root.resolve() == (ROOT / "runs").resolve() or (ROOT / "runs").resolve() in a.runs_root.resolve().parents:
            p.error("competition requires a dedicated runs root outside historical runs")
    seconds_ceiling = 28800 if competition else (3600 if a.allow_long_run else 600)
    decisions_ceiling = 100000 if competition else (500 if a.allow_long_run else 20)
    api_ceiling = 1000000 if competition else (2000 if a.allow_long_run else 100)
    if not 1 <= a.max_seconds <= seconds_ceiling or not 1 <= a.max_actions <= decisions_ceiling:
        p.error("max-seconds or max-actions out of bounded range")
    if not 1 <= a.max_api_actions <= api_ceiling:
        p.error("max-api-actions out of bounded range")
    if a.mode == "run" and not a.confirm_live_actions:
        p.error("real gameplay needs --confirm-live-actions")
    if a.mode == "probe" and a.confirm_live_actions:
        p.error("--confirm-live-actions only applies to --mode run")
    token = token_from_file(a.token_file)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    mc = Minecraft(a.api_url, token=token)
    policy = None
    summary = {"run_id": run_id, "target": "official", "mode": a.mode,
               "api_url": a.api_url, "policy_mode": a.policy_mode,
               "competition": competition,
               "teacher_provider": None}
    try:
        with acquire_scenario_lock(ROOT):
            # Verify account/world before even constructing the model policy.
            status = mc.call("/status", method="GET").get("result")
            summary["identity"] = validate_official_status(
                status, a.expect_server, a.expect_username)
            if a.mode == "probe":
                if competition:
                    from .local_qwen import LocalQwen27BTeacher
                    model_check = LocalQwen27BTeacher()
                    try:
                        model_check.check_ready()
                        summary["local_model_ready"] = True
                    finally:
                        model_check.close()
                raw = mc.observe(goal=a.goal, history=[])
                compact = build_compact_state(
                    mc, raw, [], {}, [], None, 0, v5_mode=a.policy_mode == "v5")
                summary["observation"] = {
                    "items": len(raw.get("inventory") or []),
                    "visible_blocks": len(raw.get("visible_blocks") or []),
                    "nearby_entities": len(raw.get("nearby_entities") or []),
                    "events": len(raw.get("recent_events") or []),
                    "compact_keys": sorted(compact),
                }
                summary["game_api_actions"] = 0
            else:
                budget = ActionBudget(
                    limit=a.max_api_actions, deadline=time.monotonic() + a.max_seconds)
                mc._agent_v4_shaft_route_file = _shaft_state_path(
                    a.runs_root, a.expect_server, a.expect_username)
                mc._agent_v4_shelter_file = mc._agent_v4_shaft_route_file.with_name(
                    mc._agent_v4_shaft_route_file.name.replace("shaft-", "shelter-", 1))
                mc._agent_v4_world_memory_file = mc._agent_v4_shaft_route_file.with_name(
                    mc._agent_v4_shaft_route_file.name.replace("shaft-", "world-", 1))
                mc._agent_v4_world_id = (status.get("world") or
                                         status.get("world_name") or "default")
                mc.episode_checkpoint = budget.check
                if a.policy_mode == "v5":
                    from .policy_v5 import V5TeacherPolicy
                    policy = V5TeacherPolicy(
                        provider=a.teacher_provider, model_root=a.model_root,
                        memory_file=mc._agent_v4_world_memory_file.with_name(
                            mc._agent_v4_world_memory_file.name.replace("world-", "policy-", 1)),
                        world_id=mc._agent_v4_world_id)
                else:
                    policy = DeathAwareTeacherPolicy(
                        provider=a.teacher_provider, model_root=a.model_root)
                recorder = DistillRecorder(run_id, a.runs_root,
                                           prompt_version=getattr(policy, "prompt_version", PROMPT_VERSION))
                record_stage(recorder, "run_started", server_mode="external",
                             provider=a.teacher_provider, model=getattr(policy, "model", None),
                             policy_mode=a.policy_mode, git_commit=_current_git_commit(),
                             git_dirty=_git_dirty())
                runner = AgentV4Runner(mc, policy, recorder, goal=a.goal)
                # Read-only initial advancement snapshot; no new /auth/login.
                raw = runner.observe()
                runner.compact(raw)
                runner.advancements_initial = runner.advancement_ids()
                runner.advancements_final = set(runner.advancements_initial)
                result = runner.run(
                    max_seconds=a.max_seconds, max_actions=a.max_actions,
                    stop_condition=budget.exhausted)
                summary.update(result)
                summary["teacher_provider"] = a.teacher_provider
                summary["game_api_actions"] = budget.used
                summary["game_api_actions_limit"] = a.max_api_actions
                summary["model_decisions_limit"] = a.max_actions
                summary["wall_seconds_limit"] = a.max_seconds
                trace = a.runs_root / run_id / "distill_steps.jsonl"
                if trace.exists():
                    rows = [json.loads(line) for line in trace.read_text(
                        encoding="utf-8").splitlines() if line.strip()]
                    results = [(row.get("skill_result") or {}) for row in rows]
                    summary["skills_ok"] = sum(r.get("ok") is True for r in results)
                    summary["skills_failed"] = sum(r.get("ok") is not True for r in results)
                    if rows:
                        last = rows[-1]
                        summary["last_step"] = {
                            "skill": (last.get("parsed_decision") or {}).get("skill"),
                            "ok": results[-1].get("ok"),
                            "error": results[-1].get("error"),
                        }
            dest = a.runs_root / run_id
            dest.mkdir(parents=True, exist_ok=True)
            report = dest / "summary.json"
            report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
            report.chmod(0o600)
            print(json.dumps({"report": str(report), **summary}, ensure_ascii=False))
    finally:
        if policy is not None:
            policy.close()
        # Token was borrowed from file: Minecraft.close() MUST NOT logout.
        mc.close()


if __name__ == "__main__":
    main()
