"""Isolated server Gate runner CLI and auditable report orchestration."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import uuid
from urllib.parse import urlparse

from .recorder import DistillRecorder, assess_gate, write_gate_report, record_stage
from .diagnostics import write_diagnostic_report
try:
    from shared.core import Minecraft, ServiceError, acquire_scenario_lock
except ImportError:
    from harness.shared.core import Minecraft, ServiceError, acquire_scenario_lock

ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = Path("/root/lsm-workspace/minecraft-model")
LOCAL_ENDPOINTS = {
    "http://127.0.0.1:19024/api/v1": (19024, 25624),
    "http://127.0.0.1:19034/api/v1": (19034, 25634),
    "http://127.0.0.1:19040/api/v1": (19040, 25640),
    "http://127.0.0.1:19044/api/v1": (19044, 25644),
    "http://127.0.0.1:19054/api/v1": (19054, 25654),
    "http://127.0.0.1:19064/api/v1": (19064, 25664),
    "http://127.0.0.1:19084/api/v1": (19084, 25684),
    "http://127.0.0.1:19401/api/v1": (19401, 25701),
    "http://127.0.0.1:19402/api/v1": (19402, 25702),
    "http://127.0.0.1:19403/api/v1": (19403, 25703),
    "http://127.0.0.1:19404/api/v1": (19404, 25704),
    "http://127.0.0.1:19405/api/v1": (19405, 25705),
    "http://127.0.0.1:19406/api/v1": (19406, 25706),
    "http://127.0.0.1:19407/api/v1": (19407, 25707),
    "http://127.0.0.1:19408/api/v1": (19408, 25708),
    "http://127.0.0.1:19409/api/v1": (19409, 25709),
    "http://127.0.0.1:19410/api/v1": (19410, 25710),
    "http://127.0.0.1:19411/api/v1": (19411, 25711),
    "http://127.0.0.1:19412/api/v1": (19412, 25712),
    "http://127.0.0.1:19413/api/v1": (19413, 25713),
    "http://127.0.0.1:19414/api/v1": (19414, 25714),
    "http://127.0.0.1:19415/api/v1": (19415, 25715),
    "http://127.0.0.1:19416/api/v1": (19416, 25716),
}

def official_credentials(config_path, args, parser):
    """Read private login credentials or a reusable official bearer token."""
    if config_path.is_file() and config_path.stat().st_mode & 0o077:
        parser.error("Official credential file permissions must be owner-only (chmod 600)")
    cfg = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    auth = cfg.get("auth") or {}
    url = (args.api_url or os.getenv("MC_OFFICIAL_API_URL") or cfg.get("api_url") or
           "https://apiin.nmo.net.cn/api/v1")
    username = args.username or os.getenv("MC_OFFICIAL_USERNAME") or auth.get("username") or cfg.get("username")
    password = os.getenv("MC_OFFICIAL_PASSWORD") or auth.get("password") or cfg.get("password")
    parsed = urlparse(url or "")
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        parser.error("Official --api-url must be HTTPS without embedded credentials")
    has_password = isinstance(username, str) and bool(username) and isinstance(password, str) and bool(password)
    token = None
    if not has_password:
        token_path = args.official_token_file
        if token_path.is_file():
            if token_path.stat().st_mode & 0o077:
                parser.error("Official token file must be owner-only (chmod 600)")
            token = token_path.read_text(encoding="utf-8").strip()
            if not re.fullmatch(r"[0-9a-fA-F]{64}", token):
                parser.error("Official token file is not a valid 64-hex token")
        else:
            parser.error("Official credentials missing (private config, environment, or --official-token-file)")
    return url, username, password, token


def main(argv=None):
    from .runner import AgentV4Runner, DeathAwareTeacherPolicy
    p = argparse.ArgumentParser(description="V4 isolated gates or one official API diagnostic run")
    p.add_argument("--gate", type=int, choices=(1, 2))
    p.add_argument("--official", action="store_true")
    p.add_argument("--max-seconds", type=int)
    p.add_argument("--no-time-limit", action="store_true",
                   help="Run without a wall-clock deadline; --max-actions still applies")
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--max-actions", type=int, default=300)
    actions.add_argument("--no-action-limit", action="store_true",
                         help="Local experiment only: no total action budget")
    p.add_argument("--api-url")
    p.add_argument("--local-config", type=Path, default=ROOT/".secrets/api_config.json")
    p.add_argument("--official-config", type=Path, default=ROOT/".secrets/official_api.json")
    p.add_argument("--official-token-file", type=Path,
                   default=Path("/root/.config/aia-minecraft/token"))
    p.add_argument("--expected-server", help="Refuse actions unless /status.server matches")
    p.add_argument("--username")
    p.add_argument("--teacher-provider", choices=("qoder", "official", "local-qwen", "local-qwen27b"), default="qoder")
    p.add_argument("--policy-mode", choices=("v4", "v5"), default="v4")
    p.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    p.add_argument("--runs-root", type=Path, default=ROOT/"runs")
    a = p.parse_args(argv)
    if a.teacher_provider == "local-qwen27b" and (a.policy_mode != "v5" or a.official):
        p.error("local-qwen27b currently supports only isolated V5/V6 experiments")
    if not a.official and a.gate is None:
        p.error("--gate is required for local isolated mode")
    if a.no_time_limit and a.max_seconds is not None:
        p.error("--no-time-limit cannot be combined with --max-seconds")
    duration = (float("inf") if a.no_time_limit else
                a.max_seconds if a.max_seconds is not None else (600 if a.gate == 1 else 1800))
    if a.no_action_limit and a.official:
        p.error("--no-action-limit is only for local isolated experiments")
    if a.no_time_limit and a.official:
        p.error("official runs require a bounded wall-clock deadline")
    # Official experiments may be explicitly authorized for up to three
    # hours. Keep the wall-clock and action limits mandatory: long sessions
    # still stop without relying on any external monitoring automation.
    # Locally isolated long-run batches may run for two hours at most.
    # Official-server limits remain independent and unchanged.
    max_duration = 10800 if a.official else 7200
    if (not a.no_time_limit and not 1 <= duration <= max_duration) or not 1 <= a.max_actions <= 10000:
        p.error("out_of_bounds")
    action_limit = None if a.no_action_limit else a.max_actions
    allowed_ports = LOCAL_ENDPOINTS
    if a.official:
        api_url, username, password, token = official_credentials(a.official_config, a, p)
        lock_root = ROOT / ".secrets"
    else:
        token = None
        api_url = a.api_url or "http://127.0.0.1:19034/api/v1"
        username = a.username or "MC_Tripolicy24"
        if api_url not in allowed_ports:
            p.error("Only explicitly approved dedicated loopback Paper/API ports may be used")
        cfg = json.loads(a.local_config.read_text(encoding="utf-8"))
        api_port, paper_port = allowed_ports[api_url]
        if (cfg.get("http", {}).get("port") != api_port or
                cfg.get("http", {}).get("host") != "127.0.0.1" or
                cfg.get("minecraft", {}).get("port") != paper_port or
                cfg.get("minecraft", {}).get("host") != "127.0.0.1"):
            p.error("api config must match selected dedicated loopback Paper/API ports")
        allowed_users = cfg.get("auth", {}).get("allowedUsernames")
        if isinstance(allowed_users, list) and username not in allowed_users:
            p.error("Bot username not present in isolated API allowlist")
        password = cfg.get("auth", {}).get("password")
        if not isinstance(password, str) or not password:
            p.error("Bot password missing")
        default_cfg = (ROOT / ".secrets/api_config.json").resolve()
        lock_root = ROOT if a.local_config.resolve() == default_cfg else a.local_config.resolve().parent.parent
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8]
    mc = Minecraft(api_url, token=token) if token else Minecraft(api_url)
    policy = None
    # Official mode uses its own account lock, without touching local Paper locks.
    with acquire_scenario_lock(lock_root):
        try:
            if token is None:
                mc.login_local(username, password)
            if a.expected_server:
                connected = mc.call("/status", method="GET").get("result") or {}
                if connected.get("server") != a.expected_server or connected.get("ready") is not True:
                    raise ServiceError("wrong_server")
            if a.official and a.expected_server == "survivaltest":
                mc._agent_v4_shaft_route_file = lock_root / "official_shaft_route.json"
                mc._agent_v4_shelter_file = lock_root / "official_shelter.json"
            if a.policy_mode == "v5":
                from .policy_v5 import V5TeacherPolicy
                policy = V5TeacherPolicy(provider=a.teacher_provider, model_root=a.model_root)
            else:
                policy = DeathAwareTeacherPolicy(provider=a.teacher_provider,
                                                 model_root=a.model_root)
            recorder = DistillRecorder(run_id, a.runs_root, prompt_version=getattr(policy, "prompt_version", None))
            record_stage(recorder, "run_started", server_mode="external" if a.official else "isolated",
                         provider=a.teacher_provider, model=getattr(policy, "model", None),
                         policy_mode=a.policy_mode)
            runner = AgentV4Runner(
                mc, policy, recorder,
                relogin=(lambda: mc.login_local(username, password)) if token is None else None)
            # Snapshot initial advancements before any decision.
            try:
                runner.observe()
                runner.compact(runner.latest_obs)
                runner.advancements_initial = runner.advancement_ids()
                runner.advancements_final = set(runner.advancements_initial)
            except ServiceError:
                pass
            summary = runner.run(max_seconds=duration, max_actions=action_limit)
            summary["gate"] = a.gate if not a.official else None
            summary["server_mode"] = "official" if a.official else "isolated"
            if a.official:
                summary["auth_mode"] = "saved_token" if token else "password_login"
            dest = a.runs_root/run_id
            (dest/"events.jsonl").touch(exist_ok=True)
            trace = dest/"distill_steps.jsonl"
            # The teacher may fail before the very first decision is recorded.
            # A zero-step run still needs a complete diagnostic summary.
            trace.touch(exist_ok=True)
            rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
            summary["acceptance"] = (
                {"status": "diagnostic_only", "gate_enforced": False} if a.official
                else assess_gate(a.gate, summary, rows))
            write_diagnostic_report(summary, rows, dest)
            (dest/"summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
            if not a.official:
                write_gate_report(a.gate, summary, dest)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
        finally:
            if policy:
                policy.close()
            mc.close()


if __name__ == "__main__":
    main()

