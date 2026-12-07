"""Preparation guard and optional audit hooks. No model or game calls originate here."""
from __future__ import annotations
import json, os, pathlib, re, time, uuid
from datetime import datetime, timezone
PRIVATE_KEYS={"authorization","password","api_key","token","access_token","refresh_token"}
def clean(value):
    if isinstance(value,dict):
        return {str(k):("[REDACTED]" if str(k).lower() in PRIVATE_KEYS else clean(v)) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    return value
def require_ready(root,opts):
    cfg=json.loads((pathlib.Path(root)/"config/experiment.json").read_text(encoding="utf-8"))
    if cfg.get("allow_run") is not True:raise RuntimeError("preparation_only: allow_run=false")
    if not isinstance(cfg.get("goal"),str) or not cfg["goal"].strip():raise RuntimeError("goal_not_configured")
    if cfg["goal"] != opts.goal:raise RuntimeError("goal_differs_from_experiment_config")
    expected_url=f'http://127.0.0.1:{cfg["services"]["api_port"]}/api/v1'
    if getattr(opts,"api_url",None)!=expected_url:raise RuntimeError("unexpected_game_api")
    if pathlib.Path(getattr(opts,"config","")).resolve()!=(pathlib.Path(root)/".secrets/api_config.json").resolve():
        raise RuntimeError("unexpected_private_config")
    if getattr(opts,"username",None)!=cfg["services"]["bot_username"]:raise RuntimeError("unexpected_bot")
    if getattr(opts,"teacher_provider",None)!=cfg["teacher"]["provider"]:raise RuntimeError("unexpected_teacher_provider")
    for key in ("max_seconds","max_actions","max_pro","max_safety_actions"):
        value=cfg.get("budgets",{}).get(key)
        if type(value) is not int or value<=0 or getattr(opts,key,None)!=value:
            raise RuntimeError("budget_not_configured_or_mismatched:"+key)
    if not cfg.get("evaluation",{}).get("success_checks"):raise RuntimeError("success_checks_not_configured")
    from .episode_goal import task_options
    opts.task = task_options(cfg.get("task"))
    if opts.task["mode"] == "episode" and not any(
        isinstance(c, dict) and c.get("type") == "survive_until_next_dawn"
        for c in cfg["evaluation"]["success_checks"]
    ):
        raise RuntimeError("day_survival_check_not_configured")
def audit_dir():
    raw=os.environ.get("MC_EXPERIMENT_AUDIT_DIR")
    if not raw:return None
    p=pathlib.Path(raw).resolve()
    root=pathlib.Path(__file__).resolve().parents[2]
    # A git-archived batch worker cannot write inside its immutable code
    # snapshot. Allow only the dedicated per-run audit directory under the
    # batch state root, in addition to the historical local runs/ location.
    batch=pathlib.Path(os.environ.get(
        "MC_BATCH_ROOT", "/root/lsm-workspace/mc-batch-state")).resolve()
    is_batch=(p.name=="audit" and p.parent.parent==batch/"jobs" and
              re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,78}",p.parent.name))
    if not (p.is_relative_to((root/"runs").resolve()) or is_batch):
        raise ValueError("audit_path_outside_runs")
    p.mkdir(parents=True,exist_ok=True,mode=0o700)
    return p
def write_private(path,data):
    raw=json.dumps(clean(data),ensure_ascii=False,indent=2)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w",encoding="utf-8") as out:out.write(raw+"\n")
def model_request(payload,url,timeout):
    root=audit_dir()
    if root is None:return None
    call_id=uuid.uuid4().hex
    write_private(root/(call_id+".request.json"),{"call_id":call_id,"timestamp":datetime.now(timezone.utc).isoformat(),
                  "url":url,"timeout_s":timeout,"payload":payload})
    return call_id
def model_response(call_id,response):
    if call_id is None:return
    root=audit_dir()
    write_private(root/(call_id+".response.json"),{"call_id":call_id,"timestamp":datetime.now(timezone.utc).isoformat(),
                  "status_code":response.status_code,"body":response.text})
def model_error(call_id,code):
    if call_id is None:return
    root=audit_dir();path=root/(call_id+".error.json")
    if not path.exists():write_private(path,{"call_id":call_id,"error_code":code})
def audited_minecraft(base):
    class AuditedMinecraft(base):
        def call(self,path,body=None,*,method="POST"):
            root=audit_dir()
            if root is None:return super().call(path,body,method=method)
            started=time.monotonic();result=None;error=None
            try:
                result=super().call(path,body,method=method);return result
            except Exception as exc:
                error=getattr(exc,"code",type(exc).__name__);raise
            finally:
                from .core import READ_ONLY_ENDPOINTS
                record={"timestamp":datetime.now(timezone.utc).isoformat(),"path":path,"method":method,
                        "kind":"read" if path in READ_ONLY_ENDPOINTS else "session" if path.startswith("/auth/") else "action",
                        "body":body,"response":result,"error_code":error,"elapsed_s":time.monotonic()-started,
                        "dispatched":getattr(self,"_call_dispatched",None)}
                fd=os.open(root/"api_calls.jsonl",os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
                with os.fdopen(fd,"a",encoding="utf-8") as out:out.write(json.dumps(clean(record),ensure_ascii=False)+"\n")
    return AuditedMinecraft

def verify_initial(root,obs):
    import math
    manifest=json.loads((pathlib.Path(root)/"config/baseline_manifest.json").read_text(encoding="utf-8"))
    expected=manifest["initial_observation"]
    p=obs.get("player",{});e=expected["player"]
    if any(type(p.get(k)) is int and p[k] > 0 for k in ("death_count", "respawn_count")):
        raise RuntimeError("initial_death_or_respawn_observed")
    if p.get("alive") is not True or p.get("dimension")!=e.get("dimension"):
        raise RuntimeError("initial_world_or_alive_mismatch")
    if p.get("health")!=e.get("health") or p.get("food")!=e.get("food"):
        raise RuntimeError("initial_health_or_food_mismatch")
    if not isinstance(p.get("pos"),list) or math.dist(p["pos"],e["pos"])>.75:
        raise RuntimeError("initial_position_mismatch")
    def counts(value):
        result={}
        for item in value:
            result[item["name"]]=result.get(item["name"],0)+item["count"]
        return result
    if counts(obs.get("inventory",[]))!=counts(expected["inventory"]):
        raise RuntimeError("initial_inventory_mismatch")
    if p.get("submerged")!=e.get("submerged"):raise RuntimeError("initial_submerged_mismatch")
