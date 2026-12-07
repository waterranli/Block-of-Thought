"""V4 resilient gate main loop: status, respawn, dispatch and persisted steps."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import threading
import time

from .advancement_guide import parse_completed
from .decision_cycle import choose_next_decision
from .obs_builder import build_compact_state
from .recorder import assess_gate, summarize_run, record_skill_dispatch, record_stage
from .run_loop import run_agent_loop
from .reachability import cache_for
from .reflex import ReflexController, WaterSafetyMixin
from .recovery import DeathAwareTeacherPolicy, _valid_recovery, normalize_last_death
from .schema import detect_stuck_warning, progress_checkpoint, normalize_error
from .skills_resource import RESOURCE_SKILLS
from .skills_world import WORLD_SKILLS
from .shaft_route import mark_shaft_needs_recheck
from .world_memory import on_death as invalidate_working_task, note_step as note_world_step
from .terrain import reset_terrain
from .shelter import clear_emergency_shelter
try:
    from shared.core import Minecraft, ServiceError
except ImportError:
    from harness.shared.core import Minecraft, ServiceError

RECOVERY_ERRORS = {"dead", "not_ready", "not_ready_or_dead", "wrong_server", "busy"}
AUTH_ERRORS = {"invalid_token", "not_connected"}
SKILLS = {**WORLD_SKILLS, **RESOURCE_SKILLS}
def _code(exc):
    return str(getattr(exc, "code", None) or type(exc).__name__)

def _failed(skill, error, *, calls=0, elapsed=0, progress=None):
    code, detail = normalize_error(error)
    return {"ok": False, "skill": skill, "progress": {**(progress or {}), **({"detail": detail} if detail else {})}, "error": code, "api_calls": calls, "elapsed_s": max(0., elapsed)}
class AgentV4Runner(WaterSafetyMixin):
    def __init__(self, mc, policy, recorder, *, goal="优先生存并推进原版Advancement",
                 reflex=None, poll_s=0.5, ready_timeout_s=30, relogin=None):
        self.mc, self.policy, self.recorder = mc, policy, recorder
        self.goal, self.reflex = goal, reflex or ReflexController()
        self.poll_s, self.ready_timeout_s = poll_s, ready_timeout_s
        self.scan_memory = {}
        self.recent_steps = []
        self.reflex_events = []
        self.last_seq = 0
        self.latest_obs = {}
        self.death_count = 0
        self.seen_deaths = None
        self.death_signature = None
        self.collected_deaths = set()
        self.last_death = None
        self._previous_submerged = False
        self._last_death_submerged = False
        self.errors = Counter()
        self.events = []
        self.step_count = 0
        self.advancements_initial = set()
        self.advancements_final = set()
        self._in_ready_wait = False
        self.relogin = relogin
        self._relogin_attempts = 0
        self._water_posture = False
        self._water_watch_stop = threading.Event()
        self._water_watch_thread = None
        self._last_water_stop = 0.
        self._water_escape_active = False; self._water_escape_turn = 0; self._water_swim_stalls = 0
        self._waiting_for_dawn = False
        self.policy_mode = "v5" if hasattr(policy, "get_agent_memory") else "v4"
    def event(self, kind, **kw):
        row = {"kind": kind, "time": datetime.now(timezone.utc).isoformat(), **kw}
        self.events.append(row)
        self.events = self.events[-100:]
        record_stage(self.recorder, kind, **kw)
        return row
    def _invalidate(self):
        self._water_posture = False  # server resets posture on death/respawn
        clear_emergency_shelter(self.mc)
        self._water_escape_active = False
        self._water_escape_turn = 0; self._water_swim_stalls = 0
        self.scan_memory.clear()
        cache_for(self.mc).reset(); __import__("agent_v4.trail_memory", fromlist=["trail_for"]).trail_for(self.mc).protected_treads.clear()
        # Death invalidates navigation access, not observed world geography.
        mark_shaft_needs_recheck(self.mc)
        invalidate_working_task(self.mc)
        reset_terrain(self.mc)
        self.recent_steps.clear()  # includes old entity IDs and positions
        if hasattr(self.policy, "on_death"): self.policy.on_death()
        self.reflex_events.clear()
        self.latest_obs = {}
        self.last_seq = 0
        for key in ("_agent_v4_adv_cache", "_agent_v4_stage", "_agent_v4_night_cover_cache"):
            if hasattr(self.mc, key):
                delattr(self.mc, key)
        self.event("death_cache_invalidated")
    def _track_status(self, status):
        from .runner_death import track_death_status
        track_death_status(self, status)

    def status(self):
        status = self.mc.call("/status", method="GET").get("result") or {}
        self._track_status(status)
        return status
    def wait_ready(self):
        """On death: poll status every 0.5s up to 30s; preserve login token."""
        self._in_ready_wait = True
        try:
            deadline = time.monotonic() + self.ready_timeout_s
            while time.monotonic() <= deadline:
                try:
                    state = self.status()
                    if state.get("alive") is True and state.get("ready") is True:
                        self.event("ready", death_count=self.death_count)
                        return True
                except Exception as exc:
                    code = _code(exc)
                    self.errors[code] += 1
                    if code == "invalid_token" and self.relogin and self._relogin_attempts < 2:
                        self._relogin_attempts += 1
                        try:
                            self.relogin()
                            self.seen_deaths = None
                            self.last_death = None
                            self._previous_submerged = False
                            self._last_death_submerged = False
                            self.death_signature = None
                            self._invalidate()
                            self.event("reauthenticated", attempt=self._relogin_attempts)
                            continue
                        except Exception as login_error:
                            self.errors["relogin_" + _code(login_error)] += 1
                    if code in AUTH_ERRORS:
                        self.event("session_disconnected", code=code)
                        return False
                time.sleep(self.poll_s)
            self.event("respawn_wait_timeout")
            return False
        finally:
            self._in_ready_wait = False
    def observe(self):
        raw = self.mc.observe(goal=self.goal, history=[], previous_events_seq=self.last_seq)
        self.last_seq = int(raw.get("_last_seq") or self.last_seq)
        self._track_status(raw.get("player") or {})
        self.latest_obs = raw
        return raw
    def advancement_ids(self):
        cache = getattr(self.mc, "_agent_v4_adv_cache", {})
        return set(cache.get("completed") or ()) if isinstance(cache, dict) else set()
    def compact(self, raw):
        state = build_compact_state(
            self.mc, raw, self.recent_steps, self.scan_memory, self.reflex_events,
            detect_stuck_warning(self.recent_steps), self.step_count, v5_mode=self.policy_mode == "v5")
        state["last_death"] = normalize_last_death(
            self.last_death, collected=self.death_signature in self.collected_deaths,
            submerged_at_death=self._last_death_submerged)
        return state

    def safety_cb(self):
        status = self.status()
        if status.get("alive") is not True or status.get("ready") is not True:
            raise ServiceError("not_ready_or_dead")
        status, water_events = self.water_rescue(status)
        if water_events:
            self.reflex_events.extend(water_events)
            if any(e["kind"] in {"drowning_rescue", "water_rescue_incomplete"}
                   for e in water_events):
                # Stop the current task after a submerged-to-air rescue.
                return water_events
        entities = (self.mc.call("/get_entities", {"radius": 12,
                    "types": ["hostile"]}).get("result") or {}).get("entities") or []
        obs = {**self.latest_obs, "player": status, "nearby_entities": entities}
        self.latest_obs, events = self.reflex.tick(self.mc, obs, water_managed=True)
        self.reflex_events.extend(events)
        return events
    def dispatch(self, decision, raw, state):
        name, args = decision.get("skill"), decision.get("args") or {}
        if name == "interact_world" and args.get("action") == "recover_corpse":
            if not _valid_recovery(decision, state):
                return _failed(name, "invalid_corpse_recovery")
            result = WORLD_SKILLS["interact_world"](
                self.mc, {**raw, "last_death": state.get("last_death")},
                args, reflex_cb=self.safety_cb)
            err = result.get("error")
            transient = err in ("timeout", "interrupted_by_danger", "timeout_unknown_outcome", "transport_or_json_error", "busy")
            tries = getattr(self, "_corpse_tries", None) or {}
            self._corpse_tries = tries
            if not result.get("ok") and transient and tries.get(self.death_signature, 0) < 1:
                tries[self.death_signature] = tries.get(self.death_signature, 0) + 1
                self.event("corpse_recovery_retryable", error=err, attempt=tries[self.death_signature])
            else:
                self.collected_deaths.add(self.death_signature)
                if not result.get("ok"):
                    self.event("corpse_recovery_abandoned", error=err)
            return result
        skill_fn = SKILLS.get(name)
        if skill_fn is None:
            return _failed(str(name), "unknown_skill")
        try:
            result = skill_fn(self.mc, {**raw,"_v5_mode":self.policy_mode=="v5","player":{**(raw.get("player") or {}),"terrain":(state.get("player") or {}).get("terrain")}}, args, reflex_cb=self.safety_cb)
        except Exception as exc:
            result = _failed(name, _code(exc))
        if not isinstance(result, dict) or result.get("skill") != name:
            return _failed(name, "invalid_skill_result")
        progress=result.get("progress") or {}
        if (progress.get("dug_blocks") or progress.get("placed_blocks") or
                name=="mine_down" and progress.get("steps_completed") or
                name=="gather_block" and result.get("ok") and progress.get("gained") or
                name=="interact_world" and result.get("ok") and args.get("action") in ("place","setup_shelter","use_block")):
            cache_for(self.mc).clear_paths()
        return result
    def step(self):
        self._waiting_for_dawn = False
        try:
            status = self.status()
            if status.get("alive") is not True or status.get("ready") is not True:
                self.wait_ready()
                return None
            deaths_at_start = self.death_count
            raw = self.observe()
            ready = self.status()
            if ready.get("alive") is not True or ready.get("ready") is not True:
                self.wait_ready()
                return None
            player = raw.get("player") or {}
            if (player.get("submerged") is True or
                    player.get("in_water") is True or self._water_posture or
                    cache_for(self.mc).water_active):
                status, water_events = self.water_rescue(raw["player"])
                self.reflex_events.extend(water_events)
                # Surface swimming must remain under explore_move control;
                # emergency swimming is reserved for actual submersion.
                if status.get("submerged") is True:
                    if getattr(self, "_water_swim_stalls", 0) < 3:
                        escape_event = self.emergency_swim(status)
                        self.reflex_events.append(escape_event)
                        moved = escape_event.get("moved") if isinstance(escape_event, dict) else 0
                        if isinstance(escape_event, dict) and (escape_event.get("submerged") is not True or (isinstance(moved, (int, float)) and moved >= 1.2)):
                            self._water_swim_stalls = 0
                        else:
                            self._water_swim_stalls = getattr(self, "_water_swim_stalls", 0) + 1
                        return None
                    self.reflex_events.append(self.event("water_escape_circuit_breaker", stalls=self._water_swim_stalls, pos=status.get("pos")))
                    self._water_swim_stalls = 0
                else:
                    self._water_swim_stalls = 0
                raw = self.observe()
            raw, events = self.reflex.tick(self.mc, raw, water_managed=True)
            self.latest_obs = raw
            self.reflex_events.extend(events)
            compact = self.compact(raw)
            before = self.advancement_ids()
            decision = choose_next_decision(self, raw, compact, events)
            if decision is None:
                return None
            result = record_skill_dispatch(self.recorder, self.step_count,
                                           self.dispatch, decision, raw, compact)
            if hasattr(self.policy, "on_step_result"): self.policy.on_step_result(decision, result)
            note_world_step(self.mc, (compact.get("player") or {}).get("dimension"), decision, result)
            if result.get("error") in RECOVERY_ERRORS or result.get("progress", {}).get("detail") in RECOVERY_ERRORS:
                self.wait_ready()
            try:
                self.observe()
                response = self.mc.call("/advancements", {
                    "status": "completed", "include_recipes": False})
                self.advancements_final = parse_completed(response.get("result") or {})
            except Exception as exc:
                code = _code(exc)
                self.errors[code] += 1
                if code in RECOVERY_ERRORS:
                    self.wait_ready()
                self.advancements_final = self.advancement_ids()
            row = self.recorder.log_step(
                step_idx=self.step_count, compact_state=compact,
                raw_model_output=None if decision.get("source") in ("night_phase","resource_phase") else getattr(self.policy, "last_raw_model_output", None),
                parsed_decision=decision, skill_result=result,
                advancements_before=before, advancements_after=self.advancements_final,
                reflex_events=self.reflex_events[-8:])
            self.reflex_events.clear()
            if self.death_count == deaths_at_start:
                self.recent_steps.append({"skill": decision["skill"], "args": decision["args"],
                                          "ok": result.get("ok"), "error": result.get("error"),
                                          "progress": result.get("progress"),
                                          "fallback": result.get("fallback"),
                                          "fallback_reason": result.get("fallback_reason"),
                                          "checkpoint": progress_checkpoint(
                                              self.latest_obs, self.advancements_final)})
                self.recent_steps = self.recent_steps[-8:]
                found = (result.get("progress") or {}).get("found")
                if decision["skill"] == "scan_surroundings" and isinstance(found, dict):
                    self.scan_memory = {"found": found}
            else:
                # This step may carry pre-death entity IDs: retain them in the
                # immutable audit row, never in new policy memory.
                self.recent_steps.clear()
                self.scan_memory.clear()
            self.step_count += 1
            return row
        except Exception as exc:
            if getattr(exc, "model_unavailable", False):
                raise
            code = _code(exc)
            self.errors[code] += 1
            self.event("step_error", code=code)
            if code in RECOVERY_ERRORS:
                self.wait_ready()
            return None

    def run(self, *, max_seconds, max_actions, stop_condition=None):
        return run_agent_loop(self, max_seconds=max_seconds, max_actions=max_actions, stop_condition=stop_condition, summarize=summarize_run)
from .gate_cli import main

if __name__ == "__main__":
    main()
