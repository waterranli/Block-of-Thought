"""V5 world runtime: extracted Layer-2 execution logic."""
from __future__ import annotations

import math
import time

from .schema import normalize_error
from .world_ops import pos3 as _pos3


# Re-exports in legacy entry modules preserve old import paths.

_SAFE_INTERRUPTS = {"drowning_rescue", "fire_water", "fire_retreat",
                    "hostile_retreat"}
_SURVIVAL_SKILL_INTERRUPTS = frozenset({"fire_water", "fire_retreat"})
_READ_ONLY_PATHS = frozenset({"/get_block", "/status", "/inventory", "/find_blocks",
                              "/get_entities", "/events", "/advancements", "/recipe/lookup"})
_READ_SAFETY_INTERVAL_S = 1.5

def _number(n):
    return isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n)

def _error(exc: Exception) -> str:
    return str(getattr(exc, "code", None) or (str(exc) if isinstance(exc, RuntimeError) and str(exc) else type(exc).__name__))

class _Interrupted(Exception):
    pass

class _Execution:
    def __init__(self, mc, skill: str, reflex_cb, *, interrupt_kinds=None):
        self.mc, self.skill, self.reflex_cb = mc, skill, reflex_cb
        self.interrupt_kinds = (_SAFE_INTERRUPTS if interrupt_kinds is None
                                else frozenset(interrupt_kinds))
        self.calls = 0
        self.started = time.monotonic()
        self._last_safety_check = None
        self.alerts: list[dict] = []

    def check_safety(self):
        if self.reflex_cb is None:
            return
        try:
            events = self.reflex_cb() or []
            self._last_safety_check = time.monotonic()
        except Exception as exc:
            self.alerts.append({"kind": "reflex_callback_error", "error": _error(exc)})
            raise _Interrupted("reflex_callback_error") from exc
        if not isinstance(events, list):
            self.alerts.append({"kind": "invalid_reflex_events"})
            raise _Interrupted("invalid_reflex_events")
        self.alerts.extend(e for e in events if isinstance(e, dict))
        if any(e.get("ok") is True and
               (e.get("kind") or e.get("type") or e.get("event")) in self.interrupt_kinds
               for e in events if isinstance(e, dict)):
            raise _Interrupted("interrupted_by_danger")

    def call(self, path, body=None, *, method="POST"):
        # Never retry an unknown outcome from a mutating action.
        mutating = path not in _READ_ONLY_PATHS
        if (mutating or self._last_safety_check is None or
                time.monotonic() - self._last_safety_check >= _READ_SAFETY_INTERVAL_S):
            self.check_safety()
        self.calls += 1
        try:
            response = self.mc.call(path, body, method=method) if method == "GET" else self.mc.call(path, body)
        finally:
            # A write with an unknown outcome can still have broken a saved
            # branch entrance. Never keep its old reverse-route guarantee.
            if path in ("/dig", "/place") and isinstance(body, dict):
                point = body.get("pos")
                if point is None and all(k in body for k in ("x", "y", "z")):
                    point = [body[k] for k in ("x", "y", "z")]
                if _pos3(point):
                    from .shaft_route import invalidate_branch_access
                    invalidate_branch_access(self.mc, point)
        if not isinstance(response, dict):
            raise ValueError("invalid_api_response")
        if response.get("ok") is False:
            err = response.get("error")
            raise RuntimeError(str(err.get("code") if isinstance(err, dict) else err))
        result = response.get("result")
        if result is not None and not isinstance(result, dict):
            raise ValueError("invalid_result")
        if mutating or (self._last_safety_check is not None and
                        time.monotonic() - self._last_safety_check >= _READ_SAFETY_INTERVAL_S):
            self.check_safety()
        return result or {}

    def end(self, ok: bool, progress=None, error=None):
        progress = dict(progress) if isinstance(progress, dict) else {}
        if self.alerts:
            progress["reflex_events"] = self.alerts
        canonical, detail = normalize_error(None if ok else (error or "no_progress"))
        if detail:
            progress.setdefault("detail", detail)
        return {"ok": bool(ok), "skill": self.skill, "progress": progress,
                "error": canonical,
                "api_calls": self.calls,
                "elapsed_s": round(max(0.0, time.monotonic() - self.started), 4)}

def _moved(start, end):
    if _pos3(start) and _pos3(end):
        return round(math.hypot(end[0] - start[0], end[2] - start[2]), 3)
    return 0.0

class _MiningWorldClient:
    """Expose the mining helper's API envelope through guarded world calls."""
    def __init__(self, ex):
        self.ex = ex

    def call(self, path, body=None, **kwargs):
        return {"result": self.ex.call(path, body, **kwargs)}

def _move_result(ex: _Execution, obs: dict, request: dict, progress=None):
    start = (obs.get("player") or {}).get("pos")
    out = ex.call("/move_to", request)
    finish = out.get("pos")
    # The API returns authoritative final position; an independent status
    # query is used only when the response omits it.
    if not _pos3(finish):
        finish = ex.call("/status", method="GET").get("pos")
    moved = _moved(start, finish)
    partial = out.get("partial") is True
    detail = {"from": start, "to": finish, "moved": moved, "partial": partial,
              "target": [request.get("x"), request.get("z")], **(progress or {})}
    if "dist" in out:
        detail["remaining_distance"] = out["dist"]
    if partial and moved < 3:
        return ex.end(False, detail, "partial_no_progress")
    if not _pos3(finish):
        return ex.end(False, detail, "movement_unverified")
    return ex.end(True, detail)
