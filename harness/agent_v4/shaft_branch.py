"""Verify that a newly cut side branch can climb back onto the main stair."""
from __future__ import annotations

import math
import time

from .mining import escape_protected
from .reachability import cache_for
from .staircase import ascend_staircase


def verify_branch_return(client, mc, entry, anchor, stock, reflex_cb, start):
    """Check real reverse travel once at the junction, not every mine step."""
    result = {"return_anchor": list(anchor), "branch_entry_pos": list(entry),
              "return_access": "unverified", "upward_recovery": None}
    deadline = min(start + 35, getattr(mc, "_agent_v4_run_deadline", float("inf")))

    def status():
        state = (client.call("/status", method="GET").get("result") or {})
        pos = state.get("pos")
        if (not isinstance(pos, (tuple, list)) or len(pos) != 3 or
                any(type(v) not in (int, float) for v in pos) or
                state.get("busy") or state.get("ready") is False or
                any(state.get(k) for k in ("in_water", "submerged", "in_lava"))):
            raise RuntimeError("branch_stance_unverified")
        return pos

    def walk(target):
        if time.monotonic() > deadline - 2 or (reflex_cb and reflex_cb()):
            raise RuntimeError("branch_return_budget")
        try:
            client.call("/move_to", {
                "x": target[0] + .5, "y": target[1],
                "z": target[2] + .5, "range": 0,
                "allow_partial": False, "timeout": 4500})
        except Exception as exc:
            result["movement_error"] = str(getattr(exc, "code", None) or exc)[:80]
        at = status()
        return math.dist(at, [target[0] + .5, target[1], target[2] + .5]) <= 1

    try:
        if not walk(anchor):
            at = status()
            if anchor[1] <= at[1] + .6:
                raise RuntimeError("branch_junction_unreached")
            dx, dz = anchor[0] - at[0], anchor[2] - at[2]
            preferred = ((1 if dx > 0 else -1, 0) if abs(dx) >= abs(dz)
                         else (0, 1 if dz > 0 else -1))
            ascent = ascend_staircase(
                client, at, anchor[1], stock, cache_for(mc, at), reflex_cb,
                max_steps=2, underground=True, allow_hand_dig=True,
                hand_soil_only=True,
                protected=lambda p: escape_protected(mc, p),
                deadline=deadline, prefer_dir=preferred)
            result["upward_recovery"] = {
                "ok": ascent.get("ok"), "error": ascent.get("error"),
                "steps_completed": ascent.get("steps_completed", 0)}
            if not ascent.get("ok") or not walk(anchor):
                raise RuntimeError(ascent.get("error") or "branch_junction_unreached")
        # Verify that the newly cut branch remains enterable after reverse
        # travel; don't leave the bot in an unknown half-completed state.
        if not walk(entry):
            raise RuntimeError("branch_reentry_unverified")
        result["return_access"] = "verified"
    except Exception as exc:
        result["detail"] = str(getattr(exc, "code", None) or exc)[:90]
    return result
