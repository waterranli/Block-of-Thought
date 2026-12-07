"""Reconnect a displaced miner to a verified uphill shaft waypoint."""
from __future__ import annotations

import math
import time

from .mining import escape_protected
from .reachability import cache_for
from .shaft_route import shaft_for
from .staircase import ascend_staircase
from .terrain import is_underground
from .world_ops import live_inventory
from .world_runtime import _MiningWorldClient


def try_shaft_rejoin(ex, mc, obs, pos, targets, reflex_cb, route_error):
    """Try a bounded physical stair; never infer a route from proximity alone.

    None means there is no safe, verified uphill anchor to attempt. The caller
    retains its original causal failure in that case.
    """
    route = shaft_for(mc)
    if not route or time.monotonic() > ex.started + ex.nav_seconds - 7:
        return None
    candidates = [p for p in targets
                  if p[1] > pos[1] + .6 and math.dist(p, pos) <= 8]
    if not candidates:
        return None
    anchor = min(candidates, key=lambda p: math.dist(p, pos))
    status = ex.call("/status", method="GET")
    here = status.get("pos")
    if (not isinstance(here, (list, tuple)) or len(here) != 3 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in here)):
        return ex.end(False, {"detail": "shaft_rejoin_position_unknown",
                              "target_waypoint": anchor}, "blocked_or_unreachable")
    if (status.get("busy") or status.get("ready") is False or
            any(status.get(k) for k in ("in_water", "submerged", "in_lava"))):
        return ex.end(False, {"detail": "shaft_rejoin_unsafe_stance",
                              "target_waypoint": anchor}, "blocked_or_unreachable")
    if math.dist(here, pos) > 1.5:
        return ex.end(False, {"detail": "shaft_rejoin_position_changed",
                              "target_waypoint": anchor, "to": here}, "blocked_or_unreachable")
    dx, dz = anchor[0] - here[0], anchor[2] - here[2]
    if max(abs(dx), abs(dz)) > .5:
        preferred = ((1 if dx > 0 else -1, 0) if abs(dx) >= abs(dz)
                     else (0, 1 if dz > 0 else -1))
    else:
        heading = route.get("direction")
        preferred = (-heading[0], -heading[1]) if (
            isinstance(heading, (list, tuple)) and len(heading) == 2) else None
    target_y = min(anchor[1], math.floor(here[1]) + 6)
    stock = live_inventory(ex)
    ug = is_underground((obs.get("player") or {}))
    result = ascend_staircase(
        _MiningWorldClient(ex), here, target_y, stock,
        cache_for(mc, here), reflex_cb, max_steps=6,
        underground=ug,
        allow_hand_dig=True, hand_soil_only=True,
        protected=lambda p: escape_protected(mc, p),
        deadline=ex.started + ex.nav_seconds, prefer_dir=preferred)
    if (not result.get("ok") and result.get("error") == "need_better_tool" and
            ug and time.monotonic() < ex.started + ex.nav_seconds - 5):
        result = ascend_staircase(
            _MiningWorldClient(ex), here, min(anchor[1], math.floor(here[1]) + 3), stock,
            cache_for(mc, here), reflex_cb, max_steps=3,
            underground=True, allow_hand_dig=True, hand_soil_only=False,
            protected=lambda p: escape_protected(mc, p),
            deadline=ex.started + ex.nav_seconds, prefer_dir=preferred)
    verified = ex.call("/status", method="GET")
    end = verified.get("pos")
    climbed = (end[1] - here[1] if isinstance(end, (list, tuple)) and
               len(end) == 3 and type(end[1]) in (int, float) else 0)
    safe = not any(verified.get(k) for k in ("in_water", "submerged", "in_lava"))
    ok = result.get("ok") and safe and climbed >= .7
    progress = {**result, "shaft_return": True, "target_waypoint": anchor,
                "attempted_recovery": "ascend_staircase",
                "shaft_return_failure": route_error,
                "to": end, "climbed": max(0, round(climbed, 3)),
                "surface_reached": None, "escaped": None,
                "navigation_status": "progress" if ok else "blocked",
                "stair_error": result.get("error"),
                "detail": "shaft_rejoin_progress" if ok else
                          (result.get("error") or "shaft_rejoin_unverified")}
    return ex.end(bool(ok), progress, None if ok else
                  (result.get("error") or "blocked_or_unreachable"))
