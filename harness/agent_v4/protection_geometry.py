"""Minimal standing-foot and verified main-shaft tread protection.

No home-memory footprint or inferred structure is a mining exclusion zone.
"""
from __future__ import annotations

import math


def _point(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v)
                   for v in value)):
        return None
    return tuple(math.floor(v) for v in value)


def escape_protection_reason(mc, point):
    """Protect only the current sole footing and recorded verified stair treads."""
    from .shaft_route import shaft_for, nearest_trunk_cell

    point = _point(point)
    if point is None:
        return None

    route = shaft_for(mc)
    if route and route.get("verification") == "verified":
        support = [point[0], point[1] + 1, point[2]]
        if nearest_trunk_cell(mc, support, radius=.6) is not None:
            return "verified_route_support"
    # Shared Minecraft.call remembers actual /status positions; simple fake
    # worlds expose .pos instead. Never issue a network read from a predicate.
    stance = _point(getattr(mc, "_agent_v4_last_player_pos", None))
    if stance is None:
        stance = _point(getattr(mc, "pos", None))
    if stance is not None and point == (stance[0], stance[1] - 1, stance[2]):
        return "underfoot_support"
    return None
