"""Transactional excavation when a requested ore is a saved route support."""
from __future__ import annotations

import math
import time

from .block_physics import is_hazard, is_passable, is_supportive
from .mining import escape_protected
from .world_ops import best_tool, live_inventory, pick_filler, pos3, read_block


def mine_support_ore(ex, mc, target, material, *, deadline=None):
    """Move to a proven side stance, collect, then restore the exact support.

    This never treats a failed pickup as permission to bury an item. Failures
    after a dig expose the actual gap; no speculative success is recorded.
    """
    target = [math.floor(v) for v in target]
    progress = {"pos": target, "block": material, "support_restored": False,
                "pickup_verified": False, "gained": {}, "breach_pos": None}
    budget = min(deadline or ex.started + 26,
                 getattr(mc, "_agent_v4_run_deadline", float("inf")))

    def fail(detail, error="blocked_or_unreachable"):
        progress["detail"] = detail
        return ex.end(False, progress, error)

    if not material.endswith("_ore") or not escape_protected(mc, target):
        return fail("not_a_recorded_support_ore", "invalid_args")
    stock = live_inventory(ex)
    tool, filler = best_tool(stock, material), pick_filler(stock)
    if not tool:
        return fail("support_ore_tool_unavailable")
    if not filler:
        return fail("support_ore_filler_unavailable")
    status = ex.call("/status", method="GET")
    here = status.get("pos")
    if (not pos3(here) or
            status.get("ready") is False or status.get("busy") or
            any(status.get(k) for k in ("in_water", "submerged", "in_lava", "on_fire"))):
        return fail("support_ore_stance_unsafe", "hazard_detected")
    if math.dist(here, [target[0] + .5, target[1] + .5, target[2] + .5]) > 4.5:
        return fail("support_ore_too_far")
    above = read_block(ex, [target[0], target[1] + 1, target[2]])
    if not above or is_hazard(above) or above in (
            "water", "flowing_water", "sand", "red_sand", "gravel"):
        return fail("support_ore_overhead_unsafe", "hazard_detected")

    y = math.floor(here[1])
    offsets = ((1, 0), (-1, 0), (0, 1), (0, -1))
    adjacent = [[target[0] + dx, y, target[2] + dz] for dx, dz in offsets]
    adjacent.sort(key=lambda p: math.dist(here, [p[0] + .5, p[1], p[2] + .5]))
    stand = None
    for cell in adjacent:
        if time.monotonic() > budget - 8:
            return fail("support_ore_budget")
        floor = read_block(ex, [cell[0], cell[1] - 1, cell[2]])
        feet = read_block(ex, cell)
        head = read_block(ex, [cell[0], cell[1] + 1, cell[2]])
        if (is_supportive(floor, allow_canopy=False) and
                all(is_passable(block) and block not in ("seagrass", "tall_seagrass")
                    for block in (feet, head))):
            stand = cell
            break
    if stand is None:
        return fail("support_ore_no_safe_side_stand", "hazard_detected")
    destination = [stand[0] + .5, stand[1], stand[2] + .5]
    if math.dist(here, destination) > .65:
        ex.call("/move_to", {"x": destination[0], "y": destination[1],
                              "z": destination[2], "range": 0,
                              "allow_partial": False, "timeout": 5500})
    status = ex.call("/status", method="GET")
    at = status.get("pos")
    if (not pos3(at) or status.get("busy") or status.get("ready") is False or
            math.dist(at, destination) > .75 or
            any(status.get(k) for k in ("in_water", "submerged", "in_lava", "on_fire"))):
        return fail("support_ore_side_stand_unverified", "hazard_detected")
    progress["safe_stand"] = stand
    if read_block(ex, target) != material:
        return fail("support_ore_changed")
    if time.monotonic() > budget - 5:
        return fail("support_ore_budget")

    before = live_inventory(ex)
    ex.call("/equip", {"item": tool, "slot": "hand"})
    try:
        ex.call("/dig", {"pos": target, "collect": False})
    except Exception:
        progress["possible_breach_pos"] = target[:]
        return fail("support_ore_dig_outcome_unknown")
    if not is_passable(read_block(ex, target, refresh=True)):
        return fail("support_ore_dig_unverified")
    progress["breach_pos"] = target[:]
    # The adjacent stand is within normal item pickup reach. Never step
    # into the newly opened support hole just to chase its drop.
    from .resource_runtime import _DROPS
    drop = _DROPS.get(material, material)
    for _ in range(2):
        stock = live_inventory(ex)
        gained = ({drop: stock[drop] - before.get(drop, 0)}
                  if stock.get(drop, 0) > before.get(drop, 0) else {})
        if gained:
            progress["gained"] = gained
            progress["pickup_verified"] = True
            break
    if not progress["pickup_verified"]:
        return fail("support_ore_drop_unverified")
    if time.monotonic() > budget - 2:
        return fail("support_ore_refill_budget")
    # Re-probe the exact gap; a surprising block change is not ours to
    # overwrite. Never attempt placement in an occupied player cell.
    if (not is_passable(read_block(ex, target, refresh=True)) or
            tuple(math.floor(v) for v in at) == tuple(target)):
        return fail("support_ore_refill_stance_changed")
    ex.call("/equip", {"item": filler, "slot": "hand"})
    try:
        ex.call("/place", {"item": filler, "x": target[0],
                            "y": target[1], "z": target[2]})
    except Exception:
        return fail("support_ore_refill_outcome_unknown")
    if read_block(ex, target, refresh=True) != filler:
        return fail("support_ore_refill_unverified")
    progress.update(support_restored=True, breach_pos=None, filler=filler)
    return ex.end(True, progress)
