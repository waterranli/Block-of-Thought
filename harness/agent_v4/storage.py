"""Conservative chest deposit policy: preserve survival gear before storing extras."""
from __future__ import annotations

import math

from .reflex import FOODS, item_counts

_MATERIAL = ("netherite", "diamond", "iron", "stone", "golden", "wooden")
_EXTRA_VALUABLE = {"diamond", "gold_ingot", "obsidian", "emerald"}
_BULK = {"stone", "dirt", "granite", "diorite", "andesite", "deepslate",
         "copper_ore", "deepslate_copper_ore", "raw_copper", "gravel"}
_TOOL_TYPES = ("pickaxe", "axe", "sword", "shovel", "hoe")
_ARMOR_SUFFIXES = ("helmet", "chestplate", "leggings", "boots")


def _planned_deposits(stock):
    deposit = {}
    # Explicit reserve amounts: never bank food, shield, or the sole best tool.
    reserved = {k: 0 for k in stock}
    for kind in _TOOL_TYPES:
        best = next((f"{material}_{kind}" for material in _MATERIAL
                     if stock.get(f"{material}_{kind}", 0)), None)
        if best:
            reserved[best] = 1
    for name, count in stock.items():
        if name in FOODS or name.startswith(("raw_", "cooked_")) and name.endswith(
                ("beef", "chicken", "mutton", "porkchop", "rabbit")):
            reserved[name] = count
        if name in ("shield", "arrow", "bow", "crossbow", "torch", "water_bucket"):
            reserved[name] = count
    wood_left = 16
    for name in sorted(stock, key=lambda n: (not n.endswith(("_log", "_stem")), n)):
        if name.endswith(("_log", "_stem", "_planks")):
            held = min(stock[name], wood_left)
            reserved[name] = held
            wood_left -= held
    for name, count in stock.items():
        if name == "iron_ingot":
            reserved[name] = 3
        elif name == "cobblestone":
            reserved[name] = 32
        elif name == "coal":
            reserved[name] = 16
        elif name in _BULK:
            reserved[name] = 64
        elif name in _EXTRA_VALUABLE:
            reserved[name] = 0
        elif name.endswith(("_log", "_stem", "_planks")):
            pass  # shared sixteen-block wood allowance, calculated above
        elif name.endswith(tuple("_" + suffix for suffix in _ARMOR_SUFFIXES)):
            reserved[name] = 0
        elif name.endswith(tuple("_" + kind for kind in _TOOL_TYPES)):
            pass  # best one of each tool type already reserved
        else:
            continue
        extra = count - reserved.get(name, 0)
        if extra > 0:
            deposit[name] = extra
    return deposit


def _chest_near(ex, home):
    result = ex.call("/find_blocks", {"types": ["chest"], "radius": 16, "limit": 20})
    options = [row for row in result.get("blocks") or []
               if isinstance(row, dict) and isinstance(row.get("pos"), list)
               and len(row["pos"]) == 3]
    if home:
        at_home = [row for row in options if math.dist(row["pos"], home) <= 6]
        if at_home:
            options = at_home
    options.sort(key=lambda row: float(row.get("dist") or 1e6))
    return options[0]["pos"] if options else None


def store_chest(mc, obs, args, *, reflex_cb=None):
    from .skills_world import _Execution, _Interrupted

    ex = _Execution(mc, "interact_world", reflex_cb)
    progress = {"stored": {}, "chest_pos": None}
    try:
        from .home_memory import current_home
        base = current_home(mc)
        if base:
            # A chest near another player's base is not automatically ours.
            candidate = (base.get("home_stations") or {}).get("chest")
            chest = list(candidate) if isinstance(candidate, list) and len(candidate) == 3 else None
            if chest and ex.call("/get_block", {"pos": chest}).get("name") != "chest":
                chest = None
        else:
            home = getattr(mc, "_agent_v4_home_pos", None)
            chest = _chest_near(ex, home)
            if chest is None and isinstance(home, (list, tuple)) and len(home) == 3:
                ex.call("/move_to", {"x": home[0]+0.5, "z": home[2]+0.5,
                                     "range": 3, "allow_partial": True, "timeout": 8000})
                chest = _chest_near(ex, home)
        if chest is None:
            return ex.end(False, progress, "chest_not_found")
        progress["chest_pos"] = list(chest)
        target = {"pos": list(chest)}
        viewed = ex.call("/window/view", {"target": target})
        if not isinstance((viewed.get("sections") or {}).get("container"), list):
            return ex.end(False, progress, "invalid_container_window")
        rows = ex.call("/inventory", method="GET").get("items") or []
        before = item_counts({"inventory": rows})
        desired = _planned_deposits(before)
        if not desired:
            return ex.end(True, {**progress, "already_secure": True})
        ops = [{"op": "put", "to": "container", "item": n, "count": min(k, 64)}
               for n, k in sorted(desired.items())[:8]]
        ex.call("/window/act", {"target": target, "ops": ops})
        after = item_counts({"inventory": ex.call("/inventory", method="GET").get("items") or []})
        progress["stored"] = {n: before[n] - after.get(n, 0) for n in desired
                              if before[n] > after.get(n, 0)}
        progress["attempted"] = len(ops)
        return ex.end(bool(progress["stored"]), progress,
                      None if progress["stored"] else "storage_unverified")
    except _Interrupted:
        return ex.end(False, progress, "interrupted_by_danger")
    except Exception as exc:
        # An interrupted GUI operation may have partly succeeded; re-observe
        # inventory on the following turn, never blindly replay uncertain puts.
        return ex.end(False, progress, str(getattr(exc, "code", None) or exc))
