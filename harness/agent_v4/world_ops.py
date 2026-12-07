"""Shared Layer-2 voxel reads and verified, bounded world edits.

Accept either a raw Minecraft client (enveloped API replies) or an execution
adapter (unwrapped replies). Preserve the caller's safety/reflex checks by
always dispatching through the supplied adapter, not directly through its mc.
"""
from __future__ import annotations

import math

from .block_physics import is_hazard, is_passable
from .voxel_cache import voxels_for


ORE_DROPS = {name: drop for base, drop in (
    ("iron", "raw_iron"), ("diamond", "diamond"), ("gold", "raw_gold"),
    ("redstone", "redstone"), ("lapis", "lapis_lazuli"), ("emerald", "emerald"),
    ("copper", "raw_copper"), ("coal", "coal"))
    for name in (base+"_ore", "deepslate_"+base+"_ore")}
ORE_DROPS.update(nether_gold_ore="gold_nugget", nether_quartz_ore="quartz")

_PICKAXES = ("netherite_pickaxe", "diamond_pickaxe", "iron_pickaxe",
             "stone_pickaxe", "wooden_pickaxe", "golden_pickaxe")
_AXES = ("netherite_axe", "diamond_axe", "iron_axe", "stone_axe",
         "wooden_axe", "golden_axe")


def pos3(pos):
    """Reject malformed or nonfinite coordinates without silently coercing."""
    return (isinstance(pos, (tuple, list)) and len(pos) == 3
            and all(type(value) in (int, float) and math.isfinite(value)
                    for value in pos))


def dangerous_material(name):
    """Unknown blocks are unsafe for speculative movement or digging."""
    return not isinstance(name, str) or not name or is_hazard(name)


def _owner(handle):
    """Unwrap execution clients only for the shared voxel-cache identity."""
    owner = getattr(handle, "mc", None)
    if owner is None:
        owner = getattr(getattr(handle, "ex", None), "mc", None)
    return owner if owner is not None else handle


def _result(reply):
    if not isinstance(reply, dict):
        raise ValueError("invalid_api_response")
    if reply.get("ok") is False:
        error = reply.get("error")
        raise RuntimeError(str(error.get("code") if isinstance(error, dict) else error))
    payload = reply.get("result")
    return payload if isinstance(payload, (dict, list)) else reply


def read_block(mc_or_ex, pos, *, refresh=False):
    """Read a known voxel name, fetching only when the cache has no fact.

    `refresh` is for verifying an actual world edit: invalidate the target
    and its neighborhood *before* reading the post-write state.
    """
    if not pos3(pos):
        return None
    cache = voxels_for(_owner(mc_or_ex))
    if refresh:
        cache.invalidate(pos)
    known = cache.get(pos)
    if known is not None:
        return known
    return _result(mc_or_ex.call("/get_block", {"pos": list(pos)})).get("name")


def live_inventory(ex):
    """Return live name→count facts for both API reply envelopes."""
    from .reflex import item_counts
    payload = _result(ex.call("/inventory", method="GET"))
    items = payload.get("items", payload) if isinstance(payload, dict) else payload
    return item_counts({"inventory": items})


def best_tool(stock, block_name, *, conserve=False):
    """Same tier requirements as the existing resource tool selector."""
    if not isinstance(block_name, str):
        return None
    pick = any(term in block_name for term in ("stone", "ore", "obsidian", "deepslate", "ancient_debris"))
    if pick:
        required_tier = (3 if block_name in ("obsidian", "ancient_debris") else
                         2 if not block_name.startswith("nether_") and any(ore in block_name for ore in
                                  ("diamond_ore", "gold_ore", "redstone_ore",
                                   "emerald_ore")) else
                         1 if any(ore in block_name for ore in
                                  ("iron_ore", "copper_ore", "lapis_ore")) else 0)
        tiers = {"netherite": 4, "diamond": 3, "iron": 2, "stone": 1,
                 "wooden": 0, "golden": 0}
        eligible = [name for name in _PICKAXES if stock.get(name, 0)
                    and tiers[name.removesuffix("_pickaxe")] >= required_tier]
        if conserve and eligible:
            # Stone is cheap to replace. Use it for ordinary excavation rather
            # than spend the only iron/diamond-tier pick on bulk rock.
            efficient = [n for n in eligible if tiers[n.removesuffix("_pickaxe")] >= 1]
            return min(efficient or eligible, key=lambda n: tiers[n.removesuffix("_pickaxe")])
        return next(iter(eligible), None)
    if block_name.endswith(("_log", "_wood", "_stem")):
        return next((name for name in _AXES if stock.get(name, 0)), None)
    return None


def pick_filler(stock):
    """Use the existing stable, carryable support-material priority."""
    from .cave_water import FILLERS
    return next((name for name in FILLERS if stock.get(name, 0) > 0), None)


def verified_dig(ex, pos, stock):
    """Perform one already-authorized dig, then re-read the edited voxel."""
    material = read_block(ex, pos)
    if dangerous_material(material) or is_passable(material):
        raise RuntimeError("unsafe_or_empty_dig")
    tool = best_tool(stock, material)
    if tool:
        ex.call("/equip", {"item": tool, "slot": "hand"})
    ex.call("/dig", {"pos": list(pos), "collect": True})
    if not is_passable(read_block(ex, pos, refresh=True)):
        raise RuntimeError("dig_unverified")
    return material


def verified_place(ex, pos, item):
    """Perform one caller-approved placement; verify the exact target block."""
    if not pos3(pos) or not isinstance(item, str) or not item:
        raise RuntimeError("invalid_placement")
    ex.call("/place", {"item": item, "pos": list(pos)})
    if read_block(ex, pos, refresh=True) != item:
        raise RuntimeError("placement_unverified")
    return item
