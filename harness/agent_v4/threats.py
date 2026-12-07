"""Read-only, bounded line-of-sight threat assessment for V4."""
from __future__ import annotations

import math
import time

from .reachability import cache_for

RANGED_HOSTILES = frozenset({"skeleton", "stray", "bogged", "pillager", "blaze",
                             "ghast", "witch", "drowned"})
WALL_IGNORE_HOSTILES = frozenset({"vex", "warden", "evoker"})
HOSTILES = frozenset({
    "blaze", "bogged", "breeze", "cave_spider", "creeper", "drowned", "endermite",
    "evoker", "ghast", "guardian", "hoglin", "husk", "magma_cube", "phantom",
    "piglin_brute", "pillager", "ravager", "shulker", "silverfish", "skeleton",
    "slime", "spider", "stray", "vex", "vindicator", "warden", "witch",
    "wither_skeleton", "zoglin", "zombie", "zombie_villager", "zombified_piglin",
})
NON_OPAQUE = frozenset({
    "air", "cave_air", "void_air", "water", "flowing_water", "lava", "glass",
    "short_grass", "tall_grass", "grass", "fern", "large_fern", "dead_bush",
    "vine", "torch", "wall_torch", "soul_torch", "soul_wall_torch",
    "cobweb", "snow", "fire", "soul_fire", "ladder", "rail", "redstone_wire",
    "dandelion", "poppy", "seagrass", "tall_seagrass", "kelp", "bamboo",
})
TRANSPARENT_SUFFIXES = ("_glass", "_glass_pane", "_leaves", "_fence",
                        "_slab", "_stairs", "_torch", "_flower", "_sapling")
SOLID_NAMES = frozenset({
    "stone", "deepslate", "dirt", "grass_block", "cobblestone", "bedrock",
    "obsidian", "sand", "gravel", "netherrack", "end_stone", "tuff",
    "granite", "diorite", "andesite", "clay", "mud", "sandstone", "bricks",
    "calcite", "dripstone_block", "packed_mud", "moss_block", "ice",
})
SOLID_SUFFIXES = ("_planks", "_log", "_wood", "_bricks", "_concrete",
                  "_terracotta", "_ore", "_stone", "_deepslate", "_block")


def _pos(value):
    return (tuple(float(x) for x in value)
            if isinstance(value, (tuple, list)) and len(value) == 3
            and all(type(x) in (int, float) and math.isfinite(x) for x in value)
            else None)


def _opaque(value):
    if not isinstance(value, str) or not value:
        return None
    name = value.removeprefix("minecraft:")
    if name in NON_OPAQUE or name.endswith(TRANSPARENT_SUFFIXES):
        return False
    if name in SOLID_NAMES or name.endswith(SOLID_SUFFIXES):
        return True
    return None  # An unknown block must not be mistaken for confirmed exposure.


def _hurt_recent(events):
    now = time.time()
    for e in events if isinstance(events, list) else ():
        if not isinstance(e, dict) or str(e.get("type") or e.get("kind") or e.get("event") or "").lower() not in {"hurt", "damage"}:
            continue
        stamp = next((e[k] for k in ("t", "timestamp", "time", "ts") if k in e), None)
        if type(stamp) in (int, float) and math.isfinite(stamp):
            seconds = stamp / 1000 if stamp > 1e11 else stamp
            if 0 <= now - seconds <= 2:
                return True
    return False


def assess_threats(mc, obs: dict, *, max_probes: int = 28,
                   timeout_ms: int = 200) -> dict:
    """Classify at most four nearby hostiles with two cached, budgeted rays."""
    obs = obs if isinstance(obs, dict) else {}
    player = obs.get("player") or {}
    start = _pos(player.get("pos")) if isinstance(player, dict) else None
    recent_hurt = _hurt_recent(obs.get("recent_events"))
    raw = obs.get("nearby_entities")
    if raw is None:
        raw = (obs.get("nearby") or {}).get("entities", [])
    raw = raw if isinstance(raw, list) else []
    nearest = player.get("nearest_hostile") if isinstance(player, dict) else None
    if isinstance(nearest, dict) and not any(e.get("id") == nearest.get("id") for e in raw if isinstance(e, dict)):
        raw = [*raw, nearest]
    cache = cache_for(mc, start)
    candidates = []
    for e in raw:
        if not isinstance(e, dict):
            continue
        name = str(e.get("name") or "").removeprefix("minecraft:")
        if e.get("type") not in {"hostile", "monster"} and name not in HOSTILES:
            continue
        if type(e.get("id")) is int and cache.entity_blocked(e["id"]):
            continue
        target = _pos(e.get("pos"))
        distance = e.get("dist")
        if type(distance) not in (int, float) or not math.isfinite(distance):
            distance = math.dist(start, target) if start and target else float("inf")
        if 0 <= distance <= 16:
            candidates.append((float(distance), name, e, target))
    candidates.sort(key=lambda row: row[0])
    immediate, watched = [], []
    block_cache = {}
    probes = 0
    deadline = time.monotonic() + max(0, timeout_ms) / 1000
    limit = max(0, int(max_probes))

    def ray(origin, end):
        nonlocal probes
        count = max(1, math.ceil(math.dist(origin, end) / 0.7))
        origin_block = tuple(math.floor(v) for v in origin)
        end_block = tuple(math.floor(v) for v in end)
        for step in range(1, count):
            point = tuple(math.floor(a + (b - a) * step / count)
                          for a, b in zip(origin, end))
            if point in (origin_block, end_block):
                continue
            if point not in block_cache:
                if probes >= limit or time.monotonic() >= deadline:
                    return None
                probes += 1
                try:
                    response = mc.call("/get_block", {"pos": list(point)})
                    if not isinstance(response, dict) or response.get("ok") is False:
                        return None
                    result = response.get("result")
                    block_cache[point] = result.get("name") if isinstance(result, dict) else None
                except Exception:
                    return None
            opaque = _opaque(block_cache[point])
            if opaque is None:
                return None
            if opaque:
                return False
        return True

    for index, (distance, name, entity, target) in enumerate(candidates):
        entry = dict(entity)
        threshold = 8 if name in WALL_IGNORE_HOSTILES else 14 if name in RANGED_HOSTILES else 6
        if index >= 4:
            exposed = False  # Only the four nearest candidates get active evaluation.
        elif name in WALL_IGNORE_HOSTILES and distance <= threshold:
            exposed = True
        elif distance > threshold:
            exposed = False
        elif not start or not target:
            exposed = distance <= 3
        else:
            a = ray((start[0], start[1] + 0.9, start[2]),
                    (target[0], target[1] + 0.9, target[2]))
            b = None if a is True else ray((start[0], start[1] + 1.6, start[2]),
                                           (target[0], target[1] + 0.9, target[2]))
            exposed = a is True or b is True or (a is None or b is None) and distance <= 3
        entry["exposed"] = exposed
        entry["retreat_only"] = name == "creeper"
        (immediate if exposed and distance <= threshold else watched).append(entry)
    return {"level": "immediate" if recent_hurt or immediate else "watch" if watched else "none",
            "immediate_hostiles": immediate, "watched_hostiles": watched,
            "recent_hurt": recent_hurt, "probes_used": probes}
