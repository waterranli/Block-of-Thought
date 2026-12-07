"""Small, attributed world facts for V5; no navigation or policy decisions."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import tempfile

SCHEMA_VERSION = 1
_KEY = "_agent_v5_world_memory"
_STATIONS = frozenset(("crafting_table", "furnace", "blast_furnace",
                       "chest", "barrel", "bed"))


def _now():
    return datetime.now(timezone.utc)


def _pos(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 3 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
        return None
    return [math.floor(v) for v in value]


def _file(mc):
    path = getattr(mc, "_agent_v4_world_memory_file", None)
    return Path(path) if isinstance(path, (str, os.PathLike)) else None


def _document(mc):
    document = getattr(mc, _KEY, None)
    if isinstance(document, dict):
        return document
    path = _file(mc)
    loaded = False
    try:
        document = json.loads(path.read_text(encoding="utf-8")) if path else None
        loaded = isinstance(document, dict)
    except (OSError, ValueError, UnicodeError, TypeError):
        document = None
    if (not isinstance(document, dict) or
            document.get("schema_version") != SCHEMA_VERSION or
            not isinstance(document.get("worlds"), dict)):
        document = {"schema_version": SCHEMA_VERSION, "worlds": {}}
        loaded = False
    if loaded:
        for part in document["worlds"].values():
            if not isinstance(part, dict):
                continue
            shaft = part.get("main_shaft")
            if isinstance(shaft, dict):
                shaft["verification"] = "needs_recheck"
            task = part.get("working_task")
            if isinstance(task, dict):
                task["recheck_required"] = True
    setattr(mc, _KEY, document)
    return document


def _save(mc):
    path = _file(mc)
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    staged = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix="world_", delete=False) as handle:
            staged = Path(handle.name)
            json.dump(_document(mc), handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staged, path)
    except OSError:
        # A full/read-only disk must not turn a successful world action into
        # an apparent Skill failure or cause it to be executed twice.
        pass
    finally:
        if staged is not None and staged.exists():
            staged.unlink()


def _partition(mc, dimension):
    # The configured world id and the observed dimension form independent
    # namespaces within a server/account-isolated file.
    explicit = os.getenv("AIA_MC_WORLD_ID") or getattr(mc, "_agent_v4_world_id", None)
    world = explicit if isinstance(explicit, str) and explicit else "default"
    name = f"{str(world)[:80]}::{str(dimension or 'unknown')[:40]}"
    worlds = _document(mc)["worlds"]
    if name not in worlds or not isinstance(worlds[name], dict):
        if len(worlds) >= 8:
            worlds.pop(next(iter(worlds)))
        worlds[name] = {"main_shaft": None, "landmarks": [],
                        "avoid_zones": [], "working_task": None}
    return worlds[name]


def record_observation(mc, dimension, visible_blocks, shaft=None):
    """Keep scarce visible landmarks as observations, never verified claims."""
    part = _partition(mc, dimension)
    previous = json.dumps(part, sort_keys=True, ensure_ascii=False)
    timestamp = _now().isoformat()
    if shaft and shaft.get("dimension") in (None, "unknown", dimension):
        prior = part.get("main_shaft") or {}
        observed_at = (prior.get("observed_at", timestamp)
                       if prior.get("entry_pos") == shaft.get("entry_pos") else timestamp)
        summary = {"entry_pos": shaft.get("entry_pos"),
                   "deepest_pos": shaft.get("deepest_pos") or
                                  (shaft.get("waypoints") or [None])[-1],
                   "verification": shaft.get("verification", "verified"),
                   "branches": [{"junction_pos": b.get("junction_pos"),
                                 "return_anchor": b.get("return_anchor"),
                                 "return_access": (b.get("return_access") or {}).get("status")}
                                for b in (shaft.get("branches") or [])[:3]],
                   "source": "recorded_server_positions",
                   "observed_at": observed_at,
                   "last_verified_at": shaft.get("last_verified_at")}
        part["main_shaft"] = summary
    seen = {(p.get("name"), tuple(p.get("pos") or ()))
            for p in part["landmarks"] if isinstance(p, dict)}
    candidates = visible_blocks if isinstance(visible_blocks, list) else []
    for block in candidates[:96]:
        if not isinstance(block, dict):
            continue
        name, pos = block.get("name"), _pos(block.get("pos"))
        if (not isinstance(name, str) or pos is None or
                not (name.endswith(("_ore", "_log")) or name in _STATIONS) or
                (name, tuple(pos)) in seen):
            continue
        part["landmarks"].append({
            "name": name, "pos": pos, "source": "visible_blocks",
            "observed_at": timestamp, "last_verified_at": None,
            "expires_at": (_now() + timedelta(minutes=45)).isoformat()})
        seen.add((name, tuple(pos)))
    part["landmarks"] = part["landmarks"][-8:]
    if json.dumps(part, sort_keys=True, ensure_ascii=False) != previous:
        _save(mc)


def note_step(mc, dimension, decision, result):
    """Keep verified unfinished work as an optional hint across recovery actions."""
    part = _partition(mc, dimension)
    progress = result.get("progress") or {}
    skill = decision.get("skill")
    if skill in ("mine_down", "gather_block", "interact_world"):
        # These are actual /find_blocks observations, not inferred ore locations.
        ores = progress.get("discovered_ores")
        if isinstance(ores, dict):
            for name, positions in ores.items():
                if not isinstance(name, str) or not name.endswith("_ore") or not isinstance(positions, list):
                    continue
                for value in positions[:6]:
                    pos = _pos(value)
                    if pos is None:
                        continue
                    part["landmarks"] = [x for x in part["landmarks"]
                                         if _pos(x.get("pos")) != pos]
                    part["landmarks"].append({"name": name, "pos": pos,
                        "source": "mine_down_find_blocks" if skill == "mine_down" else "ore_collection_find_blocks", "observed_at": _now().isoformat(),
                        "last_verified_at": None,
                        "expires_at": (_now() + timedelta(minutes=5)).isoformat()})
            part["landmarks"] = part["landmarks"][-8:]
    previous = part.get("working_task")
    if isinstance(previous, dict):
        try:
            if _now() - datetime.fromisoformat(previous["observed_at"]) > timedelta(minutes=15):
                previous = None
                part["working_task"] = None
        except (KeyError, TypeError, ValueError):
            previous = None
            part["working_task"] = None
    if skill == "gather_block":
        if progress.get("goal_met") is True:
            part["working_task"] = None
        elif progress.get("partial") is True:
            target = _pos(progress.get("target_pos"))
            distance = progress.get("remaining_distance")
            if target is not None and type(distance) in (int, float) and math.isfinite(distance):
                part["working_task"] = {
                    "skill": skill, "target_pos": target,
                    "target_block": progress.get("target_block"),
                    "remaining_distance": round(distance, 2),
                    "remaining_count": (progress.get("remaining_count")
                                        if type(progress.get("remaining_count")) is int
                                        and progress["remaining_count"] >= 0 else None),
                    "distance_reduced": progress.get("distance_reduced"),
                    "attempts": (previous.get("attempts", 0) + 1
                                 if isinstance(previous, dict) and
                                 previous.get("target_pos") == target else 1),
                    "observed_at": _now().isoformat(),
                    "source": "verified_status_position"}
        elif result.get("ok") and not progress.get("partial"):
            # A completed gather supersedes the previous resource target.
            part["working_task"] = None
    # Scanning, tool crafting and safe repositioning may be prerequisites to
    # finishing a partially approached resource. They must not silently erase
    # its verified target. The model is always free to ignore this hint.
    blocker = _pos(progress.get("blocker_pos") or progress.get("breach_pos"))
    if blocker is not None and result.get("error") == "hazard_detected":
        part["avoid_zones"].append({
            "pos": blocker, "source": "skill_hazard_feedback",
            "observed_at": _now().isoformat(),
            "expires_at": (_now() + timedelta(minutes=10)).isoformat()})
        part["avoid_zones"] = part["avoid_zones"][-6:]
    _save(mc)


def on_death(mc):
    """Only task state is ephemeral; old geometry remains attributed and stale."""
    document = _document(mc)
    for part in document["worlds"].values():
        if isinstance(part, dict):
            part["working_task"] = None
    _save(mc)


def nearby_ore_sightings(mc, dimension, here, visible_blocks):
    """Bounded historical hints. Never represent these as current visibility."""
    if _pos(here) is None or dimension in (None, "unknown"):
        return {}
    part = _partition(mc, dimension)
    current = {tuple(pos): b.get("name") for b in (visible_blocks or [])
               if isinstance(b, dict) and (pos := _pos(b.get("pos"))) is not None
               and isinstance(b.get("name"), str) and b.get("name") != "occluded"}
    candidates = []
    for fact in part["landmarks"]:
        if fact.get("source") not in ("mine_down_find_blocks", "ore_collection_find_blocks"):
            continue
        pos = _pos(fact.get("pos")); name = fact.get("name")
        if pos is None or not isinstance(name, str):
            continue
        if tuple(pos) in current and current[tuple(pos)] != name:
            continue
        try:
            if datetime.fromisoformat(fact["expires_at"]) <= _now():
                continue
        except (KeyError, TypeError, ValueError):
            continue
        distance = math.dist(here, pos)
        if distance <= 16:
            candidates.append((distance, name, pos))
    out = {}
    for _, name, pos in sorted(candidates)[:3]:
        out.setdefault(name, []).append(pos)
    return out


def compact_summary(mc, dimension, here):
    part = _partition(mc, dimension)
    now = _now()
    def current(fact):
        try:
            expires = fact.get("expires_at")
            return not expires or datetime.fromisoformat(expires) > now
        except (TypeError, ValueError):
            return False
    def by_distance(item):
        pos = _pos(item.get("pos"))
        return math.dist(here, pos) if here and pos else float("inf")
    landmarks = sorted((x for x in part["landmarks"] if current(x)),
                       key=by_distance)[:4]
    zones = sorted((x for x in part["avoid_zones"] if current(x)),
                   key=by_distance)[:3]
    task = part.get("working_task")
    if task:
        try:
            if _now() - datetime.fromisoformat(task["observed_at"]) > timedelta(minutes=15):
                task = None
        except (KeyError, ValueError, TypeError):
            task = None
    shaft = part.get("main_shaft")
    if shaft and here and _pos(shaft.get("entry_pos")):
        shaft = {**shaft, "entry_distance": round(
            math.dist(here, shaft["entry_pos"]), 1)}
    return {"main_shaft": shaft, "landmarks": landmarks,
            "avoid_zones": zones, "working_task": task}
