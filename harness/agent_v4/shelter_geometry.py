"""Read-only enclosure verification for emergency burrows."""
from __future__ import annotations

from collections import deque

from .voxel_cache import voxels_for


def _night_solid(name):
    return bool(name and (name in _NIGHT_SOLID or name.endswith("_planks")))


def _shift(q, dx=0, dy=0, dz=0):
    return (q[0] + dx, q[1] + dy, q[2] + dz)


def _read(mc, q, ex=None):
    known = voxels_for(mc).get(q)
    if known is not None:
        return known
    if ex is not None:
        ex.calls += 1
    try:
        reply = mc.call("/get_block", {"pos": list(q)})
        if reply.get("ok") is False:
            return None
        from .resource_eval import observed_material
        return observed_material(reply.get("result") or {})
    except Exception:
        return None


def _root(marker):
    if marker.get("root") is not None:
        return tuple(marker["root"])
    x, y, z = marker["pos"]
    return (x, y - 3, z)


def _night_cells(marker):
    return {tuple(q) for q in marker.get("cells", [_root(marker)])}


def _night_interior(marker):
    return ({p for c in _night_cells(marker) for p in (c, _shift(c, dy=1))}
            | {tuple(p) for key in ("niches", "partial") for p in marker.get(key, [])})


def _walk_distances(walk, start):
    distances = {start: 0} if start in walk else {}
    queue = deque(distances)
    while queue:
        q = queue.popleft()
        for dx, dz in _NIGHT_DIRS.values():
            n = _shift(q, dx=dx, dz=dz)
            if n in walk and n not in distances:
                distances[n] = distances[q] + 1
                queue.append(n)
    return distances


def _boundary(interior):
    return {_shift(q, dx, dy, dz) for q in interior
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0))
            if _shift(q, dx, dy, dz) not in interior}


def emergency_space(mc, player, ex=None):
    """Re-read the small actual boundary; never equate memory with enclosure."""
    marker = _emergency_marker(mc)
    if not isinstance(marker, dict):
        return None
    pos = _position(player.get("pos"))
    if not pos:
        return None
    if marker.get("dimension") not in (None, player.get("dimension")) and player.get("dimension") is not None:
        clear_emergency_shelter(mc)
        return None
    cells = _night_cells(marker)
    root = _root(marker)
    inside = tuple(pos) in cells
    if not inside:
        pending = marker.get("phase") in ("sealing", "abandon") and (
            pos[0] == root[0] and pos[2] == root[2] and root[1] <= pos[1] <= marker["surface_y"])
        if not (pending or tuple(pos) in {_shift(q, dy=1) for q in cells} or
                marker.get("exiting") and pos[0] == root[0] and pos[2] == root[2] and root[1] <= pos[1] < marker["surface_y"]):
            marker["sealed"] = False
            clear_emergency_shelter(mc)
            return None
    interior = _night_interior(marker)
    names = {q: _read(mc, q, ex) for q in interior}
    walk = {q for q in cells if names.get(q) in _NIGHT_AIR | _NIGHT_LIGHT and
            names.get(_shift(q, dy=1)) in _NIGHT_AIR | _NIGHT_LIGHT}
    boundary = _boundary(interior)
    outer = {q: _read(mc, q, ex) for q in sorted(boundary)}
    breach = next((q for q in sorted(boundary) if outer[q] is not None and
                   not _night_solid(outer[q])), None)
    walk = {q for q in walk if _night_solid(outer.get(_shift(q, dy=-1)))}
    complete = all(_night_solid(n) for n in outer.values())
    allowed = all(n in _NIGHT_AIR | _NIGHT_LIGHT | _NIGHT_STATIONS for n in names.values())
    dry = not any(player.get(k) for k in ("in_water", "submerged", "in_lava"))
    distances = _walk_distances(walk, root)
    connected = set(distances)
    sealed = bool(inside and tuple(pos) in connected and connected == walk and complete and allowed and dry and not marker.get("exiting") and marker.get("phase") != "abandon")
    pending = marker.get("pending_place")
    if pending and outer.get(tuple(pending)) == marker.get("cover"):
        marker.setdefault("owned_plugs", {})[str(pending)] = marker["cover"]
        marker["pending_place"] = None
    marker["sealed"] = sealed
    if sealed:
        marker["phase"] = "work"
    lit = any(n in _NIGHT_LIGHT for n in names.values())
    marker["lit"] = lit
    stations = {q: n for q, n in names.items() if n in _NIGHT_STATIONS}
    return {
        "sealed": sealed, "root": root, "cells": cells, "walk": walk,
        "interior": interior, "boundary": boundary, "lit": lit,
        "stations": stations, "inside": inside, "distances": distances,
        **({"breach_pos": list(breach), "breach_block": outer[breach]}
           if breach is not None else {}),
    }


from .shelter import (
    _NIGHT_AIR,
    _NIGHT_DIRS,
    _NIGHT_LIGHT,
    _NIGHT_SOLID,
    _NIGHT_STATIONS,
    _emergency_marker,
    _position,
    clear_emergency_shelter,
)
