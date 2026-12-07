"""Remember verified staircase segments for a safe return without map caching."""
from __future__ import annotations

import math
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone

from .block_physics import is_passable, is_supportive
from .voxel_cache import voxels_for

_KEY = "_agent_v4_shaft_route"
_CARDINAL = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _point(pos):
    if (not isinstance(pos, (tuple, list)) or len(pos) != 3 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in pos)):
        return None
    return [math.floor(v) for v in pos]


def _valid_route(route):
    if not isinstance(route, dict):
        return False
    points = route.get("waypoints")
    if not isinstance(points, list) or not 1 <= len(points) <= 512:
        return False
    if not all(_point(p) == p for p in points):
        return False
    if route.get("entry_pos") != points[0]:
        return False
    # Accept both legacy compressed straight flights and new per-stair nodes.
    if any((a[1] - b[1]) < 1 or (a[1] - b[1]) > 20 or
           abs(b[0] - a[0]) + abs(b[2] - a[2]) != a[1] - b[1] or
           (a[0] != b[0] and a[2] != b[2])
           for a, b in zip(points, points[1:])):
        return False
    branches = route.get("branches", [])
    if not isinstance(branches, list) or len(branches) > 12:
        return False
    for branch in branches:
        if not isinstance(branch, dict):
            return False
        nodes = branch.get("waypoints")
        anchor = branch.get("return_anchor")
        access = branch.get("return_access")
        if (not isinstance(nodes, list) or not 1 <= len(nodes) <= 512 or
                not all(_point(p) == p for p in nodes) or
                _point(anchor) is None or _point(anchor) != anchor or
                not isinstance(access, dict) or access.get("status") not in (
                    "verified", "unverified", "needs_recheck")):
            return False
    partitions = route.get("other_dimensions", {})
    if not isinstance(partitions, dict) or len(partitions) > 3:
        return False
    for name, saved in partitions.items():
        if (not isinstance(name, str) or not isinstance(saved, dict) or
                "other_dimensions" in saved or not _valid_route(saved)):
            return False
    direction = route.get("direction")
    return direction is None or tuple(direction) in _CARDINAL


def _persist(mc, route):
    path = getattr(mc, "_agent_v4_shaft_route_file", None)
    if path is None or not _valid_route(route):
        return
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix="shaft_", delete=False) as tmp:
        json.dump(route, tmp)
        tmp_path = tmp.name
    os.replace(tmp_path, path)


def shaft_for(mc):
    route = getattr(mc, _KEY, None)
    path = getattr(mc, "_agent_v4_shaft_route_file", None)
    if route is None and path is not None and not getattr(mc, "_agent_v4_shaft_loaded", False):
        setattr(mc, "_agent_v4_shaft_loaded", True)
        try:
            candidate = json.loads(Path(path).read_text(encoding="utf-8"))
            if _valid_route(candidate):
                route = candidate
                setattr(mc, _KEY, route)
                mark_shaft_needs_recheck(mc)
        except (OSError, ValueError, TypeError):
            pass
    return route if isinstance(route, dict) and route.get("waypoints") else None


def reset_shaft(mc):
    if hasattr(mc, _KEY):
        delattr(mc, _KEY)
    path = getattr(mc, "_agent_v4_shaft_route_file", None)
    if path is not None:
        Path(path).unlink(missing_ok=True)


def mark_shaft_needs_recheck(mc):
    """Retain geographical facts while revoking old access guarantees."""
    route = getattr(mc, _KEY, None)
    if not isinstance(route, dict):
        return
    route["verification"] = "needs_recheck"
    for branch in route.get("branches") or []:
        branch["return_access"] = {"status": "needs_recheck"}
    _persist(mc, route)


def note_shaft_shelter(mc, marker, *, sealed):
    """Keep only verified, reversible shelter ownership on a shaft route."""
    route = shaft_for(mc)
    if route is None or not isinstance(marker, dict):
        return
    route["sealed"] = bool(sealed)
    route["last_shelter_verified_at"] = datetime.now(timezone.utc).isoformat()
    if sealed:
        route["door_pos"] = list(marker.get("exit_blocks") or [])
        route["owned_seals"] = dict(marker.get("owned_plugs") or {})
    _persist(mc, route)


def verify_shaft_stance(mc, pos, dimension, ex):
    """Bounded live proof of support and 2-high clearance at a saved stair.

    A recovered route remains only a hint until /move_to verifies travel.
    """
    route = shaft_for(mc)
    if not route or route.get("verification") != "needs_recheck":
        return bool(route)
    if (dimension not in (None, "unknown") and
            route.get("dimension") not in (None, "unknown", dimension)) or (
            nearest_trunk_cell(mc, pos, radius=1.6) is None):
        return False
    feet = _point(pos)
    if feet is None:
        return False
    voxels = voxels_for(mc)
    for query, predicate in (
        ([feet[0], feet[1] - 1, feet[2]], is_supportive),
        (feet, is_passable),
        ([feet[0], feet[1] + 1, feet[2]], is_passable),
    ):
        name = voxels.get(query)
        if name is None:
            try:
                name = (ex.call("/get_block", {"pos": query}) or {}).get("name")
            except Exception:
                return False
        if not predicate(name):
            return False
    route["verification"] = "verified"
    route["last_verified_at"] = datetime.now(timezone.utc).isoformat()
    _persist(mc, route)
    return True


def ensure_shaft(mc, pos, dimension=None, *, surface_entry=False):
    """Start a new route when beginning elsewhere on the surface."""
    point = _point(pos)
    if point is None:
        return None
    route = shaft_for(mc)
    different_world = bool(route and dimension not in (None, "unknown") and
                           route.get("dimension") not in (None, "unknown", dimension))
    new_entrance = bool(route and surface_entry and
                        math.dist(point, route["entry_pos"]) > 3 and
                        math.dist(point, route["waypoints"][-1]) > 8)
    if different_world:
        partitions = dict(route.get("other_dimensions") or {})
        old = {k: v for k, v in route.items() if k != "other_dimensions"}
        if old.get("dimension") not in (None, "unknown"):
            partitions[old["dimension"]] = old
        restored = partitions.pop(dimension, None)
        if isinstance(restored, dict) and _valid_route(restored):
            route = {**restored, "other_dimensions": partitions}
            route["verification"] = "needs_recheck"
            for branch in route.get("branches") or []:
                branch["return_access"] = {"status": "needs_recheck"}
        else:
            route = {"entry_pos": point[:], "waypoints": [point[:]],
                     "direction": None, "dimension": dimension,
                     "surface_entry": bool(surface_entry),
                     "other_dimensions": partitions, "verification": "verified"}
        setattr(mc, _KEY, route)
        _persist(mc, route)
    elif route is None or new_entrance:
        previous = list((route or {}).get("previous_shafts") or [])[-2:]
        if new_entrance:
            previous.append({"entry_pos": route["entry_pos"],
                             "deepest_pos": route["waypoints"][-1],
                             "dimension": route.get("dimension"),
                             "source": "verified_mining_route"})
        route = {"entry_pos": point[:], "waypoints": [point[:]],
                 "direction": None, "dimension": dimension,
                 "surface_entry": bool(surface_entry),
                 "verification": "verified",
                 "previous_shafts": previous[-3:],
                 "other_dimensions": (route or {}).get("other_dimensions", {})}
        setattr(mc, _KEY, route)
        _persist(mc, route)
    elif surface_entry and math.dist(point,route["entry_pos"]) <= 1:
        route["surface_entry"] = True
        _persist(mc, route)
    return route


def shaft_directions(mc, pos, directions):
    """Prefer the active heading; allow 90-degree turns, never double back."""
    route = shaft_for(mc)
    directions = list(directions)
    point = _point(pos)
    if route is None or point is None or math.dist(point, route["waypoints"][-1]) > 3:
        return directions
    heading = route.get("direction")
    if not isinstance(heading, (tuple, list)) or tuple(heading) not in _CARDINAL:
        return directions
    dx, dz = heading
    return ([tuple(heading)] if tuple(heading) in directions else []) + [
        direction for direction in directions
        if direction != tuple(heading) and direction != (-dx, -dz)]


def note_stair(mc, before, after, heading):
    """Only record a segment after the server confirms the new bot position."""
    route = shaft_for(mc)
    first, last = _point(before), _point(after)
    if (route is None or first is None or last is None or
            tuple(heading) not in _CARDINAL or
            math.dist(first, route["waypoints"][-1]) > 3):
        return False
    # Preserve verified single stair footholds: a multi-level /move_to is not
    # equivalent to walking back each occupied step on a narrow staircase.
    if route["waypoints"][-1] != last:
        route["waypoints"].append(last)
    route["direction"] = list(heading)
    route["deepest_pos"] = min(route["waypoints"], key=lambda p: p[1])[:]
    route["last_verified_at"] = datetime.now(timezone.utc).isoformat()
    _persist(mc, route)
    return True


def nearest_trunk_cell(mc, pos, *, radius=1.5):
    """Find an actual recorded stair cell, even within a compressed flight."""
    route, at = shaft_for(mc), _point(pos)
    if not route or at is None:
        return None
    nodes = route["waypoints"]
    cells = [nodes[0]]
    for a, b in zip(nodes, nodes[1:]):
        dx, dy, dz = (b[i] - a[i] for i in range(3))
        n = abs(dx) + abs(dz)
        if (not n or dx and dz or dy != -n or n > 20):
            return None
        cells.extend([[a[0] + dx * k // n, a[1] - k,
                       a[2] + dz * k // n] for k in range(1, n + 1)])
    anchor = min(cells, key=lambda p: math.dist(p, pos))
    return anchor[:] if math.dist(anchor, pos) <= radius else None


def night_refuge_target(mc, pos, *, dimension=None, max_distance=28):
    """Nearest interior main-stair cell, or a shallow extension anchor.

    The target is a navigation hint, never proof of current accessibility.
    Its stance must be checked live before treating it as a night refuge.
    """
    route, at = shaft_for(mc), _point(pos)
    if not route or at is None or len(route["waypoints"]) < 2:
        return None
    if (dimension not in (None, "unknown") and
            route.get("dimension") not in (None, "unknown", dimension)):
        return None
    entry_y = route["entry_pos"][1]
    interior = [p for p in route["waypoints"] if p[1] <= entry_y - 3]
    # An existing but shallow shaft should be extended, not replaced with an
    # unrelated one-by-two burrow next to its entrance.
    candidate_cells = interior or route["waypoints"][1:]
    closest = min(candidate_cells, key=lambda p: math.dist(at, p))
    distance = math.dist(at, closest)
    return ({"pos": closest[:], "distance": round(distance, 2),
             "needs_extension": not bool(interior),
             "verification": route.get("verification", "unverified")}
            if distance <= max_distance else None)


def active_branch_at(mc, pos):
    """Recognize a previously recorded side-branch tail for continuation."""
    route = shaft_for(mc)
    if not route or _point(pos) is None:
        return None
    return next((b for b in route.get("branches") or []
                 if b.get("waypoints") and
                 math.dist(pos, b["waypoints"][-1]) <= 1.6), None)


def note_branch(mc, anchor, before, after, *, verified=None):
    """Never append a lateral branch to the linear main staircase."""
    route = shaft_for(mc)
    at, previous, end = _point(anchor), _point(before), _point(after)
    if not route or at is None or previous is None or end is None:
        return False
    branches = route.setdefault("branches", [])
    branch = next((b for b in branches if b.get("return_anchor") == at
                   and b.get("waypoints") and
                   math.dist(b["waypoints"][-1], previous) <= 1.5), None)
    if branch is None:
        if math.dist(at, previous) > 1.5 or len(branches) >= 12:
            return False
        branch = {"branch_id": len(branches) + 1,
                  "junction_pos": at[:], "return_anchor": at[:],
                  "branch_entry_pos": end[:], "waypoints": [end[:]],
                  "return_access": {"status": "unverified"}}
        branches.append(branch)
    elif branch["waypoints"][-1] != end:
        branch["waypoints"].append(end[:])
    if verified is True:
        branch["return_access"] = {"status": "verified"}
    _persist(mc, route)
    return True


def invalidate_branch_access(mc, point):
    """Terrain writes revoke any affected physical route guarantees."""
    route, at = shaft_for(mc), _point(point)
    if route is None or at is None:
        return
    changed = False
    for branch in route.get("branches") or []:
        if math.dist(branch.get("junction_pos", [math.inf] * 3), at) <= 2:
            branch["return_access"] = {"status": "needs_recheck"}
            changed = True
    support_above = [at[0], at[1] + 1, at[2]]
    if nearest_trunk_cell(mc, support_above, radius=.6) is not None:
        route["verification"] = "needs_recheck"
        changed = True
    if changed:
        _persist(mc, route)


def stair_cells(route):
    """Expand only recorded cardinal, unit-slope segments, never infer terrain."""
    nodes=(route or {}).get("waypoints") or []
    if not nodes:return []
    cells=[nodes[0][:]]
    for a,b in zip(nodes,nodes[1:]):
        dx,dy,dz=(b[i]-a[i] for i in range(3))
        count=abs(dx)+abs(dz)
        if not count or dx and dz or dy!=-count or count>20:
            return []
        cells.extend([[a[0]+dx*k//count,a[1]-k,a[2]+dz*k//count]
                      for k in range(1,count+1)])
        if len(cells)>21:return []
    return cells


def closest_segment(pos, points):
    """Distance to compressed straight staircase segments, not a world map."""
    best = (math.inf, None)
    for i,(a,b) in enumerate(zip(points,points[1:])):
        v = [b[j]-a[j] for j in range(3)]
        length = sum(x*x for x in v)
        if not length:
            continue
        t = max(0,min(1,sum((pos[j]-a[j])*v[j] for j in range(3))/length))
        distance = math.dist(pos,[a[j]+t*v[j] for j in range(3)])
        if distance < best[0]:
            best = (distance,i)
    return best


def return_targets(mc, pos):
    """Return reverse endpoints even when attached to a compressed mid-segment."""
    route, point = shaft_for(mc), _point(pos)
    if (route is None or point is None or len(route["waypoints"]) < 2 or
            route.get("verification") == "needs_recheck"):
        return []
    # A verified branch has a real junction, not a fictitious linear shaft
    # waypoint. Recover along its own observed descending nodes first.
    for branch in route.get("branches") or []:
        branch_nodes = branch.get("waypoints") or []
        anchor = branch.get("return_anchor")
        if not branch_nodes or _point(anchor) != anchor:
            continue
        nearest = min(range(len(branch_nodes)),
                      key=lambda i: math.dist(point, branch_nodes[i]))
        if math.dist(point, branch_nodes[nearest]) > 2:
            continue
        if (branch.get("return_access") or {}).get("status") != "verified":
            return []  # Do not treat an unverified junction as a main stair.
        backward = [p[:] for p in reversed(branch_nodes[:nearest + 1])]
        if backward and math.dist(point, backward[0]) <= .75:
            backward.pop(0)
        return backward + [anchor[:]] + _main_return_targets(route, anchor)
    return _main_return_targets(route, point)


def _main_return_targets(route, point):
    """Keep main-trunk return logic independent of optional side branches."""
    points = route["waypoints"]
    if math.dist(point, points[0]) <= 1:
        return []
    nearest=min(range(len(points)),key=lambda i:math.dist(point,points[i]))
    if nearest == len(points) - 1 and 1.5 < math.dist(point, points[-1]) <= 3:
        return [points[-1][:]] + [p[:] for p in reversed(points[:-1])]
    if math.dist(point,points[nearest])<=1.5:
        if nearest == len(points) - 1 and math.dist(point, points[nearest]) > 0.5:
            return [points[-1][:]] + [p[:] for p in reversed(points[:-1])]
        return [p[:] for p in reversed(points[:nearest])]
    distance,index=closest_segment(point,points)
    if index is not None and distance<=2:
        return [p[:] for p in reversed(points[:index+1])]
    # Reconnect only to actual saved nodes. The API must verify the connection.
    node=points[nearest]
    if math.hypot(point[0]-node[0],point[2]-node[2])<=12 and abs(point[1]-node[1])<=6:
        return [p[:] for p in reversed(points[:nearest+1])]
    return []
