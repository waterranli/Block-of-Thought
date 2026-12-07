"""Compact 3D local spatial perception for LLM-first Minecraft play."""
from __future__ import annotations

import math
import json

from .block_physics import is_canopy, is_fluid, is_passable, is_supportive, is_removable
from .shaft_route import shaft_for, return_targets, closest_segment
from .voxel_cache import voxels_for
from .mining import escape_protected

_WATER = frozenset({"water", "flowing_water", "bubble_column"})
_LAVA = frozenset({"lava", "flowing_lava"})
_CARDINALS = (("north", 0, -1), ("south", 0, 1), ("east", 1, 0), ("west", -1, 0))
_MAX_PROBES = 20


def _pos3(p) -> bool:
    return (isinstance(p, (list, tuple)) and len(p) == 3 and
            all(type(v) in (int, float) and math.isfinite(v) for v in p))


def _compass(dx: float, dz: float) -> str:
    if math.hypot(dx, dz) < 1.0:
        return "here"
    angle = math.degrees(math.atan2(dz, dx))  # 0=E, 90=S, -90=N, 180=W
    dirs = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")
    idx = int(((angle + 22.5) % 360) // 45)
    return dirs[idx]


def _passable(name: str | None) -> bool:
    return is_passable(name)


def _solid(name: str | None) -> bool:
    return is_supportive(name)


def build_spatial_view(mc, raw: dict, center, blocks: dict, entities: list,
                       *, probe: bool = False) -> dict:
    """Build a high-signal, low-token 3D local spatial summary."""
    if not _pos3(center):
        return {}
    x, y, z = math.floor(center[0]), math.floor(center[1]), math.floor(center[2])
    voxels = voxels_for(mc)
    voxels.warm(raw)

    known: dict[tuple[int, int, int], str | None] = {}
    for b in (raw.get("visible_blocks") or []):
        if isinstance(b, dict) and _pos3(b.get("pos")):
            name = b.get("name")
            if isinstance(name, str):
                known[tuple(math.floor(v) for v in b["pos"])] = name
    for name, pts in ((raw.get("nearby") or {}).get("blocks") or {}).items():
        if not isinstance(pts, list):
            continue
        for p in pts:
            if _pos3(p):
                known.setdefault(tuple(math.floor(v) for v in p), name)

    if probe:
        voxels.prefetch_sections(center, radius_blocks=5)
    probes_used = 0

    def get_block(bx: int, by: int, bz: int) -> str | None:
        nonlocal probes_used
        key = (bx, by, bz)
        if key in known:
            return known[key]
        cached = voxels.get(key)
        if cached is not None:
            known[key] = cached
            return cached
        if not probe or probes_used >= _MAX_PROBES:
            return None
        probes_used += 1
        try:
            rep = mc.call("/get_block", {"pos": [bx, by, bz]})
            name = None if rep.get("ok") is False else (rep.get("result") or {}).get("name")
            if not isinstance(name, str):
                name = None
        except Exception:
            name = None
        known[key] = name
        if name is not None:
            voxels.put(key, name)
        return name

    # 1. Vertical profile (include exact block coordinates to prevent off-by-one dig errors)
    underfoot = get_block(x, y - 1, z) or "unknown"
    # A bounded local ray cannot establish unbroken sky beyond the samples.
    overhead = "overhead_unverified"
    for dy in (2, 3, 4, 5, 6, 7):
        # Immediate roof needs live evidence; more distant roof observations
        # reuse known voxels instead of displacing near-footstep probes.
        b = (get_block(x, y + dy, z) if dy <= 3 else
             known.get((x, y + dy, z)) or voxels.get((x, y + dy, z)))
        if b is None:
            continue
        if is_canopy(b):
            if overhead == "overhead_unverified":
                overhead = f"under_leaves(pos={[x, y + dy, z]})"
        elif _solid(b):
            overhead = f"solid_roof({b}, pos={[x, y + dy, z]})"
            break
        elif b in _WATER:
            overhead = f"water_above(pos={[x, y + dy, z]})"
            break
        elif b in _LAVA:
            overhead = f"lava_above(pos={[x, y + dy, z]})"
            break

    # 2. Four cardinal passability radar (1..2m probed directly + known blocks to 3m)
    cardinal = {}
    blocked_dirs = 0
    step_up_dirs = 0
    for dname, dx, dz in _CARDINALS:
        status = None
        open_dist = 0
        for step in (1, 2, 3):
            nx, nz = x + dx * step, z + dz * step
            # Only spend live probes on step=1 (and step=2 if step=1 is open)
            feet = get_block(nx, y, nz) if step <= 2 else known.get((nx, y, nz))
            head = get_block(nx, y + 1, nz) if step == 1 else known.get((nx, y + 1, nz))
            below = get_block(nx, y - 1, nz) if step == 1 else known.get((nx, y - 1, nz))
            if feet in _LAVA or below in _LAVA:
                status = f"lava_hazard(at {step}m)"
                break
            if feet in _WATER or below in _WATER:
                status = f"water(at {step}m)"
                break
            if _solid(feet):
                # Check if we can step up +1
                above_head = known.get((nx, y + 2, nz))
                if step == 1 and _passable(head) and _passable(above_head) and above_head is not None:
                    status = f"step_up(+1 at {[nx, y, nz]}: {feet})"
                    step_up_dirs += 1
                else:
                    status = f"wall_blocked(at {[nx, y, nz]}: {feet})"
                    if step == 1:
                        blocked_dirs += 1
                break
            if _solid(head):
                status = f"low_ceiling(at {[nx, y + 1, nz]}: {head})"
                if step == 1:
                    blocked_dirs += 1
                break
            if step == 1 and below is not None and _passable(below):
                # An empty immediate floor is not proof of a one-block step.
                # Confirm the next layer has real support, using at most one
                # additional bounded probe; share the same physics as navigation.
                below2 = get_block(nx, y - 2, nz)
                if below2 is None:
                    status = "drop_unknown(at 1m)"
                elif _solid(below2):
                    status = "step_down(-1 at 1m)"
                elif _passable(below2):
                    status = "drop_cliff(at 1m)"
                else:
                    status = "drop_unsafe(at 1m)"
                break
            if feet is not None:
                open_dist = step
        if status is None:
            status = f"open_flat({open_dist}m)" if open_dist > 0 else "unobserved"
        cardinal[dname] = status

    # 3. Relative resource summary (top 8 types)
    resources_rel = {}
    for btype, pts in list((blocks or {}).items())[:8]:
        if not pts:
            continue
        p = pts[0]
        if not _pos3(p):
            continue
        dx, dy, dz = p[0] - center[0], p[1] - center[1], p[2] - center[2]
        hdist = round(math.hypot(dx, dz), 1)
        dy_i = int(round(dy))
        if abs(dy) <= 2:
            vtag = "same_level"
        elif dy_i >= 5:
            vtag = f"above+{dy_i}/need_ascent"
        elif dy_i <= -5:
            vtag = f"below{dy_i}/need_mine_down"
        else:
            vtag = f"above+{dy_i}" if dy > 0 else f"below{dy_i}"
        rtag = ""
        if probe and hdist <= 12.0 and abs(dy) <= 4.0:
            from .local_pathfinder import find_local_path
            if voxels.get((x, y, z)) is not None:
                lp = find_local_path(voxels, center, p, reach_dist=3.2, max_expansions=160, max_range=12)
                rtag = ", walk_ok" if lp is not None else ", wall_or_cliff"
        resources_rel[btype] = f"{_compass(dx, dz)} {hdist}m ({vtag}{rtag}, pos={[int(math.floor(v)) for v in p]})"

    # 4. Relative entity summary (with dy & occlusion)
    entities_rel = []
    raw_ents = (raw.get("nearby_entities") or (raw.get("nearby") or {}).get("entities") or [])
    pos_by_id = {e.get("id"): e.get("pos") for e in raw_ents if isinstance(e, dict) and _pos3(e.get("pos"))}
    for e in (entities or [])[:8]:
        if not isinstance(e, dict):
            continue
        epos = pos_by_id.get(e.get("id"))
        if _pos3(epos):
            dx, dy, dz = epos[0] - center[0], epos[1] - center[1], epos[2] - center[2]
            comp = _compass(dx, dz)
            dy_i = int(round(dy))
            vis = "exposed" if e.get("exposed") is True else ("occluded" if e.get("exposed") is False else "")
            tag = f"{e.get('name')}({e.get('type')}, id={e.get('id')}): {comp} {e.get('dist')}m, dy={dy_i:+d}"
            if vis:
                tag += f", {vis}"
            entities_rel.append(tag)
        else:
            entities_rel.append(f"{e.get('name')}({e.get('type')}, id={e.get('id')}): {e.get('dist')}m")

    in_pit = blocked_dirs >= 3 or (
        blocked_dirs >= 2 and (blocked_dirs + step_up_dirs) >= 3 and overhead.startswith("solid_roof(")
    )
    vertical = {
        "underfoot": underfoot,
        "overhead": overhead,
        "in_pit": in_pit,
        # The nearest top cell may become air after a *partial* terrain
        # operation. Make its current exact fact visible even when the
        # higher sky remains unverified; past model memory is not geometry.
        "above_2": {"pos": [x, y + 2, z],
                    "block": get_block(x, y + 2, z) or "unknown"},
    }
    if is_canopy(underfoot):
        vertical["on_canopy"] = True
    if in_pit or overhead.startswith("solid_roof("):
        # Distant high logs describe a nearby tree, not this player's depth.
        # Perception reports the local constraint; the model owns the escape choice.
        vertical["surface_hint"] = "局部通路被围挡或头顶有实心顶板；通向地表的路线仍需核验"
    # Recorded shaft geometry is a physical memory, not a guaranteed path.
    # Expose its relative bearing and nearby return waypoint without probing
    # the server or choosing an action on the model's behalf.
    route = shaft_for(mc)
    shaft_view = None
    if route and _pos3(route.get("entry_pos")):
        entry = route["entry_pos"]
        dx, dy, dz = (entry[i] - center[i] for i in range(3))
        shaft_view = {"entry_pos": entry,
                      "entry_relative": f"{_compass(dx, dz)} {math.hypot(dx, dz):.1f}m, dy={dy:+.1f}",
                      "path_verified_now": False}
        targets = return_targets(mc, center)
        if targets:
            shaft_view["next_recorded_waypoint"] = targets[0]
        distance, index = closest_segment(center, route["waypoints"])
        if index is not None and distance <= 2:
            a, b = route["waypoints"][index:index+2]
            heading = next((name for name, sx, sz in _CARDINALS
                            if (sx, sz) == (a[0] - b[0], a[2] - b[2])), None)
            if heading:
                shaft_view["recorded_ascent_heading"] = heading
    # 4. Compact 5x5 local top-down ASCII map (N=top, W=left, @=player)
    def _cell_char(cx: int, cz: int) -> str:
        if cx == x and cz == z:
            return "@"
        f_blk = get_block(cx, y, cz) if abs(cx - x) <= 1 and abs(cz - z) <= 1 else known.get((cx, y, cz))
        h_blk = get_block(cx, y + 1, cz) if abs(cx - x) <= 1 and abs(cz - z) <= 1 else known.get((cx, y + 1, cz))
        b_blk = get_block(cx, y - 1, cz) if abs(cx - x) <= 1 and abs(cz - z) <= 1 else known.get((cx, y - 1, cz))
        if f_blk is None and h_blk is None and b_blk is None:
            return "?"
        if f_blk in _LAVA or b_blk in _LAVA or h_blk in _LAVA:
            return "!"
        if f_blk in _WATER or b_blk in _WATER:
            return "~"
        for blk in (f_blk, h_blk):
            if blk and blk.endswith(("_log", "_stem")):
                return "T"
            if blk and blk.endswith("_ore"):
                return "O"
        if (f_blk and is_canopy(f_blk)) or (h_blk and is_canopy(h_blk)):
            return "L"
        if _solid(h_blk):
            return "#"
        if _solid(f_blk):
            return "+" if h_blk is not None and _passable(h_blk) else "#"
        if b_blk is not None and _passable(b_blk):
            return ","
        return "."

    map_rows = ["".join(_cell_char(x + dx, z + dz) for dx in range(-2, 3)) for dz in range(-2, 3)]
    result = {
        "vertical": vertical,
        "cardinal": cardinal,
        "map_5x5": {
            "legend": "@=you .=flat +=step_up ,=drop #=wall L=leaves ~=water !=lava T=log O=ore ?=unknown (N=top,W=left)",
            "rows": map_rows,
        },
        "resources_rel": resources_rel,
        "entities_rel": entities_rel,
    }
    # Local 3D layers are *facts*, with unknown cells preserved. Front-load
    # exact adjacent action anchors: no inferred dig(air) or unsupported place.
    def cell_token(n):
        if n is None: return "?"
        if n in _LAVA: return "!"
        if n in _WATER: return "~"
        if is_canopy(n): return "L"
        if is_passable(n): return "."
        return "#"
    layers = {}
    for dy in (-1, 0, 1, 2):
        layers[str(dy)] = ["".join(cell_token(get_block(x+dx, y+dy, z+dz))
                                      for dx in (-1, 0, 1)) for dz in (-1, 0, 1)]
    result["local_3d"] = {"layers": layers,
                          "legend": ".=free #=solid L=canopy ~=water !=lava ?=unknown"}
    edit_hints = {}
    for direction, dx, dz in _CARDINALS:
        bx, bz = x+dx, z+dz
        dig = []
        for h in (0, 1):
            n = known.get((bx, y+h, bz))
            cell = (bx, y+h, bz)
            if n and is_removable(n) and not is_fluid(n) and not escape_protected(mc, cell):
                dig.append({"pos": list(cell), "block": n})
        hint = {}
        if dig: hint["dig"] = dig
        floor = known.get((bx, y-1, bz))
        if (floor is not None and is_passable(floor) and
                is_supportive(underfoot, allow_canopy=False) and
                not escape_protected(mc, (bx, y-1, bz))):
            hint["supported_place"] = [bx, y-1, bz]
        if hint: edit_hints[direction] = hint
    if edit_hints: result["local_edit_hints"] = edit_hints
    if shaft_view:
        result["shaft_route"] = shaft_view
    # Exact spatial facts take precedence over optional remote resource/entity
    # summaries. Never fabricate unknown cells merely to satisfy a token limit.
    while len(json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)) > 1400:
        if result["entities_rel"]:
            result["entities_rel"].pop()
        elif result["resources_rel"]:
            result["resources_rel"].pop(next(reversed(result["resources_rel"])))
        else:
            break
    return result
