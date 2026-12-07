"""V5 mine down: extracted Layer-2 execution logic."""
from __future__ import annotations

import math
import time

from .reachability import cache_for
from .mining import (excavate_nearby_ore, plug_cave_water, escape_protected,
                     ESCAPE_ROCK, ESCAPE_SOIL)
from .skills_world import _nav_ground, _Interrupted
from .terrain import is_underground, surface_reached
from .shaft_route import (ensure_shaft, shaft_for, shaft_directions, note_stair,
                          nearest_trunk_cell, active_branch_at, note_branch)
from .shaft_branch import verify_branch_return
from .world_ops import best_tool as _best_tool

from .resource_runtime import (
    _Client, _OPEN_BLOCKS, _ORES, _DROPS, _STONE_PLUS_PICKAXES,
    _WET_BLOCKS, _blocks, _error, _finish,
    _inventory, _pickaxe_next_step, _position, _reflex,
)

def _mine_horizontal(client, pos, directions, steps, stock_before, progress, reflex_cb, start, underground=False):
    """Extend a dry 1x2 ore tunnel, counting only new excavation or travel."""
    name, cache = "mine_down", cache_for(client.mc, pos)
    progress["mode"] = "horizontal_tunnel"
    progress["lowest_y"] = pos[1]
    progress["dug_blocks"] = 0
    start_pos = list(pos)
    visited_cells = {(math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2]))}
    directed = excavate_nearby_ore(
        client, pos, ("iron_ore", "deepslate_iron_ore"), stock_before,
        cache, lambda: _reflex(reflex_cb))
    if directed is not None:
        skip_errs = {"hazard_or_unsupported_ore_path", "ore_passage_not_open", "ore_vertical_only"}
        if not directed["ok"] and directed.get("error") in skip_errs:
            progress["skipped_side_ore"] = directed.get("error")
        else:
            progress.update({"mode": "targeted_ore", "excavation": directed,
                             "dug_blocks": directed["dug_blocks"],
                             "steps_completed": directed["steps_completed"],
                             "gained": directed["gained"]})
            return _finish(name, client, start, directed["ok"], progress, directed["error"])
    ore_targets = [o for o in _blocks(client, _ORES, radius=10, limit=12)
                   if "iron_ore" in o.get("name", "")]
    if ore_targets:
        focus = min(ore_targets, key=lambda o: math.dist(pos, o["pos"]))
        directions = sorted(directions, key=lambda d:
                            -((focus["pos"][0]-pos[0])*d[0] +
                              (focus["pos"][2]-pos[2])*d[1]))

    def finish():
        distance = math.hypot(pos[0] - start_pos[0], pos[2] - start_pos[2])
        progress["net_displacement"] = round(distance, 3)
        advanced = progress["dug_blocks"] > 0 or distance >= 2
        if not advanced:
            cache.mark_block("*", [math.floor(pos[0]), math.floor(pos[1]),
                                   math.floor(pos[2])])
        return _finish(name, client, start, advanced, progress,
                       None if advanced else "tunnel_no_new_blocks")

    stock = stock_before.copy()
    for _ in range(steps):
        if _reflex(reflex_cb):
            return _finish(name, client, start, False, progress, "interrupted_by_danger")
        passage = None
        for dx, dz in directions:
            x, y, z = math.floor(pos[0])+dx, math.floor(pos[1]), math.floor(pos[2])+dz
            if (x, y, z) in visited_cells:
                continue
            cells = {}
            for part, height in (("support", y-1), ("feet", y), ("head", y+1)):
                cells[part] = (client.call("/get_block", {"pos": [x, height, z]})
                               .get("result") or {}).get("name")
            wet = next(([x, height, z] for part, height in (
                ("support", y-1), ("feet", y), ("head", y+1))
                if cells[part] and "water" in cells[part]), None)
            if wet and underground and not progress.get("water_plug"):
                plug = plug_cave_water(client, pos, wet, stock_before,
                                      underground=True, tunnel_entrance=(x, y, z))
                progress["water_plug"] = plug
                if plug["ok"] and plug["kind"] == "plug_spring":
                    cells = {part: (client.call("/get_block", {"pos": [x, height, z]})
                                   .get("result") or {}).get("name")
                             for part, height in (("support", y-1), ("feet", y), ("head", y+1))}
            if (all(cells.values()) and cells["support"] not in _OPEN_BLOCKS and
                    not any("water" in block or "lava" in block or block in _WET_BLOCKS
                            for block in cells.values()) and
                    not cache.block_blocked("*", [x, y, z])):
                passage = (x, y, z, cells, dx, dz)
                break
        if passage is None:
            return finish()
        x, y, z, cells, dx, dz = passage
        for part, height in (("head", y+1), ("feet", y)):
            material = cells[part]
            if material not in _OPEN_BLOCKS:
                tool = _best_tool(stock, material, conserve=True)
                if any(k in material for k in ("stone", "ore", "deepslate")) and not tool:
                    cache.mark_block("*", [x, y, z])
                    return _finish(name, client, start, False, progress, "missing_pickaxe_for_stone")
                if tool:
                    client.call("/equip", {"item": tool, "slot": "hand"})
                client.call("/dig", {"pos": [x, height, z], "collect": True})
                progress["dug_blocks"] += 1
        try:
            moved = (client.call("/move_to", {"x": x, "y": y, "z": z,
                                             "range": 0, "allow_partial": True,
                                             "timeout": 10000}).get("result") or {})
        except Exception:
            cache.mark_block("*", [x, y, z])
            return _finish(name, client, start, False, progress, "tunnel_move_blocked")
        actual = moved.get("pos")
        if not isinstance(actual, list) or len(actual) != 3 or math.dist(actual, [x+.5, y, z+.5]) > 1.6:
            cache.mark_block("*", [x, y, z])
            return _finish(name, client, start, False, progress, "tunnel_move_blocked")
        pos = actual
        visited_cells.add((x, y, z))
        cache.position(pos)
        progress["steps_completed"] += 1
        stock = _inventory(client)
        progress["gained"] = {item: stock[item]-stock_before[item]
                              for item in ("cobblestone", "cobbled_deepslate", *sorted({_DROPS[o] for o in _ORES}))
                              if stock[item] > stock_before[item]}
        ores = _blocks(client, _ORES, radius=10, limit=12)
        for ore in ores:
            nearby = progress["discovered_ores"].setdefault(ore["name"], [])
            if ore["pos"] not in nearby and len(nearby) < 6:
                nearby.append(ore["pos"])
        directed = excavate_nearby_ore(
            client, pos, ("iron_ore", "deepslate_iron_ore"), stock,
            cache, lambda: _reflex(reflex_cb))
        if directed is not None:
            progress["excavation"] = directed
            progress["dug_blocks"] += directed["dug_blocks"]
            progress["steps_completed"] += directed["steps_completed"]
            progress["gained"].update(directed["gained"])
            if not directed["ok"]:
                return _finish(name, client, start, False, progress, directed["error"])
            return finish()
        directions = [(dx, dz)] + [direction for direction in directions
                                   if direction != (dx, dz)]
    return finish()

def mine_down(mc, obs: dict, args: dict, *, reflex_cb=None) -> dict:
    """Probe each forward/down stair cell; never dig directly under the bot."""
    start, client, name = time.monotonic(), _Client(mc), "mine_down"
    progress = {"steps_completed": 0, "lowest_y": None,
                "discovered_ores": {}, "gained": {}}
    def finish(ok, error=None):
        return _finish(name, client, start, ok, progress, error)
    try:
        target_y, steps = args.get("target_y"), args.get("steps", 10)
        if type(target_y) is not int or not -64 <= target_y <= 320 or type(steps) is not int or not 1 <= steps <= 32:
            return finish(False, "invalid_args")
        player = obs.get("player") or {}
        pos = _position(obs)
        if pos is None:
            status = client.call("/status", method="GET").get("result") or {}
            player, pos = status, status.get("pos")
        if not isinstance(pos, list) or len(pos) != 3:
            return finish(False, "missing_position")
        if player.get("in_water") is True or player.get("submerged") is True or cache_for(mc).water_active:
            return finish(False, "in_water_move_to_land_first")
        stock_before = _inventory(client)
        stock = stock_before.copy()
        def no_pick(reason):
            progress["next_step_hint"] = _pickaxe_next_step(stock, is_underground(player))
            return finish(False, reason)
        if (target_y < math.floor(pos[1]) and not any(stock_before[p] > 0 for p in _STONE_PLUS_PICKAXES) and
                stock_before["cobblestone"] + stock_before["cobbled_deepslate"] >= 3):
            return no_pick("craft_stone_pickaxe_before_deeper_mining")
        cache = cache_for(mc, pos)
        branching = args.get("branch") is True
        route = (shaft_for(mc) if branching else
                 ensure_shaft(mc, pos, player.get("dimension"),
                              surface_entry=surface_reached(player.get("terrain") or {}) is True))
        if branching and (not route or len(route.get("waypoints") or []) < 2):
            progress["detail"] = "branch_requires_verified_main_stair"
            return finish(False, "blocked_or_unreachable")
        branch_dir = args.get("direction")
        cardinal = {"east": (1, 0), "west": (-1, 0),
                    "south": (0, 1), "north": (0, -1)}
        if branching and branch_dir not in cardinal:
            return finish(False, "invalid_args")
        existing_branch = active_branch_at(mc, pos) if branching else None
        junction = (existing_branch["return_anchor"] if existing_branch else
                    nearest_trunk_cell(mc, pos) if branching else None)
        if branching and junction is None:
            progress["detail"] = "branch_junction_unverified"
            return finish(False, "blocked_or_unreachable")
        if existing_branch and (existing_branch.get("return_access") or {}).get("status") != "verified":
            progress["detail"] = "branch_access_needs_recheck"
            progress["return_anchor"] = junction
            return finish(False, "blocked_or_unreachable")
        yaw = float(player.get("yaw") or 0)  # Mineflayer yaw is radians.
        directions = sorted(((1, 0), (-1, 0), (0, 1), (0, -1)),
                            key=lambda d: (d[0] + math.sin(yaw)) ** 2 +
                                          (d[1] - math.cos(yaw)) ** 2)
        if branching:
            selected = cardinal[branch_dir]
            directions = [selected]  # An explicit branch heading is intent.
        else:
            directions = shaft_directions(mc, pos, directions)
        # Check the six horizontal columns at feet and one below BEFORE
        # selecting a staircase. A stair-only diagonal probe can miss the
        # adjacent river and make /move_to path through its water.
        dry_directions = []
        wet_directions = []
        for try_dx, try_dz in directions:
            wet = False
            for distance in range(1, 7):
                x = math.floor(pos[0]) + try_dx * distance
                z = math.floor(pos[2]) + try_dz * distance
                for y in (math.floor(pos[1]), math.floor(pos[1]) - 1):
                    cell = (client.call("/get_block", {"pos": [x, y, z]})
                            .get("result") or {}).get("name")
                    if cell and ("water" in cell or cell in _WET_BLOCKS):
                        wet = True
                        break
                if wet:
                    break
            (wet_directions if wet else dry_directions).append((try_dx, try_dz))
        progress["water_avoidance"] = {"wet_directions": wet_directions,
                                        "dry_directions": dry_directions}
        if not dry_directions:
            return finish(False, "too_close_to_water_explore_inland_first")
        directions = dry_directions
        if is_underground(player):
            directed = excavate_nearby_ore(
                client, pos, ("iron_ore", "deepslate_iron_ore"), stock_before,
                cache_for(mc, pos), lambda: _reflex(reflex_cb))
            if directed is not None:
                skip_errs = {"hazard_or_unsupported_ore_path", "ore_passage_not_open", "ore_vertical_only"}
                if not directed["ok"] and directed.get("error") in skip_errs and math.floor(pos[1]) > target_y + 1:
                    progress["skipped_side_ore"] = directed.get("error")
                else:
                    progress.update({"mode": "targeted_ore", "excavation": directed,
                                     "dug_blocks": directed["dug_blocks"],
                                     "steps_completed": directed["steps_completed"],
                                     "gained": directed["gained"]})
                    return finish(directed["ok"], directed["error"])
        if math.floor(pos[1]) <= 40 and pos[1] <= target_y + 1 and steps > 0:
            return _mine_horizontal(client, pos, directions, steps, stock_before,
                                    progress, reflex_cb, start, is_underground(player))
        # Preflight the requested 6-step mining segment, not just the first
        # few stairs: exposed river water can lurk below the fourth step.
        first_probes = None
        dx, dz = directions[0]
        saw_hazard, saw_unsupported, saw_unknown = False, False, False
        best_dry_depth = 0
        for try_dx, try_dz in directions:
            dry_depth, candidate_first = 0, None
            for distance in range(1, min(steps, 6) + 1):
                px, py, pz = (math.floor(pos[0]) + try_dx * distance,
                              math.floor(pos[1]) - distance,
                              math.floor(pos[2]) + try_dz * distance)
                candidate = {}
                for kind, test_y in (("support", py - 1), ("feet", py),
                                     ("head", py + 1), ("above", py + 2)):
                    response = client.call("/get_block", {"pos": [px, test_y, pz]})
                    candidate[kind] = (response.get("result") or {}).get("name")
                if any(cell and ("lava" in cell or "water" in cell or
                                 cell in _WET_BLOCKS) for cell in candidate.values()):
                    saw_hazard = True
                    wet = next(([px, ty, pz] for part, ty in (
                        ("support", py-1), ("feet", py), ("head", py+1), ("above", py+2))
                        if candidate[part] and "water" in candidate[part]), None)
                    if wet and (is_underground(player) or progress["steps_completed"] > 0) and not progress.get("water_plug"):
                        plug = plug_cave_water(client, pos, wet, stock,
                                              underground=True, tunnel_entrance=(px, py, pz))
                        progress["water_plug"] = plug
                        if plug["ok"] and plug["kind"] == "plug_spring":
                            candidate = {part: (client.call("/get_block", {"pos": [px, ty, pz]})
                                                .get("result") or {}).get("name")
                                         for part, ty in (
                                             ("support", py-1), ("feet", py),
                                             ("head", py+1), ("above", py+2))}
                            if all(v and "water" not in v and "lava" not in v
                                   for v in candidate.values()):
                                if candidate_first is None:
                                    candidate_first = candidate
                                dry_depth += 1
                                continue
                    break
                if any(not cell for cell in candidate.values()):
                    saw_unknown = True
                    break
                if candidate["support"] in _OPEN_BLOCKS:
                    saw_unsupported = True
                    break
                if candidate_first is None:
                    candidate_first = candidate
                dry_depth += 1
            if dry_depth > best_dry_depth:
                best_dry_depth, dx, dz = dry_depth, try_dx, try_dz
                first_probes = candidate_first
            if best_dry_depth >= min(steps, 6):
                break  # Keep single straight locked direction without probing other 3 sides.
            if (route and route.get("direction") == [try_dx, try_dz]
                    and dry_depth > 0):
                break  # Preserve a usable shaft rather than choosing a longer turn.
            if best_dry_depth >= min(steps, 6):
                break
        if first_probes is None:
            error = ("hazard_water_or_lava_ahead" if saw_hazard else
                     "unsupported_stair" if saw_unsupported else
                     "unsafe_fluid_or_unknown")
            return finish(False, error)
        progress["initial_safe_stair_depth"] = best_dry_depth
        progress["lowest_y"] = pos[1]
        for step_idx in range(steps):
            if math.floor(pos[1]) <= target_y:
                return finish(True)
            if _reflex(reflex_cb):
                return finish(False, "interrupted_by_danger")
            x, y, z = math.floor(pos[0]) + dx, math.floor(pos[1]) - 1, math.floor(pos[2]) + dz
            # Support is one block lower than the next stair; clear a 1x3
            # forward passage. Do not step onto fluids or unsupported air.
            if step_idx == 0:
                probes = first_probes
            else:
                probes = {}
                for kind, test_y in (("support", y - 1), ("feet", y),
                                     ("head", y + 1), ("above", y + 2)):
                    response = client.call("/get_block", {"pos": [x, test_y, z]})
                    probes[kind] = (response.get("result") or {}).get("name")
            if any(cell and ("lava" in cell or "water" in cell or
                             cell in _WET_BLOCKS) for cell in probes.values()):
                wet = next(([x, ty, z] for part, ty in (
                    ("support", y-1), ("feet", y), ("head", y+1), ("above", y+2))
                    if probes[part] and "water" in probes[part]), None)
                if wet and (is_underground(player) or progress["steps_completed"] > 0) and not progress.get("water_plug"):
                    plug = plug_cave_water(client, pos, wet, stock,
                                          underground=True, tunnel_entrance=(x, y, z))
                    progress["water_plug"] = plug
                    if plug["ok"] and plug["kind"] == "plug_spring":
                        probes = {part: (client.call("/get_block", {"pos": [x, ty, z]})
                                        .get("result") or {}).get("name")
                                  for part, ty in (
                                      ("support", y-1), ("feet", y),
                                      ("head", y+1), ("above", y+2))}
                if any(cell and ("lava" in cell or "water" in cell or
                                 cell in _WET_BLOCKS) for cell in probes.values()):
                    return finish(False, "hazard_water_or_lava_ahead")
            if any(not cell for cell in probes.values()):
                return finish(False, "unsafe_fluid_or_unknown")
            if probes["support"] in {"air", "cave_air", "void_air"}:
                bridged = False
                filler = next((it for it in ("cobblestone", "cobbled_deepslate", "dirt", "andesite", "diorite", "granite")
                               if stock.get(it, 0) > 0), None)
                if filler and progress["steps_completed"] > 0:
                    below2 = (client.call("/get_block", {"pos": [x, y - 2, z]}).get("result") or {}).get("name")
                    if below2 and below2 not in _OPEN_BLOCKS and below2 not in _WET_BLOCKS and "lava" not in below2 and "water" not in below2:
                        try:
                            client.call("/place", {"item": filler, "pos": [x, y - 1, z]})
                            after_sup = (client.call("/get_block", {"pos": [x, y - 1, z]}).get("result") or {}).get("name")
                            if after_sup and after_sup not in {"air", "cave_air", "void_air"}:
                                probes["support"] = after_sup
                                stock[filler] = max(0, stock[filler] - 1)
                                bridged = True
                        except Exception:
                            pass
                if not bridged:
                    return finish(False, "unsupported_stair")
            for level in ("above", "head", "feet"):
                material = probes[level]
                if material not in _OPEN_BLOCKS:
                    cell = [x, y + {"feet": 0, "head": 1, "above": 2}[level], z]
                    from .mining import escape_protection_reason
                    protected = escape_protection_reason(mc, cell)
                    if protected:
                        progress.update(detail=("protected_route_support"
                                                if protected == "verified_route_support"
                                                else protected),
                                        protection_reason=protected,
                                        blocker_pos=cell, blocker_block=material)
                        return finish(False, "blocked_or_unreachable")
                    if _reflex(reflex_cb):
                        return finish(False, "interrupted_by_danger")
                    is_mineral = any(term in material for term in
                                     ("stone", "ore", "deepslate", "obsidian"))
                    tool = _best_tool(stock, material, conserve=True)
                    if is_mineral and tool is None:
                        return no_pick("missing_pickaxe_for_stone")
                    if tool:
                        client.call("/equip", {"item": tool, "slot": "hand"})
                    client.call("/dig", {"pos": cell,
                                         "collect": True})
                    stock = _inventory(client)
                    progress["gained"] = {
                        item: stock[item] - stock_before[item]
                        for item in ("cobblestone", "cobbled_deepslate", *sorted({_DROPS[o] for o in _ORES}))
                        if stock[item] > stock_before[item]}
            if _reflex(reflex_cb):
                return finish(False, "interrupted_by_danger")
            previous_pos = pos
            moved = client.call("/move_to", {"x": x, "y": y, "z": z, "range": 0,
                                             "allow_partial": True, "timeout": 10000}).get("result") or {}
            actual = moved.get("pos")
            if not isinstance(actual, list) or len(actual) != 3 or math.dist(actual, [x + .5, y, z + .5]) > 1.6:
                return finish(False, "stair_move_blocked")
            pos = actual
            if branching:
                if step_idx == 0 and existing_branch is None:
                    connection = verify_branch_return(
                        client, mc, [x, y, z], junction, stock,
                        lambda: _reflex(reflex_cb), start)
                    progress["branch_connection"] = connection
                    verified = connection["return_access"] == "verified"
                    note_branch(mc, junction, previous_pos, pos,
                                verified=verified)
                    if not verified:
                        progress["detail"] = connection.get("detail", "branch_return_unverified")
                        return finish(False, "blocked_or_unreachable")
                else:
                    note_branch(mc, junction, previous_pos, pos)
                progress["branch_return_verified"] = (
                    (existing_branch or (route.get("branches") or [{}])[-1]
                     ).get("return_access", {}).get("status")
                    == "verified")
                progress["return_anchor"] = junction
                if not progress["branch_return_verified"]:
                    progress["detail"] = "branch_access_needs_recheck"
                    return finish(False, "blocked_or_unreachable")
            else:
                note_stair(mc, previous_pos, pos, (dx, dz))
            progress["steps_completed"] += 1
            if y < 55 and progress["steps_completed"] % 8 == 0 and stock.get("torch", 0) > 0:
                try:
                    tpos = [math.floor(previous_pos[0]), math.floor(previous_pos[1]), math.floor(previous_pos[2])]
                    client.call("/place", {"item": "torch", "pos": tpos})
                    stock["torch"] = max(0, stock["torch"] - 1)
                    progress["torches_placed"] = progress.get("torches_placed", 0) + 1
                except Exception:
                    pass
            progress["lowest_y"] = min(progress["lowest_y"], pos[1])
            progress["shaft_entry_pos"] = route["entry_pos"] if route else None
            progress["shaft_dir"] = [dx, dz]
            if (target_y < math.floor(pos[1]) and not any(stock_before[p] > 0 for p in _STONE_PLUS_PICKAXES) and
                    stock["cobblestone"] + stock["cobbled_deepslate"] >= 3):
                progress["craft_stone_pickaxe_now"] = True
                return finish(True)
            for ore in _blocks(client, _ORES, radius=6, limit=12):
                progress["discovered_ores"].setdefault(ore["name"], [])
                if ore["pos"] not in progress["discovered_ores"][ore["name"]]:
                    progress["discovered_ores"][ore["name"]].append(ore["pos"])
            if progress["discovered_ores"]:
                return finish(True)
        return finish(progress["steps_completed"]>0,"no_stair_progress")
    except _Interrupted:
        return finish(False,"interrupted_by_danger")
    except Exception as exc:
        return finish(False,_error(exc))
