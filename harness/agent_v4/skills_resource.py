"""Bounded, observable Minecraft resource skills (GOAL V4, Track B3).

Only ordinary player API endpoints are used. An ambiguous action failure is
never retried without re-observation. No model, admin, or world reset calls.
"""
from __future__ import annotations

from collections import Counter
import math
import re
import time

try:
    from harness.shared.recipe_planner import RecipeCatalog, ResourceLedger
except ImportError:
    from shared.recipe_planner import RecipeCatalog, ResourceLedger
from .block_physics import is_canopy, is_supportive
from .reachability import cache_for
from .mining import (excavate_nearby_ore, plug_cave_water, escape_protected,
                     ESCAPE_ROCK, ESCAPE_SOIL)
from .cave_water import FILLERS
from .reflex import SHORE_FREE
from .skills_world import _Execution, _nav_walk, _nav_ground, _Interrupted, _dry_segment, _navigate
from .terrain import is_underground, surface_reached
from .shaft_route import ensure_shaft, shaft_directions, note_stair, stair_cells
from .schema import normalize_error
from .resource_eval import DRY_PASSABLE, DROP_PASSABLE, RAY_PASSABLE, observed_material
from .resource_eval import (collection_cost, gather_radius, geometry_rejection,
                            valid_position, STONE_MATERIALS, mining_cost,
                            GATHER_SECONDS, preparation_budget, preparation_cost, access_score, resource_region, drop_landing,
                            soft_vegetation, access_candidate_cost, access_transition)
from .survival_guide import urgent_supply
from .world_ops import best_tool as _best_tool, live_inventory


# Re-exports in legacy entry modules preserve old import paths.
from .resource_runtime import (
    TERMINAL_RAW_ITEMS,
    _AXES,
    _CHARCOAL_INPUTS,
    _Client,
    _DANGER,
    _DROPS,
    _ITEM,
    _LOGS,
    _OPEN_BLOCKS,
    _ORES,
    _PICKAXES,
    _RAW_ORE_SOURCES,
    _RESERVE,
    _SMELTS,
    _STONE_PLUS_PICKAXES,
    _WET_BLOCKS,
    _WOOL_COLORS,
    _access_block,
    _blocks,
    _dry_state,
    _error,
    _finish,
    _inventory,
    _local_stone_faces,
    _nearest,
    _observation,
    _pickaxe_next_step,
    _position,
    _reflex,
    _resource_walk,
    _stock,
    _verified_stair_cell,
)
from .resource_access import (
    _access_plans,
    _dig_stance_reachable,
    _prepare_access,
    _recover_pickup,
)
from .craft_smelt import (
    _collection_advice,
    _find_station,
    _fuel,
    _place_station,
    _section,
    craft_chain,
    smelt_item,
)
from .mine_down import (
    _mine_horizontal,
    mine_down,
)


def gather_block(mc, obs: dict, args: dict, *, reflex_cb=None) -> dict:
    """Find and harvest exposed blocks; verify actual item deltas after digs."""
    start, client, name = time.monotonic(), _Client(mc), "gather_block"
    requested_count = args.get("count", 1) if isinstance(args, dict) else None
    progress = {"gained": {}, "attempts": 0, "blocked_positions": [],
                "blocks_dug":0,"pickup_failures":0,"pickup_recovery_attempts":0,
                "preparation_dug":0,"preparation_placed":0,"block_probes":0}
    def finish(ok,error=None):
        # Skill execution progress is not the same as the requested resource
        # goal. The latter is verified only through actual inventory deltas.
        gained = sum(max(0, int(v)) for v in progress.get("gained", {}).values())
        valid_count = type(requested_count) is int and 1 <= requested_count <= 64
        if valid_count:
            progress["requested_count"] = requested_count
            progress["remaining_count"] = max(0, requested_count-gained)
        goal_met = bool(valid_count and gained >= requested_count)
        progress["goal_met"] = goal_met
        interrupted = error in ("interrupted_by_danger", "entered_water_abort",
                                "not_ready_or_dead", "timeout_unknown_outcome",
                                "transport_or_json_error", "dimension_changed")
        if interrupted:
            progress["status"] = "interrupted"
        elif goal_met:
            progress["status"] = "completed"
            progress.pop("partial", None)
        elif (progress.get("partial") is True or gained or
              progress["blocks_dug"] or progress["preparation_dug"] or
              progress["preparation_placed"]):
            progress["status"] = "partial"
            progress["partial"] = True
        else:
            progress["status"] = "blocked"
        if goal_met and ok and not interrupted and all(t.endswith("_ore") for t in expanded) and deadline-time.monotonic()>=3:
            try:
                hints = {}
                for b in _blocks(client, expanded, radius=6, limit=8):
                    if b.get("name") in expanded and valid_position(b.get("pos")):
                        hints.setdefault(b["name"], []).append(b["pos"])
                if hints:
                    progress["discovered_ores"] = hints
            except Exception:
                pass  # A failed optional scan does not undo verified collection.
        return _finish(name,client,start,ok,progress,error)
    try:
        types = args.get("block_types") if isinstance(args, dict) else None
        count, radius = args.get("count", 1), args.get("radius", 32)
        if not isinstance(types, list) or not types or not all(
                isinstance(x, str) and (_ITEM.fullmatch(x) or x in ("any_log", "log")) for x in types):
            return finish(False, "invalid_block_types")
        if type(count) is not int or not 1 <= count <= 64 or type(radius) is not int:
            return finish(False, "invalid_args")
        player_status = obs.get("player") or {}
        if player_status.get("in_water") is True or player_status.get("submerged") is True or cache_for(mc).water_active:
            return finish(False, "in_water_move_to_land_first")
        expanded = list(dict.fromkeys(x for t in types for x in
                                      (_LOGS if t in ("any_log", "log") else
                                       _RAW_ORE_SOURCES.get(t, (t,)))))
        wanted = set(_DROPS.get(x, x) for x in expanded)
        stock = _inventory(client)
        before = stock.copy()
        cache=cache_for(mc,_position(obs))
        nav_failures = no_yield = 0
        deadline=start+GATHER_SECONDS
        stone_gather = bool(expanded) and all(b in STONE_MATERIALS for b in expanded)
        filtered_underwater = 0
        player_pos = _position(obs)
        ore_hunt = bool(player_pos and is_underground(player_status) and
                        all("ore" in block for block in expanded))
        if not valid_position(player_pos):
            return finish(False, "position_unknown")
        anchor_y = player_pos[1]
        search_radius = gather_radius(radius, ore_hunt)
        attempts = min(count + 3, 8) if ore_hunt else min(count * 3 + 4, 24)
        choices=[]

        approach_hops = 0
        def approach_resource(block, player, *, allow_chain=True):
            """Approach one observed candidate; never mistake XY arrival for reach."""
            nearest = block["pos"]
            above = _access_block(client, (nearest[0], nearest[1]+1, nearest[2]))
            if above in _WET_BLOCKS or above and "lava" in above:
                return "finish", False, "water_or_lava_cover"
            ex = _Execution(mc, "gather_block", reflex_cb)
            ex.nav_seconds = max(3, min(24, deadline-ex.started-2))
            try:
                approach = _navigate(
                    ex, {**obs, "player": {**player_status, "pos": player}},
                    [nearest[0]+.5, None, nearest[2]+.5])
            finally:
                client.api_calls += ex.calls
            p = approach.get("progress") or {}
            progress["approach"] = {k: p.get(k) for k in
                                    ("to", "moved", "distance_reduced",
                                     "navigation_status", "movement_error")}
            if not valid_position(p.get("to")):
                return "finish", False, "resource_approach_unverified"
            nonlocal player_pos
            player_pos = p["to"]
            target = [v+.5 for v in nearest]
            remaining_dist = math.dist(player_pos, target)
            reduced = math.dist(player, target)-remaining_dist
            progress.update(target_pos=list(nearest), target_block=block["name"],
                            remaining_distance=round(remaining_dist, 2),
                            distance_reduced=round(reduced, 2))
            if remaining_dist <= 4.5:
                return "reobserve", False, None
            if (reduced > .15 and p.get("navigation_status") != "unknown"
                    and approach.get("error") not in
                    ("hazard_detected", "interrupted_by_danger",
                     "movement_unverified", "dimension_changed")):
                progress.update(status="partial", partial=True,
                                detail="resource_approach_progress")
                nonlocal approach_hops
                if allow_chain and approach_hops < 1 and reduced >= 3.0 and deadline - time.monotonic() >= 10.0 and remaining_dist <= 12.0:
                    approach_hops += 1
                    return "reobserve", False, None
                return "finish", True, None
            cache.mark_block("access_candidate:" + block["name"], nearest, ttl=45)
            horizontal = math.hypot(player_pos[0]-target[0],
                                    player_pos[2]-target[2])
            if horizontal <= 1.5 and abs(player_pos[1]-target[1]) > 3:
                progress["next_step_hint"] = "needs_elevation_or_lower_resource"
                return "finish", False, "resource_approach_incomplete"
            return "finish", False, "resource_approach_incomplete"

        def directed_approach(player, stock):
            directed = excavate_nearby_ore(
                client, player, expanded, stock, cache,
                lambda: _reflex(reflex_cb), deadline=deadline, radius=search_radius)
            if directed is None:
                return None
            progress["excavation"] = directed
            progress["target_pos"] = directed["target"]
            progress["target_block"] = directed["ore"]
            progress["blocks_dug"] += directed.get("dug_blocks", 0)
            progress["preparation_dug"] += directed.get("preparation_dug", 0)
            after = _inventory(client)
            progress["gained"] = {x: after[x]-before[x] for x in wanted if after[x]>before[x]}
            complete = sum(progress["gained"].values()) >= count
            if not complete and directed.get("ok") and not directed.get("error"):
                progress.update(status="partial", partial=True, detail="ore_tunnel_advanced_retry")
                return finish(True)
            return finish(complete, directed.get("error"))

        for attempt in range(attempts):
            # A failed wood harvest cannot exhaust the whole budget on remote
            # stand enumeration; retry only after a verified local change.
            if (all(n.endswith(("_log", "_stem")) for n in expanded)
                    and progress["block_probes"] >= 48 and not progress["gained"]):
                progress["next_step_hint"] = "wood_probe_budget: change_position_before_retry"
                break
            if deadline-time.monotonic()<3:
                progress["budget_exhausted"]=True;break
            if _reflex(reflex_cb):
                return finish(False, "interrupted_by_danger")
            if attempt or reflex_cb is not None:
                state = client.call("/status", method="GET").get("result") or {}
                if not valid_position(state.get("pos")):
                    return finish(False, "position_unknown")
                player_pos = state["pos"]
                if state.get("in_water") or state.get("submerged"):
                    return finish(False, "entered_water_abort")
                if state.get("alive") is False or state.get("ready") is False or state.get("busy"):
                    return finish(False, "not_ready_or_dead")
            blocks = _blocks(client, expanded, max(1, min(128, search_radius)))
            player = player_pos
            cache.position(player)
            # Nearby exposed stone is a physical resource fact, independent
            # of any V4 recipe quota or shallow-prospect state machine.
            if stone_gather and radius<=6:
                local=[b for b in _local_stone_faces(client,player)
                       if not cache.block_blocked(b["name"],b["pos"])]
                blocks=list({tuple(b["pos"]):b for b in blocks+local}.values())
            observed = [b for b in blocks if b.get("name") in expanded and
                        valid_position(b.get("pos"))]
            rejected = Counter()
            choices = []
            for block in observed:
                reason = geometry_rejection(block["name"], block["pos"], player, search_radius, access=True)
                if reason:
                    rejected[reason] += 1
                elif cache.block_blocked(block["name"], block["pos"]):
                    rejected["unreachable_cache"] += 1
                else:
                    choices.append(block)
            from .voxel_cache import LocalVoxelCache
            from .local_pathfinder import find_local_path
            _voxels = LocalVoxelCache(mc)
            _pcell = (math.floor(player[0]), math.floor(player[1]), math.floor(player[2]))
            _sec_blocks = getattr(mc, "_agent_v4_section_blocks", None)
            _has_sec = isinstance(_sec_blocks, dict) and len(_sec_blocks) > 0

            def _local_unreachable(b):
                if not _has_sec:
                    return False
                bp = b["pos"]
                if math.dist(player, bp) > 12.0:
                    return False
                goal = (math.floor(bp[0]), math.floor(bp[1]), math.floor(bp[2]))
                return find_local_path(_voxels, _pcell, goal, reach_dist=2.5, max_range=12, max_expansions=400) is None

            def candidate_priority(b):
                return (bool(b["name"].endswith("_ore") and
                             escape_protected(mc, b["pos"])),
                        cache.block_blocked("access_candidate:"+b["name"],b["pos"]),
                        _local_unreachable(b),
                        access_candidate_cost(player,b,anchor_y))
            choices.sort(key=candidate_priority)
            feedback = {"observed": len(observed), "candidates": len(choices),
                        "rejected": rejected}
            if observed:
                nearest = min(observed, key=lambda b: math.dist(player, b["pos"]))
                feedback["nearest_dy"] = round(nearest["pos"][1] - player[1], 1)
            progress["collection"] = feedback
            if not choices and rejected.get("resource_above_player") and search_radius < 56:
                search_radius = min(56, max(40, search_radius * 2))
                wider = _blocks(client, expanded, search_radius)
                choices_w = [b for b in wider
                             if b.get("name") in expanded and valid_position(b.get("pos"))
                             and geometry_rejection(b["name"], b["pos"], player,
                                                    search_radius, access=True) is None
                             and not cache.block_blocked(b["name"], b["pos"])
                             and not cache.block_blocked("gather", b["pos"])]
                if choices_w:
                    choices_w.sort(key=candidate_priority)
                    choices = choices_w
            if not choices:
                feedback["hint"] = ("resource_above_player" if rejected["resource_above_player"]
                                    else "change_position_or_seek_other_resources")
                break
            feedback["best_cost"] = round(collection_cost(player, choices[0]["pos"], anchor_y), 1)
            local_choices = [b for b in choices
                             if math.dist(player, [v+.5 for v in b["pos"]]) <= 4.5]
            remote_choices = []
            for b in choices:
                if math.dist(player, [v+.5 for v in b["pos"]]) <= 4.5:
                    continue
                if cache.block_blocked("access_candidate:"+b["name"], b["pos"]):
                    continue
                if (any(k in b["name"] for k in
                        ("stone", "ore", "deepslate", "obsidian"))
                        and not _best_tool(stock, b["name"])):
                    rejected["missing_tool"] += 1
                    continue
                remote_choices.append(b)
            if not local_choices:
                if not remote_choices:
                    feedback["hint"] = ("craft_required_tool" if
                                        rejected["missing_tool"] else
                                        "all_candidates_temporarily_blocked")
                    break
                # Underground remote ores need safe three-dimensional excavation,
                # not a surface-style move that discards the target Y coordinate.
                if ore_hunt and deadline-time.monotonic() >= 4:
                    directed = directed_approach(player, stock)
                    if directed is not None:
                        return directed
                step, ok, error = approach_resource(remote_choices[0], player)
                if step == "reobserve":
                    continue
                return finish(ok, error)
            nearest=local_choices[0]["pos"]
            if (local_choices[0]["name"].endswith("_ore") and
                    escape_protected(mc, nearest) and
                    math.dist(player, [v + .5 for v in nearest]) <= 4.5):
                from .support_ore import mine_support_ore
                ex = _Execution(mc, "gather_block", reflex_cb)
                outcome = mine_support_ore(
                    ex, mc, nearest, local_choices[0]["name"], deadline=deadline)
                client.api_calls += ex.calls
                progress["support_ore"] = outcome.get("progress") or {}
                gains = progress["support_ore"].get("gained") or {}
                progress["gained"] = gains
                progress["blocks_dug"] += int(bool(gains))
                if outcome.get("ok") and sum(gains.values()) < count:
                    progress.update(status="partial", partial=True,
                                    remaining_count=count-sum(gains.values()))
                return finish(bool(outcome.get("ok")), outcome.get("error"))
            remaining=count-sum(max(0,stock[x]-before[x]) for x in wanted)
            wood_only=all(n.endswith(("_log","_stem")) for n in expanded)
            probe_limit=max(0,min(24,48-progress["block_probes"]))
            plans,denied,probes=_access_plans(client,local_choices[:12],player,stock,remaining,
                                            cache.active_task,cache,deadline-2,
                                            max_probes=probe_limit)
            progress["block_probes"]+=probes
            rejected.update(denied)
            totals=Counter(progress.get("access_rejections",{}))
            totals.update(denied)
            progress["access_rejections"]=dict(totals)
            filtered_underwater+=denied["water_or_unknown_above"]
            if not plans:
                if remote_choices and deadline-time.monotonic() >= 4:
                    step, ok, error = approach_resource(remote_choices[0], player, allow_chain=False)
                    if step == "reobserve":
                        continue
                    return finish(ok, error)
                feedback["hint"]="evaluate_preparation_or_prospect"
                break
            def within_budget(p):
                if not p["edits"]:return True
                digs,places,seconds=preparation_budget(p["block"])
                return (progress["preparation_dug"]+sum(e[0]=="dig" for e in p["edits"])<=digs and
                        progress["preparation_placed"]+sum(e[0]=="place" for e in p["edits"])<=places and
                        progress.get("preparation_elapsed_s",0)<seconds)
            plans=[p for p in plans if within_budget(p)]
            if not plans:
                rejected["preparation_budget"]+=1;break
            plan=plans[0]
            pos,block_name=plan["pos"],plan["block"]
            key=tuple(pos)
            progress["attempts"]+=1
            progress["alternatives"]=[{"pos":p["pos"],"prepared":bool(p["edits"]),
                                       "score":p["estimate"]["score"]} for p in plans[:4]]
            progress["access_plan"]={k:plan[k] for k in ("pos","stand","prepare_stand","landing","pickup_stand","estimate")}
            progress["access_plan"]["edits"]=[list(e[:3]) for e in plan["edits"]]
            progress["access"]={"mode":"preparable" if plan["edits"] else "direct",
                                "reason":"verified_local_plan"}
            try:
                if plan["edits"]:
                    _prepare_access(client,plan,player,stock,reflex_cb,deadline,progress)
                    stock=_inventory(client)
                    progress["gained"]={x:stock[x]-before[x] for x in wanted if stock[x]>before[x]}
                    if sum(progress["gained"].values())>=count:
                        return finish(True)
                    progress["last_prepared_plan"]=progress["access_plan"]
                    progress["preparation_replans"]=progress.get("preparation_replans",0)+1
                    continue
                state=_dry_state(client)
                player_pos=_resource_walk(client,start,state["pos"],plan["stand"],
                                           state.get("dimension"),reflex_cb,deadline,
                                           arrival_check=lambda actual:
                                           _dig_stance_reachable(client,actual,pos))
                # Recheck the actual stand and target immediately before dig.
                stance=tuple(math.floor(v) for v in player_pos)
                cells=[(stance[0],stance[1]+h,stance[2]) for h in (-1,0,1)]
                materials=[_access_block(client,p) for p in cells]
                actual=_access_block(client,pos)
                if (not _nav_ground(materials[0]) or any(n not in DRY_PASSABLE for n in materials[1:]) or
                    actual!=block_name or tuple(pos)==cells[0] or escape_protected(mc,pos) or
                    math.dist([player_pos[0],player_pos[1]+1.62,player_pos[2]],
                        [pos[0]+.5,pos[1]+.5,pos[2]+.5])>4.5):
                    raise RuntimeError("pickup_stance_unreached")
                eye=[player_pos[0],player_pos[1]+1.62,player_pos[2]]
                goal=[v+.5 for v in pos]
                ray={tuple(math.floor(eye[j]+(goal[j]-eye[j])*i/12) for j in range(3)) for i in range(1,12)}-{tuple(pos)}
                if any(_access_block(client,p) not in RAY_PASSABLE for p in ray):
                    raise RuntimeError("pickup_stance_unreached")
            except _Interrupted:
                return finish(False, "interrupted_by_danger")
            except Exception as exc:
                rejected["path_unreachable"]+=1
                feedback["last_error"]=_error(exc)
                # No further actions after an uncertain or mutating outcome.
                if plan["edits"] or _error(exc) not in ("path_not_found","cached_path_blocked","pickup_stance_unreached","dig_stance_unreached","blocked_or_unreachable"):
                    return finish(False, _error(exc))
                if ore_hunt:break
                cache.mark_path(player,plan["stand"],_error(exc))
                cache.mark_block("access_candidate:"+block_name,key,ttl=15)
                progress["blocked_positions"].append(pos)
                nav_failures+=1
                if nav_failures>=3:break
                continue
            if _reflex(reflex_cb):
                return finish(False, "interrupted_by_danger")
            if deadline-time.monotonic()<2:break
            previous=_inventory(client)
            try:
                if plan["tool"]:
                    client.call("/equip",{"item":plan["tool"],"slot":"hand"})
                # Avoid the API's long internal multi-drop chase. The public
                # item endpoint plus real inventory deltas verify pickup.
                live_block=client.call("/get_block",{"pos":pos}).get("result") or {}
                if live_block.get("name")!=block_name or live_block.get("diggable") is False or live_block.get("harvest_tool_ok") is False:
                    return finish(False,"missing_tool_or_undiggable")
                reply=client.call("/dig",{"pos":pos,"collect":False}).get("result") or {}
                progress["last_dig"]={k:reply[k] for k in ("dug","gained","warning") if k in reply}
                if (client.call("/get_block",{"pos":pos}).get("result") or {}).get("name") not in DRY_PASSABLE:
                    raise RuntimeError("dig_unverified")
                progress["blocks_dug"]+=1
                cache.terrain_changed(pos)
            except Exception as exc:
                rejected["dig_failed"]+=1;feedback["last_error"]=_error(exc)
                # A known ore obstruction belongs to the directed mining path.
                if ore_hunt and _error(exc) in ("blocked_by_wall","path_not_found","too_far"):break
                cache.mark_block(block_name,key);progress["blocked_positions"].append(pos)
                return finish(False, _error(exc))
            stock=_inventory(client)
            if not any(stock[x]>previous[x] for x in wanted):
                progress["pickup_failures"]+=1
                st=_dry_state(client)
                stock=_recover_pickup(client,start,wanted,stock,st["pos"],
                                      st.get("dimension"),reflex_cb,deadline,progress)
            gained_now=sum(max(0,stock[x]-previous[x]) for x in wanted)
            if not gained_now:
                progress["unrecovered_drops"]=progress.get("unrecovered_drops",0)+1
            progress["gained"]={x:stock[x]-before[x] for x in wanted if stock[x]>before[x]}
            if sum(progress["gained"].values())>=count:
                return finish(True)
            # Same-trunk vertical sweep: mine verified reachable logs, then
            # reconcile all drops against inventory, not the count of dug logs.
            if block_name.endswith(("_log", "_stem")) and deadline - time.monotonic() >= 3:
                bx, by, bz = pos
                before_sweep = stock.copy()
                sweep_dug = 0
                for up_y in (by + 1, by + 2, by + 3):
                    if sum(progress["gained"].values()) >= count or deadline - time.monotonic() < 2.5:
                        break
                    if _reflex(reflex_cb):
                        return finish(False, "interrupted_by_danger")
                    up_pos = [bx, up_y, bz]
                    if math.dist([player_pos[0], player_pos[1] + 1.62, player_pos[2]],
                                 [bx + 0.5, up_y + 0.5, bz + 0.5]) > 4.5:
                        break
                    if (_access_block(client, tuple(up_pos)) != block_name or
                            not _dig_stance_reachable(client,player_pos,up_pos)):
                        break
                    try:
                        client.call("/dig", {"pos": up_pos, "collect": False})
                        if (client.call("/get_block", {"pos": up_pos}).get("result") or {}).get("name") in DRY_PASSABLE:
                            progress["blocks_dug"] += 1
                            sweep_dug += 1
                            cache.terrain_changed(up_pos)
                            stock = _inventory(client)
                            progress["gained"] = {x: stock[x] - before[x] for x in wanted if stock[x] > before[x]}
                    except Exception:
                        break
                if sweep_dug and not any(stock[x] > before_sweep[x] for x in wanted):
                    progress["pickup_failures"] += 1
                    st = _dry_state(client)
                    stock = _recover_pickup(client,start,wanted,stock,st["pos"],
                                            st.get("dimension"),reflex_cb,deadline,progress)
                progress["gained"] = {x: stock[x]-before[x] for x in wanted
                                       if stock[x] > before[x]}
                gained_now = sum(max(0,stock[x]-previous[x]) for x in wanted)
                if sum(progress["gained"].values()) >= count:
                    return finish(True)
            if gained_now:
                no_yield=0
            else:
                no_yield+=1
                cache.mark_block("pickup_region:"+plan["item"],resource_region(pos),ttl=15)
                if no_yield>=2:
                    feedback["hint"]="change_resource_region_after_pickup_failure"
                    break
        progress["skipped_underwater_or_covered"] = filtered_underwater
        if (ore_hunt and not progress["gained"] and not progress["blocks_dug"]
                and not progress["preparation_dug"] and not progress["preparation_placed"]
                and deadline-time.monotonic()>=4):
            state=_dry_state(client)
            directed = directed_approach(state["pos"], _inventory(client))
            if directed is not None:
                return directed
            progress["next_step_hint"] = (
                "No exposed ore: change position or pursue another objective; "
                "mine_down(target_y=32,steps=6) is optional only when mining remains the goal")
            return finish(False, "ore_not_accessible_extend_tunnel")
        if not progress["gained"] and not progress["blocks_dug"] and not progress["preparation_dug"] and not progress["preparation_placed"]:
            feedback=progress.get("collection") or {}
            task=cache.active_task or {}
            pending=any(not cache.block_blocked("access_candidate:"+b["name"],b["pos"]) for b in choices)
            progress["access"]=access_transition(expanded,stock,player_pos,task,
                None,progress.get("access_rejections",{}),
                observed=feedback.get("observed",0),pending=pending)
            progress["access"]["origin"]=list(player_pos)
        # A covered tree is not a reason to start tunneling for ore. Preserve
        # the mining hint only for geological targets; all other resources
        # need an honest access/relocation failure, not an invented strategy.
        mining_targets=all("ore" in n or n in STONE_MATERIALS for n in expanded)
        if filtered_underwater and not mining_targets:
            progress["next_step_hint"]="Seek another dry approach or resource location"
        if sum(progress["gained"].values()) > 0:
            progress["partial"] = True
            progress["requested_count"] = count
            return finish(True)
        if progress.get("partial") is True and progress.get("detail") == "resource_approach_progress":
            return finish(True)
        return finish(False,"only_underwater_or_blocked_use_mine_down"
                       if filtered_underwater and mining_targets else "not_found_or_blocked")
    except _Interrupted:
        return finish(False, "interrupted_by_danger")
    except Exception as exc:
        return finish(False, _error(exc))


RESOURCE_SKILLS = {"gather_block": gather_block, "craft_chain": craft_chain,
                   "smelt_item": smelt_item, "mine_down": mine_down}
