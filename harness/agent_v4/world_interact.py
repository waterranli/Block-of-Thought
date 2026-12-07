"""V5 world interact: extracted Layer-2 execution logic."""
from __future__ import annotations

import math
import re
import time

from .block_physics import is_canopy, is_hazard, is_supportive
from .reflex import FOODS, item_counts
from .world_ops import pos3 as _pos3, best_tool, ORE_DROPS


# Re-exports in legacy entry modules preserve old import paths.
from .world_runtime import (
    _Execution,
    _SURVIVAL_SKILL_INTERRUPTS,
    _Interrupted,
    _error,
    _number,
)

_CONTAINERS = {"chest", "trapped_chest", "barrel", "ender_chest"}

_VALUABLES = {"diamond", "emerald", "iron_ingot", "gold_ingot", "coal",
              "redstone", "lapis_lazuli", "obsidian", "raw_iron", "raw_gold",
              "cobblestone", "oak_log", "bread", "wheat", "string", "arrow",
              "bucket", "water_bucket", "shield", "torch", "stick", "flint",
              "flint_and_steel", "apple"}

def _find_container(obs: dict):
    for item in obs.get("visible_blocks") or []:
        if isinstance(item, dict) and item.get("name") in _CONTAINERS and _pos3(item.get("pos")):
            return item["pos"]
    nearby = ((obs.get("nearby") or {}).get("blocks") or {})
    if isinstance(nearby, dict):
        for name in _CONTAINERS:
            poss = nearby.get(name) or []
            if poss and _pos3(poss[0]):
                return poss[0]
    return None

def _useful(name: str) -> bool:
    return (name in _VALUABLES or name in FOODS or
            name.endswith(("_sword", "_pickaxe", "_axe", "_shovel", "_hoe",
                           "_helmet", "_chestplate", "_leggings", "_boots",
                           "_log", "_planks", "_ore", "_ingot")))

def interact_world(mc, obs: dict, args: dict, *, reflex_cb=None) -> dict:
    ex = _Execution(mc, "interact_world", reflex_cb)
    try:
        if not isinstance(args, dict):
            return ex.end(False, error="invalid_args")
        action, item, pos, eid = (args.get("action"), args.get("item"),
                                   args.get("pos"), args.get("entity_id"))
        if action == "recover_corpse":
            return _recover_corpse(mc, obs, args, reflex_cb)
        if action == "setup_shelter":
            from .shelter import setup_shelter
            return setup_shelter(mc, obs, args, reflex_cb=reflex_cb)
        if action == "carve_shelter":
            return ex.end(False, {"detail":"carve_shelter_disabled",
                                  "next_step_hint":"Return to a nearby verified main shaft"},
                          "unsupported_action")
        if action in ("clear_passage", "pillar_up"):
            from .terrain_primitives import clear_passage, pillar_up
            if action == "pillar_up":
                pillar_ex = _Execution(mc, "interact_world", reflex_cb,
                                       interrupt_kinds=_SURVIVAL_SKILL_INTERRUPTS)
                return pillar_up(pillar_ex, obs, args)
            return clear_passage(ex, obs, args)
        if action == "store_chest":
            from .storage import store_chest
            return store_chest(mc, obs, args, reflex_cb=reflex_cb)
        if action == "wait":
            secs = max(1, min(30, int(args.get("seconds", 15))))
            waited = 0.0
            while waited < secs:
                ex.check_safety()
                chunk = min(2.0, secs - waited)
                time.sleep(chunk)
                waited += chunk
            ex.check_safety()
            st = ex.call("/status", method="GET")
            return ex.end(True, {"waited_s": round(waited, 1), "time_of_day": st.get("time_of_day"),
                                 "pos": st.get("pos")})
        if action == "dig":
            if pos is None or not _pos3(pos):
                return ex.end(False, error="invalid_position")
            target = [math.floor(v) for v in pos]
            cur = (obs.get("player") or {}).get("pos")
            if _pos3(cur) and math.dist(cur, [target[0] + 0.5, target[1] + 0.5, target[2] + 0.5]) > 4.8:
                return ex.end(False, {"pos": target, "detail": "block_too_far_gt_4_5"}, "blocked_or_unreachable")
            before = ex.call("/get_block", {"pos": target}).get("name")
            from .mining import escape_protected, escape_protection_reason
            # The observation is immediate authority even when a fake client
            # does not implement shared /status position tracking.
            underfoot = (_pos3(cur) and target == [math.floor(cur[0]),
                                                  math.floor(cur[1])-1,
                                                  math.floor(cur[2])])
            protected = escape_protection_reason(mc, target)
            _t_state = ((obs.get("player") or {}).get("terrain") or {}).get("state")
            _in_ug = (_t_state == "underground") or (_t_state in (None, "unknown") and _pos3(cur) and cur[1] < 62)
            if (not protected and _pos3(cur) and _in_ug and
                    target[1] <= math.floor(cur[1]) and
                    __import__("agent_v4.trail_memory", fromlist=["trail_for"]).trail_for(mc).is_protected_tread(target)):
                _em = getattr(mc, "_agent_v4_emergency_shelter", None)
                _shelter_exempt = False
                if isinstance(_em, dict):
                    _tkey = tuple(target)
                    _roof = _em.get("roof")
                    if isinstance(_roof, (list, tuple)) and len(_roof) == 3 and tuple(math.floor(v) for v in _roof) == _tkey:
                        _shelter_exempt = True
                    for _k in ("shaft", "side", "exit"):
                        _val = _em.get(_k)
                        if isinstance(_val, (list, tuple)):
                            if len(_val) == 3 and all(isinstance(x, (int, float)) for x in _val):
                                if tuple(math.floor(v) for v in _val) == _tkey:
                                    _shelter_exempt = True
                            else:
                                for _pt in _val:
                                    if isinstance(_pt, (list, tuple)) and len(_pt) == 3 and tuple(math.floor(v) for v in _pt) == _tkey:
                                        _shelter_exempt = True
                if not _shelter_exempt:
                    return ex.end(
                        False,
                        {"pos": target, "detail": "protected_shaft_tread",
                         "next_step_hint": "do_not_dig_your_own_stair_tread"},
                        "blocked_or_unreachable",
                    )
            if underfoot and protected != "verified_route_support":
                # Underfoot is NOT the only support when a lower solid block
                # is verified or a canopy can be safely removed onto land.
                below2 = ex.call("/get_block", {"pos": [target[0], target[1]-1, target[2]]}).get("name")
                alternate = bool(is_supportive(below2))
                if not alternate and (is_canopy(before) or str(before or "").endswith(("_log", "_stem", "_wood", "_planks"))) and below2 not in {"lava", "flowing_lava", "water", "flowing_water"}:
                    for depth in range(2, 13):
                        probe = ex.call("/get_block", {"pos": [target[0], target[1]-depth, target[2]]}).get("name")
                        if is_hazard(probe) or probe in {"water", "flowing_water"}:
                            break
                        if is_supportive(probe):
                            alternate = True
                            break
                if alternate:
                    protected = None
                else:
                    return ex.end(False, {"pos": target, "block": before,
                                          "protection_reason": "underfoot_support",
                                          "detail": "unsafe_dig_underfoot"}, "hazard_detected")
            if protected:
                if before and before.endswith("_ore"):
                    from .support_ore import mine_support_ore
                    return mine_support_ore(ex, mc, target, before)
                return ex.end(False, {"pos": target,
                                      "block": before,
                                      "protection_reason": protected,
                                      "detail": ("protected_route_support"
                                                 if protected == "verified_route_support"
                                                 else protected),
                                      "next_step_hint": (
                                          "Move onto another verified support before digging"
                                          if protected == "underfoot_support" else
                                          "Preserve the verified main-shaft tread")},
                              "blocked_or_unreachable")
            if before in {"air", "cave_air", "void_air"}:
                return ex.end(False, {"pos": target, "block": before, "detail": "already_air",
                                      "next_step_hint": "block_already_empty_do_not_dig_again"}, "blocked_or_unreachable")
            if not before or before in {"bedrock", "water", "flowing_water", "lava", "flowing_lava"}:
                return ex.end(False, {"pos": target, "block": before, "detail": "not_diggable"}, "blocked_or_unreachable")
            stock = item_counts(obs)
            tool = None
            if any(k in before for k in ("log", "planks", "wood", "chest", "crafting_table")):
                tool = next((t for t in ("diamond_axe", "iron_axe", "stone_axe", "wooden_axe") if stock.get(t, 0) > 0), None)
            elif any(k in before for k in ("dirt", "grass", "sand", "gravel", "clay")):
                tool = next((t for t in ("diamond_shovel", "iron_shovel", "stone_shovel", "wooden_shovel") if stock.get(t, 0) > 0), None)
            else:
                tool = best_tool(stock, before, conserve=True) or (None if before in ORE_DROPS or before in ("obsidian", "ancient_debris") else next((t for t in ("stone_pickaxe", "wooden_pickaxe", "iron_pickaxe", "diamond_pickaxe") if stock.get(t,0)>0), None))
            if before in ORE_DROPS or before in ("obsidian", "ancient_debris"):
                if not tool:
                    return ex.end(False, {"pos":target,"block":before,"detail":"missing_tool_or_undiggable","next_step_hint":"Obtain a pickaxe of sufficient tier; do not destroy the ore."}, "missing_materials")
            if tool:
                try:
                    ex.call("/equip", {"item": tool, "slot": "hand"})
                except Exception:
                    pass
            out = ex.call("/dig", {"pos": target, "collect": True, "tool": tool or "hand"})
            after = ex.call("/get_block", {"pos": target}).get("name")
            gained = dict(out.get("gained") or {}) if isinstance(out.get("gained"), dict) else {}
            dug = after in {"air", "cave_air", "void_air"} or after != before or bool(gained)
            prog = {"dug": dug, "collected": bool(gained),
                    "pos": target, "block": before, "gained": gained}
            pickup = out.get("pickup") if isinstance(out.get("pickup"), dict) else {}
            if pickup:
                prog["pickup"] = pickup
            # Bounded adjacent ore vein sweep: finish reachable connected same-ore blocks (up to 6 total)
            # in one turn instead of spending 1 LLM call per ore block and leaving half a vein behind.
            if dug and before.endswith("_ore"):
                underfoot_cell = (math.floor(cur[0]), math.floor(cur[1]) - 1, math.floor(cur[2])) if _pos3(cur) else None
                eye_pos = [cur[0], cur[1] + 1.62, cur[2]] if _pos3(cur) else None
                vein_dug = [list(target)]
                frontier = [tuple(target)]
                seen_v = {tuple(target)}
                while frontier and len(vein_dug) < 6:
                    cx, cy, cz = frontier.pop(0)
                    for dx, dy, dz in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
                        if len(vein_dug) >= 6:
                            break
                        nb = (cx + dx, cy + dy, cz + dz)
                        if nb in seen_v or nb == underfoot_cell or escape_protected(mc, nb):
                            continue
                        seen_v.add(nb)
                        if eye_pos and math.dist(eye_pos, [nb[0] + 0.5, nb[1] + 0.5, nb[2] + 0.5]) > 4.2:
                            continue
                        try:
                            nb_name = ex.call("/get_block", {"pos": list(nb)}).get("name")
                        except _Interrupted:
                            raise
                        except Exception:
                            continue
                        if not isinstance(nb_name, str) or nb_name.removeprefix("deepslate_") != before.removeprefix("deepslate_"):
                            continue
                        try:
                            above_nb = ex.call("/get_block", {"pos": [nb[0], nb[1] + 1, nb[2]]}).get("name")
                        except _Interrupted:
                            raise
                        except Exception:
                            continue
                        if above_nb in {"water", "flowing_water", "lava", "flowing_lava"}:
                            continue
                        try:
                            live = ex.call("/inventory", method="GET")
                            live_stock = item_counts({"inventory": live}) if isinstance(live, dict) and "items" in live else stock
                            vein_tool = best_tool(live_stock, nb_name, conserve=True)
                            if not vein_tool:
                                break
                            ex.call("/equip", {"item": vein_tool, "slot": "hand"})
                            sub_out = ex.call("/dig", {"pos": list(nb), "collect": True, "tool": vein_tool})
                            if ex.call("/get_block", {"pos":list(nb)}).get("name") == nb_name:
                                continue
                        except _Interrupted:
                            raise
                        except Exception:
                            continue
                        sub_g = sub_out.get("gained") if isinstance(sub_out, dict) else None
                        if isinstance(sub_g, dict):
                            for gk, gv in sub_g.items():
                                gained[gk] = gained.get(gk, 0) + gv
                        vein_dug.append(list(nb))
                        frontier.append(nb)
                if len(vein_dug) > 1:
                    prog["vein_blocks_dug"] = len(vein_dug)
                    prog["vein_dug"] = vein_dug
                    prog["gained"] = gained
                    prog["collected"] = bool(gained)
            # The bounded sweep cannot prove the entire vein is exhausted.
            # Report remaining nearby same-family ore from the public API, even
            # when the next block lies outside the direct-dig reach.
            if dug and before in ORE_DROPS:
                base = before.removeprefix("deepslate_")
                try:
                    family = [name for name in ORE_DROPS if name.removeprefix("deepslate_") == base]
                    remaining = ex.call("/find_blocks", {"types": family, "radius": 6, "limit": 8}).get("blocks") or []
                    hints = {}
                    for b in remaining:
                        if isinstance(b, dict) and b.get("name") in family and _pos3(b.get("pos")) and b["pos"] not in vein_dug:
                            hints.setdefault(b["name"], []).append(b["pos"])
                    if hints:
                        prog["discovered_ores"] = hints
                except _Interrupted:
                    raise
                except Exception:
                    pass  # Optional observation must not erase a completed dig.
            valuable_block = (
                before.endswith("_ore")
                or before in {"crafting_table", "furnace", "blast_furnace", "smoker",
                              "chest", "barrel", "ancient_debris"}
            )
            if dug and valuable_block and not gained:
                drop_pos = pickup.get("drop_pos") if _pos3(pickup.get("drop_pos")) else None
                # Do not repeat a path the API has already proved unreachable.
                if pickup.get("status") != "approach_failed":
                    try:
                        move_pos = drop_pos or [target[0] + 0.5, target[1], target[2] + 0.5]
                        ex.call("/move_to", {
                            "x": move_pos[0], "y": move_pos[1], "z": move_pos[2],
                            "range": 1, "allow_partial": True, "timeout": 2500,
                        })
                        inv_after = item_counts({"inventory": ex.call("/inventory", method="GET")})
                        gained = {k: v - stock.get(k, 0) for k, v in inv_after.items() if v > stock.get(k, 0)}
                        prog["gained"] = gained
                    except _Interrupted:
                        raise
                    except Exception:
                        pass
                prog["collected"] = bool(gained)
                if not gained:
                    prog["uncollected_drop"] = {
                        "pos": drop_pos or target, "block": before,
                        "pickup_error": pickup.get("error_code"),
                        "hint": "掉落物未入包（可能卡在1格墙洞内），先挖开下方或前方阻挡格走近拾取，勿直接离开",
                    }
            return ex.end(dug, prog, None if dug else "dig_unverified")
        if action not in {"place", "use_block", "use_item", "loot_chest", "sleep"}:
            return ex.end(False, error="invalid_action")
        if pos is not None and not _pos3(pos):
            return ex.end(False, error="invalid_position")
        if eid is not None and type(eid) is not int:
            return ex.end(False, error="invalid_entity_id")
        if action == "place":
            if not isinstance(item, str) or not item:
                return ex.end(False, error="missing_item")
            body = {"item": item}
            if pos is not None:
                body.update(zip(("x", "y", "z"), pos))
            out = ex.call("/place", body)
            placed = out.get("placed")
            # Manual placement of a bed/chest is not proof of a formal base.
            return ex.end(bool(placed), {"placed": placed, "pos": out.get("pos")},
                          None if placed else "placement_unverified")
        if action in {"use_block", "sleep"}:
            if pos is None and eid is None:
                return ex.end(False, error="missing_target")
            if action == "sleep" and pos is not None:
                # A remembered home coordinate is not evidence of a placed bed.
                block = ex.call("/get_block", {"pos": list(pos)}).get("name")
                if isinstance(block, str) and not block.endswith("_bed"):
                    return ex.end(False, {"bed_pos": list(pos)}, "missing_bed_at_position")
            body = dict(zip(("x", "y", "z"), pos)) if pos is not None else {"entity_id": eid}
            if item:
                body["item"] = item
            out = ex.call("/interact", body)
            if action == "sleep":
                slept = out.get("slept") is True
                return ex.end(slept, {"slept": slept, "daytime": out.get("daytime", False)},
                              None if slept else "cannot_sleep_now")
            changed = (out.get("changed") is True or out.get("slept") is True or
                       out.get("vehicle_changed") is True or
                       bool(out.get("used")) or bool(out.get("gained")) or
                       out.get("interacted") is True)
            return ex.end(changed, {"interaction": out},
                          None if changed else "interaction_unverified")
        if action == "use_item":
            if not isinstance(item, str) or not item:
                return ex.end(False, error="missing_item")
            body = {"item": item}
            if pos is not None:
                body["target"] = {"pos": list(pos)}
            elif eid is not None:
                body["target"] = {"entity_id": eid}
            out = ex.call("/use_item", body)
            used = bool(out.get("used"))
            return ex.end(used, {"used": out.get("used"), "effect": out},
                          None if used else "item_use_unverified")
        # loot_chest: view and act are intentionally separate API operations.
        if pos is None:
            pos = _find_container(obs)
        if pos is None and eid is None:
            return ex.end(False, error="container_not_found")
        target = {"pos": list(pos)} if pos is not None else {"entity_id": eid}
        viewed = ex.call("/window/view", {"target": target})
        sections = viewed.get("sections") or {}
        contents = sections.get("container") or []
        ops = [{"op": "take", "from": "container", "item": row["name"],
                "count": min(max(1, int(row.get("count") or 1)), 64)}
               for row in contents if isinstance(row, dict) and
               isinstance(row.get("name"), str) and _useful(row["name"])
               ][:8]
        if not ops:
            return ex.end(False, {"items_seen": len(contents)}, "no_useful_loot")
        acted = ex.call("/window/act", {"target": target, "ops": ops})
        done = acted.get("done") or []
        loot: dict[str, int] = {}
        for row in done:
            for key, amount in (row.get("took") or {}).items():
                loot[key] = loot.get(key, 0) + int(amount)
        return ex.end(bool(loot), {"looted": loot, "attempted": len(ops)},
                      None if loot else "loot_unverified")
    except _Interrupted:
        return ex.end(False, error="interrupted_by_danger")
    except Exception as exc:
        return ex.end(False, error=_error(exc))

def scan_surroundings(mc, obs: dict, args: dict, *, reflex_cb=None) -> dict:
    ex = _Execution(mc, "scan_surroundings", reflex_cb)
    try:
        names, radius = (args.get("block_types"), args.get("radius", 48)) if isinstance(args, dict) else (None, None)
        if (not isinstance(names, list) or not 1 <= len(names) <= 32 or
                any(not isinstance(s, str) or not s or len(s) > 100 for s in names)):
            return ex.end(False, error="invalid_block_types")
        if type(radius) is not int or not 1 <= radius <= 128:
            return ex.end(False, error="invalid_radius")
        raw = ex.call("/find_blocks", {"types": names, "radius": radius, "limit": 100})
        found = {name: [] for name in names}
        blocks = raw.get("blocks") or []
        if isinstance(blocks, list):
            for row in blocks:
                if isinstance(row, dict) and row.get("name") in found and _pos3(row.get("pos")):
                    found[row["name"]].append(list(row["pos"]))
        return ex.end(True, {"found": found, "total": sum(map(len, found.values())),
                             "radius": radius})
    except _Interrupted:
        return ex.end(False, error="interrupted_by_danger")
    except Exception as exc:
        return ex.end(False, error=_error(exc))

def _recover_corpse(mc, obs, args, reflex_cb=None):
    """Five-minute bounded retrieval by live 3D positions, valuable drops first."""
    from .recovery import _valid_recovery
    ex = _Execution(mc, "interact_world", reflex_cb, interrupt_kinds=_SURVIVAL_SKILL_INTERRUPTS)
    death = obs.get("last_death")
    eff_args = dict(args) if isinstance(args, dict) else {}
    if "pos" not in eff_args and isinstance(death, dict) and _pos3(death.get("dropped_items_at")):
        eff_args["pos"] = list(death["dropped_items_at"])
    valid = {"skill": "interact_world", "reason": "retrieve", "args": eff_args}
    if not _valid_recovery(valid, {**obs, "last_death": death}):
        return ex.end(False, error="corpse_unrecoverable_or_expired")
    progress = {"segments": 0, "picked_up": {}, "found_drops": 0, "remaining_drops": 0}
    before = item_counts(obs)
    destination = death["dropped_items_at"]
    deadline = ex.started + 28.0
    try:
        for _ in range(12):
            if time.monotonic() >= deadline:
                break
            pos = ex.call("/status", method="GET").get("pos")
            if not _pos3(pos):
                break
            distance = math.hypot(destination[0]-pos[0], destination[2]-pos[2])
            if distance <= 4:
                break
            fraction = min(24 / distance, 1)
            move_body = {"x": pos[0]+(destination[0]-pos[0])*fraction,
                         "z": pos[2]+(destination[2]-pos[2])*fraction,
                         "range": 2, "allow_partial": True, "timeout": 12000}
            if fraction >= 1:
                move_body["y"] = destination[1]
            ex.call("/move_to", move_body)
            progress["segments"] += 1

        def _drop_rank(d):
            raw_item = str((d or {}).get("item") or "")
            item_name = re.sub(r"x[0-9]+$", "", raw_item.removeprefix("minecraft:"))
            dist_v = d.get("dist") if isinstance(d, dict) and _number(d.get("dist")) else 99.0
            return (0 if _useful(item_name) else 1, float(dist_v))

        patrolled = False
        remaining = []
        for _ in range(4):
            if time.monotonic() >= deadline:
                break
            drops = ex.call("/get_entities", {"radius": 12,
                                              "types": ["item"]}).get("entities") or []
            drops = [d for d in drops if isinstance(d, dict) and _pos3(d.get("pos"))]
            progress["found_drops"] += len(drops)
            remaining = drops
            if not drops:
                break
            drops.sort(key=_drop_rank)
            for drop in drops[:12]:
                if time.monotonic() >= deadline:
                    break
                ex.check_safety()
                dpos = drop["pos"]
                try:
                    ex.call("/move_to", {"x": dpos[0], "y": dpos[1], "z": dpos[2],
                                         "range": 0.5, "allow_partial": True, "timeout": 5000})
                except _Interrupted:
                    raise
                except Exception:
                    continue
            # If drops are still scattered around the death site, do one bounded
            # 2-block perimeter patrol to magnetize items stuck on ledges/pits.
            if not patrolled and time.monotonic() < deadline - 4:
                after_round = ex.call("/get_entities", {"radius": 12,
                                                        "types": ["item"]}).get("entities") or []
                remaining = [d for d in after_round if isinstance(d, dict) and _pos3(d.get("pos"))]
                if not remaining:
                    break
                patrolled = True
                for dx, dz in ((2, 0), (-2, 0), (0, 2), (0, -2)):
                    if time.monotonic() >= deadline - 2:
                        break
                    ex.check_safety()
                    try:
                        ex.call("/move_to", {"x": destination[0] + dx, "y": destination[1],
                                             "z": destination[2] + dz, "range": 1.0,
                                             "allow_partial": True, "timeout": 3500})
                    except _Interrupted:
                        raise
                    except Exception:
                        continue
        current = ex.call("/inventory", method="GET").get("items") or []
        after = item_counts({"inventory": current})
        progress["picked_up"] = {k: n-before.get(k, 0) for k, n in after.items()
                                 if n > before.get(k, 0)}
        progress["remaining_drops"] = len(remaining)
        if remaining:
            progress["remaining_items"] = [str(d.get("item") or "") for d in remaining[:5]]
        ok = bool(progress["picked_up"])
        return ex.end(ok, progress, None if ok else "corpse_pickup_unverified")
    except _Interrupted:
        return ex.end(False, progress, "interrupted_by_danger")
    except Exception as exc:
        return ex.end(False, progress, _error(exc))
