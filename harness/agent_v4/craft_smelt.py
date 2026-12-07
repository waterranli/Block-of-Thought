"""V5 craft smelt: extracted Layer-2 execution logic."""
from __future__ import annotations

from collections import Counter
import math
import time

try:
    from harness.shared.recipe_planner import RecipeCatalog, ResourceLedger
except ImportError:
    from shared.recipe_planner import RecipeCatalog, ResourceLedger
from .world_ops import best_tool as _best_tool


# Re-exports in legacy entry modules preserve old import paths.
from .resource_runtime import (
    TERMINAL_RAW_ITEMS,
    _CHARCOAL_INPUTS,
    _Client,
    _ITEM,
    _LOGS,
    _OPEN_BLOCKS,
    _RESERVE,
    _SMELTS,
    _WET_BLOCKS,
    _WOOL_COLORS,
    _blocks,
    _error,
    _finish,
    _inventory,
    _nearest,
    _observation,
    _position,
    _reflex,
)

def _collection_advice(deficits, stock):
    advice = {}
    for item, missing in deficits.items():
        if type(missing) is not int or missing <= 0:
            continue
        reserve = _RESERVE.get("log" if item.endswith(("_log", "_stem")) else item, 0)
        additional = missing + reserve
        advice[item] = {"required_additional": missing,
                        "recommended_additional": additional,
                        "target_stock": stock[item] + additional}
    return advice

def _find_station(client, name, obs, radius=16):
    blocks = _nearest(_blocks(client, [name], radius), _position(obs))
    if not blocks:
        return False
    near = blocks[0]
    if float(near.get("dist") or 0) > 4:
        try:
            moved = (client.call("/move_to", {"x": near["pos"][0],
                                              "z": near["pos"][2],
                                              "range": 2, "allow_partial": True,
                                              "timeout": 8000}).get("result") or {})
        except Exception:
            return False  # Unreachable remote station, build a nearby one.
        arrived = moved.get("pos")
        if (not isinstance(arrived, list) or len(arrived) != 3 or
                math.dist(arrived, near["pos"]) > 4):
            return False
    return True

def _place_station(client, item):
    """Create a dry adjacent placement pocket if auto-place has no support."""
    try:
        return (client.call("/place", {"item": item}).get("result") or {})
    except Exception as exc:
        if _error(exc) != "no_support":
            raise  # Do not retry ambiguous placement failures.
    status = client.call("/status", method="GET").get("result") or {}
    pos = status.get("pos")
    if not isinstance(pos, list) or len(pos) != 3:
        raise RuntimeError("no_support")
    if status.get("in_water") is True or status.get("submerged") is True:
        raise RuntimeError("in_water_move_to_land_first")
    stock = _inventory(client)
    x0, y, z0 = (math.floor(v) for v in pos)
    # A staircase can have four blocked cardinal neighbors but a usable
    # diagonal landing. Check those as well, without digging stone by hand.
    sites = ((1, 0), (-1, 0), (0, 1), (0, -1),
             (1, 1), (-1, 1), (1, -1), (-1, -1))
    for dy in (0, 1):
      for dx, dz in sites:
        x, z = x0 + dx, z0 + dz
        level = y + dy
        here = (client.call("/get_block", {"pos": [x, level, z]}).get("result") or {}).get("name")
        below = (client.call("/get_block", {"pos": [x, level-1, z]}).get("result") or {}).get("name")
        if (not here or not below or below in _OPEN_BLOCKS or
                here in _WET_BLOCKS or below in _WET_BLOCKS or
                "lava" in here or "lava" in below):
            continue
        if here not in _OPEN_BLOCKS:
            if here not in {"dirt", "grass_block", "stone", "cobblestone", "sand",
                            "gravel", "deepslate", "cobbled_deepslate"}:
                continue
            tool = _best_tool(stock, here)
            if here in {"stone", "deepslate"} and not tool:
                continue
            if tool:
                client.call("/equip", {"item": tool, "slot": "hand"})
            client.call("/dig", {"pos": [x, level, z], "collect": True})
            after = (client.call("/get_block", {"pos": [x, level, z]}).get("result") or {}).get("name")
            if after not in _OPEN_BLOCKS:
                continue
        try:
            return (client.call("/place", {"item": item, "x": x, "y": level,
                                            "z": z}).get("result") or {})
        except Exception as exc:
            if _error(exc) not in {"no_support", "occupied", "blocked_by_self"}:
                raise
    raise RuntimeError("no_support")

def craft_chain(mc, obs: dict, args: dict, *, reflex_cb=None) -> dict:
    """Use live recipes and a real inventory ledger to craft prerequisites."""
    start, client, name = time.monotonic(), _Client(mc), "craft_chain"
    progress = {"crafted": {}, "deficits": {}, "operations": []}
    placed_table = False
    try:
        item, count = args.get("item"), args.get("count", 1)
        if not isinstance(item, str) or not _ITEM.fullmatch(item) or type(count) is not int or not 1 <= count <= 64:
            return _finish(name, client, start, False, progress, "invalid_args")
        before = _inventory(client)
        if item == "bed" or item.endswith("_bed"):
            beds = sorted((f"{color}_bed" for color in _WOOL_COLORS
                           if before[f"{color}_bed"] >= count))
            requested = item
            if item == "bed" and beds:
                item = beds[0]
            elif item == "bed" or (item in {f"{c}_bed" for c in _WOOL_COLORS}
                                   and before[item] < count
                                   and before[item.removesuffix("_bed") + "_wool"] < 3*count):
                colors = sorted(_WOOL_COLORS, key=lambda color:
                                (-before[f"{color}_wool"], color))
                usable = next((c for c in colors if before[f"{c}_wool"] >= 3*count), None)
                if usable is None:
                    wool = f"{colors[0]}_wool"
                    progress["deficits"] = {wool: 3*count - before[wool]}
                    return _finish(name, client, start, False, progress, "missing_materials")
                item = f"{usable}_bed"
            if requested != item:
                progress["resolved_alias"] = item
        if item in {"planks", "log"}:
            planks = sorted((k for k in before if k.endswith("_planks") and before[k] > 0),
                            key=lambda k: (-before[k], k))
            logs = sorted((k for k in before if k.endswith(("_log", "_stem")) and before[k] > 0),
                          key=lambda k: (-before[k], k))
            if planks:
                item = planks[0]
            elif logs:
                wood = logs[0].removesuffix("_log").removesuffix("_stem")
                item = wood + "_planks"
            else:
                return _finish(name, client, start, False, progress, "missing_raw_materials")
            progress["resolved_alias"] = item
        if before[item] >= count:
            return _finish(name, client, start, True, {**progress, "already_available": count})
        catalog = RecipeCatalog(client, _observation(before, obs))
        catalog.load([item, "crafting_table"])
        # Terminal minerals are mined or smelted, never reverse-crafted from
        # blocks/nuggets; those reversible recipes form dependency cycles.
        for mineral in TERMINAL_RAW_ITEMS:
            catalog.selected.pop(mineral, None)
        ledger = ResourceLedger(catalog, Counter({item: count}), _observation(before, obs))
        snapshot = ledger.snapshot
        progress["deficits"] = dict(snapshot["resource_deficits"])
        if progress["deficits"]:
            progress = {"deficits": progress["deficits"],
                        "collection_advice": _collection_advice(progress["deficits"], before),
                        **{k: v for k, v in progress.items() if k != "deficits"}}
            if progress["deficits"].get("iron_ingot"):
                progress["next_step_hint"] = (
                    "gather iron_ore/deepslate_iron_ore, then smelt_item(raw_iron)")
            return _finish(name, client, start, False, progress, "missing_raw_materials")
        for op in snapshot["craft_operations"]:
            if _reflex(reflex_cb):
                return _finish(name, client, start, False, progress, "interrupted_by_danger")
            if op["requires_crafting_table"]:
                if not _find_station(client, "crafting_table", obs):
                    stock = _inventory(client)
                    if not stock["crafting_table"]:
                        # The old table may be unreachable across a river or
                        # abandoned mining tunnel. Craft a local replacement.
                        replacement = craft_chain(
                            mc, obs, {"item": "crafting_table", "count": 1},
                            reflex_cb=reflex_cb)
                        client.api_calls += replacement["api_calls"]
                        if not replacement["ok"]:
                            progress["deficits"] = replacement["progress"].get("deficits", {})
                            return _finish(name, client, start, False, progress,
                                           replacement["error"])
                        stock = _inventory(client)
                        if not stock["crafting_table"]:
                            return _finish(name, client, start, False, progress,
                                           "missing_crafting_table")
                    _place_station(client, "crafting_table")
                    placed_table = True
                    if not _find_station(client, "crafting_table", obs):
                        return _finish(name, client, start, False, progress, "table_not_found_after_placement")
            total = op["count"]
            for n in range(0, total, 32):
                chunk = min(32, total - n)
                prev = _inventory(client)
                request = {"item": op["item"], "count": chunk}
                try:
                    client.call("/craft", request)
                except Exception as exc:
                    if _error(exc) != "missing_ingredients":
                        raise
                    # The server may reject its chosen recipe variant while
                    # our selected recipe is fully stocked (e.g. birch beds).
                    # Do not report this as a raw-material deficit or retry
                    # an ambiguous crafting action without re-observing.
                    current = _inventory(client)
                    batches = math.ceil(chunk / max(1, op["output_per_batch"]))
                    needed = {k: v * batches for k, v in op["inputs"].items()}
                    # Classify deficits from the *pre-request* inventory.
                    # A missing input afterwards may have been consumed by an
                    # uncertain server action, rather than being unavailable.
                    if not all(prev[k] >= qty for k, qty in needed.items()):
                        progress["deficits"] = {k: qty - prev[k] for k, qty in needed.items()
                                                if prev[k] < qty}
                        raise
                    changed = (any(current[k] != prev[k] for k in needed) or
                               current[op["item"]] != prev[op["item"]])
                    progress["recipe_rejected"] = {
                        "item": op["item"], "inputs": needed, "request": request,
                        "before_inputs": {k: prev[k] for k in needed},
                        "observed_inputs": {k: current[k] for k in needed},
                        "output_before": prev[op["item"]],
                        "output_after": current[op["item"]],
                        "server_error": "missing_ingredients",
                    }
                    details = getattr(exc, "diagnostics", None)
                    if isinstance(details, dict) and details:
                        progress["recipe_rejected"]["server_diagnostics"] = {
                            k: v for k, v in details.items()
                            if k in {"message", "example_recipe_needs", "inner_code"}}
                        if isinstance(details.get("inventory"), dict):
                            progress["recipe_rejected"]["server_inventory_inputs"] = {
                                k: details["inventory"].get(k) for k in needed}
                    progress["next_step_hint"] = (
                        "Craft API failed after inventory changed; inspect the output and "
                        "materials before any retry." if changed else
                        "Craft API rejected a stocked recipe; verify server recipe variant/"
                        "crafting table, do not regather the same ingredients.")
                    return _finish(name, client, start, False, progress,
                                   "craft_result_ambiguous" if changed else "craft_recipe_rejected")
                current = _inventory(client)
                # Crafting a table can be consumed immediately by place; verify first.
                if current[op["item"]] <= prev[op["item"]]:
                    return _finish(name, client, start, False, progress, "craft_unverified")
                progress["operations"].append({"item": op["item"], "count": chunk})
                progress["crafted"][op["item"]] = progress["crafted"].get(op["item"], 0) + current[op["item"]] - prev[op["item"]]
                if _reflex(reflex_cb):
                    return _finish(name, client, start, False, progress, "interrupted_by_danger")
        final = _inventory(client)
        if placed_table and final[item] >= count and not getattr(mc,"_agent_v4_emergency_shelter",None):
            # The table is a tool, not a permanent breadcrumb: carry it onward.
            try:
                stations = _nearest(_blocks(client, ["crafting_table"], radius=6, limit=8),
                                    _position(obs))
                if stations:
                    station = stations[0]
                    tpos = station["pos"]
                    if float(station.get("dist") or 0) <= 6:
                        axe = _best_tool(final, "crafting_table")
                        if axe:
                            try:
                                client.call("/equip", {"item": axe, "slot": "hand"})
                            except Exception:
                                pass
                        client.call("/dig", {"pos": tpos, "collect": True})
                        cur_inv = _inventory(client)
                        if cur_inv["crafting_table"] <= final["crafting_table"]:
                            # Retry dig once if block still present, then walk onto drop to pick it up.
                            still = (client.call("/get_block", {"pos": tpos}).get("result") or {}).get("name")
                            if still == "crafting_table":
                                client.call("/dig", {"pos": tpos, "collect": True})
                            try:
                                client.call("/move_to", {"x": tpos[0] + 0.5, "y": tpos[1], "z": tpos[2] + 0.5,
                                                         "range": 0.5, "allow_partial": True, "timeout": 4000})
                            except Exception:
                                pass
                            time.sleep(0.35)
                            cur_inv = _inventory(client)
                        reclaimed = cur_inv["crafting_table"] > final["crafting_table"]
                        progress["reclaimed_crafting_table"] = reclaimed
                        if not reclaimed:
                            progress["lost_crafting_table_pos"] = list(tpos)
            except Exception:
                progress["reclaimed_crafting_table"] = False
        return _finish(name, client, start, final[item] >= count, progress,
                       "target_not_in_inventory")
    except Exception as exc:
        if getattr(exc,"breach_pos",None) is not None:
            progress["breach_pos"]=exc.breach_pos
            progress["breach_block"]=exc.breach_block
        return _finish(name, client, start, False, progress, _error(exc))

def _fuel(stock, count, wanted=None):
    def burnable(n):
        return n in ("coal","charcoal") or n in _CHARCOAL_INPUTS or (
            n.endswith("_planks") and n not in ("crimson_planks","warped_planks"))
    candidates = [wanted] if wanted else ["coal", "charcoal"] + [
        x for x in sorted(stock) if x.endswith("_planks")] + [
        x for x in sorted(stock) if x in _CHARCOAL_INPUTS]
    best = None
    for item in candidates:
        if item and burnable(item) and stock[item] > 0:
            capacity = 8 if item in ("coal", "charcoal") else 1.5
            units = min(stock[item], math.ceil(count / capacity))
            power = units * capacity
            score = (power >= count, min(power, count), -units)
            if best is None or score > best[0]: best = (score, item, units)
    return (best[1], best[2]) if best else (None, 0)

def _section(window, name):
    rows = (window.get("sections") or {}).get(name) or []
    return [row for row in rows if isinstance(row, dict) and row.get("name")]

def smelt_item(mc, obs: dict, args: dict, *, reflex_cb=None) -> dict:
    """Fuel a furnace using named GUI sections; collect only verified output."""
    start, client, name = time.monotonic(), _Client(mc), "smelt_item"
    progress = {"gained": {}, "fuel_used": {}, "wait_polls": 0}
    try:
        material, count, preferred = (args.get("input_item"), args.get("count", 1),
                                       args.get("fuel_item"))
        if material not in _SMELTS or type(count) is not int or not 1 <= count <= 64 or (preferred is not None and
                (not isinstance(preferred, str) or not _ITEM.fullmatch(preferred))):
            return _finish(name, client, start, False, progress, "invalid_args")
        output = _SMELTS[material]
        # A recipe alias such as raw_beef denotes the same ingredient as the
        # actual Minecraft inventory item beef. Raw ores (raw_iron, etc.) are
        # distinct real item IDs and must never be stripped.
        canonical = material.removeprefix("raw_")
        if canonical != material and _SMELTS.get(canonical) == output:
            material = canonical
        if getattr(mc,"_agent_v4_emergency_shelter",None):
            count=min(count,4)
        # Reflex feeding may consume the last raw food. Let that happen
        # before any station crafting/placement, then use live inventory.
        if _reflex(reflex_cb):
            return _finish(name, client, start, False, progress, "interrupted_by_danger")
        initial = _inventory(client)
        placed_furnace_pos = None
        if not _find_station(client, "furnace", obs):
            # A newly placed furnace has no preloaded input. Verify that the
            # requested ingredient exists before consuming the furnace item.
            if initial[material] < count:
                progress["deficits"] = {material: count-initial[material]}
                return _finish(name, client, start, False, progress,
                               "missing_raw_materials")
            if not initial["furnace"]:
                crafted = craft_chain(mc, obs, {"item": "furnace", "count": 1}, reflex_cb=reflex_cb)
                client.api_calls += crafted["api_calls"]
                if not crafted["ok"]:
                    progress["deficits"] = crafted["progress"].get("deficits", {})
                    return _finish(name, client, start, False, progress,
                                   crafted["progress"].get("detail") or crafted["error"])
            _place_station(client, "furnace")
            if not _find_station(client, "furnace", obs):
                return _finish(name, client, start, False, progress, "furnace_not_found_after_placement")
            _fblks = _nearest(_blocks(client, ["furnace"], 6), _position(obs))
            if _fblks and isinstance(_fblks[0].get("pos"), (list, tuple)) and len(_fblks[0]["pos"]) == 3:
                placed_furnace_pos = list(_fblks[0]["pos"])
        target = {"block": "furnace"}
        window = (client.call("/window/view", {"target": target}).get("result") or {})
        occupied = _section(window, "input")
        if occupied and occupied[0]["name"] != material:
            return _finish(name, client, start, False, progress, "furnace_occupied")
        already = sum(int(x.get("count") or 0) for x in occupied)
        inv = _inventory(client)
        missing = max(0, count - already)
        if inv[material] < missing:
            progress["deficits"] = {material: missing - inv[material]}
            return _finish(name, client, start, False, progress, "missing_raw_materials")
        ops = []
        existing_fuel = _section(window, "fuel")
        if existing_fuel and existing_fuel[0]["name"] in ("coal", "charcoal"):
            existing_capacity = 8 * sum(int(x.get("count") or 0) for x in existing_fuel)
        elif existing_fuel:
            existing_capacity = 1.5 * sum(int(x.get("count") or 0) for x in existing_fuel)
        else:
            existing_capacity = 0
        if existing_capacity < count:
            # Reserve all requested input before choosing or crafting fuel.
            # The same log cannot be both a furnace input and a fuel item.
            available = inv.copy()
            available[material] -= missing
            # A different fuel cannot be mixed with an occupied fuel slot.
            fuel_stock = available.copy()
            if existing_fuel:
                fuel_stock = Counter({existing_fuel[0]["name"]: available[existing_fuel[0]["name"]]})
            elif not any(available[f] * 8 >= count - existing_capacity for f in ("coal", "charcoal")):
                # 1 log burns 1.5 items; its 4 planks burn 6.
                for log in _LOGS:
                    if log not in _CHARCOAL_INPUTS:continue
                    planks = log.removesuffix("_log") + "_planks"
                    if available[log] <= 0 or (preferred and preferred != planks):
                        continue
                    needed_logs = min(available[log], math.ceil(max(0, count - existing_capacity - available[planks] * 1.5) / 6))
                    if needed_logs:
                        old_count = inv[planks]
                        client.call("/craft", {"item": planks, "count": 4 * needed_logs})
                        inv = _inventory(client)
                        if inv[planks] <= old_count: return _finish(name, client, start, False, progress, "craft_unverified")
                        progress["logs_to_planks"] = {log: needed_logs}
                        fuel_stock = inv.copy()
                        fuel_stock[material] -= missing
                    break
            fuel_name, fuel_count = _fuel(fuel_stock, math.ceil(count - existing_capacity),
                                          preferred)
            if fuel_name:
                ops.append({"op": "put", "item": fuel_name, "count": fuel_count, "to": "fuel"})
                existing_capacity += fuel_count * (8 if fuel_name in ("coal", "charcoal") else 1.5)
        max_cookable = math.floor(existing_capacity)
        if max_cookable < 1:
            return _finish(name, client, start, False, progress, "missing_fuel")
        actual = min(count, max_cookable)
        if actual < count:
            progress.update({"partial_due_to_fuel": True, "requested": count, "cooked": actual})
        if actual > already:
            ops.insert(0, {"op": "put", "item": material, "count": actual - already, "to": "input"})
        if _reflex(reflex_cb):
            return _finish(name, client, start, False, progress, "interrupted_by_danger")
        if ops:
            # Reflex may have eaten an input since the first inventory read.
            # Do not send a stale /window/act or claim fuel use on failure.
            live_stock = _inventory(client)
            missing_ops = {op["item"]: op["count"]-live_stock[op["item"]]
                           for op in ops if op["op"] == "put" and
                           live_stock[op["item"]] < op["count"]}
            if missing_ops:
                progress["deficits"] = missing_ops
                return _finish(name, client, start, False, progress,
                               "missing_raw_materials" if material in missing_ops
                               else "missing_fuel")
            client.call("/window/act", {"target": target, "ops": ops})
            for op in ops:
                if op["op"] == "put" and op["to"] == "fuel":
                    progress["fuel_used"] = {op["item"]: op["count"]}
        # Each item normally cooks in 10 seconds. A bounded wait preserves
        # responsiveness to the Reflex layer and can return partial progress.
        deadline = time.monotonic() + min(10.5 * actual + 20, 240)
        while time.monotonic() < deadline:
            if _reflex(reflex_cb):
                return _finish(name, client, start, False, progress, "interrupted_by_danger")
            # Check safety every 2.5s, but only poll the furnace every ~5s.
            # Never postpone a Reflex callback just to save GUI requests.
            if progress["wait_polls"] % 2 == 0:
                window = client.call("/window/view", {"target": target}).get("result") or {}
                outputs = _section(window, "output")
                if outputs and any(x["name"] == output for x in outputs):
                    current = _inventory(client)
                    client.call("/window/act", {"target": target,
                                                "ops": [{"op": "take", "from": "output"}]})
                    latest = _inventory(client)
                    progress["gained"][output] = latest[output] - initial[output]
                    if latest[output] - initial[output] >= actual:
                        progress["cooked"] = actual
                        if placed_furnace_pos:
                            best_pick = next(
                                (t for t in ("diamond_pickaxe", "iron_pickaxe", "stone_pickaxe", "wooden_pickaxe")
                                 if latest.get(t, 0) > 0),
                                None,
                            )
                            if best_pick:
                                try:
                                    client.call("/dig", {"pos": placed_furnace_pos, "collect": True, "tool": best_pick})
                                    progress["furnace_recovered"] = True
                                except Exception:
                                    pass
                        return _finish(name, client, start, True, progress)
                    if latest[output] <= current[output]:
                        return _finish(name, client, start, False, progress, "take_unverified")
            time.sleep(2.5)
            progress["wait_polls"] += 1
        return _finish(name, client, start, False, progress, "smelt_timeout")
    except Exception as exc:
        return _finish(name, client, start, False, progress, _error(exc))
