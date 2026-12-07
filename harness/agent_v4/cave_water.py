"""Bounded cave-water sealing implementation for the mining layer."""
import math
from .mining import AIR, PICKS, _block, _inventory

FILLERS = ("cobblestone", "cobbled_deepslate", "dirt",
           "andesite", "diorite", "granite", "tuff")

def plug_cave_water(client, pos, water_pos, stock=None, *,
                    tunnel_entrance=None, max_blocks=2, underground=False):
    """Plug at most two verified cells in an underground player-made passage.

    Small springs are replaced directly; large aquifers are sealed at the
    forward 1x2 entrance. Never place inside the player's occupied cells.
    """
    out = {"ok": False, "kind": "skipped", "placed": [], "error": None}
    if (not isinstance(pos, (list, tuple)) or len(pos) != 3 or
            not isinstance(water_pos, (list, tuple)) or len(water_pos) != 3 or
            not all(type(v) in (int, float) and math.isfinite(v)
                    for v in (*pos, *water_pos)) or not underground or
            math.dist(pos, water_pos) > 4.5):
        out["error"] = "not_underground_or_invalid_position"
        return out
    current = tuple(math.floor(v) for v in pos)
    water = tuple(int(v) for v in water_pos)
    if "water" not in str(_block(client, water) or ""):
        out["error"] = "not_a_water_cell"
        return out
    if stock is None:
        stock = _inventory(client)
    filler = next((name for name in FILLERS if stock.get(name, 0) > 0), None)
    if filler is None:
        out["error"] = "missing_filler_blocks"
        return out
    neighbors = [(water[0]+dx, water[1], water[2]+dz)
                 for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    surrounding = [_block(client, p) for p in neighbors]
    if any(value is None for value in surrounding):
        out["error"] = "unknown_water_neighbors"
        return out
    large = sum("water" in name for name in surrounding) > 2
    out["kind"] = "seal_tunnel" if large else "plug_spring"
    if large:
        entrance = tuple(int(v) for v in (tunnel_entrance or water))
        targets = [entrance, (entrance[0], entrance[1]+1, entrance[2])]
    else:
        targets = [water]
    occupied = {current, (current[0], current[1]+1, current[2])}
    if any(p in occupied for p in targets):
        out["error"] = "player_occupied_cell"
        return out
    inventory = client.call("/inventory", method="GET").get("result") or {}
    held = inventory.get("held") if isinstance(inventory, dict) else None
    old_item = held.get("name") if isinstance(held, dict) else held
    if not old_item:
        old_item = next((name for name, _ in PICKS if stock.get(name, 0) > 0), None)
    try:
        client.call("/equip", {"item": filler, "slot": "hand"})
        budget = min(2, max(0, int(max_blocks)), stock.get(filler, 0))
        for target in targets[:budget]:
            previous = _block(client, target)
            if not previous or ("lava" in previous) or (
                    not large and "water" not in previous):
                out["error"] = "unsafe_or_changed_target"
                break
            if large and previous not in AIR and "water" not in previous:
                continue
            try:
                client.call("/place", {"item": filler, "pos": list(target)})
            except Exception:
                # The uncertain place may have succeeded; inspect once, no retry.
                if _block(client, target) != filler:
                    out["error"] = "placement_unconfirmed"
                    break
            if _block(client, target) != filler:
                out["error"] = "placement_unverified"
                break
            out["placed"].append(list(target))
        if large:
            sealed = [_block(client, target) for target in targets]
            out["ok"] = (out["error"] is None and all(
                name and name not in AIR and "water" not in name for name in sealed))
        else:
            out["ok"] = bool(out["placed"]) and out["error"] is None
        return out
    finally:
        if old_item and old_item != filler:
            try:
                client.call("/equip", {"item": old_item, "slot": "hand"})
            except Exception:
                out["restore_tool_error"] = True
