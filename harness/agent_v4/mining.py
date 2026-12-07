"""Small, bounded, fluid-safe excavation toward an observed underground ore."""
import math
import time
from .resource_eval import preparation_budget, mining_cost, resource_value, resource_region, drop_landing
from .world_ops import read_block, live_inventory, best_tool, ORE_DROPS
from .protection_geometry import escape_protection_reason

AIR = {"air", "cave_air", "void_air"}
PICKS = (("netherite_pickaxe", 4), ("diamond_pickaxe", 3),
         ("iron_pickaxe", 2), ("stone_pickaxe", 1),
         ("wooden_pickaxe", 0), ("golden_pickaxe", 0))
DROPS = ORE_DROPS

def plug_cave_water(client, pos, water_pos, stock=None, *,
                    tunnel_entrance=None, max_blocks=2, underground=False):
    """Layer-2 shared water microaction; no new public Skill."""
    from .cave_water import plug_cave_water as seal
    return seal(client, pos, water_pos, stock,
                tunnel_entrance=tunnel_entrance, max_blocks=max_blocks, underground=underground)
def _block(client, pos, refresh=False):
    return read_block(client,pos,refresh=refresh)

def _inventory(client):
    return live_inventory(client)

def _pick(stock, ore):
    return best_tool(stock, ore)

def _unsafe(block):
    return not block or "water" in block or "lava" in block or block in {
        "seagrass", "tall_seagrass", "kelp", "kelp_plant", "bubble_column"}


ESCAPE_ROCK = {"stone","deepslate","cobblestone","cobbled_deepslate","andesite",
               "diorite","granite","tuff","sandstone","terracotta","calcite"}
ESCAPE_SOIL = {"dirt","grass_block","coarse_dirt","podzol","rooted_dirt","clay","mud"}
ESCAPE_SUPPORT = ESCAPE_ROCK | ESCAPE_SOIL | {"sand","gravel","stone_bricks"}

def escape_protected(mc, point):
    return escape_protection_reason(mc, point) is not None

def _ray_obstruction(client, pos, ore):
    eye = [pos[0], pos[1] + 1.62, pos[2]]
    goal = [ore[0] + .5, ore[1] + .5, ore[2] + .5]
    length = math.dist(eye, goal)
    seen = set()
    for i in range(1, max(2, math.ceil(length * 4))):
        point = tuple(math.floor(eye[j] + (goal[j] - eye[j]) *
                                 i / (length * 4)) for j in range(3))
        if point == tuple(ore) or point in seen:
            continue
        seen.add(point)
        material = _block(client, point)
        if _unsafe(material):
            raise RuntimeError("hazard_on_ore_ray")
        if material not in AIR:
            return point
    return None


def excavate_nearby_ore(client, pos, target_ores, stock, cache, reflex_cb,
                        max_steps=6, deadline=None, radius=14):
    """Return None if no target; otherwise truthful bounded progress or failure."""
    budgeted=deadline is not None
    deadline=deadline if budgeted else time.monotonic()+180
    ores = (client.call("/find_blocks", {"types": list(target_ores),
                                         "radius": min(14, max(1, radius)), "limit": 24})
            .get("result") or {}).get("blocks") or []
    choices = [o for o in ores if isinstance(o, dict) and
               o.get("name") in target_ores and isinstance(o.get("pos"), list)
               and len(o["pos"]) == 3 and _pick(stock, o["name"])
               and not cache.block_blocked(o["name"], o["pos"])]
    choices.sort(key=lambda o: (abs(o["pos"][1] - pos[1]) > 4,
                                math.dist(pos, o["pos"]), o["pos"][1] > pos[1]))
    def viable(o):
        q=o["pos"]; kind=o["name"]
        if _block(client,q)!=kind:
            return False
        if not budgeted:
            return True
        item=DROPS.get(kind, kind)
        return (not escape_protected(client.mc,q)
                and not cache.block_blocked("pickup_region:"+item,resource_region(q))
                and not _unsafe(_block(client,(q[0],q[1]+1,q[2])))
                and drop_landing(q,lambda p:_block(client,p),ESCAPE_SUPPORT.__contains__,AIR,3) is not None)
    target = next((o for o in choices if viable(o)), None)
    if target is None:
        return None
    ore, kind = target["pos"], target["name"]
    result = {"ok": False, "target": ore, "ore": kind, "steps_completed": 0,
              "dug_blocks": 0, "gained": {}, "error": None}
    before = _inventory(client)
    drop = DROPS.get(kind, kind)
    pickup = drop_landing(ore,lambda p:_block(client,p),ESCAPE_SUPPORT.__contains__,AIR,3) if budgeted else None
    visited = {(math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2]))}
    ore_mined = False
    prepare_limit,_,prepare_seconds=preparation_budget(kind)
    prepare_started,prepare_cost,prepare_count=time.monotonic(),0.0,0
    if budgeted:
        result.update(preparation_dug=0,preparation_cost=0)
        value=resource_value(kind,drop,stock,cache.active_task)

    def fail(reason):
        cache.mark_block(kind, ore)
        result["error"] = reason
        return result

    def dig(where):
        nonlocal prepare_cost,prepare_count
        if deadline-time.monotonic()<2:raise RuntimeError("collection_budget")
        material = _block(client, where)
        if _unsafe(material):
            raise RuntimeError("hazard_water_or_lava_ahead")
        if material in AIR:
            return False
        is_prep=tuple(where)!=tuple(ore)
        if budgeted:
            floor=(math.floor(pos[0]),math.floor(pos[1])-1,math.floor(pos[2]))
            if escape_protected(client.mc,where) or tuple(where)==floor:
                raise RuntimeError("protected_support")
            if is_prep:
                cost=mining_cost(material,best_tool(stock,material,conserve=True))+.5
                if (material not in ESCAPE_ROCK|ESCAPE_SOIL or prepare_count>=prepare_limit or
                        prepare_cost+cost>3+2*value or
                        time.monotonic()-prepare_started+cost>prepare_seconds):
                    raise RuntimeError("preparation_budget")
        tool = best_tool(stock, material, conserve=is_prep)
        if tool is None and (not is_prep or material in ESCAPE_ROCK):
            raise RuntimeError("missing_tool_or_undiggable")
        if tool:
            client.call("/equip", {"item": tool, "slot": "hand"})
        reply = client.call("/dig", {"pos": list(where), "collect": not budgeted})
        if tuple(where) == tuple(ore):
            result["ore_dig_api"] = {k: v for k, v in
                                     (reply.get("result") or {}).items()
                                     if k in ("dug", "tool", "gained", "warning")}
        if _block(client, where, refresh=True) == material:
            raise RuntimeError("dig_unverified")
        result["dug_blocks"] += 1
        if budgeted and is_prep:
            prepare_count+=1
            prepare_cost+=cost
            result.update(preparation_dug=prepare_count,preparation_cost=round(prepare_cost,3))
        return True

    try:
        for _ in range(max(1, min(8, int(max_steps)))):
            if deadline-time.monotonic()<3:return fail("collection_budget")
            if reflex_cb is not None and reflex_cb():
                return fail("interrupted_by_danger")
            if (not ore_mined and math.dist(pos,[ore[0]+.5,ore[1]+.5,ore[2]+.5])<=3.5
                    and (not budgeted or (pickup and math.dist(pos,pickup)<=1.55))):
                try:
                    dig(ore)
                except Exception as exc:
                    if budgeted and str(getattr(exc,"code",None) or exc) not in (
                            "blocked_by_wall","path_not_found","too_far","not_visible","out_of_reach"):
                        return fail(str(getattr(exc,"code",None) or exc))
                    obstruction = _ray_obstruction(client, pos, ore)
                    if obstruction is None:
                        return fail("ore_dig_blocked")
                    dig(obstruction)
                    dig(ore)
                current = _inventory(client)
                result["gained"] = {drop: max(0, current.get(drop, 0) - before.get(drop, 0))}
                if result["gained"][drop] > 0:
                    result["ok"] = True
                    return result
                # Only a verified inventory gain proves collection.
                ore_mined = True
                status = client.call("/status", method="GET").get("result") or {}
                if status.get("in_water") or status.get("submerged"):
                    return fail("entered_water_abort")
                if isinstance(status.get("pos"), list) and len(status["pos"]) == 3:
                    pos = status["pos"]
            x, y, z = (math.floor(v) for v in pos)
            dx, dz = ore[0] - x, ore[2] - z
            if abs(dx) >= abs(dz) and dx:
                x += 1 if dx > 0 else -1
            elif dz:
                z += 1 if dz > 0 else -1
            else:
                return fail("ore_drop_unverified" if ore_mined else "ore_vertical_only")
            y -= int(ore[1] < y)
            cell = (x, y, z)
            if cell in visited:
                return fail("ore_path_loop")
            visited.add(cell)
            probes = {k: _block(client, (x, y + offset, z)) for k, offset in
                      (("support", -1), ("feet", 0), ("head", 1), ("above", 2))}
            if any(_unsafe(v) for v in probes.values()) or probes["support"] in AIR:
                return fail("hazard_or_unsupported_ore_path")
            needed = sum(probes[level] not in AIR for level in ("above", "head", "feet"))
            if result["dug_blocks"] + needed > 8:
                break  # Stop at the previous safe cell; resume next call.
            for level, offset in (("above", 2), ("head", 1), ("feet", 0)):
                if probes[level] not in AIR:
                    dig((x, y + offset, z))
            if any(_block(client, (x, y + d, z)) not in AIR for d in (0, 1)):
                return fail("ore_passage_not_open")
            if deadline-time.monotonic()<2:return fail("collection_budget")
            moved = (client.call("/move_to", {"x": x, "y": y, "z": z,
                                              "range": 0, "allow_partial": True,
                                              "timeout": min(10000,max(1000,int((deadline-time.monotonic())*1000)))}).get("result") or {}).get("pos")
            if not isinstance(moved, list) or len(moved) != 3 or math.dist(
                    moved, [x + .5, y, z + .5]) > 1.6:
                return fail("ore_move_blocked")
            pos = moved
            result["steps_completed"] += 1
            cache.position(pos)
            current = _inventory(client)
            if current.get(drop, 0) > before.get(drop, 0):
                result["gained"] = {drop: current[drop] - before.get(drop, 0)}
                result["ok"] = True
                return result
            if result["dug_blocks"] >= 8:
                break
        if ore_mined:
            return fail("ore_drop_unverified")
        if result["dug_blocks"] <= 0:
            return fail("ore_no_new_blocks")
        result["ok"] = True  # Verified tunnel excavation; ore still pending.
        return result
    except Exception as exc:
        return fail(str(exc)[:90] or "ore_excavation_failed")
def ascend_staircase(client, pos, target_y, stock, cache, reflex_cb, max_steps=6,
                     allow_hand_dig=False, underground=False, protected=None, deadline=None,
                     hand_soil_only=False, prefer_dir=None):
    """Bounded staircase helper, exposed through the mining module."""
    from .staircase import ascend_staircase as climb
    return climb(client, pos, target_y, stock, cache, reflex_cb, max_steps=max_steps,
                 allow_hand_dig=allow_hand_dig, underground=underground,
                 protected=protected, deadline=deadline, hand_soil_only=hand_soil_only, prefer_dir=prefer_dir)
