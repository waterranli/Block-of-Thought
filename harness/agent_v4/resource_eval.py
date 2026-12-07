"""Public-observation collection geometry; not a pathfinding oracle."""
import math

from .block_physics import DRY_PASSABLE_EXACT

DEFAULT_RADIUS = 32
PUBLIC_RADIUS_MAX = 64
UP_WEIGHT = 2.0
DOWN_WEIGHT = 3.0
DESCENT_WEIGHT = 0.5
DESCENT_BUFFER = 2.0
LOG_UP_LIMIT = 12.0
STONE_MATERIALS = frozenset({"stone", "cobblestone", "deepslate", "cobbled_deepslate"})


def valid_position(pos):
    return (isinstance(pos, (list, tuple)) and len(pos) == 3
            and all(type(v) in (int, float) and math.isfinite(v) for v in pos))


def collection_cost(player, block, anchor_y=None):
    dx, dy, dz = (b-p for b, p in zip(block, player))
    descent = max(0, anchor_y-block[1]-DESCENT_BUFFER) if anchor_y is not None else 0
    return (math.hypot(dx, dz) + UP_WEIGHT*max(0, dy)
            + DOWN_WEIGHT*max(0, -dy) + DESCENT_WEIGHT*descent**2)


def gather_radius(radius, ore_hunt=False):
    return max(1, min(12 if ore_hunt else PUBLIC_RADIUS_MAX, radius))


def geometry_rejection(name, pos, player, radius, *, access=False):
    if not valid_position(player) or not valid_position(pos):
        return "position_unknown"
    if name.endswith(("_log", "_stem")) and pos[1] > player[1]+LOG_UP_LIMIT:
        return "resource_above_player"
    if math.dist(player, pos) > radius:
        return "outside_gather_radius"
    return None


def collection_summary(name, positions, current, player, radius):
    """Counts cover displayed samples only; no tool/water/path guarantee."""
    candidates, reasons = [], {}
    for pos in positions:
        reason = geometry_rejection(name, pos, player, radius)
        if reason is None and tuple(pos) not in current:
            reason = "historical_only"
        if reason:
            reasons[reason] = reasons.get(reason, 0)+1
        else:
            candidates.append(pos)
    result = {"observed": len(positions), "candidates": len(candidates)}
    if candidates:
        best = min(candidates, key=lambda pos: collection_cost(player, pos))
        result.update(best_pos=best, best_cost=round(collection_cost(player, best), 1))
    if reasons:
        result["constraints"] = reasons
    if valid_position(player) and positions:
        nearest = min(positions, key=lambda pos: math.dist(player, pos))
        result["nearest_dy"] = round(nearest[1]-player[1], 1)
    return result


# Cost units approximate action time and the opportunity cost of inventory.
# They are deliberately heuristic, not calibrated probabilities or timings.
GATHER_SECONDS = 30


def resource_region(pos):
    return tuple(math.floor(v/3) for v in pos)


def gather_feedback_summary(progress, *, max_reasons=3):
    """Share a bounded, causal gather summary between prompts and history."""
    if not isinstance(progress, dict):
        return {}

    def reasons(value):
        if not isinstance(value, dict):
            return {}
        return dict(sorted(
            ((str(k),v) for k,v in value.items()
             if isinstance(v,(int,float)) and v > 0),
            key=lambda pair:(-pair[1],pair[0]))[:max_reasons])

    fields = ("status", "goal_met", "requested_count", "remaining_count",
              "gained", "target_pos", "target_block", "remaining_distance",
              "distance_reduced", "pickup_failures", "blocks_dug",
              "next_step_hint", "detail")
    summary = {key: progress[key] for key in fields if key in progress}
    for key in ("access_rejections", "pickup_rejections"):
        items = reasons(progress.get(key))
        if items:
            summary[key] = items
    collection = progress.get("collection") or {}
    if isinstance(collection, dict):
        diagnostic = {key:collection[key] for key in ("last_error", "hint")
                      if collection.get(key)}
        rejected = reasons(collection.get("rejected"))
        if rejected:
            diagnostic["rejected"] = rejected
        if diagnostic:
            summary["collection"] = diagnostic
    return summary


# Shared physics defines verified dry body/landing cells. Canopy is excluded:
# removable is not equivalent to passable.
DRY_PASSABLE = DRY_PASSABLE_EXACT
DROP_PASSABLE = DRY_PASSABLE
RAY_PASSABLE = DRY_PASSABLE - {"vine","glow_lichen","hanging_roots"}


def observed_material(block):
    """Normalize a public get_block result; wet plants are never dry."""
    if str((block.get("properties") or {}).get("waterlogged")).lower()=="true":
        return "water"
    return block.get("name")


def soft_vegetation(name):
    return bool(name and (name.endswith("_leaves") or name in
                {"vine","glow_lichen","hanging_roots","leaf_litter","azalea","flowering_azalea",
                 "bamboo","bamboo_sapling","tall_grass","short_grass","fern","large_fern"}))


def access_candidate_cost(player, block, anchor_y=None):
    # Lower reachable log segments first, without presuming a whole tree.
    pos=block["pos"]
    return collection_cost(player,pos,anchor_y)+(
        .7*max(0,pos[1]-player[1]) if block["name"].endswith(("_log","_stem")) else 0)


def access_transition(types, stock, player, task, budget, rejected, *, observed, pending=False):
    """A next action from public evidence, not a prediction of hidden ore."""
    types=set(types)
    task=task or {}
    if rejected.get("missing_tool") and rejected["missing_tool"]>=max(1,observed):
        return {"mode":"prerequisite","reason":"missing_tool"}
    stone=bool(types) and types<=STONE_MATERIALS
    required=task.get("required",0)
    needed=task.get("resource")=="cobblestone_or_cobbled_deepslate" and required>0 and (
        stock.get("cobblestone",0)+stock.get("cobbled_deepslate",0)<required)
    pick=any(n.endswith("_pickaxe") and count>0 for n,count in stock.items())
    if stone and needed and pick and valid_position(player):
        depth=6
        cost=depth*(3*mining_cost("dirt",None)+1)+depth
        prospect={"mode":"prospectable","reason":"no_feasible_stone_access",
                  "next_skill":"mine_down","next_args":{"steps":6,"target_y":math.floor(player[1])-depth},
                  "estimate":{"cost":round(cost,2),"expected_yield":0,"information":depth}}
        if pending:
            return {"mode":"unknown","reason":"candidate_budget","next_skill":"gather_block",
                    "alternative":prospect}
        return prospect
    if pending:
        return {"mode":"unknown","reason":"candidate_budget","next_skill":"gather_block"}
    return {"mode":"relocate","reason":"no_feasible_access","next_skill":"explore_move"}



def preparation_budget(block):
    if any(s in block for s in ("diamond_ore","emerald_ore","ancient_debris")):
        return 8,6,20
    if any(s in block for s in ("iron_ore","gold_ore")):
        return 6,4,15
    if block.endswith(("_log","_stem")) or "coal_ore" in block:
        return 4,3,12
    return 2,2,8


def mining_cost(block, tool):
    if block in ("vine","glow_lichen","hanging_roots"):return .3
    if soft_vegetation(block):return 1.0 if not tool else .7
    tier = (tool or "").split("_")[0]
    speed = {"wooden":1.0,"stone":1.5,"iron":2.0,"diamond":2.5,
             "netherite":2.8,"golden":2.5}.get(tier,.6)
    hardness = 2.4 if any(s in block for s in ("stone","ore","obsidian","deepslate")) else 1.5
    return hardness/speed + .5


def resource_value(block, item, stock, task):
    base = (5 if "iron_ore" in block or "gold_ore" in block else
            12 if "diamond_ore" in block or "emerald_ore" in block else
            2 if block.endswith(("_log","_stem")) or "coal_ore" in block else 1)
    task = task or {}
    target = task.get("resource") or task.get("target")
    needed = target in (block,item) or (target=="iron_ingot" and item=="raw_iron") or (
        target=="wood_reserve" and block.endswith(("_log","_stem"))) or (
        target=="cobblestone_or_cobbled_deepslate" and item in ("cobblestone","cobbled_deepslate"))
    urgency = 1.6 if needed and task.get("remaining",0)>0 else 1
    return base*urgency/(1+max(0,stock.get(item,0)-8)/24)


def preparation_cost(edits, stock):
    cost=0
    for action,_,material,tool in edits:
        if action=="dig":
            cost += mining_cost(material,tool)+.5
        else:
            cost += 2.5 + 6/max(1,stock.get(material,0))
    return cost


def access_score(plan, player, stock, task, remaining, *, quantity=1):
    """Compare plans using conservative yield, amortizing only observed sharing."""
    edits=plan["edits"]
    block,item=plan["block"],plan["item"]
    quantity=max(1,min(remaining,quantity))
    move=collection_cost(player,plan["stand"])
    pickup=(math.dist(plan["stand"],plan.get("pickup_stand",plan["landing"]))+
            .5*math.dist(plan.get("pickup_stand",plan["landing"]),plan["landing"]))
    prep=preparation_cost(edits,stock)
    approach=plan.get("prepare_stand",plan["stand"])
    if edits:move=collection_cost(player,approach)+collection_cost(approach,plan["stand"])
    cost=move*.65+prep+quantity*(mining_cost(block,plan["tool"])+.75)+pickup+.25*move
    # Reliability weights express uncertainty, not measured success probabilities.
    confidence=.8 if not edits else .6
    score=quantity*resource_value(block,item,stock,task)*confidence/max(.1,cost)
    value=resource_value(block,item,stock,task)
    return {"cost":round(cost,3),"prepare":round(prep,3),"quantity":quantity,
            "value":round(value,3),"confidence":confidence,"score":round(score,5),
            "worth_preparing":not edits or prep<=(3+2*value)*quantity}


def drop_landing(pos, read, solid, free, max_depth):
    """Conservative landing estimate; an unknown or fluid cell stops the scan."""
    x,y,z=pos
    for depth in range(1,max_depth+1):
        material=read((x,y-depth,z))
        if solid(material):
            return [x+.5,y-depth+1,z+.5]
        if material not in free:
            break
    return None
