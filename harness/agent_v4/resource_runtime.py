"""V5 resource runtime: extracted Layer-2 execution logic."""
from __future__ import annotations

from collections import Counter
import math
import re
import time

from .reachability import cache_for
from .reflex import SHORE_FREE
from .skills_world import _Execution, _nav_walk, _nav_ground, _dry_segment
from .schema import normalize_error
from .resource_eval import observed_material
from .resource_eval import valid_position, STONE_MATERIALS
from .world_ops import live_inventory, ORE_DROPS


# Re-exports in legacy entry modules preserve old import paths.

_ITEM = re.compile(r"^[a-z][a-z0-9_]{0,79}$")

_LOGS = tuple(f"{wood}_log" for wood in (
    "oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove",
    "cherry", "pale_oak", "crimson", "warped"))

_CHARCOAL_INPUTS = tuple(n for log in _LOGS if log not in ("crimson_log","warped_log")
                         for n in (log, "stripped_"+log, log.removesuffix("_log")+"_wood",
                                   "stripped_"+log.removesuffix("_log")+"_wood"))

_ORES = tuple(ORE_DROPS)

_DROPS = {
    "stone": "cobblestone", "deepslate": "cobbled_deepslate",
    **ORE_DROPS, "grass_block": "dirt", "clay": "clay_ball",
}

_SMELTS = {"raw_iron": "iron_ingot", "raw_gold": "gold_ingot",
           "raw_copper": "copper_ingot", "iron_ore": "iron_ingot",
           "gold_ore": "gold_ingot", "sand": "glass", "red_sand": "glass",
           "cobblestone": "stone", "cobbled_deepslate": "deepslate",
           "clay_ball": "brick", "ancient_debris": "netherite_scrap",
           "raw_beef": "cooked_beef", "beef": "cooked_beef",
           "raw_porkchop": "cooked_porkchop", "porkchop": "cooked_porkchop",
           "raw_chicken": "cooked_chicken", "chicken": "cooked_chicken",
           "raw_mutton": "cooked_mutton", "mutton": "cooked_mutton",
           "potato": "baked_potato", "raw_cod": "cooked_cod",
           "cod": "cooked_cod", "raw_salmon": "cooked_salmon",
           "salmon": "cooked_salmon"}

_SMELTS.update(dict.fromkeys(_CHARCOAL_INPUTS,"charcoal"))

_RAW_ORE_SOURCES = {
    "raw_iron": ("iron_ore", "deepslate_iron_ore"),
    "diamond": ("diamond_ore", "deepslate_diamond_ore"),
    "iron_ore": ("iron_ore", "deepslate_iron_ore"),
    "diamond_ore": ("diamond_ore", "deepslate_diamond_ore"),
    "coal": ("coal_ore", "deepslate_coal_ore"),
    "cobblestone": ("stone",),
    "raw_gold": ("gold_ore", "deepslate_gold_ore"),
    "raw_copper": ("copper_ore", "deepslate_copper_ore"),
}

# Treat the two Overworld variants as the same requested resource.
for _ore in _ORES:
    if not _ore.startswith(("deepslate_", "nether_")):
        _variants = (_ore, "deepslate_"+_ore)
        _RAW_ORE_SOURCES.setdefault(_ore, _variants)
        _RAW_ORE_SOURCES.setdefault(_DROPS[_ore], _variants)

TERMINAL_RAW_ITEMS = frozenset({
    "iron_ingot", "gold_ingot", "copper_ingot", "diamond", "coal",
    "charcoal", "redstone", "emerald", "lapis_lazuli", "netherite_ingot",
    "quartz", "glowstone_dust", "amethyst_shard",
})

_PICKAXES = ("netherite_pickaxe", "diamond_pickaxe", "iron_pickaxe",
             "stone_pickaxe", "wooden_pickaxe", "golden_pickaxe")

_STONE_PLUS_PICKAXES = ("stone_pickaxe", "iron_pickaxe", "diamond_pickaxe",
                        "netherite_pickaxe")

_AXES = ("netherite_axe", "diamond_axe", "iron_axe", "stone_axe",
         "wooden_axe", "golden_axe")

_DANGER = {"danger", "critical", "high", "lava", "drowning", "flee",
           "retreat", "threat", "hostile", "death", "combat",
           "drowning_rescue", "fire_water", "fire_retreat",
           "hostile_retreat", "hostile_attack", "shield_guard"}

_WET_BLOCKS = frozenset({"water", "flowing_water", "kelp", "kelp_plant",
                         "seagrass", "tall_seagrass", "bubble_column"})

_OPEN_BLOCKS = frozenset({"air", "cave_air", "void_air"})

_WOOL_COLORS = ("white", "orange", "magenta", "light_blue", "yellow", "lime",
                "pink", "gray", "light_gray", "cyan", "purple", "blue",
                "brown", "green", "red", "black")

_RESERVE = {"log": 6, "cobblestone": 8, "cobbled_deepslate": 8,
            "coal": 4, "charcoal": 4, "stick": 4, "torch": 8}

class _Client:
    def __init__(self, mc):
        self.mc, self.api_calls = mc, 0
        self._http_start = getattr(mc, "http_request_count", None)
        self._get_block_http_start = getattr(
            mc, "http_endpoint_counts", {}).get("/get_block", 0)
        self._cache_start = getattr(mc, "block_cache_hits", None)

    def call(self, endpoint, body=None, **kwargs):
        self.api_calls += 1
        try:
            reply = self.mc.call(endpoint, body, **kwargs)
        finally:
            if endpoint in ("/dig", "/place") and isinstance(body, dict):
                point = body.get("pos")
                if point is None and all(k in body for k in ("x", "y", "z")):
                    point = [body[k] for k in ("x", "y", "z")]
                if isinstance(point, (tuple, list)) and len(point) == 3:
                    from .shaft_route import invalidate_branch_access
                    invalidate_branch_access(self.mc, point)
        if not isinstance(reply, dict) or reply.get("ok") is False:
            error = (reply or {}).get("error") if isinstance(reply, dict) else None
            code = error.get("code") if isinstance(error, dict) else "invalid_api_response"
            exc = RuntimeError(str(code or "api_failed"))
            if endpoint == "/craft" and isinstance(error, dict):
                exc.diagnostics = {key: error[key] for key in
                                   ("message", "example_recipe_needs", "inventory", "inner_code")
                                   if key in error}
            raise exc
        return reply

def _error(exc):
    return str(getattr(exc, "code", None) or str(exc) or type(exc).__name__)[:90]

def _finish(name, client, start, ok, progress=None, error=None):
    progress = dict(progress or {})
    current_http = getattr(client.mc, "http_request_count", None)
    if isinstance(current_http, int) and isinstance(client._http_start, int):
        progress["http_requests"] = max(0,current_http-client._http_start)
        progress["http_get_block"] = max(0,getattr(
            client.mc, "http_endpoint_counts", {}).get("/get_block", 0) -
            client._get_block_http_start)
    cache_hits = getattr(client.mc, "block_cache_hits", None)
    if isinstance(cache_hits, int) and isinstance(client._cache_start, int):
        progress["block_cache_hits"] = max(0,cache_hits-client._cache_start)
    canonical, detail = normalize_error(None if ok else (error or "no_progress"))
    if detail:
        progress.setdefault("detail", detail)
    return {"ok": bool(ok), "skill": name, "progress": progress,
            "error": canonical,
            "api_calls": client.api_calls, "elapsed_s": round(time.monotonic() - start, 3)}

def _stock(value):
    inv = value.get("inventory", []) if isinstance(value, dict) else []
    if isinstance(inv, dict):
        if isinstance(inv.get("items"), list):
            inv = inv["items"]
        else:
            return Counter({str(k): int(v) for k, v in inv.items()
                            if type(v) is int and v > 0})
    stock = Counter()
    for item in inv if isinstance(inv, list) else []:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            stock[item["name"]] += max(0, int(item.get("count") or 0))
    return stock

def _inventory(client):
    return Counter(live_inventory(client))

def _pickaxe_next_step(stock, underground):
    """Actionable recovery for the stone-pickaxe prerequisite, not a retry."""
    wood = any(n > 0 and (k.endswith(("_log", "_stem", "_planks")) or k == "stick")
               for k, n in stock.items())
    if stock.get("cobblestone", 0) + stock.get("cobbled_deepslate", 0) >= 3 and wood:
        return 'craft_chain(item="stone_pickaxe")'
    if underground and not wood:
        return 'explore_move(direction="up", distance=12) 回到地表砍树'
    if not wood:
        return 'gather_block(block_types=["oak_log"], count=2) 先获取木头'
    return 'gather_block(block_types=["stone"], count=3) 收集至少3块圆石'

def _observation(stock, obs):
    blocks = obs.get("visible_blocks") or []
    if not blocks and isinstance(obs.get("nearby"), dict):
        blocks = [{"name": name, "pos": pos} for name, poses in
                  (obs["nearby"].get("blocks") or {}).items()
                  for pos in poses if isinstance(pos, list)]
    return {"inventory": [{"name": k, "count": v} for k, v in stock.items()],
            "visible_blocks": blocks}

def _position(obs):
    p = (obs.get("player") or {}).get("pos") or obs.get("pos")
    return list(p) if isinstance(p, (tuple, list)) and len(p) == 3 else None

def _reflex(cb):
    if cb is None:
        return False
    try:
        events = cb() or []
    except Exception:
        return True  # Safety subsystem unavailable: do not enter long action.
    if isinstance(events, dict):
        events = [events]
    for event in events:
        if not isinstance(event, dict):
            continue
        # Long resource operations must stop on imminent danger even when a
        # reflex escape failed. Unlike these long operations, the atomic
        # combat/dig executor interrupts only after a successful reflex.
        if event.get("interrupt") or event.get("danger"):
            return True
        for field in ("severity", "type", "kind", "action", "event"):
            name = str(event.get(field) or "").lower()
            if name in _DANGER or any(word in name for word in
                                      ("lava", "retreat", "flee", "drown", "death")):
                return True
    return False

def _blocks(client, types, radius=32, limit=30):
    payload = client.call("/find_blocks", {"types": list(types),
                                          "radius": min(128, max(1, radius)),
                                          "limit": min(30, max(1, limit))})
    cache = cache_for(client.mc)
    return [b for b in ((payload.get("result") or {}).get("blocks") or [])
            if isinstance(b, dict) and isinstance(b.get("pos"), list)
            and len(b["pos"]) == 3 and not cache.block_blocked(b.get("name"), b["pos"])]

def _nearest(blocks, player):
    return sorted(blocks, key=lambda b: float(b.get("dist"))
                  if isinstance(b.get("dist"), (int, float))
                  else math.dist(player or [0, 0, 0], b["pos"]))

def _dry_state(client):
    st=client.call("/status",method="GET").get("result") or {}
    if (not valid_position(st.get("pos")) or st.get("alive") is False or
            st.get("ready") is False or st.get("busy") or st.get("in_water") or
            st.get("submerged") or st.get("in_lava")):
        raise RuntimeError("entered_water_abort" if st.get("in_water") or st.get("submerged")
                           else "movement_unverified")
    return st

def _access_block(client,q):
    return observed_material(client.call("/get_block",{"pos":list(q)}).get("result") or {})

def _local_stone_faces(client, player):
    # Adjacent exposed faces only; not a search of buried stone or ore.
    x,y,z=map(math.floor,player)
    result=[]
    for dx,dz in ((1,0),(-1,0),(0,1),(0,-1)):
        for h in (0,1):
            q=[x+dx,y+h,z+dz]
            material=(client.call("/get_block",{"pos":q}).get("result") or {}).get("name")
            if material in STONE_MATERIALS:
                result.append({"pos":q,"name":material})
    return result

def _verified_stair_cell(client,q):
    names=[(client.call("/get_block",{"pos":[q[0],q[1]+h,q[2]]}).get("result") or {}).get("name")
           for h in (-1,0,1)]
    return (_nav_ground(names[0]) and names[0] not in ("sand","gravel","red_sand")
            and all(n in SHORE_FREE for n in names[1:]))

def _resource_walk(client, start, player, target, dimension, reflex_cb, deadline,
                   *, arrival_check=None):
    """Navigate to a position; an optional *verified* action reach may end early.

    Pickup still uses the original exact-position arrival semantics. Only dig
    callers pass a predicate which verifies support, eye reach and line of sight.
    """
    def arrived(pos):
        return (bool(arrival_check(pos)) if arrival_check is not None
                else math.dist(pos, target) <= .55)

    if arrived(player):
        return player
    if deadline-time.monotonic()<2:
        raise RuntimeError("collection_budget")
    ex=_Execution(client.mc,"gather_block",reflex_cb)
    ex.started=start
    try:
        end=player
        for _ in range(4):
            if arrived(end):
                error,verified,status=None,True,{"pos":end};break
            local=target
            if math.hypot(end[0]-target[0],end[2]-target[2])>1.5:
                corridor=_dry_segment(ex,end,target,limit=6,deadline=deadline)
                if not corridor:
                    error,verified,status="blocked_or_unreachable",True,{};break
                local=corridor[-1]
            old=end
            end,error,verified,status=_nav_walk(ex,end,local,dimension,
                              seconds=min(6,deadline-time.monotonic()-1),arrival_range=0,deadline=deadline)
            if error or not verified or not valid_position(end) or math.dist(end,old)<.2 or arrived(end):break
    finally:
        client.api_calls+=ex.calls
    if not verified or not valid_position(end) or (error and not arrived(end)) or any(status.get(k) for k in
            ("in_water","submerged","in_lava")) or not status.get("pos"):
        raise RuntimeError(error or "movement_unverified")
    if arrival_check is not None:
        if not arrived(end):
            raise RuntimeError("dig_stance_unreached")
    elif math.dist(end,target)>.7 or abs(end[1]-target[1])>.3:
        raise RuntimeError("pickup_stance_unreached")
    return end
