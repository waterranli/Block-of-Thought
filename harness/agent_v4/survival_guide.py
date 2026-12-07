"""Lightweight V5 progression guide (advisory hints only; never overrides LLM)."""
from __future__ import annotations

import math

from .reflex import FOODS
from .shelter import STATIONS

PICK_TIERS = ("iron", "diamond", "netherite")
FOOD_RESERVE = 6


def edible_count(inv):
    return sum(inv.get(k, 0) for k in FOODS)


def iron_needs(inv, armor):
    pick = any(inv.get(t + "_pickaxe", 0) for t in PICK_TIERS)
    has_armor = any(
        isinstance(a, str) and a.endswith(("_helmet", "_chestplate", "_leggings", "_boots"))
        and a.split("_", 1)[0] in PICK_TIERS
        for a in (armor or ())
    )
    return pick, has_armor, (0 if pick else 3) + (0 if has_armor else 4)


def iron_return_ready(inv, armor):
    pick, boots, iron_cost = iron_needs(inv, armor)
    if pick and boots:
        return False
    return inv.get("raw_iron", 0) + inv.get("iron_ingot", 0) >= iron_cost


def base_status(home):
    if not home or not home.get("home_pos"):
        return ["shelter"]
    if not home.get("home_complete"):
        return ["shelter"]
    missing = [s for s in STATIONS if s not in (home.get("stations") or {})]
    return missing


def urgent_supply(player, inv):
    hp = player.get("health", 20)
    food = player.get("food", 20)
    return bool((isinstance(hp, (int, float)) and hp <= 8) or
                (isinstance(food, (int, float)) and food <= 6 and edible_count(inv) == 0))


def guide(player, inv, base_missing, table_nearby=False, previous=None,
          previous_task=None, recent_steps=(), home=None):
    pos = player.get("pos") or []
    y = pos[1] if len(pos) == 3 else None
    surface = player.get("surface_reached")
    terrain = (player.get("terrain") or {}).get("state", "unknown")
    underground = terrain == "underground" or (terrain == "unknown" and surface is False)
    anchor = (player.get("terrain") or {}).get("last_surface_pos")
    pending_return = (terrain == "unknown" and previous == "return_surface"
                      and len(pos) == 3 and isinstance(anchor, list) and len(anchor) == 3
                      and pos[1] < anchor[1] - 1)
    below_surface = underground or pending_return
    armor = player.get("armor") or []
    pick, boots, iron_cost = iron_needs(inv, armor)
    stone_pick = pick or inv.get("stone_pickaxe", 0) > 0
    stone_axe = any(inv.get(t + "_axe", 0) for t in ("stone", *PICK_TIERS))
    wooden = stone_pick or inv.get("wooden_pickaxe", 0) > 0
    table = bool(inv.get("crafting_table", 0) or table_nearby)
    logs = sum(n for k, n in inv.items() if k.endswith(("_log", "_stem")))
    planks = sum(n for k, n in inv.items() if k.endswith("_planks"))
    edible = edible_count(inv)
    food_need = max(0, FOOD_RESERVE - edible)
    wood_need = not (logs >= 6 or planks >= 16)
    raw = inv.get("raw_iron", 0)
    ingots = inv.get("iron_ingot", 0)
    shortages = (["wood:≥6原木或≥16木板"] if wood_need else []) + (
        [f"可直接食用食物×{food_need}"] if food_need else [])

    def stage(name, goal, remaining, hint, nxt, tasks=()):
        tasks = list(tasks)
        if not tasks and remaining:
            tasks = [{"target": str(remaining[0]), "required": 1, "owned": 0, "remaining": 1}]
        old = previous_task or {}
        active = next((t for t in tasks if t["target"] == old.get("target")),
                      tasks[0] if tasks else None)
        result = {"current_stage": name, "current_goal": goal, "remaining": remaining,
                  "priority_hint": hint, "next_stage": nxt}
        if active is not None:
            result["active_task"] = active
        if name in ("return_surface", "escape_terrain") and old.get("target"):
            result["resume_task"] = old["target"]
        return result

    if player.get("dimension") in ("nether", "the_nether", "minecraft:the_nether",
                                    "end", "the_end", "minecraft:the_end"):
        return stage("achievements", "按维度推进可行成就", [],
                     "保命优先，按当前维度资源与成就前置选择低成本路线", None)
    if player.get("in_water") or player.get("submerged") or player.get("water_recovery"):
        return stage("return_surface", "脱水并抵达安全位置", ["dry_land"],
                     "调用 explore_move(up) 脱水登岸", "survival_base")
    if (player.get("mobility") or {}).get("state") == "trapped":
        resume = previous if previous not in (None, "escape_terrain") else (
            "stone_tools" if not stone_pick or not stone_axe else "survival_base")
        return stage("escape_terrain", "脱离局部阻挡并恢复原任务", ["恢复移动"],
                     "优先用 clear_passage / pillar_up / explore_move(up) 主动改地形脱困", resume)

    wood_planks_eq = logs * 4 + planks + (inv.get("stick", 0) // 2)
    wood_reserve_ok = wood_planks_eq >= 32
    milestones = {
        "wood_pick": bool(wooden),
        "stone_pick": bool(stone_pick),
        "wood_reserve_ok": bool(wood_reserve_ok),
        "furnace": bool(inv.get("furnace", 0)),
        "raw_iron": int(raw),
        "iron_ingot": int(ingots),
        "iron_pick": bool(pick),
        "shield": bool(inv.get("shield", 0)),
        "iron_armor": bool(boots),
        "bucket": bool(inv.get("bucket", 0) or inv.get("water_bucket", 0) or inv.get("lava_bucket", 0)),
        "diamond": int(inv.get("diamond", 0)),
        "food_count": int(edible),
        "wool_bed_ready": any(k.endswith("_wool") and v >= 3 for k, v in inv.items()),
    }

    def emit(name, goal, remaining, hint, nxt, tasks=()):
        out = stage(name, goal, remaining, hint, nxt, tasks)
        out["milestones"] = milestones
        return out

    if urgent_supply(player, inv):
        return emit("return_surface", "先恢复生命与饱食", ["food_or_safety"],
                    "紧急生存优先，脱险并补充食物",
                    "stone_tools" if not stone_pick else "mining")
    deep_below_anchor = (
        (isinstance(anchor, list) and len(anchor) == 3 and y is not None and y < anchor[1] - 4)
        or (anchor is None and y is not None and y < 60)
    )
    if below_surface and deep_below_anchor and not wooden and inv.get("stick", 0) < 2 and (logs * 4 + planks) < 2:
        if player.get("day_phase") == "night" and not boots:
            return emit("survival_base", "夜间地下安全等待至天亮再返表砍木", ["wait_for_dawn"],
                        "当前为夜间且无镐无护甲：严禁此时冲出地表送死！先在安全地下矿洞内调用 interact_world(action='wait', seconds=30) 等到天亮，天亮后再 explore_move(direction='up', steps=12) 返表砍≥8原木",
                        "return_surface")
        return emit("return_surface", "地下无镐缺木：持续上行返表砍木", ["surface_logs"],
                    "当前仍在地下且无镐缺木棍：持续调用 explore_move(direction='up', steps=12) 直到真正出地表看到天空，切勿中途水平折返下坡，上地表后再砍≥8原木重做镐子",
                    "iron_development" if ingots >= 3 else "initial_resources")
    if not stone_pick and ingots >= 3:
        return emit("iron_development", "用已有铁锭合成铁镐", ["iron_pickaxe"],
                    "背包已有≥3铁锭，直接 craft_chain(iron_pickaxe) 替换损坏的镐子（若缺木棍先在地表砍木）", "achievements",
                    [{"target": "iron_pickaxe", "resource": "iron_ingot", "required": 3,
                      "owned": min(3, ingots), "remaining": 0}])
    if not wooden or (not table and not stone_pick and base_missing):
        remaining = ([] if table else ["crafting_table"]) + ([] if wooden else ["wooden_pickaxe"])
        wood_hint = "木材已足，直接合成缺少工具" if logs * 4 + planks >= 24 else "地表先砍足≥8块原木（留足地下补镐木料），再合成工作台与木镐"
        return emit("initial_resources", "建立木器采集能力", remaining, wood_hint, "stone_tools")
    if not stone_pick:
        cobble = inv.get("cobblestone", 0) + inv.get("cobbled_deepslate", 0)
        task = {"target": "stone_pickaxe", "resource": "cobblestone_or_cobbled_deepslate",
                "required": 3, "owned": min(3, cobble), "remaining": max(0, 3 - cobble),
                "phase": "craft" if cobble >= 3 else "acquire_material"}
        hint = ("圆石已够，直接合成 stone_pickaxe" if cobble >= 3 else
                f"缺 {3 - cobble} 圆石：采集石头或 mine_down(steps=4,target_y={math.floor(pos[1]) - 6 if len(pos) == 3 else 56})")
        return emit("stone_tools", "制作石镐", ["stone_pickaxe"], hint, "mining", [task])
    if pick and boots:
        return emit("achievements", "推进高分成就（钻石/盾牌/水桶/床）", [],
                    "铁器与护甲已就绪：可按工具和已知矿石选择采集，未知钻石位置时参考 Y=-54 搜矿、合成盾牌/水桶，或用同色3羊毛合成对应颜色床睡觉", None)
    if ((not pick and ingots >= 3) or (not boots and ingots >= 4) or
            (not boots and any(inv.get(t + "_boots", 0) for t in PICK_TIERS)) or
            (raw >= 3)):
        missing = ([] if pick else ["iron_pickaxe"]) + ([] if boots else ["装备iron_boots"])
        required = 3 if not pick else iron_cost
        return emit("iron_development", "烧炼粗铁并升级铁器", missing,
                    "用熔炉烧炼粗铁并合成铁镐/护甲", "achievements",
                    [{"target": missing[0], "resource": "iron_ingot", "required": required,
                      "owned": min(required, ingots), "remaining": max(0, required - ingots)}])
    mining_goal = ("寻找并采集铁矿与煤炭（无已知矿时参考 Y=16）" if (below_surface or wood_reserve_ok)
                   else "先补砍至 8 块原木（32 木板当量）作地下备料，再寻找铁矿与煤炭（无已知矿时参考 Y=16）")
    mining_hint = ("避开水域在陆地高处沿安全阶梯寻找铁矿和煤；已有矿石可先复核采集，无已知矿时参考 Y=16（无需等待建房或攒6份食物）"
                   if (below_surface or wood_reserve_ok) else
                   "当前地表原木储备不足（需留足≥8原木或≥32木板防地下断镐与缺盾牌料），先 gather_block 砍木，再按已知矿石或参考 Y=16 搜矿")
    return emit("mining", mining_goal, [f"铁料缺口×{max(0, iron_cost - ingots - raw)}"],
                mining_hint, "iron_development",
                [{"target": "iron_material", "resource": "iron_ingot", "required": iron_cost,
                  "owned": min(iron_cost, ingots + raw), "remaining": max(0, iron_cost - ingots - raw)}])


def advancement_bonus(stage, aid):
    if stage == "initial_resources" and aid in ("minecraft:story/mine_stone",):
        return 10
    if stage == "stone_tools" and aid in ("minecraft:story/mine_stone", "minecraft:story/upgrade_tools"):
        return 12
    if stage == "survival_base" and aid in ("minecraft:adventure/sleep_in_bed", "minecraft:story/smelt_iron"):
        return 8
    if stage in ("iron_development", "mining") and aid in (
            "minecraft:story/smelt_iron", "minecraft:story/iron_tools",
            "minecraft:story/obtain_armor", "minecraft:story/deflect_arrow"):
        return 10
    return 0
