"""Scored Minecraft advancement compass based on the event RULES.md table."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

RULES_PATH = Path(__file__).resolve().parents[2] / "api" / "docs" / "RULES.md"
_ROW = re.compile(
    r"^\|\s*\x60(minecraft:[\w/]+)\x60\s*\|\s*([^|]+?)\s*\|\s*([1-5])\s*\|\s*(\d+|—|-)\s*\|\s*([^|]+?)\s*\|"
)


@lru_cache(maxsize=1)
def scored_advancements() -> dict[str, dict]:
    """Read all scored rows; conditional island-dependent rows are marked."""
    try:
        content = RULES_PATH.read_text(encoding="utf-8")
    except OSError:
        return {}
    result = {}
    for line in content.splitlines():
        match = _ROW.match(line)
        if not match or not match.group(4).isdigit():
            continue
        aid, title, difficulty, points, condition = match.groups()
        result[aid] = {
            "title": title.strip(), "difficulty": int(difficulty),
            "points": int(points), "condition": condition.strip(),
            "conditional": "岛上有" in condition,
        }
    return result


# Explicit, conservative dependencies for the early story and Nether progression.
PREREQUISITES = {
    "minecraft:story/upgrade_tools": ("minecraft:story/mine_stone",),
    "minecraft:story/smelt_iron": ("minecraft:story/upgrade_tools",),
    "minecraft:story/iron_tools": ("minecraft:story/smelt_iron",),
    "minecraft:story/obtain_armor": ("minecraft:story/smelt_iron",),
    "minecraft:story/deflect_arrow": ("minecraft:story/smelt_iron",),
    "minecraft:story/lava_bucket": ("minecraft:story/smelt_iron",),
    "minecraft:story/mine_diamond": ("minecraft:story/iron_tools",),
    "minecraft:story/form_obsidian": ("minecraft:story/lava_bucket",),
    "minecraft:story/enter_the_nether": ("minecraft:story/form_obsidian",),
    "minecraft:story/enchant_item": ("minecraft:story/mine_diamond",),
    "minecraft:story/shiny_gear": ("minecraft:story/mine_diamond",),
}
for _nether in ("distract_piglin", "obtain_crying_obsidian", "ride_strider",
                "charge_respawn_anchor", "obtain_ancient_debris"):
    PREREQUISITES["minecraft:nether/" + _nether] = ("minecraft:story/enter_the_nether",)

# (Chinese action hint, required inventory thresholds, estimated effort).
# These thresholds are only priority signals, not full recipe requirements.
STORY = {
    "minecraft:story/mine_stone": ("先收集原木制作木镐，再挖石头", {}, 2.2),
    "minecraft:story/upgrade_tools": ("用圆石和木棍制作石镐", {"cobblestone": 3, "stick": 2}, 1.4),
    "minecraft:story/smelt_iron": ("用熔炉和燃料烧炼粗铁获得铁锭", {"raw_iron": 1, "furnace": 1}, 1.6),
    "minecraft:story/iron_tools": ("用3个铁锭和2根木棍合成铁镐", {"iron_ingot": 3, "stick": 2}, 1.6),
    "minecraft:story/obtain_armor": ("用铁锭合成并装备护甲", {"iron_ingot": 4}, 1.7),
    "minecraft:story/deflect_arrow": ("用木板与铁锭制作盾牌，用盾牌挡箭", {"iron_ingot": 1}, 2.5),
    "minecraft:story/lava_bucket": ("用3个铁锭制作桶并装岩浆", {"iron_ingot": 3}, 2.3),
    "minecraft:story/mine_diamond": ("用铁镐寻找并挖掘钻石矿", {"iron_pickaxe": 1}, 4.1),
    "minecraft:story/form_obsidian": ("用水接触岩浆源形成黑曜石", {"bucket": 1}, 3.8),
    "minecraft:story/enter_the_nether": ("用黑曜石搭建传送门并点燃", {"obsidian": 10}, 5.5),
    "minecraft:story/enchant_item": ("积累钻石、黑曜石、书与青金石进行附魔", {"diamond": 2}, 6.0),
    "minecraft:story/shiny_gear": ("制作并穿戴钻石护甲", {"diamond": 4}, 7.0),
    # Final three Story entries are conditional on the contest island layout.
    "minecraft:story/cure_zombie_villager": ("准备虚弱药水和金苹果治愈僵尸村民", {"golden_apple": 1}, 8.0),
    "minecraft:story/follow_ender_eye": ("找到末影之眼并定位要塞", {"ender_eye": 1}, 9.0),
    "minecraft:story/enter_the_end": ("收集末影之眼，激活末地传送门", {"ender_eye": 12}, 10.0),
}
EXTRAS = {
    "minecraft:adventure/kill_a_mob": ("持武器安全击杀敌对生物", {"_weapon": 1}, 2.9),
    "minecraft:adventure/shoot_arrow": ("获取弓箭并射出一箭", {"bow": 1, "arrow": 1}, 3.0),
    "minecraft:adventure/sleep_in_bed": ("用羊毛和木板做床，入夜后睡觉", {"white_wool": 3}, 1.8),
    "minecraft:husbandry/plant_seed": ("获得种子，在耕地上播种", {"wheat_seeds": 1}, 2.2),
    "minecraft:husbandry/breed_an_animal": ("喂养两只相同种类的成年动物", {"wheat": 2}, 4.5),
    "minecraft:husbandry/fishy_business": ("制作钓竿并钓鱼", {"fishing_rod": 1}, 3.7),
    "minecraft:husbandry/tame_an_animal": ("用骨头等物品驯服动物", {}, 3.7),
    "minecraft:adventure/use_lodestone": ("用8雕纹石砖和1铁锭合成磁石，持指南针右键绑定", {"iron_ingot": 1}, 2.1),
    "minecraft:adventure/crafters_crafting_crafters": ("用铁锭、红石、投掷器与工作台制作合成器并再合成一个合成器", {"iron_ingot": 5, "redstone": 2}, 2.2),
    "minecraft:adventure/ol_betsy": ("用铁锭、木棍与线合成弩并装填发射", {"iron_ingot": 1, "string": 2}, 2.4),
    "minecraft:husbandry/tactical_fishing": ("用水桶直接装起一条活鱼", {"water_bucket": 1}, 2.3),
    "minecraft:husbandry/make_a_sign_glow": ("在地下暗水池击杀发光鱿鱼得荧光墨囊，右键涂亮告示牌", {"glow_ink_sac": 1}, 2.6),
    "minecraft:adventure/summon_iron_golem": ("用4个铁块和1个雕刻南瓜召唤铁傀儡", {"iron_ingot": 36}, 3.2),
    "minecraft:adventure/read_power_of_chiseled_bookshelf": ("用红石比较器读取雕纹书架信号", {"redstone": 3}, 2.8),
    "minecraft:nether/distract_piglin": ("在下界用金锭吸引猪灵", {"gold_ingot": 1}, 2.2),
    "minecraft:nether/obtain_crying_obsidian": ("下界交易或遗迹寻找哭泣的黑曜石", {}, 4.5),
    "minecraft:nether/ride_strider": ("下界骑乘炽足兽", {"saddle": 1}, 5.0),
    "minecraft:nether/charge_respawn_anchor": ("用荧石给重生锚充能", {"glowstone": 1}, 5.0),
    "minecraft:nether/obtain_ancient_debris": ("安全下矿寻找远古残骸", {}, 7.0),
    "minecraft:nether/uneasy_alliance": ("将恶魂带到主世界再击杀，需精确定位与战斗", {}, 10.0),
}


def _count(inv: dict, name: str) -> int:
    if name == "_weapon":
        return sum(int(v or 0) for k, v in inv.items()
                   if k.endswith(("_sword", "_axe", "_bow", "_crossbow")))
    if name == "cobblestone":
        return sum(int(inv.get(x, 0) or 0) for x in ("cobblestone", "cobbled_deepslate"))
    if name == "white_wool":
        return sum(int(v or 0) for k, v in inv.items() if k.endswith("_wool"))
    return int(inv.get(name, 0) or 0)


def score_completed(completed_ids: set[str]) -> int:
    table = scored_advancements()
    return sum(table[aid]["points"] for aid in set(completed_ids) if aid in table)


def parse_completed(response: dict | None) -> set[str]:
    """Support the actual /advancements response envelope and direct result."""
    if not isinstance(response, dict):
        return set()
    result = response.get("result", response)
    if not isinstance(result, dict):
        return set()
    entries = result.get("advancements") or []
    if isinstance(entries, dict):
        entries = [{"id": k, **(v if isinstance(v, dict) else {})}
                   for k, v in entries.items()]
    return {
        e["id"] for e in entries if isinstance(e, dict) and isinstance(e.get("id"), str)
        and (e.get("status") == "completed" or e.get("completed") is True)
    }


def recommend_next(completed_ids: set[str], inventory: dict, dimension: str,
                   top_k: int = 4, *, stage: str | None = None) -> list[dict]:
    """Prioritize scored, presently achievable advances as the inventory changes."""
    from .survival_guide import advancement_bonus
    completed = set(completed_ids or [])
    inv = inventory if isinstance(inventory, dict) else {}
    iron_ready = ("minecraft:story/smelt_iron" not in completed and
                  _count(inv, "raw_iron") >= 1 and
                  (_count(inv, "furnace") >= 1 or _count(inv, "cobblestone") >= 8) and
                  any(_count(inv, k) > 0 for k in ("coal", "charcoal", "coal_block",
                      "stick", "lava_bucket") ) or False)
    if not iron_ready and _count(inv, "raw_iron") >= 1:
        iron_ready = ("minecraft:story/smelt_iron" not in completed and
                      (_count(inv, "furnace") >= 1 or _count(inv, "cobblestone") >= 8) and
                      any(v > 0 for k, v in inv.items() if
                          k.endswith(("_planks", "_log", "_stem")) and type(v) is int))
    table = scored_advancements()
    ranked = []
    for aid, (hint, requires, effort) in {**STORY, **EXTRAS}.items():
        rule = table.get(aid)
        if not rule or aid in completed or rule["conditional"]:
            continue
        if aid.startswith("minecraft:nether/") and dimension not in {"the_nether", "nether"}:
            effort += 8.0
        prereqs = PREREQUISITES.get(aid, ())
        blocked = sum(x not in completed for x in prereqs)
        shortages = {name: n - _count(inv, name) for name, n in requires.items()
                     if _count(inv, name) < n}
        if iron_ready and aid == "minecraft:story/smelt_iron":
            shortages.pop("furnace", None)
        shortage_cost = sum(min(4, n) for n in shortages.values()) * 0.7
        priority = 10.0 / (1 + effort * 0.35 + blocked * 2 + shortage_cost) + rule["points"] / 75.0
        if iron_ready and aid == "minecraft:story/smelt_iron":
            priority += 5.0  # An immediately actionable opportunity, not a fixed route.
        if (_count(inv, "iron_ingot") >= 3 and _count(inv, "iron_pickaxe") == 0
                and aid == "minecraft:story/iron_tools"):
            priority += 15.0
            hint = "立即就地craft_chain(item=iron_pickaxe,count=1)，避免带铁锭继续冒险；" + hint
        if (_count(inv, "iron_ingot") >= 4 and _count(inv, "iron_boots") == 0
                and aid == "minecraft:story/obtain_armor"):
            priority += 14.0
            hint = "立即就地craft_chain(item=iron_boots,count=1)并穿戴；" + hint
        if shortages:
            hint += "；缺少" + "、".join(f"{name}×{n}" for name, n in shortages.items())
        elif requires:
            hint += "；已有关键材料"
        if blocked:
            hint += "；先完成前置：" + "、".join(
                x.split("/")[-1] for x in prereqs if x not in completed
            )
        priority += advancement_bonus(stage, aid)
        ranked.append((-priority, effort, aid, {"id": aid, "points": rule["points"], "hint": hint}))
    ranked.sort(key=lambda row: row[:3])
    return [row[3] for row in ranked[:max(0, min(5, top_k))]]
