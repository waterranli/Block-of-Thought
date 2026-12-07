"""Unified conservative Minecraft block physical property model.

Separates three orthogonal properties shared across navigation, spatial view,
and resource collection without requiring changes to the competition API:
  - is_passable: player body can occupy the block cell (no full collision box)
  - is_supportive: block can reliably support a standing player
  - is_removable: block can be cleared at low/reasonable cost
"""
from __future__ import annotations

_FLUIDS = frozenset({
    "water", "flowing_water", "bubble_column", "lava", "flowing_lava",
})

_HAZARDS = frozenset({
    "lava", "flowing_lava", "fire", "soul_fire", "campfire", "soul_campfire",
    "magma_block", "cactus", "sweet_berry_bush", "wither_rose",
    "powder_snow", "cobweb", "pointed_dripstone",
})

_PASSABLE_EXACT = frozenset({
    "air", "cave_air", "void_air",
    "short_grass", "tall_grass", "grass", "fern", "large_fern", "dead_bush",
    "snow", "vine", "leaf_litter", "wildflowers", "sugar_cane",
    "seagrass", "tall_seagrass", "pink_petals",
    "torch", "wall_torch", "soul_torch", "soul_wall_torch",
    "redstone_torch", "redstone_wall_torch",
    "dandelion", "poppy", "blue_orchid", "allium", "azure_bluet",
    "red_tulip", "orange_tulip", "white_tulip", "pink_tulip",
    "oxeye_daisy", "cornflower", "lily_of_the_valley",
    "sunflower", "lilac", "rose_bush", "peony",
    "brown_mushroom", "red_mushroom", "crimson_fungus", "warped_fungus",
    "nether_sprouts", "crimson_roots", "warped_roots", "hanging_roots",
    "glow_lichen", "rail", "powered_rail", "detector_rail", "activator_rail",
    "tripwire", "string", "lever",
    "wheat", "carrots", "potatoes", "beetroots",
    "torchflower_crop", "pitcher_crop", "nether_wart",
})

_PASSABLE_SUFFIXES = (
    "_sapling", "_carpet", "_button", "_pressure_plate",
    "_sign", "_hanging_sign", "_banner", "_tulip",
    "_coral", "_coral_fan",
)

# Share exact collision facts with dry navigation and collection; aquatic
# vegetation is passable but still not a verified dry stand.
DRY_PASSABLE_EXACT = _PASSABLE_EXACT - {"seagrass", "tall_seagrass"}

_NON_FULL_SUPPORT_EXACT = frozenset({
    "iron_bars", "chain", "ladder", "scaffolding", "bamboo",
    "lily_pad", "big_dripleaf", "small_dripleaf",
    "end_rod", "lightning_rod", "lantern", "soul_lantern",
    "bell", "brewing_stand", "flower_pot", "turtle_egg",
    "sniffer_egg", "sea_pickle", "candle", "cake",
})

_NON_FULL_SUPPORT_SUFFIXES = (
    "_fence", "_fence_gate", "_wall", "_pane", "_bars",
    "_door", "_trapdoor", "_bed",
)

_SUPPORTIVE_EXACT = frozenset({
    # Natural terrain & soils
    "stone", "cobblestone", "mossy_cobblestone", "deepslate", "cobbled_deepslate",
    "dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "mycelium",
    "farmland", "dirt_path", "mud", "packed_mud", "clay",
    "sand", "red_sand", "gravel", "sandstone", "red_sandstone",
    "andesite", "diorite", "granite", "tuff", "calcite", "dripstone_block",
    "moss_block", "netherrack", "soul_sand", "soul_soil",
    "basalt", "smooth_basalt", "polished_basalt", "blackstone", "end_stone",
    "obsidian", "crying_obsidian", "bedrock",
    "ice", "packed_ice", "blue_ice", "snow_block",
    "prismarine", "dark_prismarine", "sponge", "wet_sponge",
    # Common crafted/building/workstation blocks
    "stone_bricks", "mud_bricks", "bricks", "nether_bricks", "red_nether_bricks",
    "terracotta", "glass", "tinted_glass", "quartz_block", "smooth_quartz",
    "purpur_block", "amethyst_block", "budding_amethyst",
    "hay_block", "melon", "pumpkin", "carved_pumpkin", "jack_o_lantern",
    "bone_block", "glowstone", "sea_lantern", "shroomlight",
    "slime_block", "honey_block", "bookshelf",
    "crafting_table", "furnace", "blast_furnace", "smoker", "barrel",
    "stonecutter", "smithing_table", "fletching_table", "cartography_table",
    "loom", "note_block", "jukebox", "tnt",
    "copper_block", "iron_block", "gold_block", "diamond_block",
    "emerald_block", "lapis_block", "redstone_block", "coal_block",
    "netherite_block", "raw_iron_block", "raw_gold_block", "raw_copper_block",
})

_SUPPORTIVE_SUFFIXES = (
    "_log", "_wood", "_planks", "_stem", "_hyphae", "_leaves",
    "_ore", "_bricks", "_brick", "_terracotta", "_concrete",
    "_concrete_powder", "_wool", "_glass", "_sandstone",
    "_blackstone", "_deepslate", "_andesite", "_diorite", "_granite",
    "_prismarine", "_quartz", "_copper", "_stone", "_stairs", "_slab", "_block",
)

_UNREMOVABLE = frozenset({
    "bedrock", "obsidian", "crying_obsidian", "end_portal_frame",
    "reinforced_deepslate", "spawner", "barrier", "command_block",
    "chain_command_block", "repeating_command_block", "structure_block",
})

_CHEAP_REMOVABLE_EXACT = frozenset({
    "dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol",
    "sand", "red_sand", "gravel", "clay", "mud", "moss_block",
    "snow_block", "cobblestone", "stone", "deepslate", "cobbled_deepslate",
    "andesite", "diorite", "granite", "tuff", "netherrack",
})

_CHEAP_REMOVABLE_SUFFIXES = (
    "_leaves", "_log", "_planks", "_wood", "_stem", "_hyphae",
)


def normalize_block_name(block) -> str | None:
    raw = block.get("name") if isinstance(block, dict) else block
    if not isinstance(raw, str):
        return None
    name = raw.strip().removeprefix("minecraft:")
    if not name or name == "unknown":
        return None
    return name


def is_fluid(block) -> bool:
    name = normalize_block_name(block)
    return bool(name and name in _FLUIDS)


def is_hazard(block) -> bool:
    name = normalize_block_name(block)
    return bool(name and name in _HAZARDS)


def is_canopy(block) -> bool:
    name = normalize_block_name(block)
    return bool(name and (name.endswith("_leaves") or name in {"mangrove_roots"}))


def is_passable(block) -> bool:
    name = normalize_block_name(block)
    if not name:
        return False
    return name in _PASSABLE_EXACT or name.endswith(_PASSABLE_SUFFIXES)


def is_supportive(block, *, allow_canopy: bool = True) -> bool:
    name = normalize_block_name(block)
    if not name:
        return False
    if is_passable(name) or is_fluid(name) or is_hazard(name):
        return False
    if name in _NON_FULL_SUPPORT_EXACT or name.endswith(_NON_FULL_SUPPORT_SUFFIXES):
        return False
    if is_canopy(name):
        return allow_canopy
    if name in _SUPPORTIVE_EXACT or name.endswith(_SUPPORTIVE_SUFFIXES):
        return True
    return False


def is_removable(block, block_info: dict | None = None) -> bool:
    info = block if isinstance(block, dict) else block_info
    name = normalize_block_name(block)
    if not name or is_passable(name) or is_fluid(name) or name in _UNREMOVABLE:
        return False
    if isinstance(info, dict):
        if info.get("diggable") is False or info.get("harvest_tool_ok") is False:
            return False
    return (
        is_canopy(name)
        or name in _CHEAP_REMOVABLE_EXACT
        or name.endswith(_CHEAP_REMOVABLE_SUFFIXES)
    )
