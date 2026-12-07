"""V6.0 regression tests: /get_section RLE prefetch, local 3D A* pathfinder, and 9B next-action hint."""
from __future__ import annotations

import json
import unittest

from agent_v4.local_pathfinder import find_highest_walkable, find_local_path
from agent_v4.obs_builder import build_compact_state
from agent_v4.voxel_cache import decode_section_rle, voxels_for


class V6SectionAndPathfinderTests(unittest.TestCase):
    def test_decode_section_rle_yzx_and_occluded(self):
        # 16x16x16 section at origin [0, 64, 0]:
        # dy=0 (256 blocks) = stone, dy=1 (256 blocks) = occluded, rest (3584) = air
        res = {
            "origin": [0, 64, 0],
            "order": "yzx",
            "encoding": "rle",
            "palette": ["stone", "occluded", "air"],
            "data": [[0, 256], [1, 256], [2, 3584]],
        }
        decoded = decode_section_rle(res)
        self.assertEqual(len(decoded), 4096)
        self.assertEqual(decoded[(5, 64, 7)], "stone")
        self.assertEqual(decoded[(3, 65, 9)], "occluded")
        self.assertEqual(decoded[(0, 66, 0)], "air")

    def test_prefetch_sections_populates_cache_and_falls_back_on_404(self):
        class _SecMC:
            def __init__(self):
                self.calls = []
            def call(self, path, payload=None, method="POST"):
                self.calls.append((path, payload))
                return {
                    "ok": True,
                    "result": {
                        "origin": [0, 64, 0], "order": "yzx", "encoding": "rle",
                        "palette": ["stone", "air"],
                        "data": [[0, 256], [1, 3840]],
                    },
                }
        mc = _SecMC()
        vc = voxels_for(mc)
        n = vc.prefetch_sections([8.5, 72.0, 8.5], radius_blocks=4)
        self.assertEqual(n, 1)
        self.assertEqual(vc.get((8, 64, 8)), "stone")
        self.assertEqual(vc.get((8, 65, 8)), "air")
        # Second call within TTL hits cache (0 new calls)
        self.assertEqual(vc.prefetch_sections([8.5, 72.0, 8.5], radius_blocks=4), 0)
        self.assertEqual(len(mc.calls), 1)

        # Legacy server returning not_found disables /get_section cleanly
        class _OldMC:
            def call(self, path, payload=None, method="POST"):
                return {"ok": False, "error": {"code": "not_found"}}
        old = _OldMC()
        self.assertEqual(voxels_for(old).prefetch_sections([8, 65, 8]), 0)
        self.assertTrue(getattr(old, "_get_section_unsupported", False))

    def test_local_pathfinder_finds_dry_staircase_and_avoids_water(self):
        blocks = {}
        # Flat stone floor y=63, air y=64..69
        for x in range(0, 10):
            for z in range(0, 5):
                blocks[(x, 63, z)] = "stone"
                for y in range(64, 71):
                    blocks[(x, y, z)] = "air"
        # Water hazard blocking direct path at (2, 63, 2)
        blocks[(2, 63, 2)] = "water"
        # Dry 3-step staircase along x=4..6, z=2 rising y=64 -> 67
        for step in range(1, 4):
            blocks[(3 + step, 63 + step, 2)] = "stone"
        class _V:
            def get(self, pos, **k):
                return blocks.get(pos)
        path = find_local_path(_V(), [0.5, 64.0, 2.5], [6.5, 67.0, 2.5], reach_dist=1.5)
        self.assertIsNotNone(path)
        self.assertNotIn((2, 64, 2), path)  # avoided water
        hi = find_highest_walkable(_V(), [0.5, 64.0, 2.5], min_gain=2)
        self.assertIsNotNone(hi)
        self.assertGreaterEqual(hi[1], 67)

    def test_local_pathfinder_rejects_unreachable_cliff_tree(self):
        blocks = {}
        for x in range(0, 8):
            for z in range(0, 8):
                blocks[(x, 63, z)] = "grass_block"
                for y in range(64, 72):
                    blocks[(x, y, z)] = "air"
        # Vertical 4-block cliff wall at x=4..6 with a tree on top at (5, 68, 4)
        for y in range(64, 68):
            blocks[(5, y, 4)] = "stone"
        blocks[(5, 68, 4)] = "acacia_log"
        class _V:
            def get(self, pos, **k):
                return blocks.get(pos)
        path = find_local_path(_V(), [1.5, 64.0, 4.5], [5.5, 68.0, 4.5], reach_dist=2.0)
        self.assertIsNone(path)

    def test_v6_progression_guide_next_hint_for_small_models_under_3500_chars(self):
        class _MC:
            pass
        mc = _MC()
        raw = {
            "player": {"pos": [10.5, 70.0, 10.5], "health": 20, "food": 20, "dimension": "overworld", "time_of_day": 1000},
            "inventory": {"acacia_log": 8, "beef": 4},
            "nearby": {"blocks": {"acacia_log": [[12, 70, 10]]}},
        }
        cs = build_compact_state(mc, raw, [], {}, [], None, 10, v5_mode=True)
        self.assertLessEqual(len(json.dumps(cs, ensure_ascii=False)), 3500)
        self.assertEqual(cs["progression_guide"].get("next"), "craft_chain(wooden_pickaxe)")


    def test_prefetch_sections_survives_512_cap_block_cache(self):
        from shared.core import Minecraft
        from agent_v4.voxel_cache import LocalVoxelCache
        mc = Minecraft("http://127.0.0.1:19999", token="t")
        sec = {
            "origin": [224, 64, -96],
            "encoding": "rle",
            "palette": ["stone", "air"],
            "data": [[0, 2048], [1, 2048]],
        }
        mc.call = lambda path, body=None, **kw: {"ok": True, "result": sec} if path == "/get_section" else {"ok": False}
        vc = LocalVoxelCache(mc)
        n = vc.prefetch_sections((236, 72, -87), radius_blocks=5)
        self.assertGreaterEqual(n, 1)
        # Must still retain player-adjacent blocks despite Minecraft._block_cache 512 cap
        self.assertEqual(vc.get((236, 71, -87)), "stone")
        self.assertEqual(vc.get((236, 72, -87)), "air")
        self.assertLess(len(mc._block_cache), 512)
        # Invalidation must clear modified cell from section map too
        mc.invalidate_block_cache((236, 71, -87))
        self.assertIsNone(vc.get((236, 71, -87)))

    def test_v61_wood_reserve_32_and_shield_chestplate_next_hints(self):
        from agent_v4.survival_guide import guide
        from agent_v4.obs_builder import build_compact_state

        # 4 logs (16 planks) is no longer enough for underground wood_reserve_ok; 8 logs (32 planks) is.
        g4 = guide({"pos": [0, 70, 0], "dimension": "overworld"}, {"stone_pickaxe": 1, "oak_log": 4}, [], True, None, None, [])
        g8 = guide({"pos": [0, 70, 0], "dimension": "overworld"}, {"stone_pickaxe": 1, "oak_log": 8}, [], True, None, None, [])
        self.assertFalse(g4["milestones"]["wood_reserve_ok"])
        self.assertTrue(g8["milestones"]["wood_reserve_ok"])

        class DummyMC:
            def cached_block_name(self, pos): return None
            def remember_block_name(self, pos, name): pass

        base_raw = {
            "player": {"pos": [10, 16, 10], "health": 20, "food": 20, "dimension": "overworld", "on_ground": True, "time_of_day": 1000},
            "inventory": [
                {"name": "iron_pickaxe", "count": 1},
                {"name": "iron_ingot", "count": 2},
                {"name": "oak_log", "count": 2},
            ],
            "nearby": {"blocks": {}, "entities": []},
            "advancements": {"completed": ["minecraft:story/iron_tools"]},
        }
        cs1 = build_compact_state(DummyMC(), base_raw, [], {}, [], None, step_idx=10, v5_mode=True)
        self.assertEqual((cs1.get("progression_guide") or {}).get("next"), "craft_chain(shield)")

        base_raw["inventory"] = [
            {"name": "iron_pickaxe", "count": 1},
            {"name": "shield", "count": 1},
            {"name": "iron_ingot", "count": 8},
            {"name": "oak_log", "count": 2},
        ]
        cs2 = build_compact_state(DummyMC(), base_raw, [], {}, [], None, step_idx=11, v5_mode=True)
        self.assertEqual((cs2.get("progression_guide") or {}).get("next"), "craft_chain(iron_chestplate)")

    def test_v61_dig_already_air_detail(self):
        from agent_v4.world_interact import interact_world

        class AirMC:
            def call(self, path, body=None, method="POST"):
                if path == "/status":
                    return {"ok": True, "result": {"pos": [0, 64, 0], "health": 20, "food": 20, "alive": True, "ready": True}}
                if path == "/get_block":
                    return {"ok": True, "result": {"name": "air"}}
                return {"ok": True, "result": {}}

        obs = {"player": {"pos": [0, 64, 0], "health": 20, "food": 20}, "inventory": {}}
        res = interact_world(AirMC(), obs, {"action": "dig", "pos": [1, 64, 0]})
        self.assertFalse(res["ok"])
        self.assertEqual((res.get("progress") or {}).get("detail"), "already_air")

    def test_v611_full_p0_to_p4_progression_chain_and_budget(self):
        import json
        from agent_v4.obs_builder import build_compact_state

        class DummyMC:
            def cached_block_name(self, pos): return None
            def remember_block_name(self, pos, name): pass

        def next_for(inv_items, *, hp=20, pos=(10, 16, 10), dim="overworld", completed=()):
            raw = {
                "player": {"pos": list(pos), "health": hp, "food": 20, "dimension": dim, "on_ground": True, "time_of_day": 1000},
                "inventory": [{"name": k, "count": v} for k, v in inv_items.items()],
                "nearby": {"blocks": {}, "entities": []},
                "advancements": {"completed": list(completed)},
            }
            cs = build_compact_state(DummyMC(), raw, [], {}, [], None, step_idx=20, v5_mode=True)
            self.assertLessEqual(len(json.dumps(cs, ensure_ascii=False)), 3500)
            return (cs.get("progression_guide") or {}).get("next"), (cs.get("progression_guide") or {}).get("milestones")

        # P0: low HP with food -> consume_food; without food underground -> setup_shelter
        nxt, _ = next_for({"iron_pickaxe": 1, "cooked_beef": 3}, hp=6)
        self.assertEqual(nxt, "consume_food")
        nxt, _ = next_for({"iron_pickaxe": 1}, hp=6, pos=(10, 16, 10))
        self.assertEqual(nxt, "setup_shelter")

        # P2: bucket after shield + iron_armor
        nxt, ms = next_for({"iron_pickaxe": 1, "shield": 1, "iron_chestplate": 1, "iron_ingot": 3})
        self.assertEqual(nxt, "craft_chain(bucket)")
        self.assertTrue(ms["shield"])
        self.assertFalse(ms["bucket"])

        # P3: mine_down to Y=-58 -> diamond_ore -> diamond_boots -> diamond_pickaxe -> obsidian -> enchanting_table -> flint_and_steel
        base = {"iron_pickaxe": 1, "shield": 1, "iron_chestplate": 1, "water_bucket": 1}
        nxt, ms = next_for(base, pos=(10, 16, 10))
        self.assertEqual(nxt, "mine_down(target_y=-58,steps=10)")
        self.assertTrue(ms["bucket"])
        nxt, _ = next_for(base, pos=(10, -58, 10))
        self.assertEqual(nxt, "gather_block(diamond_ore,count=4)")
        nxt, ms = next_for({**base, "diamond": 3}, pos=(10, -58, 10))
        self.assertEqual(nxt, "craft_chain(diamond_pickaxe)")
        self.assertEqual(ms["diamond"], 3)
        nxt, ms = next_for({**base, "diamond": 4, "diamond_pickaxe": 1}, pos=(10, -58, 10))
        self.assertEqual(nxt, "craft_chain(diamond_boots)")
        self.assertEqual(ms["diamond"], 4)
        nxt, _ = next_for({**base, "diamond_pickaxe": 1, "diamond_boots": 1}, completed=("minecraft:story/shiny_gear",))
        self.assertEqual(nxt, "gather_block(obsidian,count=10)")
        nxt, _ = next_for({**base, "diamond_pickaxe": 1, "obsidian": 14, "diamond": 2, "book": 1}, completed=("minecraft:story/shiny_gear",))
        self.assertEqual(nxt, "craft_chain(enchanting_table)")
        nxt, _ = next_for({**base, "diamond_pickaxe": 1, "obsidian": 14}, completed=("minecraft:story/shiny_gear", "minecraft:story/enchant_item"))
        self.assertEqual(nxt, "craft_chain(flint_and_steel)")

        # P4: Nether ancient_debris
        nxt, _ = next_for({**base, "diamond_pickaxe": 1}, pos=(0, 64, 0), dim="the_nether")
        self.assertEqual(nxt, "mine_down(target_y=15,steps=10)")
        nxt, _ = next_for({**base, "diamond_pickaxe": 1}, pos=(0, 15, 0), dim="the_nether")
        self.assertEqual(nxt, "gather_block(ancient_debris,count=1)")

    def test_v611_rules_md_high_roi_advancements_recommended(self):
        from agent_v4.advancement_guide import EXTRAS, scored_advancements, recommend_next
        scored = scored_advancements()
        for aid, pts in (
            ("minecraft:adventure/use_lodestone", 15),
            ("minecraft:adventure/crafters_crafting_crafters", 15),
            ("minecraft:husbandry/make_a_sign_glow", 30),
            ("minecraft:adventure/summon_iron_golem", 30),
        ):
            self.assertIn(aid, EXTRAS)
            self.assertEqual(scored[aid]["points"], pts)
        recs = recommend_next(
            {"minecraft:story/mine_stone", "minecraft:story/upgrade_tools", "minecraft:story/smelt_iron", "minecraft:story/iron_tools"},
            {"iron_ingot": 5, "redstone": 2, "glow_ink_sac": 1},
            "overworld",
            stage="achievements",
            top_k=8,
        )
        rec_ids = {r["id"] for r in recs}
        self.assertTrue(rec_ids & {"minecraft:adventure/use_lodestone", "minecraft:adventure/crafters_crafting_crafters", "minecraft:husbandry/make_a_sign_glow"})

    def test_v612_dynamic_wood_hunting_window_cooking_and_fuel_guard(self):
        from agent_v4.obs_builder import build_compact_state

        class DummyMC:
            def cached_block_name(self, pos): return None
            def remember_block_name(self, pos, name): pass

        def next_for(inv_items, *, pos=(10, 70, 10), tod=1000, step=20, blocks=None, entities=None):
            raw = {
                "player": {"pos": list(pos), "health": 20, "food": 20, "dimension": "overworld", "on_ground": True, "time_of_day": tod},
                "inventory": [{"name": k, "count": v} for k, v in inv_items.items()],
                "nearby": {"blocks": blocks or {}, "entities": entities or []},
                "advancements": {"completed": []},
            }
            cs = build_compact_state(DummyMC(), raw, [], {}, [], None, step_idx=step, v5_mode=True)
            return (cs.get("progression_guide") or {}).get("next")

        # 1. Dynamic wood reserve: 8 logs with nearby oak_log -> keep gathering up to 16 logs
        self.assertEqual(
            next_for({"stone_pickaxe": 1, "oak_log": 8}, blocks={"oak_log": [[14, 70, 10]]}),
            "gather_block(any_log,count=8)",
        )
        # 8 logs with NO nearby logs + daytime + food<3 + nearby cow -> hunt cow
        self.assertEqual(
            next_for({"stone_pickaxe": 1, "oak_log": 8}, entities=[{"name": "cow", "pos": [15, 70, 10]}]),
            "combat_engage(attack,cow)",
        )
        # 16 logs even with nearby oak_log + daytime + food<3 + no animals + step<=45 -> explore surface
        self.assertEqual(
            next_for({"stone_pickaxe": 1, "oak_log": 16}, blocks={"oak_log": [[14, 70, 10]]}, step=25),
            "explore_move(distance=16)",
        )
        # Step > 45 (window expired) OR nighttime OR >=3 raw meat -> mine_down(Y=16)
        self.assertEqual(
            next_for({"stone_pickaxe": 1, "oak_log": 16}, step=46),
            "mine_down(target_y=16,steps=10)",
        )
        self.assertEqual(
            next_for({"stone_pickaxe": 1, "oak_log": 16}, tod=15000, step=25),
            "mine_down(target_y=16,steps=10)",
        )
        self.assertEqual(
            next_for({"stone_pickaxe": 1, "oak_log": 16, "beef": 3}, step=25),
            "mine_down(target_y=16,steps=10)",
        )
        # 2. Fuel guard: raw_iron>=3 with 0 fuel -> gather coal_ore, NOT smelt_item(raw_iron)
        self.assertEqual(
            next_for({"stone_pickaxe": 1, "raw_iron": 6, "furnace": 1}, pos=(10, 16, 10)),
            "gather_block(coal_ore,count=4)",
        )
        self.assertEqual(
            next_for({"stone_pickaxe": 1, "raw_iron": 6, "furnace": 1, "coal": 2}, pos=(10, 16, 10)),
            "smelt_item(raw_iron)",
        )
        # 3. Raw meat cooking when furnace + fuel available
        self.assertEqual(
            next_for({"iron_pickaxe": 1, "furnace": 1, "coal": 2, "beef": 3}, pos=(10, 16, 10)),
            "smelt_item(beef)",
        )

    def test_v613_runner_detects_death_from_last_death_without_death_count(self):
        from types import SimpleNamespace
        from agent_v4.runner import AgentV4Runner
        from agent_v4.trail_memory import trail_for

        mc = SimpleNamespace(call=lambda *a, **k: {"ok": True, "result": {}})
        policy = SimpleNamespace(on_death_calls=0)
        policy.on_death = lambda: setattr(policy, "on_death_calls", policy.on_death_calls + 1)
        import time; now_ms = int(time.time() * 1000)
        runner = AgentV4Runner(mc, policy, None)
        runner.recent_steps.append({"skill": "explore_move", "ok": True})
        trail_for(mc).record_trail([10.5, 51.0, 10.5], on_ground=True, in_water=False)
        self.assertTrue(trail_for(mc).is_protected_tread([10, 50, 10]))

        # Poll 1: initial alive status (no death_count field, matching real mc-agent-api)
        runner._track_status({"alive": True, "ready": True, "pos": [10, 51, 10]})
        self.assertEqual(runner.death_count, 0)

        # Poll 2: new last_death appears without death_count -> must detect & invalidate
        runner._track_status({"alive": True, "ready": True, "pos": [0, 70, 0],
                              "last_death": {"pos": [10, 50, 10], "t": now_ms + 1000}})
        self.assertEqual(runner.death_count, 1)
        self.assertEqual(policy.on_death_calls, 1)
        self.assertEqual(runner.recent_steps, [])
        self.assertFalse(trail_for(mc).is_protected_tread([10, 50, 10]))
        self.assertTrue(any(e.get("kind") == "death_detected" for e in runner.events))

        # Poll 3: identical last_death signature -> must NOT double-count
        runner._track_status({"alive": True, "ready": True, "pos": [0, 70, 0],
                              "last_death": {"pos": [10, 50, 10], "t": now_ms + 1000}})
        self.assertEqual(runner.death_count, 1)

        # Poll 4 & 5: alive=False arrives one poll before last_death updates -> count once, not twice
        runner._track_status({"alive": False, "ready": False, "pos": [5, 64, 5],
                              "last_death": {"pos": [10, 50, 10], "t": now_ms + 1000}})
        self.assertEqual(runner.death_count, 2)
        runner._track_status({"alive": False, "ready": False, "pos": [5, 64, 5],
                              "last_death": {"pos": [5, 64, 5], "t": now_ms + 2000}})
        self.assertEqual(runner.death_count, 2)

    def test_v613_shelter_roof_and_overhead_exempt_from_protected_tread(self):
        from agent_v4.trail_memory import trail_for
        from agent_v4.world_interact import interact_world

        class DigMC:
            def __init__(self):
                self.dug = []
            def call(self, path, body=None, method="POST"):
                if path == "/status":
                    return {"ok": True, "result": {"pos": [10.5, 48.0, 10.5], "health": 20, "food": 20, "alive": True, "ready": True}}
                if path == "/get_block":
                    pos = tuple((body or {}).get("pos") or ())
                    return {"ok": True, "result": {"name": "air" if pos in self.dug else "dirt"}}
                if path == "/dig":
                    pos = tuple((body or {}).get("pos") or ())
                    self.dug.append(pos)
                    return {"ok": True, "result": {"gained": {"dirt": 1}}}
                return {"ok": True, "result": {}}

        mc = DigMC()
        # Player previously stood on [10, 51, 10] -> [10, 50, 10] became a protected tread
        trail_for(mc).record_trail([10.5, 51.0, 10.5], on_ground=True, in_water=False)
        self.assertTrue(trail_for(mc).is_protected_tread([10, 50, 10]))
        # Now player is inside pit at y=48 digging overhead roof [10, 50, 10] -> must NOT be blocked
        res = interact_world(mc, {"player": {"pos": [10.5, 48.0, 10.5]}, "inventory": {}},
                             {"action": "dig", "pos": [10, 50, 10]})
        self.assertTrue(res["ok"], res)

        # Same-level emergency shelter roof/exit must also be exempted
        mc2 = DigMC()
        trail_for(mc2).record_trail([11.5, 51.0, 10.5], on_ground=True, in_water=False)
        mc2._agent_v4_emergency_shelter = {"roof": [11, 50, 10]}
        res2 = interact_world(mc2, {"player": {"pos": [10.5, 50.0, 10.5]}, "inventory": {}},
                              {"action": "dig", "pos": [11, 50, 10]})
        self.assertTrue(res2["ok"], res2)

    def test_v614_surface_detection_mountain_cave_and_low_valley(self):
        from types import SimpleNamespace
        from agent_v4.terrain import terrain_state, is_on_surface
        from agent_v4.trail_memory import trail_for
        from agent_v4.obs_builder import build_compact_state

        # 1. Mountain cave at Y=95 (high Y, but stone ceiling in prefetched section cache -> underground!)
        mc_cave = SimpleNamespace(_agent_v4_section_blocks={
            (10, 94, 10): "stone",
            (10, 95, 10): "air",
            (10, 96, 10): "air",
            (10, 97, 10): "stone",
            (10, 98, 10): "stone",
            (11, 95, 10): "stone",
            (9, 95, 10): "stone",
            (10, 95, 11): "stone",
            (10, 95, 9): "stone",
        })
        raw_cave = {
            "player": {"pos": [10.5, 95.0, 10.5], "health": 6, "food": 20, "dimension": "overworld", "on_ground": True, "time_of_day": 1000},
            "inventory": [{"name": "stone_pickaxe", "count": 1}, {"name": "oak_log", "count": 8}],
            "nearby": {"blocks": {}, "entities": []},
            "advancements": {"completed": []},
        }
        t_cave = terrain_state(mc_cave, raw_cave, probe=False)
        self.assertEqual(t_cave["state"], "underground")
        self.assertFalse(is_on_surface({"pos": [10.5, 95.0, 10.5], "terrain": t_cave}))
        cs_cave = build_compact_state(mc_cave, raw_cave, [], {}, [], None, step_idx=20, v5_mode=True)
        # Low HP underground at Y=95 during daytime -> must still suggest setup_shelter!
        self.assertEqual((cs_cave.get("progression_guide") or {}).get("next"), "setup_shelter")
        # Protected tread recorded at Y=95 because terrain is underground
        self.assertTrue(trail_for(mc_cave).is_protected_tread([10, 94, 10]))

        # 2. Low open valley at Y=52 (below old Y=58/62 threshold, but open sky + grass underfoot -> surface!)
        sec_valley = {(10, 51, 10): "grass_block"}
        for dy in range(0, 14):
            sec_valley[(10, 52 + dy, 10)] = "air"
        mc_val = SimpleNamespace(_agent_v4_section_blocks=sec_valley)
        raw_val = {
            "player": {"pos": [10.5, 52.0, 10.5], "health": 20, "food": 20, "dimension": "overworld", "on_ground": True, "time_of_day": 1000},
            "inventory": [{"name": "stone_pickaxe", "count": 1}, {"name": "oak_log", "count": 8}],
            "nearby": {"blocks": {}, "entities": [{"name": "cow", "pos": [14, 52, 10]}]},
            "advancements": {"completed": []},
        }
        t_val = terrain_state(mc_val, raw_val, probe=False)
        self.assertEqual(t_val["state"], "surface")
        self.assertTrue(is_on_surface({"pos": [10.5, 52.0, 10.5], "terrain": t_val}))
        cs_val = build_compact_state(mc_val, raw_val, [], {}, [], None, step_idx=20, v5_mode=True)
        # Open valley at Y=52 with nearby cow -> recognized as surface, suggests hunting cow!
        self.assertEqual((cs_val.get("progression_guide") or {}).get("next"), "combat_engage(attack,cow)")
        # Open valley surface ground at Y=52 must NOT be added to protected_treads
        self.assertFalse(trail_for(mc_val).is_protected_tread([10, 51, 10]))

    def test_v615_water_escape_swim_circuit_breaker_yields_to_policy(self):
        from types import SimpleNamespace
        from agent_v4.runner import AgentV4Runner

        submerged_status = {
            "alive": True, "ready": True, "in_water": True, "submerged": True,
            "oxygen": 20, "pos": [268.5, 22.2, -50.6], "health": 20, "food": 20,
            "dimension": "overworld", "time_of_day": 1000,
        }
        mc = SimpleNamespace(call=lambda path, body=None, method="POST": {"ok": True, "result": submerged_status})
        policy_calls = []
        policy = SimpleNamespace(
            decide=lambda compact: (policy_calls.append(compact) or {"skill": "scan_surroundings", "args": {}, "reason": "escape"}),
        )
        runner = AgentV4Runner(mc, policy, None)
        runner.observe = lambda: {"player": dict(submerged_status), "inventory": [], "nearby": {"blocks": {}, "entities": []}, "advancements": {"completed": []}}
        runner.water_rescue = lambda p: (dict(submerged_status), [{"kind": "water_rescue_incomplete", "ok": False}])
        swim_calls = []
        runner.emergency_swim = lambda st: (swim_calls.append(1) or {"kind": "water_escape_swim", "moved": 0.4, "submerged": True, "oxygen": 20})
        runner.reflex.tick = lambda mc_, raw_, **kw: (raw_, [])

        # First 3 stalled iterations try emergency_swim and return None
        for _ in range(3):
            self.assertIsNone(runner.step())
        self.assertEqual(len(swim_calls), 3)
        self.assertEqual(len(policy_calls), 0)

        # 4th iteration MUST trip circuit breaker and hand control to policy instead of looping forever
        runner.step()
        self.assertEqual(len(swim_calls), 3)
        self.assertEqual(len(policy_calls), 1)
        self.assertTrue(any(e.get("kind") == "water_escape_circuit_breaker" for e in runner.events))

    def test_v616_smelt_item_auto_recovers_placed_furnace(self):
        from agent_v4.craft_smelt import smelt_item

        class SmeltMC:
            def __init__(self):
                self.placed = False
                self.smelted = False
                self.dug = []
            def call(self, path, body=None, method="POST"):
                if path == "/inventory":
                    items = [
                        {"name": "stone_pickaxe", "count": 1},
                        {"name": "raw_iron", "count": 0 if self.smelted else 3},
                        {"name": "coal", "count": 2},
                    ]
                    if not self.placed:
                        items.append({"name": "furnace", "count": 1})
                    if self.smelted:
                        items.append({"name": "iron_ingot", "count": 3})
                    return {"ok": True, "result": {"items": items}}
                if path == "/find_blocks":
                    return {"ok": True, "result": {"blocks": [{"name": "furnace", "pos": [1, 64, 0]}] if self.placed else []}}
                if path == "/status":
                    return {"ok": True, "result": {"pos": [0.5, 64.0, 0.5], "health": 20, "food": 20, "alive": True, "ready": True}}
                if path == "/get_block":
                    pos = (body or {}).get("pos") or [0, 63, 0]
                    return {"ok": True, "result": {"name": "stone" if pos[1] < 64 else "air"}}
                if path == "/place":
                    self.placed = True
                    return {"ok": True, "result": {"placed": True}}
                if path == "/window/view":
                    if self.smelted:
                        return {"ok": True, "result": {"sections": {"output": [{"name": "iron_ingot", "count": 3}], "input": [], "fuel": []}}}
                    return {"ok": True, "result": {"sections": {"output": [], "input": [], "fuel": []}}}
                if path == "/window/act":
                    self.smelted = True
                    return {"ok": True, "result": {}}
                if path == "/dig":
                    self.dug.append(body)
                    return {"ok": True, "result": {"gained": {"furnace": 1}}}
                return {"ok": True, "result": {}}

        mc = SmeltMC()
        obs = {"player": {"pos": [0.5, 64.0, 0.5], "health": 20, "food": 20}, "nearby": {"blocks": {}}}
        res = smelt_item(mc, obs, {"input_item": "raw_iron", "count": 3, "fuel_item": "coal"})
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["progress"].get("furnace_recovered"))
        self.assertEqual(len(mc.dug), 1)
        self.assertEqual(mc.dug[0]["pos"], [1, 64, 0])
        self.assertEqual(mc.dug[0]["tool"], "stone_pickaxe")


    def test_v617_corpse_transient_retry_and_tristate_underground_and_iron_boots(self):
        import time
        from types import SimpleNamespace
        from agent_v4.runner import AgentV4Runner
        from agent_v4.obs_builder import build_compact_state
        from agent_v4.runner import WORLD_SKILLS
        from unittest.mock import patch

        # 1. Transient corpse recovery timeout allows 1 retry before abandoning
        mc = SimpleNamespace(call=lambda *a, **k: {"ok": True, "result": {}})
        runner = AgentV4Runner(mc, SimpleNamespace(), None)
        t = int(time.time() * 1000)
        runner.death_signature = (t, (10, 64, 10))
        state = {"last_death": {"pos": [10, 64, 10], "dropped_items_at": [10, 64, 10], "recoverable": True}}
        call = {"reason": "recover", "skill": "interact_world", "args": {"action": "recover_corpse", "pos": [10, 64, 10]}}
        with patch.dict(WORLD_SKILLS, {"interact_world": lambda *a, **k: {"ok": False, "error": "timeout"}}):
            r1 = runner.dispatch(call, {"inventory": []}, state)
            self.assertFalse(r1["ok"])
            self.assertNotIn(runner.death_signature, runner.collected_deaths)
            r2 = runner.dispatch(call, {"inventory": []}, state)
            self.assertFalse(r2["ok"])
            self.assertIn(runner.death_signature, runner.collected_deaths)

        # 2. Unknown terrain must yield underground=None (not False) and 4-ingot iron_boots hint
        raw = {
            "player": {"pos": [10, 19, 10], "health": 20, "food": 20, "dimension": "overworld", "on_ground": True, "time_of_day": 1000},
            "inventory": [{"name": "iron_pickaxe", "count": 1}, {"name": "shield", "count": 1}, {"name": "iron_ingot", "count": 4}],
            "nearby": {"blocks": {}, "entities": []},
            "advancements": {"completed": []},
        }
        cs = build_compact_state(SimpleNamespace(), raw, [], {}, [], None, step_idx=20, v5_mode=True)
        self.assertIsNone(cs["player"]["underground"])
        self.assertEqual((cs.get("progression_guide") or {}).get("next"), "craft_chain(iron_boots)")


    def test_v618_canopy_guidance_exact_floor_and_tall_canopy_dig_and_nav_descent(self):
        from types import SimpleNamespace
        from agent_v4.obs_builder import build_compact_state
        from agent_v4.skills_world import interact_world
        from agent_v4.nav import _navigate
        from agent_v4.world_runtime import _Execution

        # 1. obs_builder: on_canopy at negative X=-33.5 -> exact floor [-34, 76, 46]
        class CanopyObsMC:
            base = "http://fake"
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    x, y, z = body["pos"]
                    if (x, y, z) == (-34, 76, 46):
                        return {"ok": True, "result": {"name": "oak_leaves"}}
                    return {"ok": True, "result": {"name": "air"}}
                return {"ok": True, "result": {}}

        raw = {
            "player": {"pos": [-33.5, 77.0, 46.4], "health": 20, "food": 20, "dimension": "overworld", "on_ground": True, "time_of_day": 1000},
            "inventory": [{"name": "wooden_pickaxe", "count": 1}],
            "nearby": {"blocks": {}, "entities": []},
            "advancements": {"completed": []},
        }
        cs = build_compact_state(CanopyObsMC(), raw, [], {}, [], None, step_idx=10, v5_mode=True)
        self.assertTrue((cs.get("spatial") or {}).get("vertical", {}).get("on_canopy"))
        self.assertEqual((cs.get("progression_guide") or {}).get("next"), "interact_world(dig,pos=[-34,76,46])")

        # 2. world_interact: tall canopy (7 blocks above grass_block) is allowed
        tall_map = {76: "oak_leaves", 69: "grass_block"}
        class TallDigMC:
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    return {"ok": True, "result": {"name": tall_map.get(body["pos"][1], "air")}}
                if path == "/dig":
                    tall_map[body["pos"][1]] = "air"
                    return {"ok": True, "result": {"dug": "oak_leaves"}}
                return {"ok": True, "result": {}}

        res = interact_world(TallDigMC(), {"player": {"pos": [-33.5, 77.0, 46.4], "health": 20}, "inventory": {}},
                             {"action": "dig", "pos": [-34, 76, 46]})
        self.assertTrue(res["ok"], res)

        # 3. nav._navigate on isolated canopy leaf triggers _descend_canopy and lands on grass_block
        blocks = {(-34, 76, 46): "oak_leaves", (-34, 71, 46): "grass_block"}
        pos_state = {"pos": [-33.5, 77.0, 46.4]}
        class CanopyNavMC:
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    return {"ok": True, "result": {"name": blocks.get(tuple(body["pos"]), "air")}}
                if path == "/dig":
                    p = tuple(body["pos"])
                    blocks[p] = "air"
                    if p == (-34, 76, 46):
                        pos_state["pos"] = [-33.5, 72.0, 46.4]
                    return {"ok": True, "result": {"dug": "oak_leaves"}}
                if path == "/status":
                    return {"ok": True, "result": {"pos": list(pos_state["pos"]), "alive": True, "ready": True, "in_water": False, "submerged": False, "in_lava": False}}
                return {"ok": True, "result": {}}

        mc = CanopyNavMC()
        ex = _Execution(mc, "explore_move", None)
        obs = {"player": {"pos": [-33.5, 77.0, 46.4], "dimension": "overworld", "terrain": {"state": "surface", "last_surface_pos": [-33.5, 77.0, 46.4]}}, "inventory": {}}
        nav_res = _navigate(ex, obs, [-33.5, None, 54.4])
        self.assertTrue(nav_res["ok"], nav_res)
        self.assertEqual(nav_res["progress"]["to"][1], 72.0)
        self.assertGreaterEqual(nav_res["progress"]["dug_blocks"], 1)

    def test_v619_elevated_trunk_ledge_descent_and_early_gather_next(self):
        from types import SimpleNamespace
        from agent_v4.obs_builder import build_compact_state
        from agent_v4.nav import _navigate
        from agent_v4.world_runtime import _Execution

        # 1. Early game initial_resources with 0 wood -> next must be gather_block(any_log,count=8) (not None)
        raw0 = {
            "player": {"pos": [4.5, 66.0, -4.5], "health": 20, "food": 20, "dimension": "overworld", "on_ground": True, "time_of_day": 1000},
            "inventory": [],
            "nearby": {"blocks": {}, "entities": []},
            "advancements": {"completed": []},
        }
        cs0 = build_compact_state(SimpleNamespace(), raw0, [], {}, [], None, step_idx=1, v5_mode=True)
        self.assertEqual((cs0.get("progression_guide") or {}).get("next"), "gather_block(any_log,count=8)")

        # 2. stone_tools with wooden_pickaxe and 0 cobble -> next must be gather_block(stone,count=6)
        raw1 = {
            **raw0,
            "inventory": [{"name": "wooden_pickaxe", "count": 1}],
        }
        cs1 = build_compact_state(SimpleNamespace(), raw1, [], {}, [], None, step_idx=5, v5_mode=True)
        self.assertEqual((cs1.get("progression_guide") or {}).get("next"), "gather_block(stone,count=6)")

        # 3. Elevated jungle_planks ledge surrounded by drop_cliff -> obs_builder gives exact floor dig hint & nav descends
        blocks = {(-5, 75, 0): "jungle_planks", (-5, 66, 0): "grass_block"}
        pos_state = {"pos": [-4.4, 76.0, 0.5]}
        class TrunkMC:
            base = "http://fake"
            def call(self, path, body=None, method="POST"):
                if path == "/get_block":
                    return {"ok": True, "result": {"name": blocks.get(tuple(body["pos"]), "air")}}
                if path == "/dig":
                    p = tuple(body["pos"])
                    blocks[p] = "air"
                    if p == (-5, 75, 0):
                        pos_state["pos"] = [-4.4, 67.0, 0.5]
                    return {"ok": True, "result": {"dug": "jungle_planks"}}
                if path == "/status":
                    return {"ok": True, "result": {"pos": list(pos_state["pos"]), "alive": True, "ready": True, "in_water": False, "submerged": False, "in_lava": False}}
                return {"ok": True, "result": {}}

        mc = TrunkMC()
        raw_ledge = {
            "player": {"pos": [-4.4, 76.0, 0.5], "health": 20, "food": 20, "dimension": "overworld", "on_ground": True, "time_of_day": 1000},
            "inventory": [{"name": "wooden_pickaxe", "count": 1}],
            "nearby": {"blocks": {}, "entities": []},
            "advancements": {"completed": []},
        }
        cs_ledge = build_compact_state(mc, raw_ledge, [], {}, [], None, step_idx=15, v5_mode=True)
        self.assertEqual((cs_ledge.get("progression_guide") or {}).get("next"), "interact_world(dig,pos=[-5,75,0])")

        ex = _Execution(mc, "explore_move", None)
        obs = {"player": {"pos": [-4.4, 76.0, 0.5], "dimension": "overworld", "terrain": {"state": "surface", "last_surface_pos": [-4.4, 76.0, 0.5]}}, "inventory": {}}
        nav_res = _navigate(ex, obs, [-4.4, None, 8.5])
        self.assertTrue(nav_res["ok"], nav_res)
        self.assertEqual(nav_res["progress"]["to"][1], 67.0)

if __name__ == "__main__":
    unittest.main()
