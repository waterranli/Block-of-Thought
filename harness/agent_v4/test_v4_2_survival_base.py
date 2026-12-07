"""V4.2 survival-base contracts using only deterministic fake player APIs."""
from __future__ import annotations

from collections import Counter
from unittest import TestCase
from unittest.mock import patch

from agent_v4.obs_builder import build_compact_state
from agent_v4.schema import CANONICAL_ERRORS, SKILL_NAMES, validate_skill_call
from agent_v4.skills_world import _pick_target, combat_engage, interact_world
from agent_v4.skills_resource import craft_chain
from agent_v4.shelter import setup_shelter
from agent_v4.storage import store_chest
from agent_v4.test_b3_skills_resource import FakeMC, RECIPES, obs


class HuntingWorld:
    def __init__(self):
        self.stock = Counter({"stone_axe": 1, "iron_sword": 1})
        self.calls = []
        self.remote_animal = None

    def call(self, path, body=None, **kw):
        self.calls.append((path, body))
        if path == "/attack":
            return {"ok": True, "result": {"hits": 2, "killed": True}}
        if path == "/get_entities":
            if (body or {}).get("radius") == 24:
                return {"ok": True, "result": {"entities": [self.remote_animal]
                        if self.remote_animal else []}}
            return {"ok": True, "result": {"entities": [
                {"id": 9, "name": "item", "type": "item", "item": "beefx2"}]}}
        if path == "/move_to":
            self.stock["beef"] += 2
            self.stock["leather"] += 1
        if path == "/inventory":
            return {"ok": True, "result": {"items": [
                {"name": k, "count": v} for k, v in self.stock.items() if v]}}
        return {"ok": True, "result": {}}


class ShelterWorld:
    def __init__(self, stock=None):
        self.stock = Counter(stock or {"crafting_table": 1, "furnace": 1,
                                      "chest": 1, "black_bed": 1, "dirt": 12})
        self.blocks = {}
        self.calls = []

    def call(self, path, body=None, **kw):
        self.calls.append((path, body))
        if path == "/get_block":
            x, y, z = body["pos"]
            return {"ok": True, "result": {"name": self.blocks.get(
                (x, y, z), "grass_block" if y < 64 else "air")}}
        if path == "/find_blocks":
            return {"ok": True, "result": {"blocks": [
                {"name": name, "pos": list(pos), "dist": 2}
                for pos, name in self.blocks.items()
                if name in body["types"]]}}
        if path == "/inventory":
            return {"ok": True, "result": {"items": [
                {"name": name, "count": count}
                for name, count in self.stock.items() if count > 0]}}
        if path == "/place":
            item = body["item"]
            if self.stock[item] <= 0:
                return {"ok": False, "error": {"code": "missing_item"}}
            loc = (body["x"], body["y"], body["z"])
            self.blocks[loc] = item
            self.stock[item] -= 1
            return {"ok": True, "result": {"placed": item, "pos": list(loc)}}
        if path == "/interact":
            return {"ok": True, "result": {"interacted": True, "daytime": True}}
        if path == "/window/view":
            return {"ok": True, "result": {"sections": {"container": []}}}
        if path == "/window/act":
            done = []
            for op in body["ops"]:
                self.stock[op["item"]] -= op["count"]
                done.append({"op": "put", "put": op["item"], "count": op["count"]})
            return {"ok": True, "result": {"done": done}}
        return {"ok": True, "result": {}}


class SurvivalBaseTests(TestCase):
    def test_contract_stays_eight_skills_and_eight_errors(self):
        self.assertEqual(len(SKILL_NAMES), 8)
        self.assertEqual(len(CANONICAL_ERRORS), 8)
        for action in ("setup_shelter", "store_chest", "sleep"):
            self.assertIsNone(validate_skill_call({
                "reason": "base", "skill": "interact_world", "args": {"action": action}}))

    def test_hunting_uses_axe_8s_and_verifies_pickup(self):
        mc = HuntingWorld()
        state = {"player": {"pos": [0, 64, 0], "health": 20},
                 "inventory": {"stone_axe": 1, "iron_sword": 1},
                 "nearby_entities": [{"id": 7, "name": "cow", "type": "animal",
                                      "dist": 2, "pos": [2, 64, 0]}]}
        result = combat_engage(mc, state, {"mode": "attack", "entity_id": 7})
        self.assertTrue(result["ok"], result)
        self.assertEqual(next(body for p, body in mc.calls if p == "/attack"),
                         {"entity_id": 7, "max_hits": 4, "timeout": 8000})
        self.assertEqual(next(body for p, body in mc.calls if p == "/equip")["item"],
                         "stone_axe")
        self.assertEqual(next(body for p, body in mc.calls if p == "/move_to")["entity_id"], 9)
        self.assertEqual(result["progress"]["loot"], {"beef": 2, "leather": 1})

    def test_combat_resolves_model_aliases_and_24_block_animals_safely(self):
        mc = HuntingWorld()
        mc.base = "http://127.0.0.1:19024/api/v1"
        mc.remote_animal = {"id": 77, "name": "cow", "type": "animal",
                            "dist": 22, "pos": [22, 64, 0]}
        state = {"player": {"pos": [0, 64, 0], "health": 20},
                 "inventory": {"stone_axe": 1}, "nearby_entities": []}
        result = combat_engage(mc, state, {"mode": "attack", "target": "cow"})
        self.assertTrue(result["ok"], result)
        self.assertEqual(next(body for path, body in mc.calls if path == "/attack")["entity_id"], 77)
        self.assertEqual(_pick_target({"nearby_entities": [
            {"id": 1, "name": "villager", "type": "passive", "dist": 1},
            {"id": 2, "name": "spider", "type": "hostile", "dist": 3},
        ]}, {"target_name": "spider", "target_type": "hostile"})["id"], 2)
        self.assertIsNone(_pick_target({"nearby_entities": [
            {"id": 1, "name": "villager", "type": "passive", "dist": 1},
        ]}, {}))
        self.assertEqual(_pick_target({"nearby_entities": [
            {"id": 7, "name": "chicken", "type": "animal", "dist": 2},
        ]}, {"target_id": 7})["id"], 7)

    def test_sleep_rejects_home_without_real_bed(self):
        mc = ShelterWorld()
        state = {"player": {"pos": [0.5, 64, 0.5]}}
        failed = interact_world(mc, state, {"action": "sleep", "pos": [1, 64, 0]})
        self.assertFalse(failed["ok"])
        self.assertEqual(failed["error"], "missing_materials")
        self.assertFalse(any(path == "/interact" for path, _ in mc.calls))
        mc.blocks[(1, 64, 0)] = "white_bed"
        verified = interact_world(mc, state, {"action": "sleep", "pos": [1, 64, 0]})
        self.assertTrue(any(path == "/interact" for path, _ in mc.calls))
        self.assertFalse(verified["ok"])  # Daytime is not sleep success.

    def test_bed_alias_uses_three_identical_wool_and_leather_recipe(self):
        recipes = {"black_bed": ({"black_wool": 3, "oak_planks": 3}, 1, True),
                   "leather_boots": ({"leather": 4}, 1, True),
                   "leather_helmet": ({"leather": 5}, 1, True),
                   "leather_chestplate": ({"leather": 8}, 1, True)}
        table = [{"name": "crafting_table", "pos": [1, 64, 0], "dist": 1}]
        with patch.dict(RECIPES, recipes):
            mc = FakeMC({"black_wool": 3, "white_wool": 2,
                         "oak_planks": 3, "oak_log": 1}, table)
            out = craft_chain(mc, obs(), {"item": "bed"})
            self.assertTrue(out["ok"], out)
            self.assertEqual(out["progress"]["resolved_alias"], "black_bed")
            self.assertEqual(mc.stock["black_bed"], 1)
            self.assertEqual(mc.stock["white_wool"], 2)
            for item, quantity in (("leather_boots", 4), ("leather_helmet", 5),
                                   ("leather_chestplate", 8)):
                with self.subTest(item=item):
                    mc2 = FakeMC({"leather": quantity, "oak_log": 1}, table)
                    out2 = craft_chain(mc2, obs(), {"item": item})
                    self.assertTrue(out2["ok"], out2)
                    self.assertEqual(mc2.stock[item], 1)
            alternate = FakeMC({"black_wool": 3, "oak_planks": 3,
                                "oak_log": 1}, table)
            remapped = craft_chain(alternate, obs(), {"item": "white_bed"})
            self.assertTrue(remapped["ok"], remapped)
            self.assertEqual(remapped["progress"]["resolved_alias"], "black_bed")
        mc3 = FakeMC({"light_gray_wool": 2, "black_wool": 1}, table)
        missing = craft_chain(mc3, obs(), {"item": "bed"})
        self.assertFalse(missing["ok"])
        self.assertEqual(missing["error"], "missing_materials")
        self.assertEqual(missing["progress"]["deficits"], {"light_gray_wool": 1})

    def test_chest_never_deposits_survival_gear_or_food(self):
        mc = ShelterWorld({"stone_pickaxe": 1, "stone_axe": 1,
                           "wooden_axe": 2, "shield": 1, "cooked_beef": 5,
                           "iron_ingot": 8, "diamond": 3, "coal": 20,
                           "cobblestone": 40, "oak_log": 22})
        mc.blocks[(1, 64, 0)] = "chest"
        result = store_chest(mc, {"player": {"pos": [0.5, 64, 0.5]}}, {"action": "store_chest"})
        self.assertTrue(result["ok"], result)
        self.assertEqual(mc.stock["stone_pickaxe"], 1)
        self.assertEqual(mc.stock["stone_axe"], 1)
        self.assertEqual(mc.stock["shield"], 1)
        self.assertEqual(mc.stock["cooked_beef"], 5)
        self.assertEqual(mc.stock["iron_ingot"], 3)
        self.assertEqual(mc.stock["cobblestone"], 32)
        self.assertEqual(mc.stock["coal"], 16)
        self.assertEqual(mc.stock["oak_log"], 16)
        self.assertEqual(mc.stock["diamond"], 0)
        self.assertEqual(result["progress"]["stored"]["diamond"], 3)

    def test_observation_food_home_and_24_block_animals(self):
        mc = ShelterWorld()
        mc.base = "http://127.0.0.1:19024/api/v1"
        mc._agent_v4_home_pos = [12, 64, -3]
        def observed(path, body=None, **kw):
            if path == "/get_entities":
                return {"ok": True, "result": {"entities": [
                    {"id": i, "name": name, "type": "animal", "dist": dist}
                    for i, (name, dist) in enumerate(
                        (("pig", 8), ("chicken", 12), ("cow", 22), ("sheep", 23), ("pig", 24)), 1)]}}
            return {"ok": True, "result": {"advancements": []}}
        mc.call = observed
        raw = {"player": {"pos": [0.5, 64, 0.5], "dimension": "overworld",
                           "in_water": True, "submerged": False},
               "inventory": [{"name": "cooked_beef", "count": 3},
                             {"name": "raw_mutton", "count": 2}],
               "nearby_entities": []}
        state = build_compact_state(mc, raw, [], {}, [], None, 0)
        self.assertEqual(state["player"]["food_count"], 5)
        self.assertTrue(state["player"]["in_water"])
        self.assertFalse(state["player"]["submerged"])
        self.assertEqual(state["player"]["home_pos"], [12., 64., -3.])
        animals = state["nearby"]["entities"]
        self.assertEqual([x["name"] for x in animals[:2]], ["cow", "sheep"])
        self.assertEqual(len(animals), 4)
