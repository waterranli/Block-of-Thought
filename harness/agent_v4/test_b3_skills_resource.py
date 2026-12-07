"""Offline-only contracts for GOAL V4 Track B3. No Minecraft server used."""
from __future__ import annotations

from collections import Counter
import copy
import unittest
from unittest.mock import patch

from harness.agent_v4 import skills_resource as sr


RECIPES = {
    "oak_planks": ({"oak_log": 1}, 4, False),
    "stick": ({"oak_planks": 2}, 4, False),
    "crafting_table": ({"oak_planks": 4}, 1, False),
    "wooden_pickaxe": ({"oak_planks": 3, "stick": 2}, 1, True),
    "stone_pickaxe": ({"cobblestone": 3, "stick": 2}, 1, True),
    "furnace": ({"cobblestone": 8}, 1, True),
    "iron_ingot": ({"iron_block": 1}, 9, False),
    "iron_block": ({"iron_ingot": 9}, 1, True),
    "iron_pickaxe": ({"iron_ingot": 3, "stick": 2}, 1, True),
    "iron_boots": ({"iron_ingot": 4}, 1, True),
}


class FakeMC:
    def __init__(self, stock=None, blocks=None, *, ore=None, get_blocks=None):
        self.stock = Counter(stock or {})
        self.blocks = list(blocks or [])
        self.surface_y = 64 if blocks else None
        self.ore = ore or {}
        self.get_blocks = get_blocks or {}
        self.calls = []
        self.pos = [0.5, 64.0, 0.5]
        self.furnace = {"input": [], "fuel": [], "output": []}
        self.furnace_views = 0
        self.smelt_ready_after = 2
        self.smelt_enabled = False

    def call(self, endpoint, body=None, *, method="POST"):
        self.calls.append((endpoint, copy.deepcopy(body), method))
        body = body or {}
        result = {}
        if endpoint == "/inventory":
            result = {"items": [{"name": k, "count": v} for k, v in self.stock.items() if v > 0]}
        elif endpoint == "/recipe/lookup":
            result = {"version": "1.21.11", "items": {}}
            for item in body["items"]:
                spec = RECIPES.get(item)
                result["items"][item] = ({"status": "craftable", "variants": [{
                    "ingredients": spec[0], "output_count": spec[1],
                    "requires_crafting_table": spec[2]}]} if spec else
                    {"status": "no_crafting_recipe", "variants": []})
        elif endpoint == "/find_blocks":
            blocks = [x for x in self.blocks if x["name"] in body.get("types", [])]
            result = {"blocks": blocks[:body.get("limit", 20)]}
        elif endpoint == "/craft":
            name, count = body["item"], body["count"]
            inputs, per_batch, table = RECIPES[name]
            if table and not any(x["name"] == "crafting_table" for x in self.blocks):
                return {"ok": False, "error": {"code": "need_crafting_table"}}
            batches = (count + per_batch - 1) // per_batch
            if any(self.stock[ing] < qty * batches for ing, qty in inputs.items()):
                return {"ok": False, "error": {"code": "missing_ingredients"}}
            for ing, qty in inputs.items():
                self.stock[ing] -= qty * batches
            self.stock[name] += batches * per_batch
            result = {"crafted": name}
        elif endpoint == "/place":
            item = body["item"]
            if self.stock[item] < 1:
                return {"ok": False, "error": {"code": "missing_item"}}
            self.stock[item] -= 1
            self.blocks.append({"name": item, "pos": [1, 64, 0], "dist": 1.0})
            result = {"placed": item}
        elif endpoint == "/equip":
            if self.stock[body["item"]] < 1:
                return {"ok": False, "error": {"code": "missing_item"}}
        elif endpoint == "/dig":
            target = next((b for b in self.blocks if b["pos"] == body["pos"]), None)
            if target:
                self.blocks.remove(target)
                self.get_blocks[tuple(body["pos"])] = "air"
                drop = sr._DROPS.get(target["name"], target["name"])
                self.stock[drop] += 1
                result = {"gained": {drop: 1}}
            elif tuple(body["pos"]) in self.get_blocks:
                block = self.get_blocks[tuple(body["pos"])]
                self.get_blocks[tuple(body["pos"])] = "air"
                drop = sr._DROPS.get(block, block)
                self.stock[drop] += 1
                result = {"gained": {drop: 1}}
        elif endpoint == "/move_to":
            if "entity_id" in body:
                result = {"pos": self.pos.copy()}
            elif "y" in body:
                self.pos = [body["x"] + (.5 if float(body["x"]).is_integer() else 0), body["y"],
                            body["z"] + (.5 if float(body["z"]).is_integer() else 0)]
                result = {"pos": self.pos.copy()}
            else:
                self.pos = [body["x"] + .5, self.pos[1], body["z"] + .5]
                result = {"pos": self.pos.copy()}
        elif endpoint == "/get_entities":
            result = {"entities": []}
        elif endpoint == "/get_block":
            pos = tuple(body["pos"])
            named=next((b["name"] for b in self.blocks if tuple(b["pos"])==pos),None)
            default="stone" if self.surface_y is None or pos[1]<self.surface_y else "air"
            result = {"name": self.get_blocks.get(pos, named or default)}
        elif endpoint == "/status":
            result = {"pos": self.pos.copy(), "yaw": 0.0}
        elif endpoint == "/window/view":
            self.furnace_views += 1
            if self.smelt_enabled and self.furnace_views >= self.smelt_ready_after:
                pending = self.furnace["input"]
                if pending:
                    inp = pending.pop()
                    out = sr._SMELTS[inp["name"]]
                    self.furnace["output"].append({"name": out, "count": inp["count"]})
            result = {"window": "furnace", "sections": copy.deepcopy(self.furnace)}
        elif endpoint == "/window/act":
            done = []
            for op in body["ops"]:
                if op["op"] == "put":
                    if self.stock[op["item"]] < op["count"]:
                        return {"ok": False, "error": {"code": "missing_item"}}
                    self.stock[op["item"]] -= op["count"]
                    self.furnace[op["to"]].append({"name": op["item"], "count": op["count"]})
                elif op["op"] == "take":
                    for obj in self.furnace[op["from"]]:
                        self.stock[obj["name"]] += obj["count"]
                    self.furnace[op["from"]].clear()
                done.append(op)
            result = {"done": done}
        return {"ok": True, "result": result}


def obs(stock=None):
    return {"player": {"pos": [0.5, 64.0, 0.5], "yaw": 0},
            "inventory": stock or {}, "nearby": {"blocks": {}, "entities": []}}


class TestGather(unittest.TestCase):
    def test_underwater_stone_is_filtered_before_any_move(self):
        fake = FakeMC({"wooden_pickaxe": 1},
                      [{"name": "stone", "pos": [2, 59, 0], "dist": 6}],
                      get_blocks={(2, 60, 0): "water"})
        out = sr.gather_block(fake, obs(), {"block_types": ["stone"], "count": 1})
        self.assertEqual(out["error"], "hazard_detected")
        self.assertNotIn("/move_to", [x[0] for x in fake.calls])
        self.assertNotIn("/dig", [x[0] for x in fake.calls])

    def test_covered_resource_failure_does_not_prescribe_mining_for_wood(self):
        # Official step 37 asked for birch but received a mine_down hint.
        blocked=Counter({"water_or_unknown_above":2})
        for target,canonical in (("birch_log","blocked_or_unreachable"),
                                 ("coal_ore","hazard_detected")):
            with self.subTest(target=target):
                fake=FakeMC(blocks=[{"name":target,"pos":[2,64,0],"dist":2}])
                with patch.object(sr,"_access_plans",return_value=([],blocked,1)):
                    out=sr.gather_block(fake,obs(),{"block_types":[target],
                                                     "count":1,"radius":8})
                self.assertEqual(out["error"],canonical,out)
                if target.endswith("_log"):
                    self.assertEqual(out["progress"]["detail"],"not_found_or_blocked")
                    self.assertNotIn("mine_down",str(out["progress"]))
                else:
                    self.assertIn("use_mine_down",out["progress"]["detail"])
                self.assertNotIn("/dig",[c[0] for c in fake.calls])

    def test_low_jungle_trunk_is_preferred_over_canopy(self):
        fake = FakeMC(blocks=[
            {"name": "jungle_log", "pos": [2, 72, 0], "dist": 2},
            {"name": "jungle_log", "pos": [3, 65, 0], "dist": 3}])
        out = sr.gather_block(fake, obs(), {"block_types": ["jungle_log"], "count": 1})
        self.assertTrue(out["ok"], out)
        dug = [x[1]["pos"] for x in fake.calls if x[0] == "/dig"]
        self.assertEqual(dug, [[3, 65, 0]])

    def test_high_trunk_widening_keeps_height_rejection(self):
        high = {"name": "jungle_log", "pos": [2, 79, 0], "dist": 15}
        fake = FakeMC(blocks=[high])
        out = sr.gather_block(fake, obs(), {
            "block_types": ["jungle_log"], "count": 1, "radius": 24})
        self.assertFalse(out["ok"], out)
        self.assertEqual(out["progress"]["collection"]["hint"], "resource_above_player")
        self.assertNotIn("/dig", [c[0] for c in fake.calls])
        radii = [c[1]["radius"] for c in fake.calls if c[0] == "/find_blocks"]
        self.assertEqual(radii, [24, 48])

    def test_high_trunk_widening_finds_lower_remote_tree(self):
        high = {"name": "jungle_log", "pos": [2, 79, 0], "dist": 15}
        low = {"name": "jungle_log", "pos": [30, 64, 0], "dist": 30}
        fake = FakeMC(blocks=[high, low])
        approach = {"ok": True, "progress": {
            "to": [3.5, 64.0, 0.5], "navigation_status": "progress"}}
        with patch.object(sr, "_blocks", side_effect=[[high], [high, low]]) as find, \
                patch.object(sr, "_navigate", return_value=approach):
            out = sr.gather_block(fake, obs(), {
                "block_types": ["jungle_log"], "count": 1, "radius": 24})
        self.assertTrue(out["ok"], out)
        self.assertEqual(find.call_count, 2)
        self.assertEqual(out["progress"]["target_pos"], low["pos"])
        self.assertEqual(out["progress"]["status"], "partial")
        self.assertFalse(out["progress"]["goal_met"])
        self.assertNotIn("/dig", [c[0] for c in fake.calls])

    def test_gather_rejects_current_underwater_state(self):
        state = obs()
        state["player"]["in_water"] = True
        fake = FakeMC({"wooden_pickaxe": 1})
        result = sr.gather_block(fake, state, {"block_types": ["stone"], "count": 1})
        self.assertEqual(result["error"], "hazard_detected")
        self.assertNotIn("/move_to", [x[0] for x in fake.calls])
    def test_block_drop_mappings(self):
        for block, drop in (("stone", "cobblestone"), ("iron_ore", "raw_iron"),
                            ("diamond_ore", "diamond")):
            with self.subTest(block=block):
                fake = FakeMC({"iron_pickaxe": 1}, [{"name": block, "pos": [2, 64, 0], "dist": 2}])
                out = sr.gather_block(fake, obs(), {"block_types": [block], "count": 1})
                self.assertTrue(out["ok"], out)
                self.assertEqual(out["progress"]["gained"].get(drop), 1)
                self.assertIn("/dig", [x[0] for x in fake.calls])

    def test_no_pickaxe_is_nonfatal(self):
        fake = FakeMC({}, [{"name": "stone", "pos": [2, 64, 0], "dist": 2}])
        out = sr.gather_block(fake, obs(), {"block_types": ["stone"], "count": 1})
        self.assertFalse(out["ok"])
        self.assertEqual(out["error"], "blocked_or_unreachable")
        self.assertNotIn("/dig", [c[0] for c in fake.calls])

    def test_wrong_pickaxe_tier_does_not_waste_obsidian(self):
        fake = FakeMC({"iron_pickaxe": 1}, [{"name": "obsidian", "pos": [2, 64, 0], "dist": 2}])
        out = sr.gather_block(fake, obs(), {"block_types": ["obsidian"], "count": 1})
        self.assertEqual(out["error"], "blocked_or_unreachable")
        self.assertNotIn("/dig", [c[0] for c in fake.calls])

    def test_danger_interrupts_before_dig(self):
        fake = FakeMC({"iron_pickaxe": 1}, [{"name": "stone", "pos": [2, 64, 0], "dist": 2}])
        out = sr.gather_block(fake, obs(), {"block_types": ["stone"], "count": 1},
                              reflex_cb=lambda: [{"type": "retreat"}])
        self.assertEqual(out["error"], "interrupted_by_danger")
        self.assertNotIn("/dig", [c[0] for c in fake.calls])

    def test_any_log_alias_uses_dynamic_search(self):
        fake = FakeMC({}, [{"name": "oak_log", "pos": [2, 65, 0], "dist": 2}])
        out = sr.gather_block(fake, obs(), {"block_types": ["any_log"], "count": 1})
        self.assertTrue(out["ok"], out)
        query = next(c[1] for c in fake.calls if c[0] == "/find_blocks")
        self.assertIn("oak_log", query["types"])
        self.assertIn("spruce_log", query["types"])

    def test_raw_iron_alias_mines_nearby_ore_instead_of_bad_args(self):
        fake = FakeMC({"stone_pickaxe": 1}, [
            {"name": "deepslate_iron_ore", "pos": [2, 40, 0], "dist": 2}])
        state = obs()
        state["player"].update(pos=[0.5,40.0,0.5], terrain={"state":"underground"})
        fake.pos=state["player"]["pos"][:]
        fake.surface_y=40
        out = sr.gather_block(fake, state, {"block_types": ["raw_iron"], "count": 1})
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["progress"]["gained"].get("raw_iron"), 1)
        query = next(c[1] for c in fake.calls if c[0] == "/find_blocks")
        self.assertEqual(query["radius"], 12)
        self.assertEqual(query["types"], ["iron_ore", "deepslate_iron_ore"])

    def test_underground_unreachable_ore_requests_tunnel(self):
        fake = FakeMC({"stone_pickaxe": 1})
        state = obs()
        state["player"].update(pos=[0.5,40.0,0.5], terrain={"state":"underground"})
        out = sr.gather_block(fake, state, {"block_types": ["iron_ore"], "count": 2})
        self.assertEqual(out["error"], "blocked_or_unreachable")
        self.assertIn("mine_down", out["progress"]["next_step_hint"])


class TestCraft(unittest.TestCase):
    def test_craft_http_error_preserves_server_recipe_evidence(self):
        from harness.shared.core import Minecraft, ServiceError

        class FailedResponse:
            ok = True
            status_code = 200

            def json(self):
                return {"ok": False, "error": {
                    "code": "missing_ingredients", "message": "no recipe output",
                    "example_recipe_needs": {"oak_planks": 3, "white_wool": 3},
                    "inventory": {"birch_planks": 6, "white_wool": 3}}}

        mc = Minecraft("http://127.0.0.1:18900/api/v1")
        with patch.object(mc.session, "request", return_value=FailedResponse()):
            with self.assertRaises(ServiceError) as caught:
                mc.call("/craft", {"item": "white_bed", "count": 1})
        self.assertEqual(caught.exception.code, "missing_ingredients")
        self.assertEqual(caught.exception.diagnostics["example_recipe_needs"],
                         {"oak_planks": 3, "white_wool": 3})
        self.assertEqual(caught.exception.diagnostics["inventory"]["birch_planks"], 6)

    def test_white_bed_stocked_recipe_rejection_is_not_missing_materials(self):
        class RejectingBed(FakeMC):
            def call(self, endpoint, body=None, *, method="POST"):
                if endpoint == "/craft" and body.get("item") == "white_bed":
                    self.calls.append((endpoint, copy.deepcopy(body), method))
                    return {"ok": False, "error": {
                        "code": "missing_ingredients", "message": "server placed no result",
                        "example_recipe_needs": {"oak_planks": 3, "white_wool": 3},
                        "inventory": dict(self.stock)}}
                return super().call(endpoint, body, method=method)

        table = [{"name": "crafting_table", "pos": [1, 64, 0], "dist": 1}]
        with patch.dict(RECIPES, {"white_bed": (
                {"birch_planks": 3, "white_wool": 3}, 1, True)}):
            stocked = {"white_wool": 3, "birch_planks": 6}
            state = obs()
            state["nearby"]["blocks"]["crafting_table"] = [[1, 64, 0]]
            successful = FakeMC(stocked, table)
            self.assertTrue(sr.craft_chain(
                successful, state, {"item": "white_bed", "count": 1})["ok"])
            fake = RejectingBed(stocked, table)
            result = sr.craft_chain(fake, state, {"item": "white_bed", "count": 1})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "action_unverified")
        self.assertEqual(result["progress"]["detail"], "craft_recipe_rejected")
        rejected = result["progress"]["recipe_rejected"]
        self.assertEqual(rejected["inputs"], {"birch_planks": 3, "white_wool": 3})
        self.assertEqual(rejected["observed_inputs"], {"birch_planks": 6, "white_wool": 3})
        self.assertEqual(rejected["server_diagnostics"]["example_recipe_needs"],
                         {"oak_planks": 3, "white_wool": 3})
        self.assertEqual(rejected["request"], {"item": "white_bed", "count": 1})
        self.assertEqual(rejected["before_inputs"], {"birch_planks": 6, "white_wool": 3})
        self.assertEqual(sum(path == "/craft" for path, _, _ in fake.calls), 1)

    def test_craft_error_with_consumed_materials_is_unverified_not_missing(self):
        class ConsumingBed(FakeMC):
            def call(self, endpoint, body=None, *, method="POST"):
                if endpoint == "/craft" and body.get("item") == "white_bed":
                    self.calls.append((endpoint, copy.deepcopy(body), method))
                    self.stock["birch_planks"] -= 3
                    self.stock["white_wool"] -= 3
                    return {"ok": False, "error": {"code": "missing_ingredients"}}
                return super().call(endpoint, body, method=method)

        fake = ConsumingBed({"white_wool": 3, "birch_planks": 6},
                            [{"name": "crafting_table", "pos": [1, 64, 0], "dist": 1}])
        state = obs()
        state["nearby"]["blocks"]["crafting_table"] = [[1, 64, 0]]
        with patch.dict(RECIPES, {"white_bed": (
                {"birch_planks": 3, "white_wool": 3}, 1, True)}):
            result = sr.craft_chain(fake, state, {"item": "white_bed", "count": 1})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "action_unverified")
        self.assertEqual(result["progress"]["detail"], "craft_result_ambiguous")
        self.assertEqual(result["progress"]["recipe_rejected"]["before_inputs"],
                         {"birch_planks": 6, "white_wool": 3})
        self.assertEqual(result["progress"]["recipe_rejected"]["observed_inputs"],
                         {"birch_planks": 3, "white_wool": 0})
        self.assertEqual(sum(path == "/craft" for path, _, _ in fake.calls), 1)

    def test_mined_and_smelted_resources_are_all_terminal(self):
        self.assertEqual(sr.TERMINAL_RAW_ITEMS, frozenset({
            "iron_ingot", "gold_ingot", "copper_ingot", "diamond", "coal",
            "charcoal", "redstone", "emerald", "lapis_lazuli", "netherite_ingot",
            "quartz", "glowstone_dust", "amethyst_shard",
        }))

    def test_unreachable_old_workbench_allows_local_replacement(self):
        class BlockedMC(FakeMC):
            def call(self, endpoint, body=None, *, method="POST"):
                if endpoint == "/move_to":
                    self.calls.append((endpoint, copy.deepcopy(body), method))
                    return {"ok": False, "error": {"code": "path_not_found"}}
                return super().call(endpoint, body, method=method)
        fake = BlockedMC(
            {"oak_log": 3, "cobblestone": 3, "crafting_table": 1},
            [{"name": "crafting_table", "pos": [8, 64, 0], "dist": 8}])
        out = sr.craft_chain(fake, obs(), {"item": "stone_pickaxe", "count": 1})
        self.assertTrue(out["ok"], out)
        self.assertTrue(any(c[0] == "/place" for c in fake.calls))

    def test_unreachable_workbench_recrafts_replacement(self):
        class BlockedMC(FakeMC):
            def call(self, endpoint, body=None, *, method="POST"):
                if endpoint == "/move_to":
                    self.calls.append((endpoint, copy.deepcopy(body), method))
                    return {"ok": False, "error": {"code": "path_not_found"}}
                return super().call(endpoint, body, method=method)
        fake = BlockedMC(
            {"oak_log": 5, "cobblestone": 3},
            [{"name": "crafting_table", "pos": [8, 64, 0], "dist": 8}])
        out = sr.craft_chain(fake, obs(), {"item": "stone_pickaxe", "count": 1})
        self.assertTrue(out["ok"], out)
        self.assertEqual(fake.stock["stone_pickaxe"], 1)
        self.assertGreaterEqual(sum(c[0] == "/craft" and c[1]["item"] == "crafting_table"
                                    for c in fake.calls), 1)

    def test_workbench_explicit_place_after_no_support(self):
        class ShelteredMC(FakeMC):
            def call(self, endpoint, body=None, *, method="POST"):
                if endpoint == "/place" and "x" not in (body or {}):
                    self.calls.append((endpoint, copy.deepcopy(body), method))
                    return {"ok": False, "error": {"code": "no_support"}}
                return super().call(endpoint, body, method=method)
        fake = ShelteredMC({"oak_log": 3, "cobblestone": 3},
                           get_blocks={(1, 64, 0): "air"})
        out = sr.craft_chain(fake, obs(), {"item": "stone_pickaxe", "count": 1})
        self.assertTrue(out["ok"], out)
        placed = [c[1] for c in fake.calls if c[0] == "/place"]
        self.assertTrue(any("x" in p and p["item"] == "crafting_table" for p in placed))

    def test_workbench_uses_diagonal_air_when_four_adjacent_cells_blocked(self):
        class NarrowStair(FakeMC):
            def call(self, endpoint, body=None, *, method="POST"):
                if endpoint == "/place" and "x" not in (body or {}):
                    self.calls.append((endpoint, copy.deepcopy(body), method))
                    return {"ok": False, "error": {"code": "no_support"}}
                return super().call(endpoint, body, method=method)

        fake = NarrowStair({"oak_log": 3}, get_blocks={(1, 64, 1): "air"})
        out = sr.craft_chain(fake, obs(), {"item": "wooden_pickaxe", "count": 1})
        self.assertTrue(out["ok"], out)
        self.assertTrue(any(path == "/place" and body.get("x") == 1 and
                            body.get("z") == 1 for path, body, _ in fake.calls))

    def test_stone_pickaxe_from_logs(self):
        fake = FakeMC({"oak_log": 3, "cobblestone": 3})
        out = sr.craft_chain(fake, obs(), {"item": "stone_pickaxe", "count": 1})
        self.assertTrue(out["ok"], out)
        self.assertEqual(fake.stock["stone_pickaxe"], 1)
        self.assertEqual(fake.stock["crafting_table"], 1)  # reclaim locally placed table
        self.assertIn("/place", [c[0] for c in fake.calls])
        place_at = next(i for i, c in enumerate(fake.calls) if c[0] == "/place")
        final_craft = next(i for i, c in enumerate(fake.calls)
                           if c[0] == "/craft" and c[1]["item"] == "stone_pickaxe")
        self.assertLess(place_at, final_craft)
        self.assertNotIn("/recipe/lookup", [c[0] for c in fake.calls])

    def test_missing_raw_materials(self):
        fake = FakeMC({"oak_log": 3})
        out = sr.craft_chain(fake, obs(), {"item": "stone_pickaxe", "count": 1})
        self.assertFalse(out["ok"])
        self.assertEqual(out["error"], "missing_materials")
        self.assertEqual(out["progress"]["deficits"].get("cobblestone"), 3)
        self.assertNotIn("/craft", [c[0] for c in fake.calls])

    def test_iron_pickaxe_missing_ingot_reports_deficit_not_recipe_cycle(self):
        fake = FakeMC({"iron_ingot": 2, "stick": 2, "crafting_table": 1})
        out = sr.craft_chain(fake, obs(), {"item": "iron_pickaxe"})
        self.assertEqual(out["error"], "missing_materials")
        self.assertEqual(out["progress"]["deficits"].get("iron_ingot"), 1)
        self.assertIn("iron_ore", out["progress"]["next_step_hint"])
        self.assertNotIn("/craft", [c[0] for c in fake.calls])

    def test_iron_pickaxe_crafts_once_three_ingots_present(self):
        fake = FakeMC({"iron_ingot": 3, "stick": 2, "crafting_table": 1})
        out = sr.craft_chain(fake, obs(), {"item": "iron_pickaxe"})
        self.assertTrue(out["ok"], out)
        self.assertEqual(fake.stock["iron_pickaxe"], 1)

    def test_reuses_existing_workbench(self):
        fake = FakeMC({"oak_log": 2, "cobblestone": 3},
                      [{"name": "crafting_table", "pos": [5, 64, 0], "dist": 5}])
        out = sr.craft_chain(fake, obs(), {"item": "stone_pickaxe", "count": 1})
        self.assertTrue(out["ok"], out)
        self.assertNotIn("/place", [c[0] for c in fake.calls])
        self.assertIn("/move_to", [c[0] for c in fake.calls])


class TestSmelt(unittest.TestCase):
    def test_reflex_eats_last_raw_food_before_furnace_placement(self):
        fake = FakeMC({"porkchop": 1, "furnace": 1, "coal": 1})
        def hungry_reflex():
            fake.stock["porkchop"] = 0
            return [{"kind": "eat_food", "ok": True}]
        out = sr.smelt_item(fake, obs(), {"input_item": "porkchop", "count": 1},
                            reflex_cb=hungry_reflex)
        self.assertFalse(out["ok"], out)
        self.assertEqual(out["progress"].get("detail"), "missing_raw_materials")
        self.assertEqual(fake.stock["furnace"], 1)
        self.assertNotIn("/place", [call[0] for call in fake.calls])
        self.assertNotIn("/window/act", [call[0] for call in fake.calls])
        self.assertEqual(out["progress"]["fuel_used"], {})

    def test_missing_raw_input_does_not_place_new_furnace(self):
        fake = FakeMC({"furnace": 1, "coal": 1})
        out = sr.smelt_item(fake, obs(), {"input_item": "raw_iron", "count": 1})
        self.assertFalse(out["ok"], out)
        self.assertEqual(out["progress"].get("detail"), "missing_raw_materials")
        self.assertEqual(fake.stock["furnace"], 1)
        self.assertNotIn("/place", [call[0] for call in fake.calls])

    def test_preloaded_furnace_input_works_without_inventory_raw_input(self):
        fake = FakeMC({}, [{"name": "furnace", "pos": [1,64,0], "dist": 1}])
        fake.furnace["input"] = [{"name": "raw_iron", "count": 1}]
        fake.furnace["fuel"] = [{"name": "coal", "count": 1}]
        fake.smelt_enabled = True
        with patch.object(sr.time, "sleep", lambda _: None):
            out = sr.smelt_item(fake, obs(), {"input_item": "raw_iron", "count": 1})
        self.assertTrue(out["ok"], out)
        self.assertEqual(fake.stock["iron_ingot"], 1)

    def test_raw_food_recipe_alias_uses_actual_inventory_item(self):
        for item in ("beef", "porkchop", "chicken", "mutton", "cod", "salmon"):
            with self.subTest(item=item):
                fake = FakeMC({item: 1, "birch_planks": 1},
                              [{"name": "furnace", "pos": [1, 64, 0], "dist": 1}])
                fake.smelt_enabled = True
                with patch.object(sr.time, "sleep", lambda _: None):
                    out = sr.smelt_item(fake, obs(),
                                        {"input_item": "raw_" + item, "count": 1})
                self.assertTrue(out["ok"], out)
                self.assertEqual(fake.stock[sr._SMELTS[item]], 1)
                ops = [op for endpoint, body, _ in fake.calls if endpoint == "/window/act"
                       for op in body["ops"]]
                self.assertIn({"op": "put", "item": item, "count": 1,
                               "to": "input"}, ops)

    def test_canonical_raw_ore_id_is_not_renamed(self):
        fake = FakeMC({"raw_iron": 2, "coal": 1},
                      [{"name": "furnace", "pos": [1, 64, 0], "dist": 1}])
        fake.smelt_enabled = True
        with patch.object(sr.time, "sleep", lambda _: None):
            out = sr.smelt_item(fake, obs(), {"input_item": "raw_iron", "count": 2})
        self.assertTrue(out["ok"], out)
        self.assertEqual(fake.stock["iron_ingot"], 2)
        ops = [op for endpoint, body, _ in fake.calls if endpoint == "/window/act"
               for op in body["ops"]]
        self.assertIn({"op": "put", "item": "raw_iron", "count": 2,
                       "to": "input"}, ops)

    def test_furnace_gui_and_reflex_polling(self):
        fake = FakeMC({"raw_iron": 2, "coal": 1},
                      [{"name": "furnace", "pos": [1, 64, 0], "dist": 1}])
        fake.smelt_enabled = True
        safety_calls = []
        with patch.object(sr.time, "sleep", lambda _: None):
            out = sr.smelt_item(fake, obs(), {"input_item": "raw_iron", "count": 2,
                                                  "fuel_item": None},
                                reflex_cb=lambda: safety_calls.append(True) or [])
        self.assertTrue(out["ok"], out)
        self.assertEqual(fake.stock["iron_ingot"], 2)
        self.assertGreaterEqual(len(safety_calls), 2)
        self.assertIn("/window/view", [c[0] for c in fake.calls])
        ops = [c[1]["ops"] for c in fake.calls if c[0] == "/window/act"]
        self.assertTrue(any(o["op"] == "put" and o["to"] == "fuel" for line in ops for o in line))
        self.assertTrue(any(o["op"] == "take" and o["from"] == "output" for line in ops for o in line))

    def test_furnace_missing_cobblestone_returns_deficits(self):
        fake = FakeMC({"raw_iron": 1, "coal": 1, "oak_log": 2})
        out = sr.smelt_item(fake, obs(), {"input_item": "raw_iron", "count": 1,
                                             "fuel_item": None})
        self.assertFalse(out["ok"])
        self.assertEqual(out["error"], "missing_materials")
        self.assertEqual(out["progress"]["deficits"].get("cobblestone"), 8)

    def test_reflex_cancels_before_furnace_write(self):
        fake = FakeMC({"raw_iron": 1, "coal": 1},
                      [{"name": "furnace", "pos": [1, 64, 0], "dist": 1}])
        out = sr.smelt_item(fake, obs(), {"input_item": "raw_iron", "count": 1},
                            reflex_cb=lambda: [{"severity": "critical"}])
        self.assertEqual(out["error"], "interrupted_by_danger")
        self.assertNotIn("/window/act", [c[0] for c in fake.calls])

    def test_existing_furnace_fuel_reused(self):
        fake = FakeMC({"raw_iron": 2},
                      [{"name": "furnace", "pos": [1, 64, 0], "dist": 1}])
        fake.furnace["fuel"] = [{"name": "coal", "count": 1}]
        fake.smelt_enabled = True
        with patch.object(sr.time, "sleep", lambda _: None):
            out = sr.smelt_item(fake, obs(), {"input_item": "raw_iron", "count": 2})
        self.assertTrue(out["ok"], out)
        acts = [c[1]["ops"] for c in fake.calls if c[0] == "/window/act"]
        self.assertFalse(any(op["op"] == "put" and op["to"] == "fuel"
                             for ops in acts for op in ops))


class TestMine(unittest.TestCase):
    def test_v5_requested_stone_collection_is_not_limited_by_v4_recipe(self):
        fake = FakeMC({"wooden_pickaxe": 1, "cobblestone": 3},
                      [{"name": "stone", "pos": [x, 64, 0], "dist": x}
                       for x in (1, 2, 3)])
        fake._agent_v4_stage = "stone_tools"
        wanted = {**obs(), "_v5_mode": True}
        result = sr.gather_block(fake, wanted,
                                 {"block_types": ["stone"], "count": 1})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["progress"]["gained"].get("cobblestone"), 1)
        self.assertNotIn("recipe_stone_cap", result["progress"])

    def test_v5_mining_ignores_v4_stone_recipe_quota(self):
        fake = FakeMC({"stone_pickaxe": 1, "cobblestone": 16})
        fake._agent_v4_stage = "stone_tools"
        out = sr.mine_down(fake, obs({"_v5_mode": True}), {"target_y": 60, "steps": 2})
        self.assertTrue(out["ok"], out)
    def test_stone_or_higher_pickaxes_pass_deep_mining_guard(self):
        for pickaxe in ("stone_pickaxe", "iron_pickaxe", "diamond_pickaxe",
                        "netherite_pickaxe"):
            with self.subTest(pickaxe=pickaxe):
                fake = FakeMC({pickaxe: 1, "cobblestone": 3})
                state = obs()
                state["player"]["pos"] = [0.5, 54.0, 0.5]
                out = sr.mine_down(fake, state, {"target_y": 32, "steps": 1})
                self.assertTrue(out["ok"], out)
                self.assertNotEqual(out["error"], "craft_stone_pickaxe_before_deeper_mining")

    def test_target_depth_has_priority_over_early_horizontal_tunnel(self):
        fake = FakeMC({"stone_pickaxe": 1})
        state = obs()
        state["player"].update(pos=[0.5,40.0,0.5], terrain={"state":"underground"})
        out = sr.mine_down(fake, state, {"target_y": 32, "steps": 2})
        self.assertTrue(out["ok"], out)
        self.assertNotEqual(out["progress"].get("mode"), "horizontal_tunnel")
        self.assertLess(out["progress"]["lowest_y"], 40)

    def test_two_by_two_empty_cells_never_claim_tunnel_success(self):
        pocket = {(0, 0), (0, 1), (1, 0), (1, 1)}
        outside = {(x + dx, z + dz) for x, z in pocket
                   for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))}
        outside -= pocket
        blocks = {(x, y, z): "air" for x, z in pocket for y in (32, 33)}
        blocks.update({(x, 31, z): "lava" for x, z in outside})
        fake = FakeMC({"stone_pickaxe": 1}, get_blocks=blocks)
        state = obs()
        state["player"]["pos"] = [0.5, 32.0, 0.5]
        out = sr.mine_down(fake, state, {"target_y": 32, "steps": 10})
        self.assertFalse(out["ok"], out)
        self.assertEqual(out["error"], "action_unverified")
        self.assertEqual(out["progress"]["dug_blocks"], 0)
        self.assertLess(out["progress"]["net_displacement"], 2)
        self.assertNotIn("/dig", [c[0] for c in fake.calls])

    def test_nearby_coal_does_not_end_new_tunnel_after_one_step(self):
        fake = FakeMC({"stone_pickaxe": 1}, [
            {"name": "coal_ore", "pos": [0, 34, 1], "dist": 2}])
        state = obs()
        state["player"]["pos"] = [0.5, 32.0, 0.5]
        out = sr.mine_down(fake, state, {"target_y": 32, "steps": 4})
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["progress"]["steps_completed"], 4)
        self.assertGreater(out["progress"]["net_displacement"], 2)

    def test_exposed_nearby_iron_ore_mined_within_tunnel(self):
        fake = FakeMC({"stone_pickaxe": 1},
                      [{"name": "iron_ore", "pos": [1, 33, 1], "dist": 2}],
                      get_blocks={(1, 33, 1): "iron_ore",
                                  (0, 33, 1): "stone",
                                  (0, 32, 1): "stone"})
        state = obs()
        state["player"]["pos"] = [0.5, 32.0, 0.5]
        out = sr.mine_down(fake, state, {"target_y": 32, "steps": 4})
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["progress"]["gained"].get("raw_iron"), 1)
        self.assertIn([1, 33, 1],
                      [c[1]["pos"] for c in fake.calls if c[0] == "/dig"])

    def test_failed_nearby_ore_dig_uses_shared_unreachable_cache(self):
        class BlockedOreMC(FakeMC):
            def call(self, endpoint, body=None, *, method="POST"):
                if endpoint == "/dig" and body["pos"] == [1, 33, 1]:
                    self.calls.append((endpoint, copy.deepcopy(body), method))
                    return {"ok": False, "error": {"code": "blocked_by_wall"}}
                return super().call(endpoint, body, method=method)
        fake = BlockedOreMC({"stone_pickaxe": 1},
                            [{"name": "iron_ore", "pos": [1, 33, 1], "dist": 2}],
                            get_blocks={(1, 33, 1): "iron_ore",
                                        (0, 33, 1): "stone",
                                        (0, 32, 1): "stone"})
        state = obs()
        state["player"]["pos"] = [0.5, 32.0, 0.5]
        sr.mine_down(fake, state, {"target_y": 32, "steps": 3})
        self.assertTrue(sr.cache_for(fake).block_blocked("iron_ore", [1, 33, 1]))

    def test_lava_stops_without_digging(self):
        fake = FakeMC(get_blocks={
            (0, 63, 1): "lava", (0, 63, -1): "lava",
            (1, 63, 0): "lava", (-1, 63, 0): "lava"})
        out = sr.mine_down(fake, obs(), {"target_y": 55, "steps": 4})
        self.assertFalse(out["ok"])
        self.assertEqual(out["error"], "hazard_detected")
        self.assertNotIn("/dig", [c[0] for c in fake.calls])

    def test_stair_mines_forward_not_own_feet(self):
        fake = FakeMC({"wooden_pickaxe": 1},
                      get_blocks={(0, 62, 1): "stone", (0, 63, 1): "stone",
                                      (0, 64, 1): "stone", (0, 65, 1): "stone"})
        out = sr.mine_down(fake, obs(), {"target_y": 63, "steps": 1})
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["progress"]["steps_completed"], 1)
        self.assertEqual(len([c for c in fake.calls if c[0] == "/dig"]), 3)
        self.assertTrue(all(c[1]["pos"][2] == 1 for c in fake.calls if c[0] == "/dig"))
        self.assertEqual(out["progress"]["gained"].get("cobblestone"), 3)

    def test_mine_down_refuses_underwater_start(self):
        state = obs()
        state["player"]["submerged"] = True
        fake = FakeMC({"wooden_pickaxe": 1})
        out = sr.mine_down(fake, state, {"target_y": 56, "steps": 6})
        self.assertEqual(out["error"], "hazard_detected")
        self.assertNotIn("/dig", [x[0] for x in fake.calls])

    def test_mine_down_blocks_water_ahead(self):
        fake = FakeMC({"wooden_pickaxe": 1},
                      get_blocks={
                          (0, 63, 1): "water", (0, 63, -1): "water",
                          (1, 63, 0): "water", (-1, 63, 0): "water"})
        out = sr.mine_down(fake, obs(), {"target_y": 56, "steps": 6})
        self.assertEqual(out["error"], "hazard_detected")
        self.assertNotIn("/dig", [x[0] for x in fake.calls])

    def test_mine_down_chooses_dry_direction_away_from_river(self):
        fake = FakeMC({"wooden_pickaxe": 1},
                      get_blocks={(0, 63, 1): "water"})
        out = sr.mine_down(fake, obs(), {"target_y": 63, "steps": 1})
        self.assertTrue(out["ok"], out)
        dug = [c[1]["pos"] for c in fake.calls if c[0] == "/dig"]
        self.assertTrue(dug)
        self.assertTrue(all(p[2] != 1 for p in dug))

    def test_mine_down_looks_ahead_for_second_step_water(self):
        fake = FakeMC({"wooden_pickaxe": 1},
                      get_blocks={(0, 62, 2): "water"})
        out = sr.mine_down(fake, obs(), {"target_y": 61, "steps": 2})
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["progress"]["initial_safe_stair_depth"], 2)
        dug = [c[1]["pos"] for c in fake.calls if c[0] == "/dig"]
        self.assertTrue(dug)
        self.assertTrue(all(p[2] == 0 for p in dug))

    def test_mine_down_avoids_water_on_fourth_stair(self):
        fake = FakeMC({"wooden_pickaxe": 1},
                      get_blocks={(0, 60, 4): "water"})
        out = sr.mine_down(fake, obs(), {"target_y": 60, "steps": 4})
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["progress"]["initial_safe_stair_depth"], 4)
        dug = [c[1]["pos"] for c in fake.calls if c[0] == "/dig"]
        self.assertTrue(all(p[2] == 0 for p in dug))

    def test_unsupported_stair_is_safe(self):
        fake = FakeMC(get_blocks={
            (0, 62, 1): "air", (0, 62, -1): "air",
            (1, 62, 0): "air", (-1, 62, 0): "air"})
        out = sr.mine_down(fake, obs(), {"target_y": 55})
        self.assertEqual(out["error"], "action_unverified")

    def test_ore_discovery_returns_for_upper_layer(self):
        fake = FakeMC({"wooden_pickaxe": 1},
                      blocks=[{"name": "iron_ore", "pos": [1, 63, 2], "dist": 2}])
        out = sr.mine_down(fake, obs(), {"target_y": 55, "steps": 2})
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["progress"]["discovered_ores"],
                         {"iron_ore": [[1, 63, 2]]})
        self.assertEqual(out["progress"]["steps_completed"], 1)


if __name__ == "__main__":
    unittest.main()


class CharcoalProcessingTests(unittest.TestCase):
    def test_log_can_smelt_to_charcoal_with_default_count_and_plank_fuel(self):
        w=FakeMC({"jungle_log":1,"jungle_planks":2},
                 [{"name":"furnace","pos":[1,64,0],"dist":1}])
        w.smelt_enabled=True
        with patch.object(sr.time,"sleep",lambda _:None):
            out=sr.smelt_item(w,obs(),{"input_item":"jungle_log"})
        self.assertTrue(out["ok"],out)
        self.assertEqual(w.stock["charcoal"],1)
        self.assertEqual(w.stock["jungle_log"],0)
        self.assertEqual(out["progress"]["fuel_used"],{"jungle_planks":1})

    def test_only_log_is_reserved_not_consumed_as_fuel(self):
        w=FakeMC({"jungle_log":1},[{"name":"furnace","pos":[1,64,0],"dist":1}])
        r=sr.smelt_item(w,obs(),{"input_item":"jungle_log","count":1})
        self.assertFalse(r["ok"],r)
        self.assertEqual(w.stock["jungle_log"],1)
        self.assertNotIn("/window/act",[p for p,_,_ in w.calls])
        self.assertNotIn("/craft",[p for p,_,_ in w.calls])

    def test_nether_wood_not_used_as_charcoal_input_or_fuel(self):
        self.assertNotIn("crimson_stem",sr._SMELTS)
        self.assertNotIn("warped_log",sr._SMELTS)
        from collections import Counter
        self.assertEqual(sr._fuel(Counter({"crimson_planks":8,"warped_stem":3}),1),(None,0))
