"""V5.1 world-mechanism tests. All backends are in-memory; never touch a server."""
import json
import unittest
from unittest.mock import patch

from agent_v4.schema import SKILL_NAMES, CANONICAL_ERRORS, parse_skill_call
from agent_v4.skills_world import interact_world
from agent_v4.voxel_cache import voxels_for
from agent_v4.spatial_view import build_spatial_view
from shared.core import Minecraft


class TerrainMC:
    def __init__(self, *, obstacle="dirt", gap=False, roof="air", stock=None):
        self.pos = [0.5, 64.0, 0.5]
        self.blocks = {(1, 64, 0): obstacle, (1, 65, 0): obstacle,
                       (1, 66, 0): roof}
        if gap:
            self.blocks[1, 63, 0] = "air"
        self.stock = stock or {"cobblestone": 6, "wooden_shovel": 1}
        self.calls = []
        self.jumping = False

    def name(self, q):
        q = tuple(q)
        if q in self.blocks:
            return self.blocks[q]
        return "stone" if q[1] < 64 else "air"

    def call(self, path, body=None, method="POST"):
        body = body or {}
        self.calls.append((path, body))
        if path == "/status":
            return {"ok": True, "result": {"pos": list(self.pos), "ready": True}}
        if path == "/inventory":
            return {"ok": True, "result": {"items": [
                {"name": name, "count": n} for name, n in self.stock.items()]}}
        if path == "/get_block":
            return {"ok": True, "result": {"name": self.name(body["pos"])}}
        if path == "/dig":
            self.blocks[tuple(body["pos"])] = "air"
            return {"ok": True, "result": {"dug": "dirt"}}
        if path == "/place":
            self.blocks[tuple(body["pos"])] = body["item"]
            self.stock[body["item"]] -= 1
            return {"ok": True, "result": {"placed": body["item"]}}
        if path == "/move_to":
            self.pos = [body["x"], body["y"], body["z"]]
            return {"ok": True, "result": {"pos": list(self.pos)}}
        if path == "/posture":
            if body.get("jump") and not self.jumping:
                self.pos[1] += 1
                self.jumping = True
            if not body.get("jump"):
                self.jumping = False
            return {"ok": True, "result": {}}
        return {"ok": True, "result": {}}


def player_obs():
    return {"player": {"pos": [0.5, 64.0, 0.5], "health": 20,
                       "dimension": "overworld"}, "inventory": {
                           "cobblestone": 6, "wooden_shovel": 1}}


class TerrainActionTests(unittest.TestCase):
    def test_clear_passage_digs_two_high_and_verifies_move(self):
        mc = TerrainMC()
        res = interact_world(mc, player_obs(), {
            "action": "clear_passage", "direction": "east", "steps": 1})
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["progress"]["dug_blocks"], 2)
        self.assertEqual(res["progress"]["steps_completed"], 1)
        self.assertEqual(mc.pos, [1.5, 64, 0.5])
        self.assertEqual(sum(p == "/dig" for p, _ in mc.calls), 2)

    def test_clear_passage_stone_tool_lookup_handles_sparse_live_inventory(self):
        # Official run 20261129T045326Z step_idx=1: KeyError arose because
        # the tool selector indexed absent pickaxes in a sparse live dict.
        mc = TerrainMC(obstacle="stone", stock={"stone_pickaxe": 1})
        res = interact_world(mc, player_obs(), {
            "action": "clear_passage", "direction": "east", "steps": 1})
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["progress"]["dug_blocks"], 2)
        self.assertTrue(any(p == "/equip" and b.get("item") == "stone_pickaxe"
                            for p, b in mc.calls))
        no_tool = TerrainMC(obstacle="stone", stock={"dirt": 2})
        blocked = interact_world(no_tool, player_obs(), {
            "action": "clear_passage", "direction": "east"})
        self.assertFalse(blocked["ok"], blocked)
        self.assertEqual(blocked["error"], "need_better_tool")
        self.assertNotIn("/dig", [p for p, _ in no_tool.calls])

    def test_clear_passage_rejects_falling_roof_and_unremovable_blocks(self):
        for mc in (TerrainMC(roof="gravel"), TerrainMC(obstacle="bedrock")):
            with self.subTest(block=mc.name((1, 64, 0))):
                res = interact_world(mc, player_obs(), {
                    "action": "clear_passage", "direction": "east"})
                self.assertFalse(res["ok"], res)
                self.assertFalse(any(p in ("/dig", "/place", "/move_to")
                                     for p, _ in mc.calls))

    def test_clear_passage_fills_only_supported_floor(self):
        mc = TerrainMC(gap=True, obstacle="air")
        res = interact_world(mc, player_obs(), {
            "action": "clear_passage", "direction": "east"})
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["progress"]["placed_blocks"], 1)
        self.assertEqual(mc.name((1, 63, 0)), "cobblestone")
        mc = TerrainMC(gap=True, obstacle="air")
        mc.blocks[1, 62, 0] = "air"
        mc.blocks[0, 63, 0] = "air"
        res = interact_world(mc, player_obs(), {
            "action": "clear_passage", "direction": "east"})
        self.assertFalse(res["ok"])
        self.assertNotIn("/place", [p for p, _ in mc.calls])

    def test_pillar_up_requires_material_and_reports_real_height(self):
        mc = TerrainMC(obstacle="air", stock={"cobblestone": 6})
        res = interact_world(mc, player_obs(), {"action": "pillar_up", "height": 2})
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["progress"]["steps_completed"], 2)
        self.assertGreaterEqual(res["progress"]["climbed"], 2)
        self.assertEqual(sum(p == "/place" for p, _ in mc.calls), 2)
        empty = TerrainMC(obstacle="air", stock={"wooden_shovel": 1})
        res = interact_world(empty, player_obs(), {"action": "pillar_up", "height": 2})
        self.assertFalse(res["ok"], res)
        self.assertNotIn("/place", [p for p, _ in empty.calls])

    def test_pillar_up_preserves_verified_roof_cut_when_placement_is_blocked(self):
        # Official run 20261129T044239Z step10: a successful roof dig was
        # lost when a following jump/place failed with blocked_by_self.
        class CollisionWorld(TerrainMC):
            def call(self, path, body=None, method="POST"):
                if path == "/place":
                    self.calls.append((path, body))
                    raise RuntimeError("blocked_by_self")
                if path == "/posture" and not (body or {}).get("jump") and self.jumping:
                    # Without a placed support the jump falls back to earth.
                    self.pos[1]-=1
                return super().call(path, body, method)

        mc = CollisionWorld(obstacle="air")
        mc.blocks[0, 66, 0] = "dirt"
        for dx,dz in ((1,0),(-1,0),(0,1),(0,-1)):
            mc.blocks[dx,65,dz] = "bedrock"  # No safe stair escape.
        result = interact_world(mc, player_obs(),
                                {"action": "pillar_up", "height": 2})
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["error"], "blocked_or_unreachable")
        self.assertEqual(result["progress"]["vertical_placement_error"], "blocked_by_self")
        self.assertEqual(result["progress"]["detail"], result["progress"]["stair_error"])
        self.assertEqual(result["progress"]["ascent_method"], "lateral_stair")
        self.assertEqual(result["progress"]["dug_blocks"], 1)
        self.assertEqual(result["progress"]["dug_positions"], [[0, 66, 0]])
        self.assertEqual(mc.name((0, 66, 0)), "air")
        self.assertEqual(sum(p == "/place" for p, _ in mc.calls), 1,
                         "never retry an unknown write")

    def test_pillar_falls_back_to_verified_lateral_stair_under_api_self_collision(self):
        class CollisionWorld(TerrainMC):
            def call(self, path, body=None, method="POST"):
                if path == "/place":
                    self.calls.append((path, body))
                    raise RuntimeError("blocked_by_self")
                if path == "/posture" and not (body or {}).get("jump") and self.jumping:
                    self.pos[1]-=1
                return super().call(path, body, method)

        mc = CollisionWorld(obstacle="air",
                            stock={"cobblestone": 6, "stone_pickaxe": 1})
        mc.blocks[0,66,0] = "dirt"
        mc.blocks[1,64,0] = "stone"  # Adjacent natural step support.
        mc.blocks[1,65,0] = "stone"  # Removable head obstruction.
        for dx,dz in ((-1,0),(0,1),(0,-1)):
            mc.blocks[dx,65,dz] = "bedrock"
        result = interact_world(mc, player_obs(),
                                {"action": "pillar_up", "height": 2})
        self.assertTrue(result["ok"],result)
        self.assertEqual(result["progress"]["ascent_method"],"lateral_stair")
        self.assertGreaterEqual(result["progress"]["climbed"],1)
        self.assertGreater(result["progress"]["dug_blocks"],0)
        self.assertTrue(any(p=="/move_to" for p,_ in mc.calls))
        self.assertEqual(sum(p=="/place" and tuple((b or {}).get("pos", ()))==(0,64,0)
                             for p,b in mc.calls),1,
                         "never repeat the known self-colliding current cell")

    def test_pillar_reports_transient_jump_that_skipped_lateral_fallback(self):
        class UnsettledJump(TerrainMC):
            def call(self, path, body=None, method="POST"):
                if path == "/place":
                    self.calls.append((path, body))
                    raise RuntimeError("blocked_by_self")
                # Posture drop request does not imply that the server already
                # observed the bot land at the original coordinate.
                return super().call(path, body, method)

        mc = UnsettledJump(obstacle="air")
        result = interact_world(mc, player_obs(),
                                {"action": "pillar_up", "height": 2})
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["progress"]["vertical_placement_error"], "blocked_by_self")
        self.assertEqual(result["progress"]["fallback_skipped_reason"], "jump_position_unstable")
        self.assertIsNone(result["progress"]["stair_error"])
        self.assertEqual(result["progress"]["ascent_method"], "vertical_support")

    def test_schema_keeps_eight_top_level_skills_and_validates_new_actions(self):
        self.assertEqual(len(SKILL_NAMES), 8)
        self.assertEqual(len(CANONICAL_ERRORS), 8)
        for action, args in (("clear_passage", {"direction": "north", "steps": 4}),
                             ("pillar_up", {"height": 6})):
            decision, error = parse_skill_call({
                "reason": "verify", "skill": "interact_world",
                "args": {"action": action, **args}})
            self.assertIsNone(error, (action, error))
            self.assertEqual(decision["args"]["action"], action)
        for args in ({"action": "clear_passage", "direction": "north", "steps": 9},
                     {"action": "pillar_up", "height": 1},
                     {"action": "carve_shelter", "direction": "east", "seal": True},
                     {"action": "carve_shelter", "direction": "up"}):
            _, error = parse_skill_call({
                "reason": "verify", "skill": "interact_world", "args": args})
            self.assertIsNotNone(error, args)


class SharedVoxelTests(unittest.TestCase):
    def test_3d_observation_shares_known_cells_and_exposes_exact_edit_anchors(self):
        mc = Minecraft(base="http://127.0.0.1:8080")
        observations = [
            {"pos": [dx, 64 + dy, dz], "name": (
                "stone" if dy == -1 else
                "dirt" if dx == 1 and dz == 0 and dy in (0, 1) else "air")}
            for dx in (-1, 0, 1) for dz in (-1, 0, 1)
            for dy in (-1, 0, 1, 2)
        ]
        raw = {"visible_blocks": observations}
        spatial = build_spatial_view(mc, raw, [0.5, 64, 0.5], {}, [], probe=False)
        layers = spatial["local_3d"]["layers"]
        self.assertEqual(set(layers), {"-1", "0", "1", "2"})
        self.assertTrue(all(len(rows) == 3 and all(len(row) == 3 for row in rows)
                            for rows in layers.values()))
        self.assertEqual(layers["0"][1][2], "#")
        self.assertEqual(layers["1"][1][2], "#")
        self.assertEqual([d["pos"] for d in spatial["local_edit_hints"]["east"]["dig"]],
                         [[1, 64, 0], [1, 65, 0]])
        self.assertLessEqual(len(json.dumps(spatial, ensure_ascii=False, separators=(",", ":"))), 1400)
        self.assertEqual(mc.block_cache_hits, 0)

    def test_unobserved_overhead_is_not_misreported_as_open_sky(self):
        class NoProbe:
            def call(self, *args, **kwargs):
                raise AssertionError("no remote probes in observation-only pass")

        spatial = build_spatial_view(NoProbe(), {}, [0.5, 64, 0.5], {}, [], probe=False)
        self.assertEqual(spatial["vertical"]["overhead"], "overhead_unverified")
        self.assertEqual(spatial["vertical"]["above_2"]["block"], "unknown")
        self.assertEqual(spatial["local_3d"]["layers"]["2"][1][1], "?")

        roof = build_spatial_view(NoProbe(), {"visible_blocks": [
            {"pos": [0, 67, 0], "name": "stone"}]},
            [0.5, 64, 0.5], {}, [], probe=False)
        self.assertIn("solid_roof(stone, pos=[0, 67, 0])",
                      roof["vertical"]["overhead"])
        self.assertEqual(roof["vertical"]["above_2"],
                         {"pos": [0, 66, 0], "block": "unknown"})

    def test_observation_cache_not_api_payload_and_write_invalidates_neighbors(self):
        mc = Minecraft(base="http://127.0.0.1:8080")
        self.assertEqual(mc.block_cache_ttl, 15.0)
        view = voxels_for(mc)
        view.put([1, 64, 0], "dirt")
        self.assertEqual(view.get([1, 64, 0]), "dirt")

        class Response:
            ok = True
            status_code = 200

            def json(self):
                return {"ok": True, "result": {"name": world[0]}}

        world = ["dirt"]
        with patch.object(mc.session, "request", return_value=Response()) as call:
            full = mc.call("/get_block", {"pos": [1, 64, 0]})
            self.assertEqual(full["result"]["name"], "dirt")
            self.assertEqual(call.call_count, 1,
                             "name-only observations must not fabricate API metadata")
            mc.call("/get_block", {"pos": [1, 64, 0]})
            self.assertEqual(call.call_count, 1, "complete response is cached")
            view.put([2, 64, 0], "stone")
            mc.invalidate_block_cache((1, 64, 0))
            self.assertIsNone(view.get([1, 64, 0]))
            self.assertIsNone(view.get([2, 64, 0]))
            world[0] = "air"
            self.assertEqual(mc.call("/get_block", {"pos": [1, 64, 0]})["result"]["name"], "air")
            self.assertEqual(call.call_count, 2)

    def test_unknown_cells_stay_unknown(self):
        mc = Minecraft(base="http://127.0.0.1:8080")
        view = voxels_for(mc)
        view.warm({"visible_blocks": [{"pos": [0, 65, 0], "name": "stone"}]})
        self.assertEqual(view.get([0, 65, 0]), "stone")
        self.assertIsNone(view.get([0, 66, 0]))
        self.assertIsNone(view.get([float("nan"), 64, 0]))


if __name__ == "__main__":
    unittest.main()
