"""A dirt shaft must be able to fund its own emergency roof safely."""
import unittest
import math
from collections import Counter
from pathlib import Path
import tempfile

from agent_v4.shelter import _emergency_burrow
from agent_v4.skills_world import _Execution


class SoilShaftWorld:
    def __init__(self, *, soil="dirt", pickup=True, stock=0, health=20,
                 on_fire=False, time_of_day=16000):
        self.blocks = {}
        self.soil = soil
        self.pickup = pickup
        self.stock = Counter({"dirt": stock})
        self.pos = [8.5, 59.0, -6119.5]
        self.calls = []
        self.health, self.on_fire = health, on_fire
        self.time_of_day = time_of_day

    def block(self, q):
        if q in self.blocks:
            return self.blocks[q]
        if q[1] >= 59:
            return "air"
        if q[0] == 8 and q[2] == -6120 and q[1] in (56, 57, 58):
            return self.soil
        return "dirt"

    def call(self, path, body=None, method="POST"):
        self.calls.append((path, body))
        if path == "/get_block":
            return {"result": {"name": self.block(tuple(body["pos"]))}}
        if path == "/status":
            return {"result": {"pos": self.pos[:], "time_of_day": self.time_of_day,
                               "dimension": "overworld", "alive": True, "ready": True,
                               "health": self.health, "food": 20,
                               "on_fire": self.on_fire}}
        if path == "/inventory":
            return {"result": {"items": [{"name": n, "count": v}
                                         for n, v in self.stock.items() if v > 0]}}
        if path == "/equip":
            assert self.stock[body["item"]] > 0
            return {"result": {}}
        if path == "/dig":
            q = tuple(body["pos"])
            n = self.block(q)
            assert n not in ("air", "water", "lava")
            self.blocks[q] = "air"
            if body.get("collect") and self.pickup and n in (
                    "dirt", "grass_block", "coarse_dirt", "podzol", "mycelium"):
                self.stock["dirt"] += 1
            if q[1] == 56:
                self.pos = [8.5, 56.0, -6119.5]
            return {"result": {"dug": True}}
        if path == "/place":
            q = body["x"], body["y"], body["z"]
            assert self.stock[body["item"]] > 0
            assert self.block(q) == "air"
            self.blocks[q] = body["item"]
            self.stock[body["item"]] -= 1
            return {"result": {"placed": True}}
        raise AssertionError(path)


class EmergencySelfFundingTests(unittest.TestCase):
    def run_burrow(self, world):
        ex = _Execution(world, "interact_world", None)
        return _emergency_burrow(ex, world, [math.floor(v) for v in world.pos], {})

    def test_empty_inventory_dirt_shaft_collects_and_seals(self):
        world = SoilShaftWorld()
        result = self.run_burrow(world)
        self.assertTrue(result["ok"], result)
        digs = [body for path, body in world.calls if path == "/dig"]
        self.assertEqual(len(digs), 3)
        self.assertTrue(all(d["collect"] for d in digs))
        self.assertEqual(world.block((8, 58, -6120)), "dirt")
        self.assertEqual(world.stock["dirt"], 2)

    def test_low_health_alone_does_not_abort_emergency_seal(self):
        world = SoilShaftWorld(stock=1, health=3.33)
        result = self.run_burrow(world)
        self.assertTrue(result["ok"], result)
        self.assertTrue(any(path == "/place" for path, _ in world.calls))

    def test_daylight_shelter_still_checks_physical_danger(self):
        daylight = SoilShaftWorld(time_of_day=6000)
        result = self.run_burrow(daylight)
        self.assertTrue(result["ok"], result)
        self.assertTrue(any(path == "/dig" for path, _ in daylight.calls))
        self.assertTrue(any(path == "/place" for path, _ in daylight.calls))

        burning = SoilShaftWorld(time_of_day=6000, on_fire=True)
        rejected = self.run_burrow(burning)
        self.assertFalse(rejected["ok"])
        self.assertEqual(rejected["error"], "interrupted_by_danger")
        self.assertFalse(any(path in ("/dig", "/place") for path, _ in burning.calls))

    def test_completed_refuge_reloads_and_does_not_dig_deeper_on_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "shelter.json"
            first = SoilShaftWorld(stock=1)
            first._agent_v4_shelter_file = state
            self.assertTrue(self.run_burrow(first)["ok"])
            self.assertTrue(state.is_file())
            resumed = SoilShaftWorld(stock=first.stock["dirt"])
            resumed.pos = list(first.pos)
            resumed.blocks = dict(first.blocks)
            resumed._agent_v4_shelter_file = state
            result = self.run_burrow(resumed)
            self.assertTrue(result["ok"], result)
            self.assertFalse(any(path in ("/dig", "/place") for path, _ in resumed.calls))

    def test_active_fire_still_aborts_before_mutation(self):
        world = SoilShaftWorld(stock=1, health=20, on_fire=True)
        result = self.run_burrow(world)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "interrupted_by_danger")
        self.assertFalse(any(path in ("/dig", "/place") for path, _ in world.calls))

    def test_unknown_wet_shaft_rejected_before_dig(self):
        world = SoilShaftWorld(soil="water")
        result = self.run_burrow(world)
        self.assertFalse(result["ok"])
        self.assertEqual(result["progress"]["detail"], "emergency_shaft_not_diggable")
        self.assertFalse(any(path == "/dig" for path, _ in world.calls))

    def test_solid_removable_shaft_respects_actual_tool_availability(self):
        # Official shelter failures at two sites with cobblestone underfoot:
        # it is a valid shaft material with a pickaxe, not an exotic exception.
        mineable = SoilShaftWorld(soil="cobblestone",stock=3)
        mineable.stock["stone_pickaxe"] = 1
        good = self.run_burrow(mineable)
        self.assertTrue(good["ok"],good)
        self.assertEqual(sum(p=="/dig" for p,_ in mineable.calls),3)
        self.assertEqual(sum(p=="/equip" for p,_ in mineable.calls),3)

        for material,with_pick in (("cobblestone",False),("gravel",True),
                                   ("water",True),("bedrock",True)):
            with self.subTest(material=material,with_pick=with_pick):
                blocked = SoilShaftWorld(soil=material,stock=3)
                if with_pick:
                    blocked.stock["stone_pickaxe"] = 1
                fail = self.run_burrow(blocked)
                self.assertFalse(fail["ok"],fail)
                self.assertEqual(fail["progress"]["detail"],"emergency_shaft_not_diggable")
                self.assertFalse(any(p=="/dig" for p,_ in blocked.calls))

    def test_uncollected_drops_never_fake_a_roof(self):
        world = SoilShaftWorld(pickup=False)
        result = self.run_burrow(world)
        self.assertFalse(result["ok"])
        self.assertEqual(result["progress"]["detail"], "emergency_collected_cover_missing")
        self.assertFalse(any(path == "/place" for path, _ in world.calls))

    def test_preowned_dirt_keeps_existing_fast_dig_path(self):
        world = SoilShaftWorld(stock=1)
        result = self.run_burrow(world)
        self.assertTrue(result["ok"], result)
        self.assertFalse(any(body["collect"] for path, body in world.calls
                             if path == "/dig"))


if __name__ == "__main__":
    unittest.main()
