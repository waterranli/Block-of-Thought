"""Frozen V5 skill entrypoints remain compatible after module extraction."""
import unittest

from . import combat, craft_smelt, mine_down, nav, resource_access
from . import skills_resource, skills_world, water_escape, world_interact, world_runtime
from .schema import CANONICAL_ERRORS, SKILL_NAMES


class ModuleLayoutTests(unittest.TestCase):
    def test_world_exports_reference_extracted_executors(self):
        self.assertIs(skills_world._Execution, world_runtime._Execution)
        self.assertIs(skills_world._navigate, nav._navigate)
        self.assertIs(skills_world._dry_segment, nav._dry_segment)
        self.assertIs(skills_world._swim_ashore, water_escape._swim_ashore)
        self.assertIs(skills_world.combat_engage, combat.combat_engage)
        self.assertIs(skills_world.interact_world, world_interact.interact_world)
        self.assertIs(skills_world.scan_surroundings, world_interact.scan_surroundings)

    def test_resource_exports_reference_extracted_executors(self):
        self.assertIs(skills_resource.craft_chain, craft_smelt.craft_chain)
        self.assertIs(skills_resource.smelt_item, craft_smelt.smelt_item)
        self.assertIs(skills_resource.mine_down, mine_down.mine_down)
        self.assertIs(skills_resource._access_plans, resource_access._access_plans)

    def test_eight_skill_and_error_contract_remains_frozen(self):
        registered = set(skills_world.WORLD_SKILLS) | set(skills_resource.RESOURCE_SKILLS)
        self.assertEqual(registered, set(SKILL_NAMES))
        self.assertEqual(len(registered), 8)
        self.assertEqual(len(CANONICAL_ERRORS), 8)
        for name, function in (*skills_world.WORLD_SKILLS.items(),
                               *skills_resource.RESOURCE_SKILLS.items()):
            self.assertTrue(callable(function), name)


if __name__ == "__main__":
    unittest.main()
