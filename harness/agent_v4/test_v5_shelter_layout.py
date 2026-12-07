"""V5 shelter module layout preserves clean imports and confirms V4 blueprint retirement."""
import importlib.util
import subprocess
import sys
import unittest

from . import shelter, shelter_emergency, shelter_geometry, shelter_hillside


class ShelterLayoutTests(unittest.TestCase):
    def test_v5_shelter_exports_are_original_functions(self):
        self.assertIs(shelter.emergency_space, shelter_geometry.emergency_space)
        self.assertIs(shelter._emergency_burrow, shelter_emergency._emergency_burrow)
        self.assertIs(shelter.emerge_emergency, shelter_emergency.emerge_emergency)
        self.assertIs(shelter.setup_shelter, shelter_emergency.setup_shelter)
        self.assertIs(shelter._try_hillside_shelter, shelter_hillside._try_hillside_shelter)

    def test_legacy_v4_blueprint_and_night_hijack_retired(self):
        self.assertIsNone(importlib.util.find_spec("agent_v4.shelter_blueprint"))
        self.assertIsNone(importlib.util.find_spec("agent_v4.shelter_construction"))
        for removed in ("night_gather", "night_move", "night_action_allowed", "night_context"):
            self.assertFalse(hasattr(shelter, removed), removed)

    def test_direct_submodule_imports_do_not_cycle(self):
        for module in ("shelter", "shelter_geometry", "shelter_emergency", "shelter_hillside"):
            with self.subTest(module=module):
                cmd = [sys.executable, "-c", f"import agent_v4.{module}"]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=2)
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
