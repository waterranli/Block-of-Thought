"""Regression for old elevated shaft entries contaminating new mining sites."""
import unittest

from agent_v4.shaft_route import ensure_shaft, note_stair, return_targets


class ShaftEntrances(unittest.TestCase):
    def test_new_lower_entrance_far_away_replaces_old_route(self):
        class MC:
            pass

        mc = MC()
        old = ensure_shaft(mc, [15.5, 81, -6130.5], "overworld")
        self.assertTrue(note_stair(mc, [15, 81, -6131], [16, 80, -6131], (1, 0)))
        # A distant underground movement must not reset the entry; this
        # replacement is an explicitly observed new surface entrance.
        new = ensure_shaft(mc, [8.5, 73, -6090.5], "overworld", surface_entry=True)
        self.assertIsNot(old, new)
        self.assertEqual(new["entry_pos"], [8, 73, -6091])
        self.assertEqual(new["waypoints"], [[8, 73, -6091]])
        self.assertTrue(note_stair(mc, [8, 73, -6091], [9, 72, -6091], (1, 0)))
        self.assertEqual(return_targets(mc, [9.5, 72, -6090.5]), [[8, 73, -6091]])

    def test_continuing_attached_stair_does_not_reset(self):
        class MC:
            pass

        mc = MC()
        route = ensure_shaft(mc, [8.5, 73, -6090.5], "overworld")
        self.assertTrue(note_stair(mc, [8, 73, -6091], [9, 72, -6091], (1, 0)))
        self.assertIs(ensure_shaft(mc, [9.5, 72, -6090.5], "overworld"), route)


if __name__ == "__main__":
    unittest.main()
