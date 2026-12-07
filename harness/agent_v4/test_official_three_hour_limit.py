"""Official runs may last three hours, but never be unbounded."""
import unittest
from unittest.mock import patch

from agent_v4 import gate_cli


class _ReachedAuthBoundary(Exception):
    pass


class ThreeHourOfficialLimitTests(unittest.TestCase):
    def test_three_hour_official_run_reaches_authentication(self):
        # Halt before any login or actual game activity.
        with patch.object(gate_cli, "official_credentials",
                          side_effect=_ReachedAuthBoundary):
            with self.assertRaises(_ReachedAuthBoundary):
                gate_cli.main(["--official", "--max-seconds", "10800",
                               "--max-actions", "3000"])

    def test_official_still_rejects_more_than_three_hours(self):
        with self.assertRaises(SystemExit):
            gate_cli.main(["--official", "--max-seconds", "10801"])

    def test_official_still_rejects_unbounded_time(self):
        with self.assertRaises(SystemExit):
            gate_cli.main(["--official", "--no-time-limit"])


if __name__ == "__main__":
    unittest.main()
