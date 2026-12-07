"""Regression checks for merged official duration and site probe limits."""
import contextlib
import io
import time
import unittest
from unittest.mock import patch

from agent_v4.gate_cli import main


class IntegrationBoundaries(unittest.TestCase):
    def test_official_accepts_bounded_60_minutes(self):
        with patch("agent_v4.gate_cli.official_credentials",
                   side_effect=RuntimeError("checked_credentials")):
            with self.assertRaisesRegex(RuntimeError, "checked_credentials"):
                main(["--official", "--max-seconds", "3600",
                      "--expected-server", "survivaltest"])

    def test_official_rejects_over_three_hours_or_unlimited_duration(self):
        for args in (["--max-seconds", "10801"], ["--no-time-limit"]):
            with self.subTest(args=args), patch(
                    "agent_v4.gate_cli.official_credentials") as auth:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(["--official", "--expected-server", "survivaltest", *args])
                auth.assert_not_called()


if __name__ == "__main__":
    unittest.main()
