"""Audit path isolation for local batch jobs and immutable code snapshots."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from shared.experiment_support import audit_dir


class AuditPathTests(unittest.TestCase):
    def test_batch_job_audit_path_is_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "jobs" / "smoke-01-a" / "audit"
            with patch.dict(os.environ, {
                "MC_BATCH_ROOT": d,
                "MC_EXPERIMENT_AUDIT_DIR": str(path),
            }):
                self.assertEqual(audit_dir(), path.resolve())
            self.assertTrue(path.is_dir())

    def test_other_batch_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            state = Path(d)
            for path in (
                state / "jobs" / "smoke-01-a" / "raw",
                state / "jobs" / "invalid.name" / "audit",
                state / "other" / "audit",
            ):
                with self.subTest(path=path), patch.dict(os.environ, {
                    "MC_BATCH_ROOT": d,
                    "MC_EXPERIMENT_AUDIT_DIR": str(path),
                }):
                    with self.assertRaisesRegex(ValueError, "audit_path_outside_runs"):
                        audit_dir()


if __name__ == "__main__":
    unittest.main()
