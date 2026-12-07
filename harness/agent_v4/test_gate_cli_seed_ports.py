"""Approved local Gate endpoints must match the pinned seed-specific worlds."""
import unittest

from agent_v4.gate_cli import LOCAL_ENDPOINTS


class SeededGatePortTests(unittest.TestCase):
    def test_new_seed_has_only_fixed_loopback_paper_api_pairs(self):
        self.assertEqual(LOCAL_ENDPOINTS["http://127.0.0.1:19064/api/v1"],
                         (19064, 25664))
        self.assertEqual(LOCAL_ENDPOINTS["http://127.0.0.1:19084/api/v1"],
                         (19084, 25684))
        self.assertTrue(all(url.startswith("http://127.0.0.1:")
                            for url in LOCAL_ENDPOINTS))
        self.assertNotIn("http://0.0.0.0:19064/api/v1", LOCAL_ENDPOINTS)


if __name__ == "__main__":
    unittest.main()
