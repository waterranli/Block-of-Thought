"""Offline watchdog invariants: log parsing and bounded repeated-error alarms."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent_v4.watchdog import _read_new, death_alert, repeated_failure


def row(skill="craft_chain", args=None, error="action_unverified",
        detail="no_support", pos=(17.5, 72, -6117.5), ok=False):
    return {"compact_state": {"player": {"pos": list(pos)}},
            "parsed_decision": {"skill": skill, "args": args or {"item": "wooden_pickaxe"}},
            "skill_result": {"ok": ok, "error": error,
                             "progress": {"detail": detail}}}


class WatchdogTests(unittest.TestCase):
    def test_first_death_stops_live_run_without_waiting_for_second(self):
        self.assertEqual(death_alert([{"kind":"step_complete"}]),(None,False))
        self.assertEqual(death_alert([{"kind":"death_detected","count":1},
                                      {"kind":"ready"}]),(None,True))
        self.assertEqual(death_alert([{"kind":"death_detected","count":2}],ready_seen=True),
                         ({"reason":"bot_death","count":2},True))
        self.assertEqual(death_alert([{"kind":"ready"},
                                      {"kind":"death_detected","count":1}]),
                         ({"reason":"bot_death","count":1},True))

    def test_three_identical_station_failures_trigger(self):
        result = repeated_failure([row(), row(), row()])
        self.assertEqual(result["reason"], "repeated_failed_action")
        self.assertEqual(result["detail"], "no_support")

    def test_movement_or_new_plan_does_not_trigger(self):
        self.assertIsNone(repeated_failure([row(), row(pos=(22, 72, -6117)), row()]))
        self.assertIsNone(repeated_failure([row(), row(skill="explore_move"), row()]))
        self.assertIsNone(repeated_failure([row(), row(ok=True, error=None), row()]))

    def test_verified_night_burrow_digs_are_not_a_zero_progress_loop(self):
        rows=[row(skill="gather_block",args={"block_types":["stone"]},
                  detail="night_resource_prepared") for _ in range(3)]
        for i,step in enumerate(rows):
            step["skill_result"]["progress"].update(
                blocks_dug=2,night_prepared=True,night_cells=i+2)
        self.assertIsNone(repeated_failure(rows))
        for step in rows:
            step["skill_result"]["progress"]={"detail":"night_no_safe_extension"}
        self.assertEqual(repeated_failure(rows)["reason"],"repeated_failed_action")

    def test_complete_utf8_jsonl_rows_only(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            first = json.dumps({"kind": "waiting", "reason": "白天"}, ensure_ascii=False)
            second = json.dumps({"kind": "death_detected"})
            path.write_bytes((first + "\n" + second[:9]).encode())
            rows, offset = _read_new(path, 0)
            self.assertEqual(rows, [{"kind": "waiting", "reason": "白天"}])
            with path.open("ab") as dest:
                dest.write((second[9:] + "\n").encode())
            rows, _ = _read_new(path, offset)
            self.assertEqual(rows, [{"kind": "death_detected"}])


if __name__ == "__main__":
    unittest.main()
