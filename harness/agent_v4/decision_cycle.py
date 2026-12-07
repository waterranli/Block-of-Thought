"""V5 LLM-first decision bridge: delegate directly to the policy."""
from __future__ import annotations

from .recorder import record_policy_decision


def choose_next_decision(runner, raw, compact, reflex_events):
    """Ask the policy directly using the compact state and spatial facts."""
    return record_policy_decision(runner.recorder, runner.step_count,
                                  runner.policy, compact)
