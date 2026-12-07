"""Agent V4 action-budget loop, including unattended-run safety checks."""
from __future__ import annotations

import threading
import time

from .recorder import summarize_run
from .policy_v5 import TeacherTransportUnavailable
try:
    from shared.core import Minecraft
except ImportError:
    from harness.shared.core import Minecraft


def run_agent_loop(agent, *, max_seconds, max_actions, stop_condition=None, summarize=None):
    begin = time.monotonic()
    agent.mc._agent_v4_run_deadline=begin+max_seconds
    no_time_limit = max_seconds == float("inf")
    continuous = no_time_limit and max_actions is None
    stalled_steps = 0
    teacher_fallbacks = 0
    transport_failures = 0
    stop_reason = None
    agent.wait_ready()
    agent._water_watch_stop.clear()
    if isinstance(agent.mc, Minecraft):
        agent._water_watch_thread = threading.Thread(
            target=agent._water_watch_loop, name="b4-water-watch", daemon=True)
        agent._water_watch_thread.start()
    try:
        while (time.monotonic()-begin < max_seconds
               and (max_actions is None or agent.step_count < max_actions)
               and not (stop_condition and stop_condition())):
            try:
                row = agent.step()
            except TeacherTransportUnavailable:
                transport_failures += 1
                agent.event("model_unavailable", step_idx=agent.step_count,
                            consecutive_failures=transport_failures)
                if transport_failures >= 2:
                    stop_reason = "model_unavailable"
                    agent.event("unattended_run_stopped", reason=stop_reason)
                    break
                time.sleep(min(3.0, transport_failures))
                continue
            transport_failures = 0
            if row is None:
                stalled_steps += 1
                if no_time_limit and not continuous and (stalled_steps >= 120 or
                                      agent.errors["invalid_token"] >= 3 or
                                      agent.errors["not_connected"] >= 3):
                    agent.event("unattended_run_stopped", reason="no_progress_or_auth_error")
                    stop_reason = "no_progress_or_auth_error"
                    break
                if continuous:
                    # Remain responsive to manual shutdown but avoid a tight
                    # error loop during an unavailable service.
                    if stalled_steps == 1 or stalled_steps % 120 == 0:
                        agent.recorder.log_event("continuous_recovery_wait", stalled_steps=stalled_steps)
                    time.sleep(min(5., max(1., agent.poll_s)*min(stalled_steps,5)))
                else:
                    time.sleep(min(1., agent.poll_s))
            else:
                stalled_steps = 0
                decision = row.get("parsed_decision") if isinstance(row, dict) else None
                if isinstance(decision, dict) and decision.get("fallback"):
                    teacher_fallbacks += 1
                    if no_time_limit and not continuous and teacher_fallbacks >= 15:
                        agent.event("unattended_run_stopped", reason="consecutive_teacher_fallback")
                        stop_reason = "consecutive_teacher_fallback"
                        break
                    if continuous and (teacher_fallbacks == 1 or teacher_fallbacks % 15 == 0):
                        agent.recorder.log_event("continuous_teacher_backoff", teacher_fallbacks=teacher_fallbacks)
                    backoff = min(30.0, max(0.0, float(getattr(agent, "poll_s", 0.5))) * (2 ** min(teacher_fallbacks, 6)))
                    if backoff > 0:
                        time.sleep(backoff)
                else:
                    teacher_fallbacks = 0
    except KeyboardInterrupt:
        stop_reason = "manual_stop"
    finally:
        if hasattr(agent.mc,"_agent_v4_run_deadline"):
            delattr(agent.mc,"_agent_v4_run_deadline")
        agent._water_watch_stop.set()
        if agent._water_watch_thread is not None:
            agent._water_watch_thread.join(timeout=3)
    return (summarize or summarize_run)(agent, begin, max_actions, stop_reason=stop_reason)
