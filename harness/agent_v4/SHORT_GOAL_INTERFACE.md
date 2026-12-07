# V5 production `short_goal` mode

The production `V5TeacherPolicy` accepts two explicit keyword arguments:

```python
policy = V5TeacherPolicy(
    provider="local-qwen",  # or any normally supported production provider
    task_mode="short_goal",
    public_goal="获得一张工作台",
    memory_file=None,
    world_id=episode_id,
)
```

- `task_mode="survival"` remains the default. With no `public_goal`, the
  original V5 system prompt and prompt version are **unchanged**.
- `task_mode="short_goal"` requires one nonempty public goal (at most 300
  characters). Only that goal is included in the added, versioned production
  instruction block. The world setup, hidden Oracle, and answer never enter
  the model prompt.
- The existing eight Skill implementations, schema, reflexes, memory flow,
  runner and model adapter remain the production implementations.
- `policy.prompt_version` is suffixed with `+short-goal-v1`, so persistent
  working-memory files cannot silently cross task modes. Benchmark episodes
  should pass `memory_file=None` and distinct `world_id` values.
- `policy.prompt_sha256` hashes the complete production system prompt,
  including `public_goal`; `policy.model_prompt_sha256` also includes the
  local Qwen adapter's fixed output-format hint, when applicable. Both are
  recorded by the Benchmark agent-short result.
- The caller, **not the policy**, owns the wall-clock/action budget and the
  task completion check. Benchmark uses an independent Paper-side Oracle,
  never a policy self-assessment.

Run the focused offline tests with:

```bash
PYTHONPATH=harness runtime/python/bin/python -m unittest \
  agent_v4.test_v5_short_goal agent_v4.test_v5_llm_first
```

In Benchmark, start with `policy-check --harness-root <V5-worktree>` and
then a frozen Development L2 scenario on a dedicated fixture. Hold-out
scenarios must not be modified based on their results.
