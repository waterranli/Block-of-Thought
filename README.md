# Block of Thought

An autonomous language-model agent for Minecraft Java Edition, with an LLM-first policy, high-level skills, spatial memory and bounded game API execution.

**Third place — Model Track, AI Agent for Minecraft competition (2026).** This is a cleaned post-competition code snapshot, not a claim of byte-identical competition reproducibility. The project is a team effort.

[中文说明](README_CN.md) | [Upstream Minecraft API](https://github.com/Zyzzyva0381/mc-agent-api)

## Architecture

```mermaid
flowchart LR
  A[Minecraft API] --> B[Observation and spatial memory]
  B --> C[LLM policy]
  C --> D[Eight high-level skills]
  D --> E[Safety and result verification]
  E --> A
```

The policy chooses `gather_block`, `craft_chain`, `smelt_item`, `mine_down`, `explore_move`, `combat_engage`, `interact_world` or `scan_surroundings`. The execution layer handles geometry, mining routes, tool selection, crafting and survival recovery; the policy receives structured outcomes rather than assuming success. The historical directory name `agent_v4` contains the evolved V5/V6 implementation.

## Quick start (Linux/macOS)

Python 3.11+ and a compatible Minecraft API deployment are required. Use a server and bot account you are permitted to automate. The upstream API server is not bundled. The local inference service is separate; see [deployment notes](docs/deployment.md).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/harness"
python -m unittest discover -s harness/agent_v4 -t harness -p 'test_*.py'
python -m agent_v4.run --help
```

Obtain a token using your own API deployment's login flow, save it in a regular owner-only file (`chmod 600`), then set `MC_API_URL`, `MC_TOKEN_FILE`, `MC_SERVER` and `MC_USERNAME` yourself. Run a read-only identity check before enabling game actions:

```bash
python -m agent_v4.run --api-url "$MC_API_URL" --token-file "$MC_TOKEN_FILE" \
  --expect-server "$MC_SERVER" --expect-username "$MC_USERNAME"
```

With a compatible local model server running, repeat the command with `--confirm-live-actions --provider local-qwen27b --max-seconds 600`. Actions remain bounded by time, decisions and API-action budgets. The runner borrows the token and does not log out the bot. Runtime traces may contain sensitive world/account information; do not publish them unreviewed.

## Model

A Qwen3.8-27B LoRA adapter was trained for the task. Model weights are deliberately not committed here; the separate model card/link will be added after release authorization and validation. No benchmark, raw training corpus, GGUF or full base weights are included.

## Release provenance and limitations

Source: Harness commit `5343874` (2026-12-05), descendant of `2ad4a7d`, plus the working-tree competition CLI and its regression test. This release adds a portable CLI and removes private experiment tooling and its three dependent test entries. The exact final match code and model hash have not yet been independently verified. Historical contest-specific runners are retained for reference, not the recommended entry point. Unit tests use mocks and do not establish live-world success or model quality. The model was designed around the accompanying policy prompt and skill schema; it is not a general-purpose Minecraft controller.

## License and attribution

Apache-2.0 for project-owned code; third-party materials retain their original licenses. See [third-party notices](THIRD_PARTY_NOTICES.md). Contributor attribution is to be finalized with the team before public release. This is not an official Minecraft product.
