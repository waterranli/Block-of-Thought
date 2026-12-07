# Block of Thought

[![Model Track — 3rd Place (2026)](https://img.shields.io/badge/AI%20Agent%20for%20Minecraft%202026-Model%20Track%203rd%20Place-gold)](#)
[![Hugging Face LoRA](https://img.shields.io/badge/Hugging%20Face-Block--of--Thought--27B--LoRA-yellow)](https://huggingface.co/waterma/Block-of-Thought-27B-LoRA)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**English** | [中文文档](README_CN.md)

**Block of Thought** is an autonomous LLM agent for **Minecraft Java Edition**, combining an **LLM-first policy**, **eight high-level semantic skills**, **spatial and long-term memory**, **closed-loop survival/result verification**, and a **two-stage distilled Qwen3.8-27B LoRA model** (`Q8_0` + MTP-3 local inference).

> 🏆 **3rd Place — Model Track**, *2026 AI Agent for Minecraft Competition*

---

## Key Highlights

- **LLM-First Control, Not Hardcoded Scripts**: All strategic decisions (resource progression, mining depth, crafting, combat, and recovery) are made directly by the language model in strict structured JSON (`thought`, `plan`, `memory`, `skill`, `args`).
- **8 High-Level Semantic Skills**: Bridges high-level reasoning with low-level Minecraft physics (`gather_block`, `craft_chain`, `smelt_item`, `mine_down`, `explore_move`, `combat_engage`, `interact_world`, `scan_surroundings`).
- **Closed-Loop Verification & Anti-Loop Recovery**: Every skill reports structured, verified outcomes (actual items gained, distance moved, error codes) rather than assuming success. Includes adaptive temperature sampling and multi-level loop detection (exact repeats, coarse action/coordinate drift, and zero-gain ping-pong cycles).
- **Compact Spatial & Working Memory**: Synthesizes 3D local block geometry, terrain safety, inventory, advancements, and persistent landmark notes into a compact observation budget optimized for local `llama.cpp` prompt caching.
- **Two-Stage Distilled 27B Model**: Fine-tuned on Qwen3.8-27B with LoRA (`r=32, alpha=64`) across attention, GDN, and MLP projections, deployed locally as `Q8_0` GGUF with Multi-Token Prediction (MTP-3) on a single 48 GB GPU.

---

## Architecture

```mermaid
flowchart LR
  A["Minecraft Java Server<br/>(mc-agent-api)"] --> B["Compact Observation &<br/>Spatial Memory"]
  B --> C["LLM-First Policy<br/>(Qwen3.8-27B LoRA)"]
  C --> D["8 High-Level<br/>Semantic Skills"]
  D --> E["Reflex Safety &<br/>Result Verification"]
  E --> A
```

*Note: The directory `harness/agent_v4` retains its historical module name and contains the evolved V5/V6 agent implementation.*

---

## Model Release

The accompanying LoRA adapter is released on Hugging Face:

- **Hugging Face**: [`waterma/Block-of-Thought-27B-LoRA`](https://huggingface.co/waterma/Block-of-Thought-27B-LoRA)
- **Base Model**: `Qwen/Qwen3.8-27B` (revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`)
- **Adapter Config**: LoRA `r=32`, `alpha=64`, `dropout=0.05` across 12 projection modules (`q/k/v/o_proj`, `in_proj_qkv/z/a/b`, `out_proj`, `gate/up/down_proj`)
- **Training Pipeline**: Two-stage QLoRA distillation — Stage 1 SFT on multi-episode teacher traces (`1,500` micro-steps) followed by Stage 2 high-purity annealing (`1,000` micro-steps, 1.0 epoch)
- **Local Serving**: Merged into `Q8_0` GGUF and served via `llama-server` with `--cache-prompt` and `--spec-type draft-mtp --spec-draft-n-max 3`

Model weights and raw training traces are intentionally kept out of this Git repository. See [docs/deployment.md](docs/deployment.md) for merging and local inference setup.

---

## Quick Start (Linux / macOS)

### Prerequisites
- Python 3.11+
- A compatible [mc-agent-api](https://github.com/Zyzzyva0381/mc-agent-api) Minecraft HTTP server and bot account that you are authorized to automate
- A local `llama.cpp` inference server (see [docs/deployment.md](docs/deployment.md))

### 1. Install and Run Offline Unit Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/harness"
python -m unittest discover -s harness/agent_v4 -t harness -p 'test_*.py'
python -m agent_v4.run --help
```

### 2. Verify Bot Identity (Read-Only)

Save your API token to an owner-only file (`chmod 600`) and set `MC_API_URL`, `MC_TOKEN_FILE`, `MC_SERVER`, and `MC_USERNAME`:

```bash
python -m agent_v4.run \
  --api-url "$MC_API_URL" \
  --token-file "$MC_TOKEN_FILE" \
  --expect-server "$MC_SERVER" \
  --expect-username "$MC_USERNAME"
```

### 3. Run Live Actions

With your local `llama-server` running on `127.0.0.1:18792`, explicitly enable live actions with bounded time/step budgets:

```bash
python -m agent_v4.run \
  --api-url "$MC_API_URL" \
  --token-file "$MC_TOKEN_FILE" \
  --expect-server "$MC_SERVER" \
  --expect-username "$MC_USERNAME" \
  --confirm-live-actions \
  --provider local-qwen27b \
  --max-seconds 600
```

> **Safety note**: Runs are strictly bounded by wall-clock time, decision count, and API-action budgets. The runner never logs out the bot session. Review runtime logs before sharing, as they may contain server or account metadata.

---

## Scope & Notes

- This repository is a cleaned post-competition release with a portable CLI (`agent_v4.run`), removing private experiment schedulers and internal credentials.
- The model and harness are co-designed around the accompanying V5/V6 prompt and 8-skill schema.
- Offline unit tests validate harness logic with mocks and do not substitute for live-world testing.

---

## License & Acknowledgments

- **License**: Project-owned code is released under the [Apache-2.0 License](LICENSE). Third-party components retain their original licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Upstream API**: Built on top of [mc-agent-api](https://github.com/Zyzzyva0381/mc-agent-api).
- This project is a team effort and is not an official Minecraft product.
