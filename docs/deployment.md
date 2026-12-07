# Deployment

The Harness requires a compatible Minecraft HTTP API and a policy inference backend. Review the upstream deployment instructions for the API. The API version and capabilities must match the vendored API reference; historical contest extensions may be unavailable elsewhere.

`python -m agent_v4.run` requires explicit API URL, token file and expected bot/server identity. HTTPS is required except for localhost; the default run is a read-only probe. Do not use the historical competition CLI for general deployment.

The competition-era 27B client expects a compatible llama.cpp server at `http://127.0.0.1:18792/v1/chat/completions`, model alias `qwen3.8-27b-q8_0`, Q8_0 metadata, and a healthy `/health` endpoint. The separately released LoRA is not a ready-to-run GGUF. To use that client, first merge the adapter with the matching base revision and export a compatible Q8_0 GGUF, then start llama-server with the corresponding alias and port. Use a llama.cpp version supporting the exact architecture; test generation and metadata before enabling actions. Full weights, conversion output, and the inference runtime are not provided. The `local-qwen` backend instead expects the historical 9B service. `official` and `qoder` are historical teacher providers and require separately authorized credentials under the specified model root; no credentials are bundled.

The original prompt and skill schemas reside in `policy_v5.py` and `schema.py`. Exact model performance depends on prompt/template and server behavior. Validate privately before public or shared-world deployment. Historical CLI defaults are not recommended for new users.
