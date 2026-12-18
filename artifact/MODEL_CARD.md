# Frozen model-output card

## Primary hosted-model ensemble

The primary firm archive was complete by 2026-06-29 (local
archive timestamp; analysis seed `20260628`). Requests used temperature 0 and
the exact provider-facing identifiers and endpoints below.

| Artifact alias | Provider | Request-side model identifier | Endpoint family | Immutable snapshot? |
|---|---|---|---|---|
| `deepseek` | DeepSeek | `deepseek-chat` | `api.deepseek.com/v1/chat/completions` | No; rolling alias |
| `gemini` | Google | `gemini-2.5-flash` | Gemini OpenAI-compatible `v1beta` chat completions | Provider model ID, but no weight hash |
| `gpt` | OpenAI | `gpt-4o` | `api.openai.com/v1/chat/completions` | No; rolling alias |
| `qwen` | Alibaba Cloud DashScope | `qwen-plus` | DashScope compatible-mode chat completions | No; rolling alias |

These are the most precise identifiers recoverable from the frozen
acquisition record. The collection scripts did **not** retain a separate
response-side resolved snapshot identifier, provider build number, or weight
hash. In particular, it would be inaccurate to retroactively relabel
`gpt-4o`, `deepseek-chat`, or `qwen-plus` as a dated snapshot. Exact numerical
reproduction therefore means recomputing the analysis over the SHA-256-locked
archived outputs; a new API call is a replication attempt.

## External stress models

These probes are not members of the evaluated four-model ensemble.

| Artifact alias | Provider-facing identifier | Route / archive note |
|---|---|---|
| `claude` | `claude-sonnet-4.5` | OpenRouter; archived output |
| `glm` | `glm-4-plus` | Provider API; archived output; fails entry diagnostics |
| `llama` | `meta-llama/llama-3.3-70b-instruct` | OpenRouter; archived 2026-07-08 |

## RewardBench 2 gold-label audit

The external benchmark is fully version-pinned. It uses
`allenai/reward-bench-2-results` at revision
`b19c7033e964187d12e74a43a07f2d727a3d37e5` and these exact frozen model
identifiers:

- `allenai/Llama-3.1-Tulu-3-8B-RM`
- `nicolinho/QRM-Gemma-2-27B`
- `Qwen/WorldPM-72B`
- `Skywork/Skywork-Reward-V2-Llama-3.1-8B`
- `OpenAssistant/reward-model-deberta-v3-large-v2`
- `internlm/internlm2-20b-reward`
- `Nexusflow/Starling-RM-34B`
- `openbmb/UltraRM-13b`

These eight models form the primary gold-audit ensemble. They were fixed to
diversify organization and training family before test accuracy was inspected;
they were not selected to maximize the reported result. The first four models
also define the archived four-model sensitivity.

Ensemble sensitivity is reported without outcome-based model selection.
`scripts/rewardbench2_panel_sensitivity.py` enumerates all 70 four-model, 28
six-model, and one eight-model even subensembles of this frozen pool. Every
subensemble
uses the same retained prompts and pairs, recalibrates its threshold without
consulting gold labels, and is included in the locked output.

`scripts/rewardbench2_gold.py` records and verifies the SHA-256 of each
upstream score file. The package contains only the compact derived binary
votes; `--download` retrieves the pinned upstream files for a provenance-level
rerun. The exchangeable calibration unit is the prompt mean over its retained
gold-vs-rejected pairs; gold outcomes do not select the CRC threshold.
