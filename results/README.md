# Raw results

One JSON-lines file per engine/model run, as emitted by
[`../scripts/speedtest.py`](../scripts/speedtest.py). Each line is one test
(`decode` or `ladder`); see the main [README](../README.md#reproduce) for the
field meanings. These are the exact runs the summary tables are built from.

| File | Engine | Model | Notes |
|---|---|---|---|
| `halogen-qwen4.jsonl` | Halogen 0.23.6 | Qwen4-35B-A3B | `amd_iommu=off` |
| `halogen-qwen38.jsonl` | Halogen 0.23.6 | Qwen3.8 Flash-Next | `amd_iommu` on (untuned) |
| `halogen-qwen38-iommu-off.jsonl` | Halogen 0.23.6 | Qwen3.8 Flash-Next | `amd_iommu=off` (tuned) |
| `halogen-inkling.jsonl` | Halogen 0.20.7-inkling-preview | Inkling 2 Mini | |
| `gufo-qwen38.jsonl` | Gufo 0.43.0 | Qwen3.8 Flash-Next (UD-Q4_K_XL) | with DFlash2 draft |
| `gufo-qwen38-v046.jsonl` | Gufo 0.46.0 | Qwen3.8 Flash-Next (UD-Q4_K_XL) | same run on the newer build, stock config (`sessions=1`) |
| `gufo-qwen38-v046-sessions4.jsonl` | Gufo 0.46.0 | Qwen3.8 Flash-Next (UD-Q4_K_XL) | decode with `--sessions 4` for a fair concurrency comparison |
| `gufo-deepseek41.jsonl` | Gufo 0.43.0 | DeepSeek V4.1 Flash (UD-IQ2_XXS) | experts streamed from NVMe |
| `gufo-deepseek41-rerun.jsonl` | Gufo 0.43.0 | DeepSeek V4.1 Flash (UD-IQ2_XXS) | rerun after the model files were rewritten sequentially on disk |
| `llamacpp-mistral5nano.jsonl` | llama.cpp (Vulkan) | NemoChonk Nano 95B-A7B (MXFP4), alias `mistral-5-nano` | with MTP draft |
| `llamacpp-glm53flash.jsonl` | llama.cpp (Vulkan) | GLM 5.3 Flash (UD-IQ2_XXS) | with built-in MTP draft |
| `llamacpp-museglimmer.jsonl` | llama.cpp (Vulkan) | Muse Glimmer 1.5 (INT4 Q4_K) | no draft |
| `llamacpp-museglimmer-draft.jsonl` | llama.cpp (Vulkan) | Muse Glimmer 1.5 (INT4 Q4_K) | DFlash-2 draft, lengths 3 / 8 / 15 |
| `soak.jsonl` | Halogen 0.23.6 | Qwen3.8 Flash-Next | 9 h continuous two-stream load |
| `soak-sensors.csv` | — | — | chip temperature / power samples during the soak |
| `soak.log` | — | — | soak summary line |

Numbers are reported as the ranges seen across repeats in the summary tables,
so a single line here may sit at either end of a quoted range.

## Newest-build sweep

Same models and prompts on the newest engine builds (see
[Engine version comparison](../README.md#engine-version-comparison--newest-builds)).

| File | Engine | Model |
|---|---|---|
| `halogen-qwen4-newest.jsonl` | Halogen 0.27.1 | Qwen4-35B-A3B |
| `halogen-qwen38-newest.jsonl` | Halogen 0.27.1 | Qwen3.8 Flash-Next |
| `gufo-deepseek41-newest.jsonl` | Gufo 0.46.0 | DeepSeek V4.1 Flash (experts from NVMe) |
| `llamacpp-mistral5nano-newest.jsonl` | llama.cpp (refreshed) | NemoChonk Nano 95B-A7B, alias `mistral-5-nano` |
| `llamacpp-glm53flash-newest.jsonl` | llama.cpp (refreshed) | GLM 5.3 Flash |
| `llamacpp-museglimmer-newest.jsonl` | llama.cpp (refreshed) | Muse Glimmer 1.5 |

The llama.cpp sweep used the stock launch (`--parallel 1`), so only the
single-stream and cold-read lines in these files are compared against the
earlier baselines.
