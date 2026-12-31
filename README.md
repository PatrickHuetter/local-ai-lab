# local-ai-lab

Benchmarks for local LLM inference on an AMD Strix Halo mini PC
(**Minisforum MS-S1 MAX**, 128 GB unified memory). The goal is practical:
which engine and which model are actually usable for agent and coding
workloads on a single 128 GB box, and where the hardware stops you.

All numbers below are **measured** on the machine described under
[Hardware](#hardware), at `temperature = 0`, with the harness in
[`scripts/speedtest.py`](scripts/speedtest.py). Figures are given as the
ranges seen across repeats, not single best runs. Nothing here is estimated or
extrapolated; where a value was not measured it is left blank.

> Status: measurements collected December 2026. The raw per-run JSON logs are
> under [`results/`](results/).

## Hardware

| Component | Detail |
|---|---|
| APU | AMD Ryzen AI Max+ 395 (Strix Halo), 16 Zen 5 cores / 32 threads, ~5.1 GHz boost |
| iGPU | AMD Radeon 8060S (RDNA 3.5, 40 CUs) |
| NPU | AMD XDNA 2, 50 TOPS — **unused** in these tests (disabled, see [Tuning](#host-tuning)) |
| Memory | 128 GB LPDDR5X-8000, unified (shared CPU/GPU), **256 GB/s** nominal bandwidth |
| Storage | 4 TB NVMe (PCIe 4.0) |
| OS | Fedora Server 45 |

Memory bandwidth (256 GB/s) is the dominant limit for inference on this class
of machine: for a dense model the generation speed is simply the model's
per-token read size divided by the bandwidth (see
[Muse Glimmer](#llamacpp--muse-glimmer-15-30b-dense)).

## What is measured

Two tests, both against an OpenAI-compatible `/v1` endpoint:

- **decode** — generation (write) speed from a fixed code-generation prompt, at
  1, 2 and 4 parallel streams. Reported as **tok/s per stream** and the
  **aggregate tok/s** across all streams (total throughput of the box).
- **ladder** — prompt ingestion (read) speed and cached follow-up latency at
  growing context sizes (8k / 32k / 128k tokens). "Cold read" is
  `prompt_tokens / time-to-first-token`; "follow-up" is the time to first token
  of a short turn on an already-processed context (prompt-cache hit).

The prompt filler uses non-repeating pseudo-code lines so no prefix- or
n-gram-cache shortcut inflates the read numbers.

### Prompt sets and versions

The same two prompts are used for every engine and model, so the comparison is
like-for-like:

- **decode prompt:** one fixed code-generation task — write a thread-safe LRU
  cache module with a pytest suite. Code, not prose.
- **ladder context:** non-repeating pseudo-code lines (`a_b_i = c(n)`).

This matters for the speculative-decoding engines (Halogen, and every `+MTP` /
`+draft` row): their decode speed depends on how predictable the output is,
because a predictable continuation lets more drafted tokens be accepted. Code is
more predictable than prose, so **all decode figures here are code-workload
numbers; a prose workload would be lower** (the vendor quotes roughly a 2x
spread between prose and code for Halogen). Engine build versions are listed in
every table.

## Summary

Single-stream generation and cold prompt-read speed per engine/model, best
observed concurrency noted separately below.

| Engine | Model | Type | Quant | Decode, 1 stream (tok/s) | Cold read (tok/s) | Fits in 128 GB |
|---|---|---|---|--:|--:|:--:|
| Halogen 0.23.6 | Qwen4-35B-A3B | MoE 35B (A3B) | native | **133** | 2,830–4,230 | yes |
| Halogen 0.23.6 | Qwen3.8 Flash-Next | MoE | native | 91 | 1,780–2,270 | yes |
| Gufo 0.43 | Qwen3.8 Flash-Next | MoE | UD-Q4_K_XL | 49–72 | 1,770–1,930 | yes |
| Halogen (inkling preview) | Inkling 2 Mini | — | — | 64–68 | — | yes |
| llama.cpp (Vulkan) | NemoChonk Nano 95B-A7B | MoE 95B (A7B) + MTP | MXFP4 | 31–35 | 395–630 | yes |
| Gufo 0.43 | DeepSeek V4.1 Flash | MoE, experts on SSD | UD-IQ2_XXS | 24–30 | 970–1,460 | streamed |
| llama.cpp (Vulkan) | GLM 5.3 Flash | MoE + MTP draft | UD-IQ2_XXS (102 GB) | 25–27 | 120–180 | tight |
| llama.cpp (Vulkan) | Muse Glimmer 1.5 | 30B **dense** | INT4 Q4_K | 14.6 (29 w/ draft) | 370–400 | yes |

Headline takeaways:

- **Fastest usable setup: Halogen + Qwen4-35B-A3B** — 133 tok/s single-stream,
  up to 330–380 tok/s aggregate at 8 streams, cold read up to ~4,200 tok/s,
  cached follow-ups in 0.07–0.08 s. This is the only combination that stays
  fast under heavy concurrency.
- **Sparse (MoE) models win.** Every fast result is a mixture-of-experts model,
  where only a few billion parameters are read per token. The one dense model
  tested (Muse Glimmer, 30B) is bandwidth-bound at ~15 tok/s.
- **Engine matters.** On the same model (Qwen3.8 Flash-Next), Halogen writes
  ~25–85 % faster than Gufo and clearly faster than llama.cpp; read speed is
  closer. Halogen was the best engine for resident models in every test.
- **Streaming experts from SSD works but costs latency.** DeepSeek V4.1 Flash
  via Gufo runs at 24–30 tok/s but serialises requests (a second concurrent
  request waited 21–56 s). Fine for a single user, not for serving.
- **Sub-3-bit giants are read-bound.** GLM 5.3 Flash at IQ2_XXS fills 101 of
  124 GB and reads a 43k-token context in 5.8 minutes — too slow for agent use
  in this form.

## Details

Per-stream decode (tok/s) and aggregate throughput. All after host tuning
(`amd_iommu=off`) unless noted.

### Halogen 0.23.6 — Qwen4-35B-A3B (MoE)

| Streams | tok/s per stream | aggregate tok/s |
|--:|--:|--:|
| 1 | 133 | 133 |
| 2 | ~120 | ~240 |
| 4 | 76–82 | ~310 |
| 8 | 55–61 | 330–380 |

Cold read 2,830–4,230 tok/s; cached follow-up 0.07–0.08 s. The standout
all-round performer on this hardware.

### Halogen 0.23.6 — Qwen3.8 Flash-Next (MoE)

| Streams | tok/s per stream (tuned) | tok/s per stream (untuned) |
|--:|--:|--:|
| 1 | 91 | 88 |
| 2 | 59–60 | 57 |
| 4 | 39 | 37 |

Cold read 1,780–2,270 tok/s (tuned) / 1,730–2,190 (untuned); cached follow-up
0.2–0.3 s. `amd_iommu=off` gained only ~3–4 % here (see [Tuning](#host-tuning)).

### Gufo 0.43 — Qwen3.8 Flash-Next (UD-Q4_K_XL, with DFlash2 draft)

| Streams | tok/s per stream |
|--:|--:|
| 1 | 49–72 |
| 2 | 37–43 |
| 4 | 26–27 |

Cold read 1,770–1,930 tok/s. Slower than Halogen at writing, about equal at
reading — so Halogen is the engine of choice for this model; Gufo earns its
place only for SSD-streamed models below.

### Halogen (inkling preview) — Inkling 2 Mini

| Streams | tok/s per stream |
|--:|--:|
| 1 | 64–68 |
| 2 | 28–31 |
| 4 | 22–23 |

### Gufo 0.43 — DeepSeek V4.1 Flash 1214 (UD-IQ2_XXS, experts streamed from SSD)

24–30 tok/s single-stream; cold read 970–1,460 tok/s; cached follow-up
0.35–0.45 s. **Requests serialise**: a second concurrent request waited
21–56 s because the experts are read from NVMe on demand. Usable for one
interactive user, not for parallel serving.

### llama.cpp (Vulkan) — NemoChonk Nano 95B-A7B (MXFP4, + MTP draft)

Served under the alias `mistral-5-nano`, hence the `mistral5nano` result
filenames; the weights are `NemoChonk-Nano-95B-A7B-Preview`, an MoE with ~7B
active parameters per token.

| Streams | tok/s per stream |
|--:|--:|
| 1 | 31–35 |
| 2 | 19–20 |
| 4 | 11 (~42 aggregate) |

Cold read only 395–630 tok/s — a 157k-token context takes ~6.7 minutes to
ingest. Cached follow-up 0.26–0.43 s.

### llama.cpp (Vulkan) — GLM 5.3 Flash (UD-IQ2_XXS, 102 GB, + built-in MTP draft)

25–27 tok/s single-stream; cold read only 120–180 tok/s — a 43k-token context
takes 5.8 minutes. Uses 101 of 124 GB available to the GPU. Cached follow-up
0.7–0.8 s. Not usable for agent work in this form.

### llama.cpp (Vulkan) — Muse Glimmer 1.5 (30B, dense)

| Setup | tok/s, 1 stream | tok/s, 2 | tok/s, 4 (aggregate) |
|---|--:|--:|--:|
| no draft | 14.6 | 14.4 | 13.5 (53) |
| DFlash-2 draft, length 3 | **29** | 23–25 | 9.4–9.9 (37) |
| DFlash-2 draft, length 8 | 11.9 | — | — |
| DFlash-2 draft, length 15 | 13.0 | — | — |

Cold read 370–400 tok/s (unchanged by the draft). This model is **dense**: it
reads 15.7 GB per token, so 256 GB/s ÷ 15.7 GB ≈ 16.3 tokens/s is the
theoretical ceiling and the measured 14.6 tok/s is the practical
memory-bandwidth limit (~90 % of nominal). Speculative
decoding (a short draft) roughly doubles single-stream speed, but hurts under
concurrency — at 4 streams the undrafted run (53 aggregate) beats the drafted
one (37).

## Engine version comparison — newest builds

Re-running every engine/model on the newest available engine builds, with the
same models and the same prompts as above. Builds: **Halogen 0.23.6 → 0.27.1**,
**Gufo 0.43.0 → 0.46.0**, and the **llama.cpp `server-vulkan`** image refreshed
(~2 weeks newer). Inkling 2 Mini is left out — no newer engine build exists for
it.

The directly comparable metrics are **single-stream decode** and **cold read**
(prompt ingestion); neither depends on slot/session counts. (Multi-stream
throughput is only compared for Halogen and Gufo, whose slot defaults matched
across versions — not for the llama.cpp models, whose stock launch pins
`--parallel 1` while the earlier baselines used more slots.) Headline per model:

| Engine upgrade | Model | 1-stream decode | Cold read (prefill) |
|---|---|---|---|
| Halogen 0.23.6 → 0.27.1 | Qwen4-35B-A3B | ~flat (133) | **+12 % … +36 %** (grows with context) |
| Halogen 0.23.6 → 0.27.1 | Qwen3.8 Flash-Next | flat (±1 %) | flat (±2 %) |
| Gufo 0.43.0 → 0.46.0 | Qwen3.8 Flash-Next | **~+15 %** | **+10 … +14 %** |
| Gufo 0.43.0 → 0.46.0 | DeepSeek V4.1 Flash | +7 % | mixed (−20 % @8K … +7 % @128K) |
| llama.cpp (newer build) | NemoChonk Nano 95B-A7B | **+25 %** | **+20 … +22 %** |
| llama.cpp (newer build) | GLM 5.3 Flash | **−26 %** (regression) | flat (+2 %) |
| llama.cpp (newer build) | Muse Glimmer 1.5 | flat (bandwidth-bound) | flat |

Details per engine below.

### Gufo 0.43.0 → 0.46.0 — Qwen3.8 Flash-Next

Re-running the **same model** (Qwen3.8 Flash-Next, UD-Q4_K_XL, with the DFlash2
draft) and the **same prompts** on a newer Gufo build. 0.46.0 is the newest
`:latest` container image (git tag `v0.46.0`; its release notes were not yet
published at the time of writing). The change most advertised by the vendor —
"+15%" — is in the **v0.45.0** notes and refers to *NemoChonk Nano 95B prefill*,
not to this model; v0.45.0 does, however, list Qwen3.8 Flash-Next as faster too.
Measured here on the MS-S1 MAX:

| Metric | Gufo 0.43.0 | Gufo 0.46.0 | Change |
|---|--:|--:|--:|
| Decode, 1 stream (tok/s) | 49–72 | 56–84 | ~+15 % |
| Decode, 2 streams (aggregate tok/s) | 72–77 | 79–82 | ~+7 % |
| Decode, 4 streams (aggregate tok/s) | 97–99 | 102–103 | ~+5 % |
| Cold read, 8K (tok/s) | 1,932 | 2,189 | +13 % |
| Cold read, 32K (tok/s) | 1,875 | 2,134 | +14 % |
| Cold read, 90K (tok/s) | 1,808 | 1,996 | +10 % |
| Cold read, 128K (tok/s) | 1,769 | 1,949 | +10 % |

So the new build is a clear win on single-stream generation (~+15 %) and on
prompt ingestion (~+10–14 %), matching the vendor's prefill trend. Concurrency
gains are smaller (~+5–7 %).

**One operational catch:** 0.46.0 defaults to a **single session**
(`sessions=1`, serial execution). With the stock launch command — which passes
no session count — concurrent requests do **not** run in parallel; each queues
behind the one before it (observed first-token waits of 13 / 27 / 40 s at 2 and
4 streams, exactly the time one generation takes). 0.43.0 defaulted to multiple
sessions. The 2- and 4-stream figures above for 0.46.0 were therefore taken with
`--sessions 4` added, to match how 0.43.0 ran. If you serve more than one user
on 0.46.0, pass `--sessions N` explicitly.

Raw data: [`results/gufo-qwen38.jsonl`](results/gufo-qwen38.jsonl) (0.43.0),
[`results/gufo-qwen38-v046.jsonl`](results/gufo-qwen38-v046.jsonl) (0.46.0, stock
`sessions=1`) and
[`results/gufo-qwen38-v046-sessions4.jsonl`](results/gufo-qwen38-v046-sessions4.jsonl)
(0.46.0, `--sessions 4`).

### Halogen 0.23.6 → 0.27.1

Decode speed is unchanged on both Halogen models. The gain is in **prefill**,
and only for Qwen4-35B-A3B — where it is large and grows with context:

| Qwen4-35B-A3B | 0.23.6 | 0.27.1 | Change |
|---|--:|--:|--:|
| Cold read, 8K (tok/s) | 4,234 | 4,737 | +12 % |
| Cold read, 32K | 3,639 | 4,437 | +22 % |
| Cold read, 90K | 2,989 | 3,994 | +34 % |
| Cold read, 128K | 2,830 | 3,848 | +36 % |
| Decode, 1 stream (tok/s) | 132–134 | 131–136 | ~flat |
| Decode, 2 streams (aggregate) | 154–178 | 182–206 | +17 % |
| Decode, 4 / 8 streams (aggregate) | 226–244 / 329–384 | 207–245 / 328–367 | ~flat |

Qwen3.8 Flash-Next is unchanged on 0.27.1 (decode and cold read both within
±2 %). So 0.27.1 is worth it mainly for long-context prompt ingestion on the
larger MoE model.

### Gufo 0.43.0 → 0.46.0 — DeepSeek V4.1 Flash

Experts streamed from NVMe, single session (as before). Decode rose ~+7 %
(22–27 → 26–32 tok/s). Cold read is mixed and noisy because the expert cache
warms during ingestion: −20 % at 8K (1,121 → 892), ~flat at 32K (1,502 → 1,512),
+7 % at 128K (1,468 → 1,574). Net: roughly even, a small decode gain.

### llama.cpp `server-vulkan` — refreshed build

Single-stream decode and cold read (the comparable metrics):

| Model | Metric | old build | new build | Change |
|---|---|--:|--:|--:|
| NemoChonk Nano 95B-A7B | decode, 1 stream | 31–35 | 41 | **+25 %** |
| NemoChonk Nano 95B-A7B | cold read, 8K → 128K | 628 → 395 | 766 → 475 | **+20–22 %** |
| GLM 5.3 Flash | decode, 1 stream | 25–27 | 19–20 | **−26 %** |
| GLM 5.3 Flash | cold read, 8K / 32K | 184 / 123 | 188 / 126 | +2 % |
| Muse Glimmer 1.5 | decode, 1 stream | 14.6 | 14.6 | flat |
| Muse Glimmer 1.5 | cold read, 8K / 32K | 398 / 367 | 397 / 371 | flat |

The newer llama.cpp build is a clear win for **NemoChonk Nano** (decode +25 %,
prefill +20 %) but a **regression for GLM 5.3 Flash** (decode −26 %, single
configuration); Muse Glimmer is unchanged, as expected for a dense model already
at the memory-bandwidth limit. Raw data for all of the above:
[`results/`](results/) (`*-newest.jsonl`).

## Stability (soak test)

Halogen + Qwen3.8 Flash-Next under continuous two-stream load:

- 9 hours, 1,663 two-stream rounds, **0 failed requests**.
- Steady 119.0 tok/s aggregate in every quarter of the run (no thermal fade).
- Cold read held at 2,107–2,118 tok/s throughout.
- Chip temperature: mean 77 °C, max 99 °C (21 of 549 minutes at ≥ 95 °C).
- Mean package power ~100 W.
- No hard reset across 39 hours of uptime.

## Host tuning

Kernel command-line changes used for these tests:

| Argument | Effect |
|---|---|
| `amdgpu.gttsize=126976` + `ttm.pages_limit=32505856` | Lets the iGPU address ~124 GiB of the unified memory instead of the default ~63.7 GiB — required to load the larger models. |
| `amd_iommu=off` | Turns off DMA address translation for the whole machine (and disables the NPU). Measured gain was only ~3–4 % on decode and read, not the larger prefill speedup sometimes claimed. A setting for a dedicated inference box, not general use. |

## Reproduce

The harness is standard-library Python 3 only:

```bash
# generation speed at 1, 2, 4 parallel streams
python3 scripts/speedtest.py --base http://127.0.0.1:8731/v1 decode --streams 1 2 4

# cold read-in and cached follow-up latency per context size
python3 scripts/speedtest.py --base http://127.0.0.1:8731/v1 ladder --tokens 8000 32000 128000
```

It auto-selects the first model the endpoint lists (override with `--model`).
Each run prints one JSON object per line:

- `decode`: `streams`, `per_stream_tok_s`, `mean_per_stream_tok_s`,
  `aggregate_tok_s`, `first_token_s`.
- `ladder`: `target_tokens`, `prompt_tokens`, `cold_first_token_s`,
  `cold_read_tok_s`, `followup_median_s`.

## Notes

- Model quantisations: `native` = the engine's own checkpoint format;
  `UD-*`/`IQ*`/`Q*` = GGUF quantisation levels; `MXFP4` = 4-bit micro-scaled
  float; `INT4 Q4_K` = 4-bit integer.
- "MTP draft" / "DFlash draft" = a small speculative-decoding draft model that
  proposes tokens for the main model to verify.
- Engine names refer to the respective inference servers as tested; version
  numbers are the exact builds used.

## License

Copyright 2026 Patrick Hütter. Licensed under the
[Apache License, Version 2.0](LICENSE).
