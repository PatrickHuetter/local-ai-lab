#!/usr/bin/env python3
"""Measure an OpenAI-compatible chat endpoint: first-token wait, write speed, read-in time.

Standard library only, so it runs on a fresh machine. Results go to stdout as JSON lines.

  speedtest.py --base http://127.0.0.1:8731/v1 decode --streams 1 2 4
  speedtest.py --base http://127.0.0.1:8731/v1 ladder --tokens 8000 32000 128000
"""

import argparse
import json
import random
import sys
import threading
import time
import urllib.request

WORDS = (
    "request handler session token cache buffer parser router worker queue index "
    "schema record field value config module export import return async await error "
    "retry timeout stream chunk header payload client server update delete create "
    "validate serialize migrate rollback commit branch merge release deploy monitor"
).split()


def filler(target_tokens: int, seed: int) -> str:
    """Pseudo-code-like text with no repeated lines, so no prefix or n-gram shortcut applies."""
    rng = random.Random(seed)
    lines = []
    # About 9 tokens per line on common tokenizers; the real count comes back in `usage`.
    for i in range(max(1, target_tokens // 9)):
        a, b, c = rng.sample(WORDS, 3)
        lines.append(f"{a}_{b}_{i} = {c}({rng.randint(1, 99999)})")
    return "\n".join(lines)


def stream_chat(base: str, model: str, messages: list, max_tokens: int, timeout: float) -> dict:
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer sk-local"},
    )
    start = time.monotonic()
    first = None
    last = start
    usage = {}
    text_chars = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "") + (delta.get("reasoning") or "")
                if piece:
                    now = time.monotonic()
                    if first is None:
                        first = now
                    last = now
                    text_chars += len(piece)
    end = time.monotonic()
    completion = usage.get("completion_tokens", 0)
    decode_window = (last - first) if first is not None else 0.0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": cached,
        "completion_tokens": completion,
        "first_token_s": round(first - start, 3) if first is not None else None,
        "total_s": round(end - start, 3),
        "decode_tok_s": round((completion - 1) / decode_window, 2) if decode_window > 0 and completion > 1 else None,
        "chars": text_chars,
    }


def pick_model(base: str, wanted: str | None) -> str:
    if wanted:
        return wanted
    with urllib.request.urlopen(f"{base}/models", timeout=30) as resp:
        return json.load(resp)["data"][0]["id"]


def run_decode(args, model: str) -> None:
    prompt = (
        "Write a complete Python module that implements an LRU cache with time-based expiry, "
        "thread safety, and statistics. Include docstrings and a full pytest test suite. "
        "Do not stop early."
    )
    for streams in args.streams:
        for rep in range(args.repeats):
            results: list = [None] * streams

            def worker(slot: int) -> None:
                msgs = [{"role": "user", "content": f"[task {slot}-{rep}-{streams}] {prompt}"}]
                try:
                    results[slot] = stream_chat(args.base, model, msgs, args.max_tokens, args.timeout)
                except Exception as exc:  # one failed stream must not hide the others
                    results[slot] = {"error": repr(exc)}

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(streams)]
            wall = time.monotonic()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            wall = time.monotonic() - wall
            ok = [r for r in results if r and "error" not in r]
            rates = [r["decode_tok_s"] for r in ok if r["decode_tok_s"]]
            total_tokens = sum(r["completion_tokens"] for r in ok)
            print(
                json.dumps(
                    {
                        "test": "decode",
                        "model": model,
                        "streams": streams,
                        "repeat": rep,
                        "ok": len(ok),
                        "per_stream_tok_s": rates,
                        "mean_per_stream_tok_s": round(sum(rates) / len(rates), 2) if rates else None,
                        "aggregate_tok_s": round(total_tokens / wall, 2) if wall > 0 else None,
                        "first_token_s": [r["first_token_s"] for r in ok],
                        "errors": [r["error"] for r in results if r and "error" in r],
                    }
                ),
                flush=True,
            )


def run_ladder(args, model: str) -> None:
    for target in args.tokens:
        seed = int(time.time() * 1000) % 1_000_000
        context = filler(target, seed)
        msgs = [
            {"role": "user", "content": f"{context}\n\nReply with the single word: ready"},
        ]
        try:
            cold = stream_chat(args.base, model, msgs, 16, args.timeout)
        except Exception as exc:
            print(json.dumps({"test": "ladder", "target_tokens": target, "error": repr(exc)}), flush=True)
            continue
        follow = []
        history = list(msgs)
        for turn in range(args.followups):
            history = history + [
                {"role": "assistant", "content": "ready"},
                {"role": "user", "content": f"Follow-up {turn}: reply with the single word: ok"},
            ]
            try:
                follow.append(stream_chat(args.base, model, history, 16, args.timeout))
            except Exception as exc:
                follow.append({"error": repr(exc)})
        waits = sorted(f["first_token_s"] for f in follow if f.get("first_token_s") is not None)
        prompt_tokens = cold.get("prompt_tokens") or 0
        print(
            json.dumps(
                {
                    "test": "ladder",
                    "model": model,
                    "target_tokens": target,
                    "prompt_tokens": prompt_tokens,
                    "cold_first_token_s": cold.get("first_token_s"),
                    "cold_read_tok_s": round(prompt_tokens / cold["first_token_s"], 1)
                    if cold.get("first_token_s")
                    else None,
                    "followup_first_token_s": [f.get("first_token_s") for f in follow],
                    "followup_median_s": waits[len(waits) // 2] if waits else None,
                    "followup_cached_tokens": [f.get("cached_tokens") for f in follow],
                }
            ),
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="endpoint base URL ending in /v1")
    parser.add_argument("--model", help="model id; default is the first one the endpoint lists")
    parser.add_argument("--timeout", type=float, default=3600)
    sub = parser.add_subparsers(dest="cmd", required=True)
    dec = sub.add_parser("decode", help="write speed at one or more parallel streams")
    dec.add_argument("--streams", type=int, nargs="+", default=[1, 2, 4])
    dec.add_argument("--max-tokens", type=int, default=768)
    dec.add_argument("--repeats", type=int, default=2)
    lad = sub.add_parser("ladder", help="cold read-in time and cached follow-up wait per context size")
    lad.add_argument("--tokens", type=int, nargs="+", default=[8000, 32000, 128000])
    lad.add_argument("--followups", type=int, default=5)
    args = parser.parse_args()
    model = pick_model(args.base, args.model)
    if args.cmd == "decode":
        run_decode(args, model)
    else:
        run_ladder(args, model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
