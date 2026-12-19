#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Smoke and acceptance checks for the Muse Glimmer 1.5 lab server.

Standard library only. Runs, in order:
  1. /v1/models
  2. chat with reasoning (reasoning_effort=low)
  3. tool call (get_weather)
  4. vision (a generated solid-colour PNG), unless --no-vision
  5. long prompt + follow-up on the same prefix: both needles must be found and
     the follow-up must be served from the prefix cache (from /metrics)
  6. single-stream decode speed on a code prompt (streaming, client-side)
and reports DFlash draft acceptance over the whole run.

    python3 tools/smoke.py                       # default http://127.0.0.1:6005
    python3 tools/smoke.py --long-words 60000    # ~80K-token prefix test
"""
import argparse
import base64
import json
import random
import re
import struct
import sys
import time
import urllib.request
import zlib

FAILS: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f": {detail}" if detail else ""))
    if not ok:
        FAILS.append(label)
    return ok


def http(base: str, path: str, body: dict | None = None, timeout: float = 1800):
    req = urllib.request.Request(
        base + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode()
    return raw if path == "/metrics" else json.loads(raw)


def metrics(base: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in http(base, "/metrics").splitlines():
        if line.startswith("#"):
            continue
        m = re.match(r"^(vllm:[a-z_]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if not m:
            continue
        name, labels, value = m.group(1), m.group(2) or "", float(m.group(3))
        src = re.search(r'source="([a-z_]+)"', labels)
        key = f"{name}[{src.group(1)}]" if src else name
        out[key] = out.get(key, 0.0) + value
    return out


def chat(base: str, model: str, messages: list, **kw) -> tuple[dict, float]:
    body = {"model": model, "messages": messages, "max_tokens": kw.pop("max_tokens", 2048)}
    body.update(kw)
    t0 = time.monotonic()
    resp = http(base, "/v1/chat/completions", body)
    return resp, time.monotonic() - t0


def png_solid(rgb: tuple[int, int, int], size: int = 96) -> bytes:
    row = b"\x00" + bytes(rgb) * size
    raw = row * size

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def stream_speed(base: str, model: str, prompt: str, max_tokens: int) -> tuple[float, float, int]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    first = last = None
    tokens = 0
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                tokens = ev["usage"].get("completion_tokens", tokens)
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning") or d.get("reasoning_content") or d.get("tool_calls"):
                    now = time.monotonic()
                    first = first or now
                    last = now
    ttft = (first or time.monotonic()) - t0
    span = (last - first) if first and last and last > first else float("nan")
    return ttft, tokens / span if span == span and span > 0 else float("nan"), tokens


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:6005")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--long-words", type=int, default=15000,
                    help="filler words in the prefix-cache test (~1.3 tokens each)")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    models = http(base, "/v1/models")
    model = models["data"][0]["id"]
    check(True, "models", f"{model} (max_model_len {models['data'][0].get('max_model_len')})")
    m0 = metrics(base)

    # 2. plain chat with reasoning
    r, dt = chat(base, model, [{"role": "user", "content": "In one sentence, what does NVLink do?"}],
                 reasoning_effort="low")
    msg = r["choices"][0]["message"]
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    check(bool((msg.get("content") or "").strip()) and r["choices"][0]["finish_reason"] == "stop",
          "chat", f"{dt:.1f}s, {len(reasoning)} reasoning chars, content: {(msg.get('content') or '')[:100]!r}")

    # 3. tool call
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}]
    r, dt = chat(base, model, [{"role": "user", "content": "What's the weather in Bangkok right now?"}],
                 tools=tools, reasoning_effort="low")
    calls = r["choices"][0]["message"].get("tool_calls") or []
    args_ok = False
    if calls:
        try:
            args_ok = "bangkok" in json.loads(calls[0]["function"]["arguments"]).get("city", "").lower()
        except (ValueError, AttributeError):
            pass
    check(bool(calls) and calls[0]["function"]["name"] == "get_weather" and args_ok, "tool call",
          f"{dt:.1f}s, {[(c['function']['name'], c['function']['arguments']) for c in calls]}")

    # 4. vision
    if not args.no_vision:
        img = base64.b64encode(png_solid((220, 30, 30))).decode()
        r, dt = chat(base, model, [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}},
            {"type": "text", "text": "What single colour fills this image? Answer with one word."}]}],
            reasoning_effort="low")
        content = (r["choices"][0]["message"].get("content") or "").strip()
        check("red" in content.lower(), "vision", f"{dt:.1f}s, {content[:60]!r}")

    # 5. long prompt, then a follow-up on the same prefix
    rng = random.Random()
    tag = f"{rng.getrandbits(64):016x}"
    words = ("alpha brisk cobalt dune ember fjord granite harbor iris juniper kelp lumen "
             "meadow nickel onyx prism quartz raven sable tundra umber velvet willow zephyr").split()
    filler = [rng.choice(words) for _ in range(args.long_words)]
    code_a, code_b = f"{rng.randrange(10**6):06d}", rng.choice(["Willow", "Cobalt", "Harbor", "Juniper"])
    filler.insert(len(filler) // 3, f"\nThe vault code is {code_a}.\n")
    filler.insert(2 * len(filler) // 3, f"\nThe meeting room is called {code_b}.\n")
    doc = f"Document {tag}.\n" + " ".join(filler)
    before = metrics(base)
    r1, t1 = chat(base, model, [{"role": "user", "content": doc + "\n\nWhat is the vault code? Answer with the code only."}],
                  reasoning_effort="low")
    mid = metrics(base)
    r2, t2 = chat(base, model, [{"role": "user", "content": doc + "\n\nWhat is the meeting room called? Answer with the name only."}],
                  reasoning_effort="low")
    after = metrics(base)
    ptoks = r1["usage"]["prompt_tokens"]
    a1 = r1["choices"][0]["message"].get("content") or ""
    a2 = r2["choices"][0]["message"].get("content") or ""
    computed1 = mid.get("vllm:prompt_tokens_by_source_total[local_compute]", 0) - before.get("vllm:prompt_tokens_by_source_total[local_compute]", 0)
    hit2 = after.get("vllm:prompt_tokens_by_source_total[local_cache_hit]", 0) - mid.get("vllm:prompt_tokens_by_source_total[local_cache_hit]", 0)
    check(code_a in a1, "long prompt needle", f"{ptoks} prompt tokens, {t1:.1f}s total ({computed1:.0f} computed), answer {a1.strip()[:40]!r}")
    check(code_b.lower() in a2.lower(), "follow-up needle", f"{t2:.1f}s total, answer {a2.strip()[:40]!r}")
    # Only whole KV blocks are reused and the question differs, so allow some slack;
    # this is meant to catch a miss (near 0), not to measure block granularity.
    check(hit2 >= max(0.75 * ptoks, ptoks - 4096), "follow-up prefix-cache hit",
          f"{hit2:.0f} of ~{ptoks} prompt tokens from cache")

    # 6. single-stream decode speed (client-side, includes reasoning tokens)
    ttft, tps, ntok = stream_speed(
        base, model,
        "Write a Python LRU cache class with get/put in O(1) using OrderedDict, plus three pytest tests. Code only.",
        1024,
    )
    check(ntok > 0, "decode speed (code)", f"{tps:.1f} tok/s over {ntok} tokens, first token {ttft:.2f}s")

    end = metrics(base)
    drafts = end.get("vllm:spec_decode_num_drafts_total", 0) - m0.get("vllm:spec_decode_num_drafts_total", 0)
    drafted = end.get("vllm:spec_decode_num_draft_tokens_total", 0) - m0.get("vllm:spec_decode_num_draft_tokens_total", 0)
    accepted = end.get("vllm:spec_decode_num_accepted_tokens_total", 0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    if drafted:
        print(f"[INFO] speculative decoding: {accepted:.0f}/{drafted:.0f} draft tokens accepted "
              f"({100 * accepted / drafted:.0f}%), mean accepted length "
              f"{(1 + accepted / drafts) if drafts else float('nan'):.2f} tokens/step")
    else:
        print("[INFO] no speculative decoding counters (drafter off?)")

    print("SMOKE_OK" if not FAILS else f"SMOKE_FAILED: {', '.join(FAILS)}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
