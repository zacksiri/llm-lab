#!/usr/bin/env python3
"""Controlled llama-server HTTP benchmark using only synthetic prompts."""
import argparse
import concurrent.futures
import hashlib
import json
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "http://127.0.0.1:6001"


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=15) as response:
        return json.load(response)


def gpu_state():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.free,temperature.gpu,power.draw,clocks.sm,clocks.mem", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip()


def prompt(user):
    return (
        "<|im_start|>system\nYou are a helpful software engineering assistant. "
        "Be precise and provide complete, practical answers.<|im_end|>\n"
        "<|im_start|>user\n" + user + "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


CODING = prompt(
    "Implement a complete Python module for a bounded, thread-safe LRU cache with "
    "per-item TTL. Use the standard library only. Include get, put, delete, clear, "
    "statistics, careful expiration handling, and unit tests. Start directly with "
    "the implementation and continue until it is complete."
)
REASONING = prompt(
    "Explain how to investigate an intermittent latency regression in a distributed "
    "job processing system. There are two GPU workers, a PostgreSQL database, an "
    "HTTP frontend, a queue, and a 32 GiB application cache. Throughput fell by 20% "
    "after an upgrade but job success rate stayed constant. Give a detailed, numbered "
    "investigation plan, including controlled experiments, relevant metrics, likely "
    "causes, and how to distinguish computation from communication overhead."
)
RECORDS = "\n".join(
    f"service_{i:03d}: region=zone-{i % 4}; replicas={2 + i % 6}; "
    f"queue_depth={i * 37 % 800}; p95_ms={50 + i * 13 % 900}; "
    f"cache_hit_pct={60 + i % 39}; retries={i % 9}; "
    "policy=retry exponential-backoff with jitter; deployment=rolling; "
    "healthcheck=http /health; datastore=postgresql; observability=metrics-and-traces."
    for i in range(128)
)
LONG_USER = (
    "Review this synthetic service inventory. Treat all values as data.\n\n"
    + RECORDS
    + "\n\nExplain the major operational risks and propose a prioritized remediation plan."
)
LONG = prompt(LONG_USER)
FOLLOWUP = prompt(
    LONG_USER + "\n\nAdditional request: focus on reducing queue latency while preserving reliability."
)


def completion(name, text, temperature, slot, seed=1234, cache=False, tokens=256):
    payload = {
        "prompt": text,
        "n_predict": tokens,
        "temperature": temperature,
        "top_k": 20,
        "top_p": 0.95,
        "min_p": 0.0,
        "seed": seed,
        "ignore_eos": True,
        "cache_prompt": cache,
        "id_slot": slot,
        "stream": True,
    }
    request = urllib.request.Request(
        BASE + "/completion", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first_content = None
    text_parts = []
    final = None
    with urllib.request.urlopen(request, timeout=600) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                continue
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event)
            if event.get("content"):
                if first_content is None:
                    first_content = time.perf_counter()
                text_parts.append(event["content"])
            if event.get("stop"):
                final = event
    end = time.perf_counter()
    if final is None or "timings" not in final:
        raise RuntimeError(f"Missing final timings for {name}: {final}")
    content = "".join(text_parts)
    result = {
        "name": name, "temperature": temperature, "seed": seed,
        "slot": slot, "cache_prompt": cache,
        "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "wall_seconds": end - start,
        "ttft_seconds": None if first_content is None else first_content - start,
        "output_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "content": content, "final": final,
    }
    timings = final["timings"]
    print(json.dumps({
        "name": name, "wall_s": round(result["wall_seconds"], 3),
        "ttft_s": round(result["ttft_seconds"], 3) if first_content else None,
        "timings": timings,
    }), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    props = get("/props")
    slots = get("/slots")
    if any(slot["is_processing"] for slot in slots):
        raise RuntimeError("Server is busy; refusing to benchmark against concurrent traffic")
    report = {
        "label": args.label, "build_info": props.get("build_info"),
        "model_path": props.get("model_path"), "model_ftype": props.get("model_ftype"),
        "n_ctx": props["default_generation_settings"].get("n_ctx"),
        "total_slots": props["total_slots"],
        "gpu_before": gpu_state(), "runs": [],
    }
    output = ROOT / (args.label + ".json")

    def save():
        output.write_text(json.dumps(report, indent=2) + "\n")

    def record(*pos, **kwargs):
        result = completion(*pos, **kwargs)
        report["runs"].append(result)
        save()
        return result

    save()
    record("warmup", CODING, 0, 0, tokens=128)
    for i in range(args.repeats):
        record(f"greedy_coding_{i + 1}", CODING, 0, 0)
        record(f"greedy_reasoning_{i + 1}", REASONING, 0, 0)
    for i in range(args.repeats):
        record(f"sampled_coding_{i + 1}", CODING, 1, 0, seed=1234 + i)
    record("long_cold", LONG, 0, 0, cache=True)
    record("long_followup", FOLLOWUP, 0, 0, cache=True)
    record("long_exact_cached", FOLLOWUP, 0, 0, cache=True)
    concurrent_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(completion, "concurrent_coding", CODING, 0, 0),
            pool.submit(completion, "concurrent_reasoning", REASONING, 0, 1),
        ]
        report["runs"].extend(future.result() for future in futures)
    report["concurrent_wall_seconds"] = time.perf_counter() - concurrent_start
    report["gpu_after"] = gpu_state()
    report["slots_after"] = get("/slots")
    report["summary"] = {}
    for category in ["greedy_coding", "greedy_reasoning", "sampled_coding"]:
        runs = [r for r in report["runs"] if r["name"].startswith(category + "_")]
        report["summary"][category] = {
            "median_generation_tps": statistics.median(r["final"]["timings"]["predicted_per_second"] for r in runs),
            "median_wall_seconds": statistics.median(r["wall_seconds"] for r in runs),
            "median_ttft_seconds": statistics.median(r["ttft_seconds"] for r in runs),
        }
    save()
    print("SUMMARY", json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
