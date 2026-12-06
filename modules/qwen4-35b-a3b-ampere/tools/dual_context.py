#!/usr/bin/env python3
"""Run two independent near-limit retrieval requests against the local Qwen4 lab."""

import argparse
import concurrent.futures
import json
import random
import re
import threading
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:6004')
    parser.add_argument('--model', default='qwen4-35b-a3b')
    parser.add_argument('--context', type=int, default=262144)
    args = parser.parse_args()
    generated = 128
    target = args.context - generated - 8
    barrier = threading.Barrier(2)
    seeds = [random.SystemRandom().getrandbits(64) for _ in range(2)]

    def request(path, body=None, timeout=900):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(args.url.rstrip('/') + path, data=data,
                                     headers={'Content-Type': 'application/json'})
        return urllib.request.urlopen(req, timeout=timeout)

    def metrics():
        names = ('num_requests_running', 'num_requests_waiting',
                 'kv_cache_usage_perc', 'num_preemptions_total')
        pattern = r'vllm:(' + '|'.join(names) + r')\{[^}]*\} ([0-9.e+-]+)'
        with request('/metrics', timeout=5) as response:
            return {k: float(v) for k, v in re.findall(pattern, response.read().decode())}

    def prepare(seed):
        rng = random.Random(seed)
        key = f'QZ-{rng.randrange(10**9, 10**10)}'
        words = ('maple lantern garden orchard meadow stone basket harbor wheat silver '
                 'window pine grass cedar ocean valley market orange lemon river cotton '
                 'rail bridge cabinet clock amber copper page field forest hill grape').split()
        lines = [f'Inventory {rng.randrange(10**8)}: ' + ' '.join(rng.choices(words, k=23)) + '.'
                 for _ in range(target // 20 + 100)]

        def payload(n):
            mid = n // 2
            text = '\n'.join([f'Inventory batch {seed}', *lines[:mid],
                              f'AUDIT KEY: {key}', *lines[mid:n],
                              'Output the exact AUDIT KEY first, then count upward from 1.'])
            return {'model': args.model, 'messages': [{'role': 'user', 'content': text}],
                    'reasoning_effort': 'none'}

        low, high, best = 1, len(lines), None
        while low <= high:
            mid = (low + high) // 2
            body = payload(mid)
            with request('/tokenize', body) as response:
                count = json.load(response)['count']
            if count <= target:
                best = (body, count)
                low = mid + 1
            else:
                high = mid - 1
        if not best or best[1] < target - 64:
            raise RuntimeError('could not size the prompt')
        print(f'Prepared {best[1]} tokens, key {key}', flush=True)
        return best[0], key

    def generate(item):
        body, key = item
        barrier.wait(timeout=10)
        start = time.monotonic()
        first = usage = None
        chunks = []
        with request('/v1/chat/completions', dict(body, stream=True, temperature=0,
                     min_tokens=generated, max_tokens=generated,
                     stream_options={'include_usage': True})) as response:
            for line in response:
                if not line.startswith(b'data: ') or line.strip() == b'data: [DONE]':
                    continue
                result = json.loads(line[6:])
                if 'error' in result:
                    raise RuntimeError(result['error'])
                usage = result.get('usage') or usage
                for choice in result.get('choices', []):
                    if content := choice.get('delta', {}).get('content'):
                        if first is None:
                            first = time.monotonic() - start
                        chunks.append(content)
        output = ''.join(chunks)
        return {'key': key, 'retrieved': key in output[:80], 'output_prefix': output[:80],
                'ttft_seconds': first, 'total_seconds': time.monotonic() - start, 'usage': usage}

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        items = list(pool.map(prepare, seeds))
        before = metrics()
        if before['num_requests_running'] or before['num_requests_waiting']:
            raise RuntimeError('endpoint is busy; retry when idle')
        futures = [pool.submit(generate, item) for item in items]
        peak = 0
        while not all(f.done() for f in futures):
            sample = metrics()
            peak = max(peak, sample['num_requests_running'])
            print('metrics:', sample, flush=True)
            concurrent.futures.wait(futures, timeout=2)
        after = metrics()
        preemptions = after['num_preemptions_total'] - before['num_preemptions_total']
        results = [f.result() for f in futures]
        print(json.dumps({'peak_running': peak, 'preemptions': preemptions,
                          'requests': results}, indent=2), flush=True)
        return 0 if peak == 2 and preemptions == 0 and all(r['retrieved'] for r in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
