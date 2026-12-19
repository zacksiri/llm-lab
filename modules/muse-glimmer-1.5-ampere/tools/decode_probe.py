#!/usr/bin/env python3
"""Warm single-stream decode probe: code, JSON and prose, two runs each, with DFlash acceptance
read from /metrics. Short prompts, reasoning_effort=low. Set GLIMMER_BASE_URL to override."""
import json, time, urllib.request, sys
import os
B=os.environ.get("GLIMMER_BASE_URL","http://127.0.0.1:6005")
P={"code":"Write a Python LRU cache class with get/put in O(1) using a dict and a doubly linked list, plus 5 unittest tests. Output only code.",
   "tool_json":"Produce a JSON array of 40 objects describing fictional employees with fields id, name, email, department, salary. Output only the JSON.",
   "prose":"Write a 400-word essay on why lighthouses were important to 19th-century shipping."}
def m():
    d={}
    for l in urllib.request.urlopen(B+"/metrics").read().decode().splitlines():
        if l.startswith("vllm:spec_decode_num_") and "_total{" in l: d[l.split("{")[0]]=float(l.split()[-1])
    return d
for name,p in P.items():
  for run in range(2):
    m0=m(); body={"model":"muse-glimmer-1.5-30b","stream":True,"max_tokens":3000,"reasoning_effort":"low","stream_options":{"include_usage":True},"messages":[{"role":"user","content":p}]}
    req=urllib.request.Request(B+"/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    t0=time.time(); first=None; usage=None
    for raw in urllib.request.urlopen(req):
        s=raw.decode().strip()
        if not s.startswith("data: ") or s=="data: [DONE]": continue
        ev=json.loads(s[6:]); usage=ev.get("usage") or usage
        for c in ev.get("choices",[]):
            d=c.get("delta",{})
            if first is None and (d.get("content") or d.get("reasoning")): first=time.time()
    t1=time.time(); m1=m()
    dr=m1["vllm:spec_decode_num_draft_tokens_total"]-m0["vllm:spec_decode_num_draft_tokens_total"]; ac=m1["vllm:spec_decode_num_accepted_tokens_total"]-m0["vllm:spec_decode_num_accepted_tokens_total"]
    n=usage["completion_tokens"]
    print(f"{name:9s} run{run}: {n:5d} tok, TTFT {first-t0:.2f}s, decode {n/(t1-first):6.1f} tok/s, draft acceptance {ac/dr*100:4.1f}%, tokens/step {1+ac/(dr/15):.2f}")
