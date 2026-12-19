#!/bin/bash
# A/B the SM86 tuning candidates on the live llm.service slot; restores the
# original env file and verifies the server on exit.
set -u
cd /home/zacksiri/llm
AB=$PWD/benchmarks/inkling-vllm-int8/ab
BENCH=/home/zacksiri/Projects/llm-lab/modules/inkling2-mini-ampere
ENV=.env.inkling-vllm-int8
ORIG=$AB/env.orig
cp "$ENV" "$ORIG"
log() { echo "$(date -Is) $*" | tee -a "$AB/progress.log"; }

restart() {  # $1 = expected max_model_len, $2 = output dir
  local old new
  old=$(docker compose ps -q llm)
  docker compose stop -t 30 llm >/dev/null 2>&1
  for _ in $(seq 1 210); do
    new=$(docker compose ps -q llm)
    if [[ -n "$new" && "$new" != "$old" ]] &&
       curl -fsS --max-time 2 http://127.0.0.1:6002/v1/models 2>/dev/null |
         jq -e ".data[0].max_model_len == $1" >/dev/null; then
      docker compose logs --no-color llm > "$2/startup.log"
      return 0
    fi
    sleep 2
  done
  docker compose logs --no-color --tail=300 llm > "$2/startup-failure.log"
  return 1
}

restore() {
  log "restoring original config"
  cp "$ORIG" "$ENV"
  mkdir -p "$AB/restored"
  if restart 250000 "$AB/restored" && python3 "$BENCH/tools/smoke.py" --dspark > "$AB/restored/smoke.log" 2>&1; then
    log "restored: OK"
  else
    log "restored: FAILED, see $AB/restored"
  fi
}
trap restore EXIT

run() {  # $1 = name, rest = KEY=VALUE overrides
  local name=$1; shift
  local out=$AB/$name
  mkdir -p "$out"
  { cat "$ORIG"; echo "INKLING_VLLM_DSPARK_IMAGE=local/inkling-vllm-int8:sm86-tune"; printf '%s\n' "$@"; } > "$ENV"
  cp "$ENV" "$out/env"
  log "$name: starting ($*)"
  if ! restart 250000 "$out"; then
    log "$name: STARTUP FAILED"; echo '{"startup":"failed"}' > "$out/result.json"; return 1
  fi
  grep -E 'GPU KV cache size|fit within the requested' "$out/startup.log" | tail -2 > "$out/kv.txt"
  if ! python3 "$BENCH/tools/smoke.py" --dspark > "$out/smoke.log" 2>&1; then
    log "$name: SMOKE FAILED"; echo '{"smoke":"failed"}' > "$out/result.json"; return 1
  fi
  (cd "$BENCH/benchmarks" && timeout 600 python3 ab_bench.py) > "$out/result.json" 2> "$out/bench-errors.log" \
    || { log "$name: BENCH FAILED"; return 1; }
  log "$name: $(jq -c '{code:(.code.tok_s|floor),prose:(.prose.tok_s|floor),pair:(.pair.aggregate_tok_s|floor),ttft64k:(.long64k.ttft_s*10|floor/10),dec64k:(.long64k.decode_tok_s|floor)}' "$out/result.json") kv=$(grep -oE 'GPU KV cache size: [0-9,]+' "$out/kv.txt")"
}

log "A/B start"
run base
run async 'INKLING_VLLM_ASYNC_FLAG=--async-scheduling' ||
  run async-c1024 'INKLING_VLLM_ASYNC_FLAG=--async-scheduling' 'INKLING_VLLM_PREFILL_CHUNK=1024'
run verify48 'INKLING_SM86_INT8_VERIFY_SPLITS=48' 'INKLING_SM86_INT8_VERIFY_TILE=1'
run k3 'INKLING_DSPARK_K=3' 'INKLING_VLLM_DECODE_GRAPH_TOKENS=8'
run k2 'INKLING_DSPARK_K=2' 'INKLING_VLLM_DECODE_GRAPH_TOKENS=6'
run customar 'INKLING_VLLM_CUSTOM_AR_FLAG=--no-disable-custom-all-reduce'
run chunk4096 'INKLING_VLLM_PREFILL_CHUNK=4096'
log "A/B done"
