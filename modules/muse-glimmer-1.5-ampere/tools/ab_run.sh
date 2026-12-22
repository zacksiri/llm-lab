#!/usr/bin/env bash
# Boot each A/B arm, probe it, and tear it down. Needs both A4500s free (llm.service stopped).
#   tools/ab_run.sh                       # all arms
#   tools/ab_run.sh customar humming      # chosen arms
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=benchmarks/ab; mkdir -p "$OUT"
DC=(docker compose -f compose.yaml -f compose.ab.yaml)
AR_OFF=--disable-custom-all-reduce AR_ON=--no-disable-custom-all-reduce

# arm -> custom-AR flag, linear backend, sliding-window backend, global-layer backend, draft tokens
arm_env() {
  case $1 in
    baseline*)    echo "$AR_OFF auto FLASH_ATTN FLASH_ATTN 15" ;;
    customar)     echo "$AR_ON auto FLASH_ATTN FLASH_ATTN 15" ;;
    humming)      echo "$AR_ON humming FLASH_ATTN FLASH_ATTN 15" ;;
    tritonswa)    echo "$AR_ON auto TRITON_ATTN FLASH_ATTN 15" ;;
    all)          echo "$AR_ON humming TRITON_ATTN FLASH_ATTN 15" ;;
    tritonglobal) echo "$AR_ON humming FLASH_ATTN TRITON_ATTN 15" ;;
    speck7)       echo "$AR_ON humming FLASH_ATTN FLASH_ATTN 7" ;;
    *) return 1 ;;
  esac
}

for g in 1 2; do
  used=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
  if ((used > 1000)); then echo "GPU $g has ${used} MiB in use; stop llm.service first" >&2; exit 1; fi
done
trap '"${DC[@]}" down --timeout 60 >/dev/null 2>&1' EXIT

[[ $# -gt 0 ]] || set -- baseline customar humming tritonswa all baseline2
for arm in "$@"; do
  read -r ar lin swa glob k < <(arm_env "$arm") || { echo "unknown arm $arm" >&2; exit 2; }
  export GLIMMER_CUSTOM_AR_FLAG=$ar AB_LINEAR_BACKEND=$lin AB_SWA_BACKEND=$swa AB_GLOBAL_BACKEND=$glob GLIMMER_SPEC_K=$k
  echo "=== $arm: $ar linear=$lin swa=$swa global=$glob k=$k ($(date +%T))"
  t0=$SECONDS
  "${DC[@]}" up -d >/dev/null 2>&1 || { echo "$arm: compose up failed"; continue; }
  ready=0
  while ((SECONDS - t0 < 900)); do
    curl -fsS -m 3 localhost:6005/health >/dev/null 2>&1 && { ready=1; break; }
    [[ -n $("${DC[@]}" ps -q --status running glimmer) ]] || break
    sleep 5
  done
  if ((ready)); then
    echo "ready in $((SECONDS - t0))s"
    timeout 1500 python3 tools/ab_probe.py --label "$arm" --json "$OUT/$arm.json" 2>&1 | tee "$OUT/$arm.txt"
    python3 tools/logprob_check.py --out "$OUT/$arm.logprobs.json" --ref "$OUT/production.logprobs.json" | tee -a "$OUT/$arm.txt"
    if [[ " ${AB_VALIDATE:-humming tritonglobal} " == *" $arm "* ]]; then  # promotion candidates
      python3 tools/smoke.py 2>&1 | tee "$OUT/$arm.smoke.txt"
      python3 tools/long_concurrency_probe.py --followup --json "$OUT/$arm.2x262k.json" 2>&1 | tee "$OUT/$arm.2x262k.txt"
    fi
    nvidia-smi -i 1,2 --query-gpu=index,memory.used,memory.total --format=csv,noheader
  else
    echo "$arm: NOT READY"
  fi
  "${DC[@]}" logs --no-color glimmer >"$OUT/$arm.server.log" 2>&1
  grep -ohE "Using \[.*\] all-reduce backends|(Marlin|Humming)[A-Za-z0-9]*(NvFp4|Mxfp8)LinearKernel|GPU KV cache size: [0-9,]+ tokens|OutOfMemoryError|illegal memory access|Traceback" \
    "$OUT/$arm.server.log" | sort | uniq -c
  "${DC[@]}" down --timeout 60 >/dev/null 2>&1
  for _ in {1..30}; do
    (($(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits) < 1000)) && break
    sleep 2
  done
done
echo "=== done ($(date +%T))"
