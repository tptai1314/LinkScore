#!/usr/bin/env bash
# Phase 2 helper: re-generate clean black-box queries for Qwen2.5-7B-Instruct QLoRA (seeds 17, 31, 53)
# without uncalibrated FP8 KV-cache (uses BF16 KV-cache 'auto' and built-in degeneration check).
#
# Usage on EC2:
#   bash paper/code/rerun_qwen_queries.sh
# Optional fallback if vLLM+LoRA still shows any issue:
#   BACKEND=hf LOAD_IN_4BIT=1 bash paper/code/rerun_qwen_queries.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

COHORT="runs/run1"
QWEN_ID="${QWEN_MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
QWEN_REV=$(python -c "import json; print(json.load(open('$COHORT/training/model_revisions.json'))['qwen']['sha'])")
BACKEND="${BACKEND:-vllm}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-0}"
VLLM_MEM="${VLLM_GPU_MEM_UTIL:-0.90}"
VLLM_SEQS="${VLLM_MAX_NUM_SEQS_QWEN:-96}"
VLLM_CHUNK="${VLLM_STATIC_CALL_CHUNK:-2}"
TEMP="${QUERY_TEMPERATURE:-0.2}"
THRESH="${LINKSCORE_THRESHOLD:-0.75}"

for seed in 17 31 53; do
  ckpt="$COHORT/checkpoints_with_phi/qwen_qlora_${seed}"
  out_dir="$COHORT/traces/qwen_qlora/${seed}"
  if [ -f "$out_dir/.clean_kv_auto" ]; then
    echo "=== Skipping already-clean qwen_qlora seed=$seed ==="
    continue
  fi
  if [ ! -d "$ckpt" ]; then
    echo "[ERROR] Missing checkpoint: $ckpt"
    exit 1
  fi
  # Back up corrupted FP8 traces before regenerating
  if [ -f "$out_dir/queries.csv" ] && [ ! -f "$out_dir/queries.corrupted_fp8.bak.csv" ]; then
    mv "$out_dir/queries.csv" "$out_dir/queries.corrupted_fp8.bak.csv"
  fi
  rm -f "$out_dir/queries.csv" "$out_dir/queries.checkpoint.jsonl"

  extra_flags=()
  if [ "$LOAD_IN_4BIT" = "1" ]; then
    extra_flags=(--load-in-4bit)
  fi

  echo "=== Re-generating clean qwen_qlora seed=$seed (backend=$BACKEND, kv_cache=auto) ==="
  python paper/code/collect_traces.py queries \
    --cohort "$COHORT" \
    --backbone "$QWEN_ID" --revision "$QWEN_REV" \
    --checkpoint "$ckpt" \
    --backend "$BACKEND" \
    "${extra_flags[@]}" \
    --seed "$seed" \
    --max-static-calls 8 \
    --skip-adaptive \
    --temperature "$TEMP" \
    --threshold "$THRESH" \
    --gpu-memory-utilization "$VLLM_MEM" \
    --kv-cache-dtype auto \
    --max-num-seqs "$VLLM_SEQS" \
    --static-call-chunk "$VLLM_CHUNK" \
    --out "$out_dir/queries.csv"
  date -u +"%Y-%m-%dT%H:%M:%SZ" > "$out_dir/.clean_kv_auto"
done

echo "=== Re-running offline RQ1-RQ3 & CPU diagnostics ==="
python paper/code/evaluate.py --cohort "$COHORT" --config paper/code/rq1.json --out paper/results --main-only
python paper/code/evaluate.py --cohort "$COHORT" --config paper/code/rq2.json --out paper/results --main-only
python paper/code/evaluate.py --cohort "$COHORT" --config paper/code/rq3.json --out paper/results --main-only
python paper/code/analyze_plan_cpu.py --cohort "$COHORT" --out paper/results/plan3day
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$COHORT/traces/qwen_qlora/.clean_kv_auto_verified"
echo "DONE: Clean Qwen2.5-7B QLoRA traces and updated CSVs are ready for Phase 2!"
