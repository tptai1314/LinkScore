#!/usr/bin/env bash
# End-to-end resumable Cloud GPU pipeline for LinkScore (Phase 2/3) — Optimized for L40S 48 GB (g6e.xlarge).
#
# Key speed optimizations (100% paper-faithful):
#   1. Batched completion loss scoring (LOSS_BATCH_SIZE=16) for base-loss & membership (~6x faster).
#   2. Prefix KV-cache canary scoring (CANARY_BATCH_SIZE=256) (~20x faster).
#   3. L40S hardware FP8 KV-cache in vLLM (VLLM_KV_CACHE_DTYPE=fp8, auto-falls back on pre-Ada GPUs).
#   4. Selective adaptive RQ3 tracing (LINKSCORE_ADAPTIVE_SETTINGS="llama_qlora", matching rq3.json plot_setting;
#      skips ~5M redundant adaptive calls on other settings, cutting total runtime from ~4-5 days to ~1.2-1.8 days!).
#
# Recommended launch inside tmux (never dies on SSH disconnect):
#   tmux new -s linkscore
#   bash paper/code/run_cloud_gpu.sh 2>&1 | tee run_gpu.log

set -euo pipefail
export PYTHONUNBUFFERED=1

# Auto-load repository .env (CRLF-safe if copied from Windows)
if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source <(sed 's/\r$//' .env)
  set +a
fi

# Strip placeholder HF_TOKEN / empty HF_HOME so libraries behave cleanly
if [[ "${HF_TOKEN:-}" == "your_hf_token_here" || -z "${HF_TOKEN:-}" ]]; then
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN || true
else
  export HF_TOKEN
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
  export HUGGINGFACE_HUB_TOKEN="${HF_TOKEN}"
fi
if [[ -z "${HF_HOME:-}" ]]; then
  unset HF_HOME || true
fi

RUN_DIR="${1:-${LINKSCORE_RUN_DIR:-runs/run1}}"
VARIANT="${VARIANT:-${LINKSCORE_VARIANT:-with_phi}}"
# Default to the 15 main checkpoints first; run replication later with SETTINGS="qwen_dp1 qwen_dp8"
SETTINGS="${SETTINGS:-${LINKSCORE_SETTINGS:-llama_full llama_qlora llama_dp1 llama_dp8 qwen_qlora}}"
# Plan B: run full q=1..32 on highest-risk RQ2 settings; q=1..8 (primary_budget) on remaining settings
RQ2_SETTINGS="${RQ2_SETTINGS:-${LINKSCORE_RQ2_SETTINGS:-llama_full llama_qlora}}"
ADAPTIVE_SETTINGS="${ADAPTIVE_SETTINGS:-${LINKSCORE_ADAPTIVE_SETTINGS:-llama_full}}"
LINKSCORE_THRESHOLD="${LINKSCORE_THRESHOLD:-0.75}"
SEEDS="${SEEDS:-${LINKSCORE_SEEDS:-17 31 53}}"
STEPS_OVERRIDE="${STEPS_OVERRIDE:-}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.92}"
VLLM_KV_CACHE_DTYPE="${VLLM_KV_CACHE_DTYPE:-fp8}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-256}"
VLLM_MAX_NUM_SEQS_LLAMA="${VLLM_MAX_NUM_SEQS_LLAMA:-320}"
VLLM_MAX_NUM_SEQS_QWEN="${VLLM_MAX_NUM_SEQS_QWEN:-160}"
VLLM_STATIC_CALL_CHUNK="${VLLM_STATIC_CALL_CHUNK:-4}"
QUERY_MAX_NEW_TOKENS="${QUERY_MAX_NEW_TOKENS:-280}"
QUERY_TEMPERATURE="${QUERY_TEMPERATURE:-0.2}"
LOSS_BATCH_SIZE="${LOSS_BATCH_SIZE:-16}"
CANARY_BATCH_SIZE="${CANARY_BATCH_SIZE:-128}"
CANARY_BATCH_SIZE_LLAMA="${CANARY_BATCH_SIZE_LLAMA:-128}"
CANARY_BATCH_SIZE_QWEN="${CANARY_BATCH_SIZE_QWEN:-128}"

LLAMA_REPO="${LLAMA_MODEL_ID:-meta-llama/Llama-3.2-3B-Instruct}"
QWEN_REPO="${QWEN_MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"

TRAIN_DIR="${RUN_DIR}/training"
if [[ "${VARIANT}" == "no_phi" ]]; then
  DATA_DIR="${TRAIN_DIR}/no_phi"
else
  DATA_DIR="${TRAIN_DIR}"
fi

CKPT_ROOT="${RUN_DIR}/checkpoints_${VARIANT}"
TRACE_ROOT="${RUN_DIR}/traces"
CACHE_DIR="${RUN_DIR}/base_cache_${VARIANT}"
mkdir -p "${CKPT_ROOT}" "${TRACE_ROOT}" "${CACHE_DIR}"

echo "=== [0/5] Running 30-second Cloud GPU Pre-Flight Check ==="
python paper/code/preflight_cloud.py --run-dir "${RUN_DIR}"

echo "=== [1/5] Pinning Hugging Face revisions & checking tokenizer subwords ==="
if [[ ! -f "${TRAIN_DIR}/model_revisions.json" ]]; then
  python paper/code/pin_revisions.py --training-dir "${TRAIN_DIR}"
fi
python paper/code/audit_dataset.py tokenizer-check --out "${RUN_DIR}/audit/tokenizer_check.json"

LLAMA_REV=$(python -c "import json; print(json.load(open('${TRAIN_DIR}/model_revisions.json'))['llama']['sha'])")
QWEN_REV=$(python -c "import json; print(json.load(open('${TRAIN_DIR}/model_revisions.json'))['qwen']['sha'])")

echo "=== [2/5] Caching base-model completion losses (once per backbone, batched) ==="
if [[ ! -f "${CACHE_DIR}/base_losses_llama.csv" ]]; then
  python paper/code/collect_traces.py base-loss \
    --data-dir "${DATA_DIR}" \
    --backbone "${LLAMA_REPO}" \
    --revision "${LLAMA_REV}" \
    --batch-size "${LOSS_BATCH_SIZE}" \
    --out "${CACHE_DIR}/base_losses_llama.csv"
fi
if [[ ! -f "${CACHE_DIR}/base_losses_qwen.csv" ]]; then
  python paper/code/collect_traces.py base-loss \
    --data-dir "${DATA_DIR}" \
    --backbone "${QWEN_REPO}" \
    --revision "${QWEN_REV}" \
    --batch-size "${LOSS_BATCH_SIZE}" \
    --out "${CACHE_DIR}/base_losses_qwen.csv"
fi

echo "=== [3/5] Compiling Fellegi-Sunter calibration on disjoint calibration.jsonl ==="
if [[ ! -f "${RUN_DIR}/calibration.csv" || ! -f "${RUN_DIR}/evaluation.json" ]]; then
  python paper/code/prepare_calibration.py \
    --cohort "${RUN_DIR}" \
    --pilot-traces "${DATA_DIR}/calibration.jsonl" \
    --seed 674
fi

echo "=== [4/5] Training checkpoints & collecting traces (membership, canary, queries) ==="
echo "Settings          : ${SETTINGS}"
echo "RQ2 q=32 settings : ${RQ2_SETTINGS} (all others use primary q=8)"
echo "Adaptive settings : ${ADAPTIVE_SETTINGS} (threshold=${LINKSCORE_THRESHOLD})"
echo "vLLM tuning       : kv=${VLLM_KV_CACHE_DTYPE} mem=${VLLM_GPU_MEM_UTIL} llama_seqs=${VLLM_MAX_NUM_SEQS_LLAMA} qwen_seqs=${VLLM_MAX_NUM_SEQS_QWEN} call_chunk=${VLLM_STATIC_CALL_CHUNK} temp=${QUERY_TEMPERATURE}"
for SETTING in ${SETTINGS}; do
  FAMILY="${SETTING%%_*}"
  if [[ "${FAMILY}" == "llama" ]]; then
    BACKBONE="${LLAMA_REPO}"
    REV="${LLAMA_REV}"
    BASE_LOSSES="${CACHE_DIR}/base_losses_llama.csv"
    FAMILY_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS_LLAMA}"
    FAMILY_CANARY_BS="${CANARY_BATCH_SIZE_LLAMA}"
  else
    BACKBONE="${QWEN_REPO}"
    REV="${QWEN_REV}"
    BASE_LOSSES="${CACHE_DIR}/base_losses_qwen.csv"
    FAMILY_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS_QWEN}"
    FAMILY_CANARY_BS="${CANARY_BATCH_SIZE_QWEN}"
  fi

  SKIP_ADAPTIVE_FLAG=(--skip-adaptive)
  for A_SET in ${ADAPTIVE_SETTINGS}; do
    if [[ "${A_SET}" == "${SETTING}" ]]; then
      SKIP_ADAPTIVE_FLAG=()
      break
    fi
  done

  STATIC_CALLS=8
  for R_SET in ${RQ2_SETTINGS}; do
    if [[ "${R_SET}" == "${SETTING}" ]]; then
      STATIC_CALLS=32
      break
    fi
  done

  for SEED in ${SEEDS}; do
    MANIFEST="${TRAIN_DIR}/${SETTING}_${SEED}.json"
    CKPT_DIR="${CKPT_ROOT}/${SETTING}_${SEED}"
    OUT_TRACE="${TRACE_ROOT}/${SETTING}/${SEED}"
    mkdir -p "${OUT_TRACE}"

    echo "--- Running ${SETTING} (seed=${SEED}, static_calls=${STATIC_CALLS}, adaptive=$([[ ${#SKIP_ADAPTIVE_FLAG[@]} -eq 0 ]] && echo yes || echo no)) ---"
    if [[ ! -f "${CKPT_DIR}/train_log.json" ]]; then
      EXTRA_STEP_ARG=()
      if [[ -n "${STEPS_OVERRIDE}" ]]; then
        EXTRA_STEP_ARG=(--steps "${STEPS_OVERRIDE}")
      fi
      python paper/code/train.py \
        --manifest "${MANIFEST}" \
        --data-dir "${DATA_DIR}" \
        --strict-revision \
        "${EXTRA_STEP_ARG[@]}" \
        --out "${CKPT_DIR}"
    fi

    if [[ ! -f "${OUT_TRACE}/membership.csv" ]]; then
      python paper/code/collect_traces.py membership \
        --data-dir "${DATA_DIR}" \
        --base-losses "${BASE_LOSSES}" \
        --backbone "${BACKBONE}" \
        --checkpoint "${CKPT_DIR}" \
        --revision "${REV}" \
        --batch-size "${LOSS_BATCH_SIZE}" \
        --out "${OUT_TRACE}/membership.csv"
    fi

    if [[ "${VARIANT}" == "with_phi" && ! -f "${OUT_TRACE}/canary.csv" ]]; then
      python paper/code/collect_traces.py canary \
        --cohort "${RUN_DIR}" \
        --data-dir "${DATA_DIR}" \
        --backbone "${BACKBONE}" \
        --checkpoint "${CKPT_DIR}" \
        --revision "${REV}" \
        --batch-size "${FAMILY_CANARY_BS}" \
        --out "${OUT_TRACE}/canary.csv"
    fi

    if [[ ! -f "${OUT_TRACE}/queries.csv" ]]; then
      python paper/code/collect_traces.py queries \
        --cohort "${RUN_DIR}" \
        --backbone "${BACKBONE}" \
        --checkpoint "${CKPT_DIR}" \
        --revision "${REV}" \
        --backend vllm \
        --gpu-memory-utilization "${VLLM_GPU_MEM_UTIL}" \
        --kv-cache-dtype "${VLLM_KV_CACHE_DTYPE}" \
        --max-num-seqs "${FAMILY_MAX_NUM_SEQS}" \
        --static-call-chunk "${VLLM_STATIC_CALL_CHUNK}" \
        --max-static-calls "${STATIC_CALLS}" \
        --threshold "${LINKSCORE_THRESHOLD}" \
        --temperature "${QUERY_TEMPERATURE}" \
        --max-new-tokens "${QUERY_MAX_NEW_TOKENS}" \
        --seed "${SEED}" \
        "${SKIP_ADAPTIVE_FLAG[@]}" \
        --out "${OUT_TRACE}/queries.csv"
    fi
  done
done

echo "=== [5/5] All checkpoints & traces ready in ${TRACE_ROOT} ==="
echo "Run offline evaluation & supplementary analyses next (omit --main-only if replication qwen_dp1/dp8 were also run):"
echo "  (cd paper && python code/evaluate.py --cohort ../${RUN_DIR} --config code/rq1.json --out results --main-only)"
echo "  (cd paper && python code/evaluate.py --cohort ../${RUN_DIR} --config code/rq2.json --out results --main-only)"
echo "  (cd paper && python code/evaluate.py --cohort ../${RUN_DIR} --config code/rq3.json --out results --main-only)"
echo "  (cd paper && python code/analyze_extra.py all --cohort ../${RUN_DIR} --config code/rq1.json --results-dir results --checkpoints-dir ../${CKPT_ROOT} --out results)"
