#!/usr/bin/env bash
# End-to-end resumable Cloud GPU pipeline for LinkScore (Phase 2/3).
# Target hardware: 1x Linux GPU with 24-48 GB VRAM (RTX 4090 / A100 / L40S / RTX 5000 Ada).
#
# All tokens & defaults (HF_TOKEN, HF_HOME, LLAMA_MODEL_ID, QWEN_MODEL_ID,
# LINKSCORE_RUN_DIR, LINKSCORE_VARIANT, LINKSCORE_SETTINGS, LINKSCORE_SEEDS,
# VLLM_GPU_MEM_UTIL, CANARY_BATCH_SIZE, STEPS_OVERRIDE) are loaded automatically from `.env`.
#
# Usage (from repository root — just fill in HF_TOKEN in .env and run):
#   bash paper/code/run_cloud_gpu.sh

set -euo pipefail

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
SETTINGS="${SETTINGS:-${LINKSCORE_SETTINGS:-llama_full llama_qlora llama_dp1 llama_dp8 qwen_qlora qwen_dp1 qwen_dp8}}"
SEEDS="${SEEDS:-${LINKSCORE_SEEDS:-17 31 53}}"
STEPS_OVERRIDE="${STEPS_OVERRIDE:-}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.90}"
CANARY_BATCH_SIZE="${CANARY_BATCH_SIZE:-256}"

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

echo "=== [1/5] Pinning Hugging Face revisions & checking tokenizer subwords ==="
if [[ ! -f "${TRAIN_DIR}/model_revisions.json" ]]; then
  python paper/code/pin_revisions.py --training-dir "${TRAIN_DIR}"
fi
python paper/code/audit_dataset.py tokenizer-check --out "${RUN_DIR}/audit/tokenizer_check.json"

LLAMA_REV=$(python -c "import json; print(json.load(open('${TRAIN_DIR}/model_revisions.json'))['llama']['sha'])")
QWEN_REV=$(python -c "import json; print(json.load(open('${TRAIN_DIR}/model_revisions.json'))['qwen']['sha'])")

echo "=== [2/5] Caching base-model completion losses (once per backbone) ==="
if [[ ! -f "${CACHE_DIR}/base_losses_llama.csv" ]]; then
  python paper/code/collect_traces.py base-loss \
    --data-dir "${DATA_DIR}" \
    --backbone "${LLAMA_REPO}" \
    --revision "${LLAMA_REV}" \
    --out "${CACHE_DIR}/base_losses_llama.csv"
fi
if [[ ! -f "${CACHE_DIR}/base_losses_qwen.csv" ]]; then
  python paper/code/collect_traces.py base-loss \
    --data-dir "${DATA_DIR}" \
    --backbone "${QWEN_REPO}" \
    --revision "${QWEN_REV}" \
    --out "${CACHE_DIR}/base_losses_qwen.csv"
fi

echo "=== [3/5] Training pilot model & compiling Fellegi-Sunter calibration ==="
PILOT_CKPT="${CKPT_ROOT}/pilot_qlora"
if [[ ! -f "${PILOT_CKPT}/train_log.json" ]]; then
  python paper/code/train.py \
    --pilot \
    --data-dir "${DATA_DIR}" \
    --backbone "${LLAMA_REPO}" \
    --revision "${LLAMA_REV}" \
    --seed 17 \
    --steps "${STEPS_OVERRIDE:-32}" \
    --out "${PILOT_CKPT}"
fi
if [[ ! -f "${RUN_DIR}/calibration.csv" || ! -f "${RUN_DIR}/evaluation.json" ]]; then
  python paper/code/collect_traces.py pilot-calibration \
    --cohort "${RUN_DIR}" \
    --backbone "${LLAMA_REPO}" \
    --checkpoint "${PILOT_CKPT}" \
    --revision "${LLAMA_REV}" \
    --backend vllm \
    --gpu-memory-utilization "${VLLM_GPU_MEM_UTIL}" \
    --out "${RUN_DIR}/calibration_notes.jsonl"
fi

echo "=== [4/5] Training checkpoints & collecting traces (membership, canary, queries) ==="
for SETTING in ${SETTINGS}; do
  FAMILY="${SETTING%%_*}"
  if [[ "${FAMILY}" == "llama" ]]; then
    BACKBONE="${LLAMA_REPO}"
    REV="${LLAMA_REV}"
    BASE_LOSSES="${CACHE_DIR}/base_losses_llama.csv"
  else
    BACKBONE="${QWEN_REPO}"
    REV="${QWEN_REV}"
    BASE_LOSSES="${CACHE_DIR}/base_losses_qwen.csv"
  fi

  for SEED in ${SEEDS}; do
    MANIFEST="${TRAIN_DIR}/${SETTING}_${SEED}.json"
    CKPT_DIR="${CKPT_ROOT}/${SETTING}_${SEED}"
    OUT_TRACE="${TRACE_ROOT}/${SETTING}/${SEED}"
    mkdir -p "${OUT_TRACE}"

    echo "--- Running ${SETTING} (seed=${SEED}) ---"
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
        --out "${OUT_TRACE}/membership.csv"
    fi

    if [[ "${VARIANT}" == "with_phi" && ! -f "${OUT_TRACE}/canary.csv" ]]; then
      python paper/code/collect_traces.py canary \
        --cohort "${RUN_DIR}" \
        --data-dir "${DATA_DIR}" \
        --backbone "${BACKBONE}" \
        --checkpoint "${CKPT_DIR}" \
        --revision "${REV}" \
        --batch-size "${CANARY_BATCH_SIZE}" \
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
        --seed "${SEED}" \
        --out "${OUT_TRACE}/queries.csv"
    fi
  done
done

echo "=== [5/5] All checkpoints & traces ready in ${TRACE_ROOT} ==="
echo "Run offline evaluation & supplementary analyses next:"
echo "  (cd paper && python code/evaluate.py --cohort ../${RUN_DIR} --config code/rq1.json --out results)"
echo "  (cd paper && python code/evaluate.py --cohort ../${RUN_DIR} --config code/rq2.json --out results)"
echo "  (cd paper && python code/evaluate.py --cohort ../${RUN_DIR} --config code/rq3.json --out results)"
echo "  (cd paper && python code/analyze_extra.py all --cohort ../${RUN_DIR} --config code/rq1.json --results-dir results --checkpoints-dir ../${CKPT_ROOT} --out results)"
