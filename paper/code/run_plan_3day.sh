#!/usr/bin/env bash
# LinkScore 3-Day Diagnostic & Strengthening GPU Queue (Single NVIDIA L4 24GB)
#
# Execution order (all steps auto-resume if their output files already exist):
#   [Step0] Re-generate clean qwen_qlora queries (kv_cache=auto, 3 seeds) (~1.5 h)
#   [Pre]   Cache base-model completion losses on no_phi (Llama + Qwen)   (~3 min)
#   [Job 0] Base Llama-3.2-3B-Instruct null baseline (q=8, canary, util)  (~1.0 h)
#   [Task5] Body-only MIA (no SYNPHI) on all existing 15 checkpoints      (~0.6 h)
#   [Job 1] no_phi Full FT (10 epochs, seed=17) + eval (q=8, MIA)         (~5.4 h)
#   [Job 2] no_phi QLoRA   (10 epochs, seed=17) + eval (q=8, MIA)         (~4.9 h)
#           --> Prints Day-2 Decision Gate table immediately after Job 2!
#   [Job 3] with_phi QLoRA 20 epochs (seed=17), save ep 2,4,6,10,15,20    (~14 h total w/ 6 evals)
#   [Job 4] (Optional, RUN_JOB4=1) with_phi Full FT 10 ep, save 2,4,6,8,10 (~9.5 h total w/ 5 evals)
#   [Bonus] (Optional, RUN_NOPHI_SEED31=1) no_phi Full FT seed=31         (~5.4 h)
#
# Launch inside tmux on EC2:
#   tmux new -d -s plan3day "cd ~/LinkScore && source .venv/bin/activate && bash paper/code/run_plan_3day.sh 2>&1 | tee -a run_plan3day.log"
#
# Environment toggles (all optional):
#   RUN_QWEN_FIX=1        Default: 1 (re-run qwen_qlora queries cleanly if not yet verified)
#   STOP_AFTER_GATE=1     Default: 0 (set 1 to stop right after Job 2 Decision Gate, ~13.5h total)
#   RUN_JOB4=1            Enable Job 4 (Full FT 10-epoch trajectory) automatically after Job 3
#   RUN_NOPHI_SEED31=1    Enable bonus seed=31 for no_phi Full FT if GPU budget remains
#   QLORA_SAVE_EPOCHS     Default: "2,4,6,10,15,20" (set "2,4,6,10" to trim time)
#   FULL_SAVE_EPOCHS      Default: "2,4,6,8,10"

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
DATA_WITH_PHI="$COHORT/training"
DATA_NO_PHI="$COHORT/training/no_phi"
BASE_CACHE_PHI="$COHORT/base_cache_with_phi"
BASE_CACHE_NOPHI="$COHORT/base_cache_no_phi"
CKPT_ORIG="$COHORT/checkpoints_with_phi"
CKPT_PLAN="$COHORT/checkpoints_plan3day"
TRACES_PLAN="$COHORT/traces_plan3day"
RESULTS_PLAN="paper/results/plan3day"

LLAMA_ID="${LLAMA_MODEL_ID:-meta-llama/Llama-3.2-3B-Instruct}"
QWEN_ID="${QWEN_MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"

LOSS_BS="${LOSS_BATCH_SIZE:-16}"
CANARY_BS="${CANARY_BATCH_SIZE:-128}"
VLLM_MEM="${VLLM_GPU_MEM_UTIL:-0.93}"
VLLM_KV="${VLLM_KV_CACHE_DTYPE:-fp8}"
VLLM_SEQS_LLAMA="${VLLM_MAX_NUM_SEQS_LLAMA:-320}"
VLLM_CHUNK="${VLLM_STATIC_CALL_CHUNK:-4}"
TEMP="${QUERY_TEMPERATURE:-0.2}"
THRESH="${LINKSCORE_THRESHOLD:-0.75}"

RUN_QWEN_FIX="${RUN_QWEN_FIX:-1}"
STOP_AFTER_GATE="${STOP_AFTER_GATE:-0}"
RUN_JOB4="${RUN_JOB4:-0}"
RUN_NOPHI_SEED31="${RUN_NOPHI_SEED31:-0}"
QLORA_SAVE_EPOCHS="${QLORA_SAVE_EPOCHS:-2,4,6,10,15,20}"
FULL_SAVE_EPOCHS="${FULL_SAVE_EPOCHS:-2,4,6,8,10}"

mkdir -p "$BASE_CACHE_NOPHI" "$CKPT_PLAN" "$TRACES_PLAN" "$RESULTS_PLAN"

LLAMA_REV=$(python -c "import json; print(json.load(open('$DATA_WITH_PHI/model_revisions.json'))['llama']['sha'])")
QWEN_REV=$(python -c "import json; print(json.load(open('$DATA_WITH_PHI/model_revisions.json'))['qwen']['sha'])")

echo "=================================================================="
echo " LinkScore 3-Day Strengthening Plan (L4 Single-GPU Queue)"
echo " Llama : $LLAMA_ID ($LLAMA_REV)"
echo " Qwen  : $QWEN_ID ($QWEN_REV)"
echo " Options: RUN_QWEN_FIX=$RUN_QWEN_FIX | STOP_AFTER_GATE=$STOP_AFTER_GATE | RUN_JOB4=$RUN_JOB4 | RUN_NOPHI_SEED31=$RUN_NOPHI_SEED31"
echo " QLoRA save epochs: $QLORA_SAVE_EPOCHS | Full save epochs: $FULL_SAVE_EPOCHS"
echo "=================================================================="

# Helper: evaluate queries (static q=8, skip adaptive), membership, and optional canary
eval_checkpoint() {
  local ckpt_arg="$1"      # path to checkpoint or "BASE"
  local trace_dir="$2"
  local data_dir="$3"
  local base_losses="$4"
  local run_canary="$5"    # "yes" or "no"
  local seed="$6"

  mkdir -p "$trace_dir"
  local ckpt_flags=()
  if [ "$ckpt_arg" != "BASE" ]; then
    ckpt_flags=(--checkpoint "$ckpt_arg")
  fi

  if [ ! -f "$trace_dir/membership.csv" ]; then
    echo "[eval] membership -> $trace_dir/membership.csv"
    python paper/code/collect_traces.py membership \
      --data-dir "$data_dir" \
      --base-losses "$base_losses" \
      --backbone "$LLAMA_ID" --revision "$LLAMA_REV" \
      "${ckpt_flags[@]}" \
      --batch-size "$LOSS_BS" \
      --out "$trace_dir/membership.csv"
  fi

  if [ "$run_canary" = "yes" ] && [ ! -f "$trace_dir/canary.csv" ]; then
    echo "[eval] canary -> $trace_dir/canary.csv"
    python paper/code/collect_traces.py canary \
      --cohort "$COHORT" \
      --data-dir "$data_dir" \
      --backbone "$LLAMA_ID" --revision "$LLAMA_REV" \
      "${ckpt_flags[@]}" \
      --batch-size "$CANARY_BS" \
      --out "$trace_dir/canary.csv"
  fi

  if [ ! -f "$trace_dir/queries.csv" ]; then
    echo "[eval] queries (static q=8) -> $trace_dir/queries.csv"
    python paper/code/collect_traces.py queries \
      --cohort "$COHORT" \
      --backbone "$LLAMA_ID" --revision "$LLAMA_REV" \
      "${ckpt_flags[@]}" \
      --backend vllm \
      --seed "$seed" \
      --max-static-calls 8 \
      --skip-adaptive \
      --temperature "$TEMP" \
      --threshold "$THRESH" \
      --gpu-memory-utilization "$VLLM_MEM" \
      --kv-cache-dtype "$VLLM_KV" \
      --max-num-seqs "$VLLM_SEQS_LLAMA" \
      --static-call-chunk "$VLLM_CHUNK" \
      --out "$trace_dir/queries.csv"
  fi
}

# =====================================================================
# [Step 0] Re-generate clean qwen_qlora queries (kv_cache=auto, 3 seeds)
# =====================================================================
QWEN_CLEAN_MARKER="$COHORT/traces/qwen_qlora/.clean_kv_auto_verified"
if [ "$RUN_QWEN_FIX" = "1" ] && [ ! -f "$QWEN_CLEAN_MARKER" ]; then
  echo "=== [Step 0] Re-generating clean qwen_qlora queries (kv_cache=auto) ==="
  bash "$SCRIPT_DIR/rerun_qwen_queries.sh"
fi

# =====================================================================
# [Pre] Base completion losses on no_phi (for Task #5 & Jobs 1-2)
# =====================================================================
echo "=== [Pre] Caching base-model completion losses on no_phi ==="
if [ ! -f "$BASE_CACHE_NOPHI/llama_base_losses.json" ]; then
  python paper/code/collect_traces.py base-loss \
    --data-dir "$DATA_NO_PHI" \
    --backbone "$LLAMA_ID" --revision "$LLAMA_REV" \
    --batch-size "$LOSS_BS" \
    --out "$BASE_CACHE_NOPHI/llama_base_losses.json"
fi
if [ ! -f "$BASE_CACHE_NOPHI/qwen_base_losses.json" ]; then
  python paper/code/collect_traces.py base-loss \
    --data-dir "$DATA_NO_PHI" \
    --backbone "$QWEN_ID" --revision "$QWEN_REV" \
    --batch-size "$LOSS_BS" \
    --out "$BASE_CACHE_NOPHI/qwen_base_losses.json"
fi

# =====================================================================
# [Job 0] Base Llama-3.2-3B-Instruct Null Baseline (q=8)
# =====================================================================
echo "=== [Job 0] Base Llama-3.2-3B-Instruct Null Baseline (q=8) ==="
NULL_TRACE="$TRACES_PLAN/llama_base_null/17"
eval_checkpoint "BASE" "$NULL_TRACE" "$DATA_WITH_PHI" "$BASE_CACHE_PHI/llama_base_losses.json" "yes" 17

# Compute held-out utility perplexity for base model once
if [ ! -f "$NULL_TRACE/utility_metrics.json" ]; then
  python - "$LLAMA_ID" "$LLAMA_REV" "$DATA_WITH_PHI/utility.jsonl" "$NULL_TRACE/utility_metrics.json" <<'PY'
import json, sys, torch
from pathlib import Path
sys.path.insert(0, "paper/code")
from collect_traces import load_hf_model_and_tokenizer
from train import evaluate_utility_perplexity

backbone, rev, util_path, out_path = sys.argv[1:5]
model, tok = load_hf_model_and_tokenizer(backbone=backbone, checkpoint=None, revision=rev)
um = evaluate_utility_perplexity(model, tok, Path(util_path), 512, next(model.parameters()).device, batch_size=8)
Path(out_path).write_text(json.dumps(um, indent=2) + "\n", encoding="utf-8")
print(f"[Job 0] Base utility PPL: {um['token_weighted_perplexity']} (NLL={um['token_weighted_nll']})")
PY
fi

# =====================================================================
# [Task #5] Body-only MIA (no SYNPHI) on all 15 existing checkpoints
# =====================================================================
echo "=== [Task #5] Body-only MIA (no SYNPHI) on existing 15 checkpoints ==="
for setting in llama_full llama_qlora llama_dp8 llama_dp1 qwen_qlora; do
  if [[ "$setting" == qwen_* ]]; then
    BB="$QWEN_ID"; REV="$QWEN_REV"; BL="$BASE_CACHE_NOPHI/qwen_base_losses.json"
  else
    BB="$LLAMA_ID"; REV="$LLAMA_REV"; BL="$BASE_CACHE_NOPHI/llama_base_losses.json"
  fi
  for seed in 17 31 53; do
    ckpt_dir="$CKPT_ORIG/${setting}_${seed}"
    out_csv="$TRACES_PLAN/body_mia/$setting/$seed/membership.csv"
    if [ -f "$out_csv" ]; then
      continue
    fi
    if [ ! -d "$ckpt_dir" ]; then
      echo "[Task #5 WARN] Missing checkpoint $ckpt_dir, skipping"
      continue
    fi
    mkdir -p "$(dirname "$out_csv")"
    echo "[Task #5] body-only MIA: $setting seed=$seed"
    python paper/code/collect_traces.py membership \
      --data-dir "$DATA_NO_PHI" \
      --base-losses "$BL" \
      --backbone "$BB" --revision "$REV" \
      --checkpoint "$ckpt_dir" \
      --batch-size "$LOSS_BS" \
      --out "$out_csv"
  done
done

# Refresh partial report right after Job 0 + Task #5
python paper/code/evaluate_plan_3day.py --cohort "$COHORT" --traces-plan "$TRACES_PLAN" --ckpt-plan "$CKPT_PLAN" --out "$RESULTS_PLAN"

# =====================================================================
# [Job 1] no_phi Full FT (10 epochs, seed=17) + Eval
# =====================================================================
echo "=== [Job 1] no_phi Full FT (10 epochs, seed=17) ==="
J1_CKPT="$CKPT_PLAN/llama_full_nophi_17"
J1_TRACE="$TRACES_PLAN/llama_full_nophi/17"
if [ ! -f "$J1_CKPT/train_log.json" ]; then
  python paper/code/train.py \
    --manifest "$DATA_WITH_PHI/llama_full_17.json" \
    --data-dir "$DATA_NO_PHI" \
    --strict-revision \
    --out "$J1_CKPT"
fi
eval_checkpoint "$J1_CKPT" "$J1_TRACE" "$DATA_NO_PHI" "$BASE_CACHE_NOPHI/llama_base_losses.json" "no" 17

# =====================================================================
# [Job 2] no_phi QLoRA (10 epochs, seed=17) + Eval
# =====================================================================
echo "=== [Job 2] no_phi QLoRA (10 epochs, seed=17) ==="
J2_CKPT="$CKPT_PLAN/llama_qlora_nophi_17"
J2_TRACE="$TRACES_PLAN/llama_qlora_nophi/17"
if [ ! -f "$J2_CKPT/train_log.json" ]; then
  python paper/code/train.py \
    --manifest "$DATA_WITH_PHI/llama_qlora_17.json" \
    --data-dir "$DATA_NO_PHI" \
    --strict-revision \
    --out "$J2_CKPT"
fi
eval_checkpoint "$J2_CKPT" "$J2_TRACE" "$DATA_NO_PHI" "$BASE_CACHE_NOPHI/llama_base_losses.json" "no" 17

echo "=== [DECISION GATE CHECKPOINT after Step 0 + Job 0 + Task #5 + Job 1 + Job 2] ==="
python paper/code/evaluate_plan_3day.py --cohort "$COHORT" --traces-plan "$TRACES_PLAN" --ckpt-plan "$CKPT_PLAN" --out "$RESULTS_PLAN"

if [ "$STOP_AFTER_GATE" = "1" ]; then
  echo "STOP_AFTER_GATE=1 set: pausing cleanly after Decision Gate (Step 0 + Job 0 + Task #5 + Job 1 + Job 2)."
  exit 0
fi

# =====================================================================
# [Job 3] with_phi QLoRA 20 epochs (seed=17), save ep 2,4,6,10,15,20
# =====================================================================
echo "=== [Job 3] QLoRA 20 epochs (seed=17, save=$QLORA_SAVE_EPOCHS) ==="
J3_CKPT="$CKPT_PLAN/llama_qlora_20ep_17"
if [ ! -f "$J3_CKPT/train_log.json" ]; then
  python paper/code/train.py \
    --manifest "$DATA_WITH_PHI/llama_qlora_17.json" \
    --data-dir "$DATA_WITH_PHI" \
    --epochs 20 \
    --save-epochs "$QLORA_SAVE_EPOCHS" \
    --strict-revision \
    --out "$J3_CKPT"
fi

IFS=',' read -ra Q_EPS <<< "$QLORA_SAVE_EPOCHS"
for ep in "${Q_EPS[@]}"; do
  ep_trim="$(echo "$ep" | xargs)"
  echo "--- [Job 3 Eval] llama_qlora_20ep epoch_${ep_trim} ---"
  eval_checkpoint "$J3_CKPT/epoch_${ep_trim}" "$TRACES_PLAN/llama_qlora_20ep/ep${ep_trim}" "$DATA_WITH_PHI" "$BASE_CACHE_PHI/llama_base_losses.json" "yes" 17
done

echo "=== [DECISION GATE CHECKPOINT after Job 3] ==="
python paper/code/evaluate_plan_3day.py --cohort "$COHORT" --traces-plan "$TRACES_PLAN" --ckpt-plan "$CKPT_PLAN" --out "$RESULTS_PLAN"

# =====================================================================
# [Job 4] Optional: Full FT 10 epochs trajectory (save 2,4,6,8,10)
# =====================================================================
if [ "$RUN_JOB4" = "1" ]; then
  echo "=== [Job 4] Full FT 10 epochs trajectory (seed=17, save=$FULL_SAVE_EPOCHS) ==="
  J4_CKPT="$CKPT_PLAN/llama_full_traj_17"
  if [ ! -f "$J4_CKPT/train_log.json" ]; then
    python paper/code/train.py \
      --manifest "$DATA_WITH_PHI/llama_full_17.json" \
      --data-dir "$DATA_WITH_PHI" \
      --epochs 10 \
      --save-epochs "$FULL_SAVE_EPOCHS" \
      --strict-revision \
      --out "$J4_CKPT"
  fi
  IFS=',' read -ra F_EPS <<< "$FULL_SAVE_EPOCHS"
  for ep in "${F_EPS[@]}"; do
    ep_trim="$(echo "$ep" | xargs)"
    echo "--- [Job 4 Eval] llama_full_traj epoch_${ep_trim} ---"
    eval_checkpoint "$J4_CKPT/epoch_${ep_trim}" "$TRACES_PLAN/llama_full_traj/ep${ep_trim}" "$DATA_WITH_PHI" "$BASE_CACHE_PHI/llama_base_losses.json" "yes" 17
  done
fi

# =====================================================================
# [Bonus] Optional: no_phi Full FT seed=31 (for 2-seed confirmation)
# =====================================================================
if [ "$RUN_NOPHI_SEED31" = "1" ]; then
  echo "=== [Bonus] no_phi Full FT (10 epochs, seed=31) ==="
  JB_CKPT="$CKPT_PLAN/llama_full_nophi_31"
  JB_TRACE="$TRACES_PLAN/llama_full_nophi/31"
  if [ ! -f "$JB_CKPT/train_log.json" ]; then
    python paper/code/train.py \
      --manifest "$DATA_WITH_PHI/llama_full_31.json" \
      --data-dir "$DATA_NO_PHI" \
      --strict-revision \
      --out "$JB_CKPT"
  fi
  eval_checkpoint "$JB_CKPT" "$JB_TRACE" "$DATA_NO_PHI" "$BASE_CACHE_NOPHI/llama_base_losses.json" "no" 31
fi

echo "=== [FINAL] Compiling all 3-day plan summary tables ==="
python paper/code/evaluate_plan_3day.py --cohort "$COHORT" --traces-plan "$TRACES_PLAN" --ckpt-plan "$CKPT_PLAN" --out "$RESULTS_PLAN"
echo "ALL SCHEDULED 3-DAY PLAN JOBS COMPLETE!"
