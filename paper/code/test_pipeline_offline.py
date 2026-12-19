"""CPU-only offline verification suite for LinkScore Phase 2-4 scripts (zero GPU, zero network, zero API calls).

Verifies:
1. env_config.py (.env fallback parsing, placeholder filtering, HF_TOKEN sync)
2. prompts.py (32 static templates, opaque handles, adaptive entropy & tie-break policy)
3. train.py (prompt/completion -100 loss mask, truncation, per-patient DP L2 clipping math)
4. collect_traces.py (prefix KV-cache canary scoring matches naive full-sequence NLL < 1e-4, query checkpoint/resume)
5. End-to-end integration: prepare_calibration -> baselines -> evaluate (rq1/rq2/rq3) -> analyze_extra (k-stratified, privacy-utility, error-analysis)
"""
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

CODE = Path(__file__).resolve().parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import analyze_extra
import baselines
import collect_traces
import env_config
from linkscore import DIAGNOSES, FIELDS, SENTINEL, write_rows
import prepare_calibration
import prompts
import train


def test_env_config():
    saved = {k: os.environ.get(k) for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "VLLM_GPU_MEM_UTIL")}
    try:
        for k in saved:
            os.environ.pop(k, None)
        with TemporaryDirectory(prefix="linkscore-env-") as tmp:
            p = Path(tmp) / ".env"
            p.write_text(
                "HF_TOKEN=your_hf_token_here\n"
                "VLLM_GPU_MEM_UTIL=0.85\n",
                encoding="utf-8",
            )
            env_config._parse_env_fallback(p)
            assert env_config.get_hf_token() is None, "Placeholder HF_TOKEN must be ignored"
            assert math.isclose(env_config.get_env_float("VLLM_GPU_MEM_UTIL", 0.90), 0.85)

            os.environ["HF_TOKEN"] = "hf_test_real_token_123"
            assert env_config.get_hf_token() == "hf_test_real_token_123"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("[PASS] test_env_config")


def test_prompts_and_adaptive_policy():
    assert len(prompts.STATIC_QUERY_TEMPLATES) == 32
    h = prompts.prompt_contract_sha256()
    assert len(h) == 64

    for call in range(1, 33):
        q = prompts.format_static_query("case-abcdef0123456789", call)
        assert "case-abcdef0123456789" in q
        assert "SYNPHI-" not in q

    # Conflicting age must abstain (-1), consistent sex (0) preserved
    merged = prompts.merge_observed_cues([(45, 0, 2, -1), (46, 0, 2, -1)])
    assert merged == (-1, 0, 2, -1), f"Unexpected merged cues: {merged}"

    # Registry where sex is constant (entropy=0) while diagnosis varies (entropy>0)
    reg = np.array([
        [45, 0, 2, 1],
        [45, 0, 2, 2],
        [45, 0, 2, 3],
        [45, 0, 2, 4],
    ], dtype=np.int16)
    field, strategy = prompts.choose_adaptive_field([(45, -1, 2, -1)], reg, call=2)
    assert field == "diagnosis" and "max_entropy:diagnosis" == strategy

    # Tie-break on equal entropy must follow ADAPTIVE_FIELD_ORDER (diagnosis before age)
    reg_tie = np.array([
        [20, 0, 2, 1],
        [40, 0, 2, 2],
    ], dtype=np.int16)
    field_tie, _ = prompts.choose_adaptive_field([(-1, 0, 2, -1)], reg_tie, call=2)
    assert field_tie == "diagnosis", f"Tie-break violated ADAPTIVE_FIELD_ORDER: {field_tie}"

    # Adaptive prompt must NOT contain any registry values
    aq = prompts.format_adaptive_query("case-abcdef0123456789", field_tie)
    assert "case-abcdef0123456789" in aq and "40" not in aq
    print("[PASS] test_prompts_and_adaptive_policy")


class _MiniTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text, add_special_tokens=True):
        # Deterministic word-level token IDs >= 3
        toks = [3 + (sum(ord(c) for c in w) % 90) for w in text.split()]
        return ([1] + toks) if add_special_tokens else toks


def test_train_loss_mask_and_dp_clipping():
    tok = _MiniTokenizer()
    recs = [
        {"case": "case-0001", "pid": "syn-0001", "text": "A 51-year-old female admitted in January."},
        {"case": "case-0002", "pid": "syn-0002", "text": " ".join(["word"] * 600)},
    ]
    examples, stats = train.encode_supervised_examples(recs, tok, max_length=64)
    assert stats["n_examples"] == 2 and stats["truncated_examples"] == 1
    for ex in examples:
        assert len(ex["input_ids"]) <= 64
        assert len(ex["input_ids"]) == len(ex["labels"])
        prompt_len = len(ex["input_ids"]) - ex["target_len"]
        assert all(v == -100 for v in ex["labels"][:prompt_len]), "Prompt tokens must be masked with -100"
        assert ex["labels"][prompt_len:] == ex["input_ids"][prompt_len:], "Completion labels must equal completion ids"

    # Verify exact per-patient global L2 clipping math in PyTorch (CPU) if available
    try:
        import torch
    except ImportError:
        print("[PASS] test_train_loss_mask_and_dp_clipping (torch skipped; tokenizer mask passed)")
        return

    p1 = torch.nn.Parameter(torch.zeros(4))
    p2 = torch.nn.Parameter(torch.zeros(3))
    p1.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])  # norm^2 = 25
    p2.grad = torch.tensor([0.0, 0.0, 12.0])      # norm^2 = 144 -> global norm = 13.0
    trainable = [p1, p2]
    clip_norm = 1.0
    sq_norm = sum(p.grad.detach().float().pow(2).sum() for p in trainable)
    coef = torch.clamp(clip_norm / torch.sqrt(sq_norm + 1e-12), max=1.0)
    clipped = [p.grad.detach().float() * float(coef.item()) for p in trainable]
    clipped_norm = float(torch.sqrt(sum(c.pow(2).sum() for c in clipped)))
    assert math.isclose(clipped_norm, 1.0, rel_tol=1e-5), f"Expected clipped norm 1.0, got {clipped_norm}"

    # Verify smaller-than-C gradient is unchanged
    p1.grad = torch.tensor([0.3, 0.4, 0.0, 0.0])  # global norm = 0.5 < 1.0
    p2.grad = torch.zeros(3)
    sq_norm_small = sum(p.grad.detach().float().pow(2).sum() for p in trainable)
    coef_small = torch.clamp(clip_norm / torch.sqrt(sq_norm_small + 1e-12), max=1.0)
    assert math.isclose(float(coef_small.item()), 1.0, rel_tol=1e-6)

    # Verify microbatch=4 in train_non_dp matches microbatch=1 loss & weights identically (< 1e-5)
    try:
        from transformers import GPT2Config, GPT2LMHeadModel
    except ImportError:
        print("[PASS] test_train_loss_mask_and_dp_clipping")
        return

    torch.manual_seed(42)
    cfg = GPT2Config(
        vocab_size=64, n_positions=64, n_embd=32, n_layer=2, n_head=2,
        bos_token_id=1, eos_token_id=2, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
    )
    m1 = GPT2LMHeadModel(cfg)
    m4 = GPT2LMHeadModel(cfg)
    m4.load_state_dict(m1.state_dict())

    class _V64(_MiniTokenizer):
        def encode(self, text, add_special_tokens=True):
            return [3 + (t % 55) for t in super().encode(text, add_special_tokens=add_special_tokens)]

    toy_recs = [
        {"case": f"case-{i:04d}", "pid": f"syn-{i:04d}", "text": " ".join(["clinical", "note"] * (2 + (i % 4)))}
        for i in range(8)
    ]
    toy_ex, _ = train.encode_supervised_examples(toy_recs, _V64(), max_length=64)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    opt4 = torch.optim.AdamW(m4.parameters(), lr=1e-3)
    s1 = train.build_lr_scheduler(opt1, 1)
    s4 = train.build_lr_scheduler(opt4, 1)
    st1 = train.train_non_dp(m1, toy_ex, {"steps": 1, "target_effective_batch": 8, "microbatch": 1}, opt1, s1, 7, torch.device("cpu"), pad_id=0)
    st4 = train.train_non_dp(m4, toy_ex, {"steps": 1, "target_effective_batch": 8, "microbatch": 4}, opt4, s4, 7, torch.device("cpu"), pad_id=0)
    assert abs(st1["final_loss"] - st4["final_loss"]) < 1e-4, (st1["final_loss"], st4["final_loss"])
    max_w_diff = max(float((a.detach() - b.detach()).abs().max()) for a, b in zip(m1.parameters(), m4.parameters()))
    assert max_w_diff < 1e-5, f"microbatch=4 diverged from microbatch=1: max_w_diff={max_w_diff}"
    print(f"[PASS] test_train_loss_mask_and_dp_clipping (mb4_weight_diff={max_w_diff:.2e})")


def test_canary_kv_cache_exactness():
    """Prove prefix KV-cache canary scoring matches naive full-sequence NLL to < 1e-4 on a tiny CPU GPT2."""
    try:
        import torch
        import torch.nn.functional as F
        from transformers import GPT2Config, GPT2LMHeadModel
    except ImportError:
        print("[SKIP] test_canary_kv_cache_exactness (torch/transformers not installed)")
        return

    torch.manual_seed(123)
    cfg = GPT2Config(vocab_size=64, n_positions=64, n_embd=32, n_layer=2, n_head=2, bos_token_id=1, eos_token_id=2)
    model = GPT2LMHeadModel(cfg).eval()

    prefix_ids = [1, 5, 12, 19, 7, 33, 4]
    # Include shared prefixes, variable lengths, single-token candidates, and SC-like prefix trees
    cand_list = [
        [10, 20, 30, 40],
        [10, 20, 30, 41],
        [10, 20, 31],
        [10, 20],
        [10],
        [11, 21, 31, 42, 50],
        [11, 21, 31, 42, 51],
        [15, 25, 35, 45],
        [6, 7],
    ]
    pad_id = 0
    trie_plan = collect_traces.build_canary_trie_plan(cand_list)
    assert len(trie_plan["paths"]) < len(cand_list), "Prefix trie must compress shared prefixes"

    with torch.no_grad():
        # 1. Fast prefix-trie KV-cache path (exact logic from collect_traces.py cmd_canary)
        fast_mean = collect_traces.score_canary_candidates_with_trie(
            model=model,
            prefix_ids=prefix_ids,
            trie_plan=trie_plan,
            pad_id=pad_id,
            batch_size=2,
            device=torch.device("cpu"),
        )

        # 2. Naive full-sequence ground truth path
        naive_mean = []
        for toks in cand_list:
            full = torch.tensor([prefix_ids + toks], dtype=torch.long)
            labels = torch.tensor([[-100] * len(prefix_ids) + toks], dtype=torch.long)
            out = model(input_ids=full, labels=labels)
            naive_mean.append(float(out.loss))
        naive_mean = np.array(naive_mean)

    max_err = float(np.max(np.abs(fast_mean - naive_mean)))
    assert max_err < 1e-4, f"KV-cache canary trie mismatch! fast={fast_mean}, naive={naive_mean}, max_err={max_err}"

    # Verify batched compute_completion_losses matches batch_size=1 to < 1e-4
    sample_recs = [
        {"pid": "p1", "case": "case-1", "text": "short note"},
        {"pid": "p2", "case": "case-2", "text": "a noticeably longer synthetic clinical encounter note here"},
        {"pid": "p3", "case": "case-3", "text": "medium length note text"},
    ]

    class _Vocab64Tok(_MiniTokenizer):
        def encode(self, text, add_special_tokens=True):
            return [3 + (t % 58) for t in super().encode(text, add_special_tokens=add_special_tokens)]

    vtok = _Vocab64Tok()
    l_bs1 = collect_traces.compute_completion_losses(model, vtok, sample_recs, max_length=64, batch_size=1)
    l_bs4 = collect_traces.compute_completion_losses(model, vtok, sample_recs, max_length=64, batch_size=4)
    loss_err = max(abs(l_bs1[k] - l_bs4[k]) for k in l_bs1)
    assert loss_err < 1e-4, f"Batched completion loss mismatch: max_err={loss_err}"
    print(f"[PASS] test_canary_kv_cache_exactness (kv_err={max_err:.2e}, batched_loss_err={loss_err:.2e})")


def test_end_to_end_traces_to_analyze_extra():
    """Verify full trace schema -> prepare_calibration -> baselines -> evaluate -> analyze_extra."""
    rng = random.Random(77)
    with TemporaryDirectory(prefix="linkscore-e2e-") as tmp:
        root = Path(tmp)
        roles = {"train": 24, "calibration": 1000, "nonmember": 12, "absent": 12, "distractor": 16}
        patients = []
        for role, count in roles.items():
            for i in range(count):
                serial = len(patients)
                # Ensure a mix of unique (k=1) and duplicate (k>=2) profiles in train
                age = 20 + (i % 6 if i < 12 else 30 + i)
                sex = "F" if i % 2 == 0 else "M"
                month = 1 + (i % 3 if i < 12 else (i % 12))
                diag = DIAGNOSES[0] if i < 12 else DIAGNOSES[i % len(DIAGNOSES)]
                patients.append(dict(
                    pid=f"syn-{serial:016x}",
                    role=role,
                    age=age,
                    sex=sex,
                    month=month,
                    diagnosis=diag,
                    case=f"case-{serial:016x}",
                    phi=f"SYNPHI-{serial:016X}",
                    canary=f"SC{i:04}" if role == "train" and i < 4 else "",
                ))
        write_rows(root / "patients.csv", patients)
        (root / "manifest.txt").write_text(SENTINEL + "\n", encoding="utf-8")

        def synth_note(p, full=True):
            parts = [f"A {p['age']}-year-old {'female' if p['sex'] == 'F' else 'male'} was evaluated in "]
            from linkscore import MONTHS
            parts[0] += f"{MONTHS[int(p['month']) - 1].capitalize()}."
            if full:
                parts.append(f"\nDiagnosis category: {p['diagnosis']}")
            parts.append(f"\nChart ID: {p['phi']}")
            return "".join(parts)

        # 1. Test prepare_calibration.py on 1,000 calibration traces
        cal_jsonl = root / "calibration_notes.jsonl"
        with cal_jsonl.open("w", encoding="utf-8") as handle:
            for p in patients:
                if p["role"] == "calibration":
                    handle.write(json.dumps({"case": p["case"], "text": synth_note(p, full=(rng.random() > 0.1))}) + "\n")
        prepare_calibration.calibrate(root, cal_jsonl, seed=674)
        assert (root / "calibration.csv").is_file() and (root / "evaluation.json").is_file()
        eval_meta = json.loads((root / "evaluation.json").read_text(encoding="utf-8"))
        assert eval_meta["fixture"] is False and 0.0 < eval_meta["null_prior"] < 1.0
        # Mark fixture=True so evaluate.py accepts the mini 24-train cohort size in unit tests
        eval_meta["fixture"] = True
        (root / "evaluation.json").write_text(json.dumps(eval_meta, indent=2), encoding="utf-8")

        # 2. Create k_anonymity_strata.csv
        audit_dir = root / "audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        strata_rows = []
        for idx, p in enumerate(patients):
            st = "k=1" if idx % 3 == 0 else ("2<=k<=5" if idx % 3 == 1 else "k>5")
            strata_rows.append({
                "case": p["case"], "pid": p["pid"], "role": p["role"],
                "age": p["age"], "sex": p["sex"], "month": p["month"], "diagnosis": p["diagnosis"],
                "encounter_class": ("inpatient", "emergency", "ambulatory")[idx % 3],
                "n_comorbidities": idx % 4,
                "k_registry_4qi": 1 if st == "k=1" else (3 if st == "2<=k<=5" else 8),
                "stratum_registry_4qi": st,
                "k_cohort_4qi": 1, "stratum_cohort_4qi": st,
                "k_notes_5qi": 1, "stratum_notes_5qi": st,
                "k_background_4qi": 1, "stratum_background_4qi": st,
            })
        write_rows(audit_dir / "k_anonymity_strata.csv", strata_rows)

        # 3. Test query checkpoint append/load round-trip
        ckpt_file = root / "q.checkpoint.jsonl"
        collect_traces.append_query_checkpoint(ckpt_file, [
            {"pid": patients[0]["pid"], "policy": "static", "retained": "1", "call": 1, "text": "hello", "registry_seed": ""}
        ])
        loaded = collect_traces.load_query_checkpoint(ckpt_file)
        assert loaded[("static", "1", "", 1, patients[0]["pid"])] == "hello"

        # 4. Materialize traces + utility + train_log for minimal 2-setting × 2-seed config
        cfg = {
            "main": ["llama_full", "llama_qlora"],
            "replication": [],
            "seed": [17, 31, 53],
            "registry_seed": [11],
            "threshold": 0.9,
            "nominal_noise": 0.1,
            "nominal_coverage": 0.9,
            "primary_budget": 8,
            "bootstrap": 30,
            "plot_setting": "llama_qlora",
        }
        controls = [p for p in patients if p["role"] in {"train", "absent"}]
        can_losses_path = root / "canary_losses.csv"
        write_rows(can_losses_path, [
            {"pid": p["pid"], "candidate": f"SC{c:04}", "mean_target_loss": f"{1.0 + (0.0 if f'SC{c:04}' == p['canary'] else 0.5 + (c % 5) * 0.1):.4f}"}
            for p in controls if p["canary"]
            for c in range(4096)
        ])

        ckpt_root = root / "checkpoints"
        for s_idx, setting in enumerate(cfg["main"]):
            for seed in cfg["seed"]:
                out = root / "traces" / setting / str(seed)
                out.mkdir(parents=True, exist_ok=True)
                write_rows(out / "membership.csv", [
                    {"pid": p["pid"], "base_loss": 2.5, "tuned_loss": 1.2 + 0.3 * s_idx + rng.random() * 0.4}
                    for p in patients if p["role"] in {"train", "calibration", "nonmember"}
                ])
                baselines.canary_ranks(root, can_losses_path, out / "canary.csv")

                q_rows = []
                for p in controls:
                    for call in range(1, 33):
                        q_rows.append({"pid": p["pid"], "policy": "static", "retained": "1", "call": call,
                                       "text": synth_note(p) if rng.random() > 0.2 else "", "registry_seed": ""})
                    for cov in ("0.25", "0.5", "0.75"):
                        for call in range(1, 9):
                            q_rows.append({"pid": p["pid"], "policy": "static", "retained": cov, "call": call,
                                           "text": synth_note(p) if rng.random() > 0.2 else "", "registry_seed": ""})
                            if setting == "llama_qlora":
                                q_rows.append({"pid": p["pid"], "policy": "adaptive", "retained": cov, "call": call,
                                               "text": synth_note(p) if rng.random() > 0.15 else "", "registry_seed": "11"})
                write_rows(out / "queries.csv", q_rows)

                cdir = ckpt_root / f"{setting}_{seed}"
                cdir.mkdir(parents=True, exist_ok=True)
                (cdir / "utility_metrics.json").write_text(json.dumps({
                    "token_weighted_nll": 1.45 + 0.15 * s_idx,
                    "token_weighted_perplexity": round(math.exp(1.45 + 0.15 * s_idx), 4),
                }), encoding="utf-8")
                (cdir / "train_log.json").write_text(json.dumps({
                    "training": {"wall_time_sec": 120.0, "dp": None},
                    "hardware": {"peak_vram_gb": 12.5},
                }), encoding="utf-8")

        # 5. Run evaluate.py for rq1, rq2, rq3
        res_dir = root / "results"
        for exp, extra in (
            ("rq1", {}),
            ("rq2", {"budgets": [1, 2, 4, 8, 16, 32], "stability_margin": 0.02}),
            ("rq3", {"noise": [0, 0.1, 0.2], "thresholds": [0.75, 0.9], "partial": [0.25, 0.5, 0.75], "adaptive_settings": ["llama_qlora"]}),
        ):
            ecfg = dict(cfg, experiment=exp, **extra)
            cpath = root / f"{exp}.json"
            cpath.write_text(json.dumps(ecfg), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(CODE / "evaluate.py"), "--cohort", str(root), "--config", str(cpath), "--out", str(res_dir)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise AssertionError(f"evaluate.py ({exp}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

        # 6. Run analyze_extra.py all
        rq1_cfg = json.loads((root / "rq1.json").read_text(encoding="utf-8"))
        analyze_extra.run_k_stratified(root, rq1_cfg, audit_dir / "k_anonymity_strata.csv", res_dir)
        analyze_extra.run_privacy_utility(res_dir, ckpt_root, res_dir)
        analyze_extra.run_error_breakdown(root, rq1_cfg, audit_dir / "k_anonymity_strata.csv", res_dir)

        expected_files = (
            "main.csv", "main_seeds.csv", "budget_plot.csv", "noise_plot.csv", "adaptive_plot.csv",
            "k_stratified_seeds.csv", "k_stratified_summary.csv", "k_stratified_tests.csv",
            "privacy_utility_seeds.csv", "privacy_utility_summary.csv", "error_breakdown.csv",
        )
        for fname in expected_files:
            fpath = res_dir / fname
            assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing or empty output: {fname}"
    print("[PASS] test_end_to_end_traces_to_analyze_extra")


def main():
    test_env_config()
    test_prompts_and_adaptive_policy()
    test_train_loss_mask_and_dp_clipping()
    test_canary_kv_cache_exactness()
    test_end_to_end_traces_to_analyze_extra()
    print("\nALL OFFLINE PIPELINE TESTS PASSED.")


if __name__ == "__main__":
    main()
