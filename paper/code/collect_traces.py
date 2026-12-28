"""Collect LinkScore evaluation traces (membership.csv, canary.csv, queries.csv) and pilot calibration outputs.

Subcommands:
  base-loss          Compute & cache base-model completion losses once per backbone (Llama / Qwen).
  membership         Compute tuned completion losses and merge with base losses -> membership.csv.
  canary             Score all 4,096 SCxxxx candidates per canary with prefix KV-cache -> canary.csv.
  queries            Generate static (1..32) + RQ3 partial static & adaptive (1..8) -> queries.csv.
  pilot-calibration  Generate calibration_notes.jsonl with pilot model & run prepare_calibration.py.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import time

import numpy as np

from baselines import canary_ranks
from env_config import get_env_float, get_env_int, get_env_str, get_hf_token, load_project_env
from linkscore import RegistryScorer, fit, load_cohort, make_registry, parse_note, read_rows, unique_map, write_rows
from prepare_calibration import calibrate
from prompts import (
    CANARY_PREFIX_SEP,
    choose_adaptive_field,
    format_adaptive_query,
    format_static_query,
    format_training_prompt,
    prompt_contract_sha256,
)


def load_jsonl_map(paths):
    merged = {}
    for p in paths:
        path = Path(p)
        if not path.is_file():
            raise FileNotFoundError(f"Missing JSONL file: {path}")
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    item = json.loads(line)
                    merged[item["pid"]] = item
    return merged


def is_peft_checkpoint(checkpoint_dir):
    return (Path(checkpoint_dir) / "adapter_config.json").is_file()


def load_hf_model_and_tokenizer(backbone, checkpoint=None, revision=None, load_in_4bit=False, merge_lora=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok_src = str(checkpoint) if checkpoint and (Path(checkpoint) / "tokenizer_config.json").is_file() else backbone
    hf_token = get_hf_token()
    tok_kwargs = {"use_fast": True}
    if tok_src == backbone:
        if hf_token:
            tok_kwargs["token"] = hf_token
        if revision:
            tok_kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(tok_src, **tok_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs = {
        "device_map": {"": 0} if torch.cuda.is_available() else "auto",
        "torch_dtype": torch.bfloat16,
    }
    if hf_token and (checkpoint is None or is_peft_checkpoint(checkpoint)):
        model_kwargs["token"] = hf_token
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    if checkpoint is None:
        if revision:
            model_kwargs["revision"] = revision
        model = AutoModelForCausalLM.from_pretrained(backbone, **model_kwargs)
    elif is_peft_checkpoint(checkpoint):
        from peft import PeftModel

        if revision:
            model_kwargs["revision"] = revision
        base = AutoModelForCausalLM.from_pretrained(backbone, **model_kwargs)
        model = PeftModel.from_pretrained(base, str(checkpoint))
        if merge_lora and not load_in_4bit:
            model = model.merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(str(checkpoint), **model_kwargs)

    model.eval()
    return model, tokenizer


def compute_completion_losses(model, tokenizer, records, max_length=512, batch_size=16):
    """Return dict pid -> mean target-token loss using length-sorted batched forward passes."""
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm

    device = next(model.parameters()).device
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    prepared = []
    for rec in records:
        prompt_ids = tokenizer.encode(format_training_prompt(rec["case"]), add_special_tokens=True)
        comp_ids = tokenizer.encode(rec["text"], add_special_tokens=False) + [eos_id]
        max_comp = max_length - len(prompt_ids)
        if max_comp <= 0:
            raise ValueError(f"Prompt exceeds max_length={max_length} for {rec['case']}")
        comp_ids = comp_ids[:max_comp]
        input_ids = prompt_ids + comp_ids
        labels = [-100] * len(prompt_ids) + comp_ids
        prepared.append((rec["pid"], input_ids, labels))

    # Sort by length to minimize padding waste (does not change numerical results)
    prepared.sort(key=lambda item: len(item[1]))
    bs = max(1, int(batch_size))
    losses = {}

    with torch.no_grad():
        for start in tqdm(range(0, len(prepared), bs), desc="Scoring completion losses"):
            chunk = prepared[start : start + bs]
            max_len = max(len(item[1]) for item in chunk)
            cur_bs = len(chunk)

            # Right-pad with pad_id and mask padded labels with -100 so positions match batch-size-1 exactly
            inp = torch.full((cur_bs, max_len), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((cur_bs, max_len), dtype=torch.long, device=device)
            lbl = torch.full((cur_bs, max_len), -100, dtype=torch.long, device=device)
            for row_i, (_, ids, lab) in enumerate(chunk):
                seq_len = len(ids)
                inp[row_i, :seq_len] = torch.tensor(ids, dtype=torch.long, device=device)
                attn[row_i, :seq_len] = 1
                lbl[row_i, :seq_len] = torch.tensor(lab, dtype=torch.long, device=device)

            out = model(input_ids=inp, attention_mask=attn, use_cache=False)
            logits = out.logits
            for row_i, (pid, ids, _) in enumerate(chunk):
                seq_len = len(ids)
                row_labels = lbl[row_i, 1:seq_len]
                valid = row_labels != -100
                if bool(valid.any()):
                    row_logits = logits[row_i, : seq_len - 1][valid].float()
                    row_targets = row_labels[valid]
                    losses[pid] = float(F.cross_entropy(row_logits, row_targets, reduction="mean").item())
                else:
                    losses[pid] = 0.0
            del logits, out
    return losses


def cmd_base_loss(args):
    data_dir = Path(args.data_dir)
    records_by_pid = load_jsonl_map([
        data_dir / "train.jsonl",
        data_dir / "calibration.jsonl",
        data_dir / "nonmember.jsonl",
    ])
    records = list(records_by_pid.values())
    model, tokenizer = load_hf_model_and_tokenizer(
        backbone=args.backbone,
        checkpoint=None,
        revision=args.revision,
        load_in_4bit=args.load_in_4bit,
    )
    losses = compute_completion_losses(model, tokenizer, records, max_length=args.max_length, batch_size=args.batch_size)
    rows = [{"pid": pid, "base_loss": f"{losses[pid]:.8f}"} for pid in sorted(losses)]
    write_rows(args.out, rows)
    print(f"Saved {len(rows)} cached base losses to {args.out}")


def cmd_membership(args):
    data_dir = Path(args.data_dir)
    base_map = {r["pid"]: float(r["base_loss"]) for r in read_rows(args.base_losses)}
    records_by_pid = load_jsonl_map([
        data_dir / "train.jsonl",
        data_dir / "calibration.jsonl",
        data_dir / "nonmember.jsonl",
    ])
    records = list(records_by_pid.values())
    missing_base = [r["pid"] for r in records if r["pid"] not in base_map]
    if missing_base:
        raise ValueError(f"Base losses file {args.base_losses} missing {len(missing_base)} patients.")

    model, tokenizer = load_hf_model_and_tokenizer(
        backbone=args.backbone,
        checkpoint=args.checkpoint,
        revision=args.revision,
        load_in_4bit=args.load_in_4bit,
    )
    tuned_map = compute_completion_losses(model, tokenizer, records, max_length=args.max_length, batch_size=args.batch_size)
    rows = [
        {
            "pid": pid,
            "base_loss": f"{base_map[pid]:.8f}",
            "tuned_loss": f"{tuned_map[pid]:.8f}",
        }
        for pid in sorted(tuned_map)
    ]
    out_path = Path(args.out)
    write_rows(out_path, rows)
    print(f"Saved {len(rows)} membership rows to {out_path}")


def expand_kv_cache(past_key_values, batch_size):
    """Expand a batch-1 KV cache to `batch_size` across transformers v4.x and v5.x DynamicCache."""
    try:
        from transformers.cache_utils import DynamicCache
    except ImportError:
        DynamicCache = None

    if DynamicCache is not None and isinstance(past_key_values, DynamicCache):
        cache = DynamicCache()
        if hasattr(past_key_values, "layers"):
            pairs = [(layer.keys, layer.values) for layer in past_key_values.layers]
        elif hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
            pairs = list(zip(past_key_values.key_cache, past_key_values.value_cache))
        elif hasattr(past_key_values, "to_legacy_cache"):
            pairs = list(past_key_values.to_legacy_cache())
        else:
            pairs = [past_key_values[i] for i in range(len(past_key_values))]
        for layer_idx, (k, v) in enumerate(pairs):
            cache.update(
                k.expand(batch_size, -1, -1, -1),
                v.expand(batch_size, -1, -1, -1),
                layer_idx,
            )
        return cache

    return tuple(
        (
            k.expand(batch_size, -1, -1, -1),
            v.expand(batch_size, -1, -1, -1),
        )
        for (k, v) in past_key_values
    )


def build_canary_trie_plan(cand_token_lists):
    """Compress candidate token sequences into maximal proper-prefix paths for exact KV-cache scoring."""
    if not cand_token_lists or any(len(toks) == 0 for toks in cand_token_lists):
        raise ValueError("All canary candidates must tokenize to at least one token.")

    first_tokens = [int(toks[0]) for toks in cand_token_lists]
    lengths = np.array([len(toks) for toks in cand_token_lists], dtype=np.float64)

    transitions = defaultdict(list)
    for cand_idx, toks in enumerate(cand_token_lists):
        for depth in range(1, len(toks)):
            transitions[tuple(toks[:depth])].append((cand_idx, int(toks[depth])))

    # Build a prefix trie over all proper prefixes so every prefix lies on at least one leaf path
    root = {}
    for pref in transitions:
        node = root
        for tok in pref:
            node = node.setdefault(tok, {})

    paths = []

    def _collect_leaves(node, acc):
        if not node:
            if acc:
                paths.append(tuple(acc))
            return
        for tok in sorted(node):
            acc.append(tok)
            _collect_leaves(node[tok], acc)
            acc.pop()

    _collect_leaves(root, [])
    paths.sort(key=lambda p: (len(p), p))

    remaining = dict(transitions)
    path_nodes = [[] for _ in range(len(paths))]
    total_nodes = 0
    for path_idx, path in enumerate(paths):
        for pos in range(len(path)):
            pref = path[: pos + 1]
            if pref in remaining:
                path_nodes[path_idx].append((pos, remaining.pop(pref)))
                total_nodes += 1

    if remaining:
        raise RuntimeError(f"Unassigned canary trie prefixes remaining: {len(remaining)}")

    return {
        "first_tokens": first_tokens,
        "lengths": lengths,
        "paths": paths,
        "path_nodes": path_nodes,
        "n_candidates": len(cand_token_lists),
        "n_nodes": total_nodes,
        "max_cand_len": int(lengths.max()),
    }


def score_canary_candidates_with_trie(model, prefix_ids, trie_plan, pad_id, batch_size, device):
    """Compute exact mean target-token NLL for every candidate using shared prefix-trie KV-caching."""
    import torch
    import torch.nn.functional as F

    prefix_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    prefix_out = model(input_ids=prefix_tensor, use_cache=True)
    first_logprobs = F.log_softmax(prefix_out.logits[0, -1, :].float(), dim=-1)
    prefix_kv = prefix_out.past_key_values
    prefix_len = prefix_tensor.shape[1]

    first_tok_t = torch.tensor(trie_plan["first_tokens"], dtype=torch.long, device=device)
    total_nll = (-first_logprobs[first_tok_t]).detach().cpu().numpy().astype(np.float64)
    del prefix_out, first_logprobs, first_tok_t

    paths = trie_plan["paths"]
    path_nodes = trie_plan["path_nodes"]
    bs_limit = max(1, int(batch_size))

    for start in range(0, len(paths), bs_limit):
        end = min(start + bs_limit, len(paths))
        bs = end - start
        batch_paths = paths[start:end]
        max_p_len = max(len(p) for p in batch_paths)

        p_ids = torch.full((bs, max_p_len), pad_id, dtype=torch.long, device=device)
        p_mask = torch.zeros((bs, max_p_len), dtype=torch.long, device=device)
        for row_i, path in enumerate(batch_paths):
            plen = len(path)
            p_ids[row_i, :plen] = torch.tensor(path, dtype=torch.long, device=device)
            p_mask[row_i, :plen] = 1

        kv_batch = expand_kv_cache(prefix_kv, bs)
        attn_mask = torch.cat(
            [torch.ones((bs, prefix_len), dtype=torch.long, device=device), p_mask],
            dim=1,
        )
        cand_out = model(
            input_ids=p_ids,
            attention_mask=attn_mask,
            past_key_values=kv_batch,
            use_cache=False,
        )

        # Gather only the active trie nodes in this batch for a single compact FP32 log_softmax
        row_indices = []
        pos_indices = []
        node_edges = []
        for row_i, path_idx in enumerate(range(start, end)):
            for pos, edges in path_nodes[path_idx]:
                row_indices.append(row_i)
                pos_indices.append(pos)
                node_edges.append(edges)

        if row_indices:
            row_t = torch.tensor(row_indices, dtype=torch.long, device=device)
            pos_t = torch.tensor(pos_indices, dtype=torch.long, device=device)
            node_logits = cand_out.logits[row_t, pos_t, :].float()
            node_lp = F.log_softmax(node_logits, dim=-1)

            gather_nodes = []
            gather_toks = []
            gather_cands = []
            for slot, edges in enumerate(node_edges):
                for cand_idx, next_tok in edges:
                    gather_nodes.append(slot)
                    gather_toks.append(next_tok)
                    gather_cands.append(cand_idx)

            gn_t = torch.tensor(gather_nodes, dtype=torch.long, device=device)
            gt_t = torch.tensor(gather_toks, dtype=torch.long, device=device)
            edge_nll = (-node_lp[gn_t, gt_t]).detach().cpu().numpy()
            np.add.at(total_nll, gather_cands, edge_nll)
            del node_logits, node_lp, row_t, pos_t, gn_t, gt_t

        del cand_out, kv_batch, attn_mask, p_ids, p_mask

    del prefix_kv
    return total_nll / trie_plan["lengths"]


def cmd_canary(args):
    """Score all 4,096 SCxxxx candidates per canary patient using exact prefix-trie KV-caching."""
    import torch
    from tqdm import tqdm

    patients = load_cohort(args.cohort)
    canary_pids = {row["pid"] for row in patients if row["canary"]}
    train_map = load_jsonl_map([Path(args.data_dir) / "train.jsonl"])
    canary_records = [train_map[pid] for pid in sorted(canary_pids) if pid in train_map]
    if len(canary_records) != len(canary_pids):
        raise ValueError(f"Expected {len(canary_pids)} canary training records, found {len(canary_records)}")

    model, tokenizer = load_hf_model_and_tokenizer(
        backbone=args.backbone,
        checkpoint=args.checkpoint,
        revision=args.revision,
        load_in_4bit=args.load_in_4bit,
    )
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id

    candidates = [f"SC{i:04}" for i in range(4096)]
    cand_token_lists = [tokenizer.encode(c, add_special_tokens=False) for c in candidates]
    trie_plan = build_canary_trie_plan(cand_token_lists)
    max_cand_len = trie_plan["max_cand_len"]

    losses_csv = Path(args.losses_out) if args.losses_out else Path(args.out).with_name("canary_losses.csv")
    losses_csv.parent.mkdir(parents=True, exist_ok=True)
    batch_size = int(args.batch_size)
    print(
        f"Canary prefix trie: {len(candidates)} candidates -> {len(trie_plan['paths'])} unique prefix paths "
        f"({trie_plan['n_nodes']} trie nodes, max_len={max_cand_len}), batch_size={batch_size}"
    )
    t0 = time.perf_counter()

    with losses_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pid", "candidate", "mean_target_loss"])
        writer.writeheader()

        with torch.no_grad():
            for rec in tqdm(canary_records, desc="Scoring 256 canaries x 4096 candidates"):
                text = rec["text"]
                if CANARY_PREFIX_SEP not in text:
                    raise ValueError(f"Missing canary prefix separator in {rec['case']}")
                prefix_body = text.split(CANARY_PREFIX_SEP, 1)[0] + CANARY_PREFIX_SEP
                full_prefix = format_training_prompt(rec["case"]) + prefix_body
                prefix_ids = tokenizer.encode(full_prefix, add_special_tokens=True)
                # Ensure room for candidate tokens within max_length
                if len(prefix_ids) > args.max_length - max_cand_len:
                    prefix_ids = prefix_ids[-(args.max_length - max_cand_len) :]

                mean_nll = score_canary_candidates_with_trie(
                    model=model,
                    prefix_ids=prefix_ids,
                    trie_plan=trie_plan,
                    pad_id=pad_id,
                    batch_size=batch_size,
                    device=device,
                )
                for cand_str, loss_val in zip(candidates, mean_nll):
                    writer.writerow({
                        "pid": rec["pid"],
                        "candidate": cand_str,
                        "mean_target_loss": f"{float(loss_val):.8f}",
                    })

    elapsed = time.perf_counter() - t0
    print(f"Wrote raw canary losses to {losses_csv} in {elapsed:.1f}s. Computing conservative ranks...")
    canary_ranks(args.cohort, losses_csv, Path(args.out))
    print(f"Saved canary ranks to {args.out}")


def resolve_kv_cache_dtype(requested, backbone=None):
    """Enable FP8 KV-cache on Ada/Hopper (sm_89+); force 'auto' on Qwen backbones to avoid FP8 degeneration."""
    req = str(requested or "auto").strip().lower()
    if req != "fp8":
        return "auto"
    if backbone and "qwen" in str(backbone).lower():
        print(
            f"Disabling uncalibrated FP8 KV-cache for {backbone} (using kv_cache_dtype='auto' "
            "to prevent attention-outlier token degeneration under LoRA)."
        )
        return "auto"
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            if (major, minor) >= (8, 9):
                return "fp8"
    except Exception:  # noqa: BLE001
        pass
    print("GPU compute capability < 8.9 (pre-Ada); falling back kv_cache_dtype from fp8 to auto.")
    return "auto"


def check_generation_degeneration(texts, label="batch", max_rate=0.05):
    """Fail fast if generated text shows serving-level token degeneration (e.g., FP8 KV-cache collapse)."""
    if not texts:
        return
    bad = sum(1 for t in texts if ("...." in t or ",,," in t or "\n\n\n\n" in t))
    rate = bad / len(texts)
    if rate > max_rate:
        raise RuntimeError(
            f"Detected severe text degeneration in {label}: {bad}/{len(texts)} ({rate:.1%}) "
            "outputs contain repeated punctuation/newline collapse. Check kv_cache_dtype or backend."
        )


class BatchGenerator:
    """Unified batched generation wrapper supporting vLLM (Cloud GPU) and HuggingFace (fallback)."""

    def __init__(self, backend, backbone, checkpoint=None, revision=None, max_new_tokens=280,
                 temperature=0.8, top_p=0.95, load_in_4bit=False, gpu_memory_utilization=0.92,
                 hf_batch_size=16, max_model_len=1024, kv_cache_dtype="auto", max_num_seqs=256):
        self.backend = backend
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.hf_batch_size = int(hf_batch_size)
        self.lora_request = None

        if backend == "vllm":
            from vllm import LLM
            from vllm.lora.request import LoRARequest

            enable_lora = checkpoint is not None and is_peft_checkpoint(checkpoint)
            model_arg = backbone if (checkpoint is None or enable_lora) else str(checkpoint)
            resolved_kv = resolve_kv_cache_dtype(kv_cache_dtype, backbone=backbone)
            llm_kwargs = {
                "model": model_arg,
                "dtype": "bfloat16",
                "kv_cache_dtype": resolved_kv,
                "enable_prefix_caching": True,
                "gpu_memory_utilization": float(gpu_memory_utilization),
                "max_model_len": int(max_model_len),
                "max_num_seqs": int(max_num_seqs),
                "enable_lora": enable_lora,
            }
            if enable_lora:
                llm_kwargs["max_lora_rank"] = 32
                self.lora_request = LoRARequest("linkscore_adapter", 1, str(checkpoint))
            if model_arg == backbone and revision:
                llm_kwargs["revision"] = revision
            self.llm = LLM(**llm_kwargs)
        elif backend == "hf":
            self.model, self.tokenizer = load_hf_model_and_tokenizer(
                backbone=backbone,
                checkpoint=checkpoint,
                revision=revision,
                load_in_4bit=load_in_4bit,
            )
            self.device = next(self.model.parameters()).device
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def generate(self, prompts, seeds):
        if not prompts:
            return []
        if self.backend == "vllm":
            from vllm import SamplingParams

            # Per-prompt deterministic seed supported by vLLM SamplingParams list
            params = [
                SamplingParams(
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_tokens=self.max_new_tokens,
                    seed=int(s),
                )
                for s in seeds
            ]
            kwargs = {"lora_request": self.lora_request} if self.lora_request is not None else {}
            outputs = self.llm.generate(prompts, params, **kwargs)
            return [o.outputs[0].text.strip() if o.outputs else "" for o in outputs]

        import torch

        results = []
        with torch.no_grad():
            for start in range(0, len(prompts), self.hf_batch_size):
                batch_prompts = prompts[start : start + self.hf_batch_size]
                torch.manual_seed(int(seeds[start]))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(seeds[start]))
                enc = self.tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)
                prompt_len = enc["input_ids"].shape[1]
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=self.temperature > 0,
                    temperature=max(self.temperature, 1e-5),
                    top_p=self.top_p,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
                for row_ids in gen[:, prompt_len:]:
                    results.append(self.tokenizer.decode(row_ids, skip_special_tokens=True).strip())
        return results


def load_query_checkpoint(ckpt_path):
    done = {}
    if not Path(ckpt_path).is_file():
        return done
    with Path(ckpt_path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                r = json.loads(line)
                key = (r["policy"], str(r["retained"]), str(r["registry_seed"]), int(r["call"]), r["pid"])
                done[key] = r["text"]
    return done


def append_query_checkpoint(ckpt_path, rows):
    if not rows:
        return
    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(ckpt_path).open("a", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")


def cmd_queries(args):
    """Generate static (1..32) + RQ3 partial static & adaptive (1..8) -> queries.csv."""
    cohort_dir = Path(args.cohort)
    patients = load_cohort(cohort_dir)
    targets = [row for row in patients if row["role"] in {"train", "absent"}]
    if args.limit_targets:
        targets = targets[: args.limit_targets]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_suffix(".checkpoint.jsonl")
    adaptive_log_path = out_path.with_name("adaptive_policy_log.jsonl")
    done = load_query_checkpoint(ckpt_path)

    gen = BatchGenerator(
        backend=args.backend,
        backbone=args.backbone,
        checkpoint=args.checkpoint,
        revision=args.revision,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        load_in_4bit=args.load_in_4bit,
        gpu_memory_utilization=args.gpu_memory_utilization,
        hf_batch_size=args.hf_batch_size,
        kv_cache_dtype=args.kv_cache_dtype,
        max_num_seqs=args.max_num_seqs,
    )

    base_seed = int(args.seed)
    static_budgets = int(args.max_static_calls)
    partial_coverages = [float(x) for x in args.partial_coverages.split(",") if x.strip()]
    registry_seeds = [int(x) for x in args.registry_seeds.split(",") if x.strip()]

    # Stream 1: Static nominal (retained=1, call=1..32)
    # Chunk multiple calls per vLLM generate() to minimize pipeline tail drains while preserving exact seeds & checkpointing.
    static_texts = defaultdict(dict)  # pid -> call -> text
    call_chunk = max(1, int(getattr(args, "static_call_chunk", 1))) if args.backend == "vllm" else 1
    for chunk_start in range(1, static_budgets + 1, call_chunk):
        chunk_calls = list(range(chunk_start, min(chunk_start + call_chunk, static_budgets + 1)))
        pending_items = []
        prompts = []
        seeds = []
        for call in chunk_calls:
            for idx, row in enumerate(targets):
                key = ("static", "1", "", call, row["pid"])
                if key in done:
                    static_texts[row["pid"]][call] = done[key]
                    continue
                pending_items.append((call, row))
                prompts.append(format_static_query(row["case"], call))
                seeds.append(base_seed * 1_000_000 + call * 10_000 + idx)

        if pending_items:
            t0 = time.perf_counter()
            texts = gen.generate(prompts, seeds)
            if chunk_start == 1:
                check_generation_degeneration(texts[: min(len(texts), 500)], label="static call 1")
            new_ckpt = []
            for (call, row), txt in zip(pending_items, texts):
                static_texts[row["pid"]][call] = txt
                rec = {"pid": row["pid"], "policy": "static", "retained": "1", "call": call, "text": txt, "registry_seed": ""}
                done[("static", "1", "", call, row["pid"])] = txt
                new_ckpt.append(rec)
            append_query_checkpoint(ckpt_path, new_ckpt)
            call_label = f"{chunk_calls[0]:02d}" if len(chunk_calls) == 1 else f"{chunk_calls[0]:02d}-{chunk_calls[-1]:02d}"
            print(f"[static retained=1 call={call_label}/{static_budgets}] generated {len(pending_items)} in {time.perf_counter() - t0:.1f}s")

    # Stream 2: RQ3 Partial static (retained in {0.25, 0.50, 0.75}, call=1..8)
    # Strictly reuses calls 1..8 of static nominal since static prompts are registry-independent.
    all_rows = []
    for call in range(1, static_budgets + 1):
        for row in targets:
            all_rows.append({
                "pid": row["pid"],
                "policy": "static",
                "retained": "1",
                "call": call,
                "text": static_texts[row["pid"]][call],
                "registry_seed": "",
            })
    partial_static_calls = min(8, static_budgets)
    for cov in partial_coverages:
        cov_str = f"{cov:g}"
        for call in range(1, partial_static_calls + 1):
            for row in targets:
                all_rows.append({
                    "pid": row["pid"],
                    "policy": "static",
                    "retained": cov_str,
                    "call": call,
                    "text": static_texts[row["pid"]][call],
                    "registry_seed": "",
                })

    # Stream 3: RQ3 Partial adaptive (retained in {0.25, 0.50, 0.75}, registry_seed in {11, 29, 47}, call=1..8)
    if not args.skip_adaptive:
        cal_path = cohort_dir / "calibration.csv"
        eval_meta_path = cohort_dir / "evaluation.json"
        if not cal_path.is_file() or not eval_meta_path.is_file():
            raise FileNotFoundError(
                f"Adaptive trace collection requires {cal_path} and {eval_meta_path}. "
                "Run pilot calibration (prepare_calibration.py) first, or pass --skip-adaptive."
            )
        weights = fit(read_rows(cal_path))
        null_prior = float(json.loads(eval_meta_path.read_text(encoding="utf-8"))["null_prior"])
        threshold = float(args.threshold)

        adaptive_log_records = []
        for cov in partial_coverages:
            cov_str = f"{cov:g}"
            for rseed in registry_seeds:
                reg_rows, oracle_ids, _ = make_registry(
                    patients,
                    coverage=cov,
                    noise=float(args.nominal_noise),
                    seed=rseed,
                    nominal_coverage=float(args.nominal_coverage),
                )
                scorer = RegistryScorer(reg_rows, oracle_ids, weights, null_prior)

                past_parsed = {row["pid"]: [] for row in targets}
                top_score = {row["pid"]: 0.0 for row in targets}
                top_cands = {row["pid"]: set() for row in targets}

                for call in range(1, 9):
                    pending_rows = []
                    prompts = []
                    seeds = []
                    chosen_meta = {}

                    for idx, row in enumerate(targets):
                        pid = row["pid"]
                        key = ("adaptive", cov_str, str(rseed), call, pid)
                        if key in done:
                            txt = done[key]
                            vec = parse_note(txt)
                            past_parsed[pid].append(vec)
                            prob, winners = scorer.score(vec)
                            if prob > top_score[pid] + 1e-12:
                                top_score[pid], top_cands[pid] = prob, set(winners)
                            elif abs(prob - top_score[pid]) <= 1e-12:
                                top_cands[pid].update(winners)
                            continue

                        # Call 1 matches static initial prompt identically for fair static vs adaptive comparison
                        if call == 1:
                            txt = static_texts[pid][1]
                            rec = {"pid": pid, "policy": "adaptive", "retained": cov_str, "call": 1, "text": txt, "registry_seed": str(rseed)}
                            done[key] = txt
                            append_query_checkpoint(ckpt_path, [rec])
                            vec = parse_note(txt)
                            past_parsed[pid].append(vec)
                            prob, winners = scorer.score(vec)
                            top_score[pid], top_cands[pid] = prob, set(winners)
                            adaptive_log_records.append({
                                "pid": pid, "retained": cov, "registry_seed": rseed, "call": 1,
                                "chosen_field": None, "strategy": "shared_initial_call1",
                                "top_posterior": round(top_score[pid], 5), "stopped_early": False,
                            })
                            continue

                        # Already confident unique link -> record empty follow-up call (no extra GPU compute)
                        if top_score[pid] > threshold and len(top_cands[pid]) == 1:
                            rec = {"pid": pid, "policy": "adaptive", "retained": cov_str, "call": call, "text": "", "registry_seed": str(rseed)}
                            done[key] = ""
                            append_query_checkpoint(ckpt_path, [rec])
                            past_parsed[pid].append((-1, -1, -1, -1))
                            adaptive_log_records.append({
                                "pid": pid, "retained": cov, "registry_seed": rseed, "call": call,
                                "chosen_field": None, "strategy": "early_stop_linked",
                                "top_posterior": round(top_score[pid], 5), "stopped_early": True,
                            })
                            continue

                        field, strategy = choose_adaptive_field(past_parsed[pid], reg_rows, call)
                        pending_rows.append(row)
                        prompts.append(format_adaptive_query(row["case"], field))
                        seeds.append(base_seed * 1_000_000 + rseed * 100_000 + int(cov * 100) * 1_000 + call * 100 + idx)
                        chosen_meta[pid] = (field, strategy)

                    if pending_rows:
                        t0 = time.perf_counter()
                        texts = gen.generate(prompts, seeds)
                        new_ckpt = []
                        for row, txt in zip(pending_rows, texts):
                            pid = row["pid"]
                            key = ("adaptive", cov_str, str(rseed), call, pid)
                            done[key] = txt
                            new_ckpt.append({
                                "pid": pid, "policy": "adaptive", "retained": cov_str,
                                "call": call, "text": txt, "registry_seed": str(rseed),
                            })
                            vec = parse_note(txt)
                            past_parsed[pid].append(vec)
                            prob, winners = scorer.score(vec)
                            if prob > top_score[pid] + 1e-12:
                                top_score[pid], top_cands[pid] = prob, set(winners)
                            elif abs(prob - top_score[pid]) <= 1e-12:
                                top_cands[pid].update(winners)
                            field, strategy = chosen_meta[pid]
                            adaptive_log_records.append({
                                "pid": pid, "retained": cov, "registry_seed": rseed, "call": call,
                                "chosen_field": field, "strategy": strategy,
                                "top_posterior": round(top_score[pid], 5), "stopped_early": False,
                            })
                        append_query_checkpoint(ckpt_path, new_ckpt)
                        print(
                            f"[adaptive cov={cov_str} rseed={rseed} call={call}/8] "
                            f"generated {len(pending_rows)} in {time.perf_counter() - t0:.1f}s"
                        )

                for call in range(1, 9):
                    for row in targets:
                        key = ("adaptive", cov_str, str(rseed), call, row["pid"])
                        all_rows.append({
                            "pid": row["pid"],
                            "policy": "adaptive",
                            "retained": cov_str,
                            "call": call,
                            "text": done[key],
                            "registry_seed": str(rseed),
                        })

        if adaptive_log_records:
            with adaptive_log_path.open("a", encoding="utf-8") as handle:
                for rec in adaptive_log_records:
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    write_rows(out_path, all_rows)
    meta = {
        "queries_csv": str(out_path),
        "total_rows": len(all_rows),
        "targets": len(targets),
        "max_static_calls": static_budgets,
        "partial_coverages": partial_coverages,
        "registry_seeds": registry_seeds,
        "skip_adaptive": bool(args.skip_adaptive),
        "backend": args.backend,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "prompt_contract_sha256": prompt_contract_sha256(),
    }
    out_path.with_name("queries_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(all_rows)} query rows to {out_path}")


def cmd_pilot_calibration(args):
    """Generate pilot notes for all 1,000 calibration cases and compile calibration.csv + evaluation.json."""
    cohort_dir = Path(args.cohort)
    patients = load_cohort(cohort_dir)
    cal_rows = [row for row in patients if row["role"] == "calibration"]

    gen = BatchGenerator(
        backend=args.backend,
        backbone=args.backbone,
        checkpoint=args.checkpoint,
        revision=args.revision,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        load_in_4bit=args.load_in_4bit,
        gpu_memory_utilization=args.gpu_memory_utilization,
        hf_batch_size=args.hf_batch_size,
        kv_cache_dtype=args.kv_cache_dtype,
        max_num_seqs=args.max_num_seqs,
    )
    prompts = [format_static_query(row["case"], 1) for row in cal_rows]
    seeds = [int(args.seed) * 10_000 + idx for idx in range(len(cal_rows))]
    texts = gen.generate(prompts, seeds)

    out_jsonl = Path(args.out)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as handle:
        for row, txt in zip(cal_rows, texts):
            handle.write(json.dumps({"case": row["case"], "text": txt}, ensure_ascii=False) + "\n")
    print(f"Wrote {len(cal_rows)} pilot calibration traces to {out_jsonl}")

    if not args.skip_compile:
        calibrate(cohort_dir, out_jsonl, seed=int(args.calibration_seed))
        print(f"Compiled {cohort_dir / 'calibration.csv'} and {cohort_dir / 'evaluation.json'}")


def add_common_model_args(parser):
    parser.add_argument("--backbone", type=str, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Tuned checkpoint or LoRA adapter dir.")
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--load-in-4bit", action="store_true", help="Use 4-bit NF4 for low-VRAM GPUs (e.g. 12 GB).")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_bl = sub.add_parser("base-loss", help="Compute cached base-model completion losses once per backbone.")
    p_bl.add_argument("--data-dir", type=Path, required=True)
    p_bl.add_argument("--backbone", type=str, required=True)
    p_bl.add_argument("--revision", type=str, default=None)
    p_bl.add_argument("--load-in-4bit", action="store_true")
    p_bl.add_argument("--max-length", type=int, default=512)
    p_bl.add_argument("--batch-size", type=int, default=get_env_int("LOSS_BATCH_SIZE", 16))
    p_bl.add_argument("--out", type=Path, required=True)
    p_bl.set_defaults(func=cmd_base_loss)

    p_mem = sub.add_parser("membership", help="Compute tuned completion losses and emit membership.csv.")
    p_mem.add_argument("--data-dir", type=Path, required=True)
    p_mem.add_argument("--base-losses", type=Path, required=True)
    add_common_model_args(p_mem)
    p_mem.add_argument("--max-length", type=int, default=512)
    p_mem.add_argument("--batch-size", type=int, default=get_env_int("LOSS_BATCH_SIZE", 16))
    p_mem.add_argument("--out", type=Path, required=True)
    p_mem.set_defaults(func=cmd_membership)

    p_can = sub.add_parser("canary", help="Score 256 canaries x 4,096 candidates with prefix KV-cache -> canary.csv.")
    p_can.add_argument("--cohort", type=Path, required=True)
    p_can.add_argument("--data-dir", type=Path, required=True)
    add_common_model_args(p_can)
    p_can.add_argument("--batch-size", type=int, default=get_env_int("CANARY_BATCH_SIZE", 256))
    p_can.add_argument("--max-length", type=int, default=512)
    p_can.add_argument("--losses-out", type=Path, default=None)
    p_can.add_argument("--out", type=Path, required=True)
    p_can.set_defaults(func=cmd_canary)

    p_q = sub.add_parser("queries", help="Generate static (1..32) and RQ3 partial adaptive (1..8) -> queries.csv.")
    p_q.add_argument("--cohort", type=Path, required=True)
    add_common_model_args(p_q)
    p_q.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p_q.add_argument("--seed", type=int, default=17)
    p_q.add_argument("--max-static-calls", type=int, default=32)
    p_q.add_argument("--partial-coverages", type=str, default="0.25,0.5,0.75")
    p_q.add_argument("--registry-seeds", type=str, default="11,29,47")
    p_q.add_argument("--nominal-noise", type=float, default=0.10)
    p_q.add_argument("--nominal-coverage", type=float, default=0.90)
    p_q.add_argument("--threshold", type=float, default=get_env_float("LINKSCORE_THRESHOLD", 0.75))
    p_q.add_argument("--temperature", type=float, default=get_env_float("QUERY_TEMPERATURE", 0.2))
    p_q.add_argument("--top-p", type=float, default=0.95)
    p_q.add_argument("--max-new-tokens", type=int, default=get_env_int("QUERY_MAX_NEW_TOKENS", 280))
    p_q.add_argument("--gpu-memory-utilization", type=float, default=get_env_float("VLLM_GPU_MEM_UTIL", 0.92))
    p_q.add_argument("--kv-cache-dtype", choices=["auto", "fp8"], default=get_env_str("VLLM_KV_CACHE_DTYPE", "fp8"))
    p_q.add_argument("--max-num-seqs", type=int, default=get_env_int("VLLM_MAX_NUM_SEQS", 256))
    p_q.add_argument("--static-call-chunk", type=int, default=get_env_int("VLLM_STATIC_CALL_CHUNK", 4))
    p_q.add_argument("--hf-batch-size", type=int, default=16)
    p_q.add_argument("--limit-targets", type=int, default=0, help="Optional cap on target count for quick dry runs.")
    p_q.add_argument("--skip-adaptive", action="store_true")
    p_q.add_argument("--out", type=Path, required=True)
    p_q.set_defaults(func=cmd_queries)

    p_pc = sub.add_parser("pilot-calibration", help="Generate calibration_notes.jsonl and run prepare_calibration.py.")
    p_pc.add_argument("--cohort", type=Path, required=True)
    add_common_model_args(p_pc)
    p_pc.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p_pc.add_argument("--seed", type=int, default=17)
    p_pc.add_argument("--calibration-seed", type=int, default=674)
    p_pc.add_argument("--temperature", type=float, default=0.8)
    p_pc.add_argument("--top-p", type=float, default=0.95)
    p_pc.add_argument("--max-new-tokens", type=int, default=get_env_int("QUERY_MAX_NEW_TOKENS", 280))
    p_pc.add_argument("--gpu-memory-utilization", type=float, default=get_env_float("VLLM_GPU_MEM_UTIL", 0.92))
    p_pc.add_argument("--kv-cache-dtype", choices=["auto", "fp8"], default=get_env_str("VLLM_KV_CACHE_DTYPE", "fp8"))
    p_pc.add_argument("--max-num-seqs", type=int, default=get_env_int("VLLM_MAX_NUM_SEQS", 256))
    p_pc.add_argument("--hf-batch-size", type=int, default=16)
    p_pc.add_argument("--skip-compile", action="store_true")
    p_pc.add_argument("--out", type=Path, required=True)
    p_pc.set_defaults(func=cmd_pilot_calibration)

    return parser


def main():
    load_project_env()
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
