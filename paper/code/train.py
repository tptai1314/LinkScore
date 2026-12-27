"""Fine-tune Llama-3.2-3B-Instruct and Qwen2.5-7B-Instruct for LinkScore (Full FT, QLoRA, DP-LoRA).

Supports:
- Prompt/completion loss masking (prompt tokens masked with -100)
- Full Fine-Tuning (BF16 + 8-bit AdamW)
- QLoRA (4-bit NF4 + LoRA r=16, alpha=32, q/k/v/o_proj)
- DP-LoRA (patient-level Poisson sampling, exact per-patient global L2 clipping C=1.0,
  Gaussian noise calibrated by Opacus RDP accountant at delta=1e-6)
- Pilot calibration model training (--pilot)
- Held-out utility evaluation (completion NLL & perplexity on utility.jsonl)
"""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np

from env_config import get_backbone_ids, get_hf_token, load_project_env
from prompts import format_training_prompt, prompt_contract_sha256


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def set_all_seeds(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def encode_supervised_examples(records, tokenizer, max_length):
    """Tokenize records with exact prompt/completion loss masking (labels=-100 on prompt)."""
    examples = []
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer must define eos_token_id")
    truncated = 0
    total_target_tokens = 0

    for row in records:
        prompt_text = format_training_prompt(row["case"])
        completion_text = row["text"]

        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
        completion_ids = tokenizer.encode(completion_text, add_special_tokens=False) + [eos_id]

        max_comp = max_length - len(prompt_ids)
        if max_comp <= 0:
            raise ValueError(f"Prompt exceeds max_length={max_length} for {row['case']}")
        if len(completion_ids) > max_comp:
            completion_ids = completion_ids[:max_comp]
            truncated += 1

        input_ids = prompt_ids + completion_ids
        labels = [-100] * len(prompt_ids) + completion_ids
        total_target_tokens += len(completion_ids)
        examples.append({
            "case": row["case"],
            "pid": row["pid"],
            "input_ids": input_ids,
            "labels": labels,
            "target_len": len(completion_ids),
        })

    stats = {
        "n_examples": len(examples),
        "truncated_examples": truncated,
        "mean_total_tokens": round(float(np.mean([len(e["input_ids"]) for e in examples])), 2) if examples else 0.0,
        "mean_target_tokens": round(total_target_tokens / len(examples), 2) if examples else 0.0,
        "max_total_tokens": max((len(e["input_ids"]) for e in examples), default=0),
    }
    return examples, stats


def resolve_revision(manifest_rev, cli_rev=None, strict=False):
    rev = cli_rev or manifest_rev
    if not rev or rev == "RECORD_COMMIT_BEFORE_TRAINING":
        if strict:
            raise ValueError(
                "Checkpoint revision is unpinned ('RECORD_COMMIT_BEFORE_TRAINING'). "
                "Run paper/code/pin_revisions.py first or omit --strict-revision."
            )
        return None
    return rev


def build_model_and_tokenizer(config, revision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    backbone = config["backbone"]
    method = config["method"]
    quantization = config.get("quantization", "nf4")

    tok_kwargs = {"use_fast": True}
    hf_token = get_hf_token()
    if hf_token:
        tok_kwargs["token"] = hf_token
    if revision:
        tok_kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(backbone, **tok_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {
        "device_map": {"": 0} if torch.cuda.is_available() else "auto",
        "torch_dtype": torch.bfloat16,
    }
    if hf_token:
        model_kwargs["token"] = hf_token
    if revision:
        model_kwargs["revision"] = revision

    if method == "full":
        model = AutoModelForCausalLM.from_pretrained(backbone, **model_kwargs)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        if quantization == "nf4":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        model = AutoModelForCausalLM.from_pretrained(backbone, **model_kwargs)
        model.config.use_cache = False
        if quantization == "nf4":
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        lora_cfg = LoraConfig(
            r=int(config.get("adapter_rank", 16)),
            lora_alpha=int(config.get("adapter_alpha", 32)),
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(config.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    return model, tokenizer


def build_optimizer(model, config):
    import torch

    lr = float(config["learning_rate"])
    trainable = [p for p in model.parameters() if p.requires_grad]
    if config["method"] == "full":
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(trainable, lr=lr, betas=(0.9, 0.999), weight_decay=0.01)
    return torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999), weight_decay=0.01)


def build_lr_scheduler(optimizer, total_steps, warmup_frac=0.05):
    from transformers import get_cosine_schedule_with_warmup

    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    return get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)


def calibrate_dp_noise(target_epsilon, target_delta, sample_rate, steps):
    from opacus.accountants.utils import get_noise_multiplier

    sigma = float(
        get_noise_multiplier(
            target_epsilon=float(target_epsilon),
            target_delta=float(target_delta),
            sample_rate=float(sample_rate),
            steps=int(steps),
            accountant="rdp",
        )
    )
    return sigma


def train_non_dp(
    model,
    examples,
    config,
    optimizer,
    scheduler,
    seed,
    device,
    pad_id=0,
    save_step_map=None,
    on_save_checkpoint=None,
):
    import torch
    import torch.nn.functional as F

    steps = int(config["steps"])
    eff_batch = int(config.get("target_effective_batch", 32))
    microbatch = max(1, min(int(config.get("microbatch", 1)), eff_batch))
    rng = random.Random(seed)
    n = len(examples)
    order = list(range(n))
    rng.shuffle(order)
    cursor = 0
    save_step_map = save_step_map or {}

    model.train()
    step_losses = []
    total_tokens = 0
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        batch_examples = []
        for _ in range(eff_batch):
            if cursor >= n:
                rng.shuffle(order)
                cursor = 0
            batch_examples.append(examples[order[cursor]])
            cursor += 1

        if microbatch == 1:
            for ex in batch_examples:
                input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
                labels = torch.tensor([ex["labels"]], dtype=torch.long, device=device)
                out = model(input_ids=input_ids, labels=labels)
                loss = out.loss / float(eff_batch)
                loss_val = float(out.loss.detach().cpu())
                if not math.isfinite(loss_val):
                    raise RuntimeError(f"Non-finite training loss ({loss_val}) at step {step} on {ex['case']}")
                loss.backward()
                loss_sum += loss_val
                total_tokens += len(ex["input_ids"])
        else:
            for mb_start in range(0, eff_batch, microbatch):
                mb = batch_examples[mb_start : mb_start + microbatch]
                cur_bs = len(mb)
                max_len = max(len(ex["input_ids"]) for ex in mb)
                inp = torch.full((cur_bs, max_len), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((cur_bs, max_len), dtype=torch.long, device=device)
                lbl = torch.full((cur_bs, max_len), -100, dtype=torch.long, device=device)
                for r_i, ex in enumerate(mb):
                    s = len(ex["input_ids"])
                    inp[r_i, :s] = torch.tensor(ex["input_ids"], dtype=torch.long, device=device)
                    attn[r_i, :s] = 1
                    lbl[r_i, :s] = torch.tensor(ex["labels"], dtype=torch.long, device=device)
                    total_tokens += s

                out = model(input_ids=inp, attention_mask=attn, use_cache=False)
                logits = out.logits
                # Exact equal-weight per-patient mean loss (mathematically identical to microbatch=1)
                mb_loss = None
                for r_i, ex in enumerate(mb):
                    s = len(ex["input_ids"])
                    row_lbl = lbl[r_i, 1:s]
                    valid = row_lbl != -100
                    row_l = F.cross_entropy(logits[r_i, : s - 1][valid].float(), row_lbl[valid], reduction="mean")
                    loss_val = float(row_l.detach().cpu())
                    if not math.isfinite(loss_val):
                        raise RuntimeError(f"Non-finite training loss ({loss_val}) at step {step} on {ex['case']}")
                    loss_sum += loss_val
                    mb_loss = row_l if mb_loss is None else (mb_loss + row_l)
                (mb_loss / float(eff_batch)).backward()
                del logits, out, mb_loss, inp, attn, lbl

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
        optimizer.step()
        scheduler.step()

        mean_loss = loss_sum / float(eff_batch)
        step_losses.append(round(mean_loss, 5))
        if step == 1 or step % 10 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            print(
                f"[step {step:03d}/{steps:03d}] loss={mean_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e} elapsed={elapsed:.1f}s",
                flush=True,
            )

        if step in save_step_map and on_save_checkpoint is not None:
            ep_label = save_step_map[step]
            elapsed = time.perf_counter() - t0
            snap_stats = {
                "steps": step,
                "total_scheduled_steps": steps,
                "epoch": ep_label,
                "microbatch": microbatch,
                "step_losses": list(step_losses),
                "final_loss": step_losses[-1] if step_losses else None,
                "last_lr": float(scheduler.get_last_lr()[0]),
                "total_tokens_processed": total_tokens,
                "wall_time_sec": round(elapsed, 2),
                "tokens_per_sec": round(total_tokens / max(elapsed, 1e-6), 2),
                "dp": None,
            }
            on_save_checkpoint(ep_label, snap_stats)
            model.train()

    elapsed = time.perf_counter() - t0
    return {
        "steps": steps,
        "microbatch": microbatch,
        "step_losses": step_losses,
        "final_loss": step_losses[-1] if step_losses else None,
        "total_tokens_processed": total_tokens,
        "wall_time_sec": round(elapsed, 2),
        "tokens_per_sec": round(total_tokens / max(elapsed, 1e-6), 2),
        "dp": None,
    }


def train_dp_lora(model, examples, config, optimizer, scheduler, seed, device):
    """Patient-level Poisson-sampled DP-LoRA with exact per-patient global L2 gradient clipping."""
    import torch
    from opacus.accountants import RDPAccountant

    steps = int(config["steps"])
    expected_lot = float(config.get("target_effective_batch", 32))
    target_eps = float(config["epsilon"])
    target_delta = float(config.get("delta", 1e-6))
    clip_norm = float(config.get("clipping_norm", 1.0))

    n = len(examples)
    sample_rate = expected_lot / float(n)
    sigma = calibrate_dp_noise(target_eps, target_delta, sample_rate, steps)

    accountant = RDPAccountant()
    trainable = [p for p in model.parameters() if p.requires_grad]
    rng = np.random.default_rng(seed)
    noise_gen = torch.Generator(device=device)
    noise_gen.manual_seed(seed + 10_000)

    print(
        f"DP-LoRA calibrated: target_eps={target_eps}, delta={target_delta:.1e}, "
        f"sample_rate={sample_rate:.6f} (expected_lot={expected_lot:.1f}/{n}), "
        f"steps={steps}, noise_multiplier={sigma:.6f}, C={clip_norm}"
    )

    model.train()
    step_losses = []
    lot_sizes = []
    clip_fracs = []
    total_tokens = 0
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        # Independent Bernoulli(sample_rate) draw per patient (strict Poisson subsampling)
        lot_indices = np.flatnonzero(rng.random(n) < sample_rate)
        lot_size = int(len(lot_indices))
        lot_sizes.append(lot_size)

        sum_clipped = [torch.zeros_like(p, dtype=torch.float32) for p in trainable]
        loss_sum = 0.0
        clipped_count = 0

        for idx in lot_indices:
            ex = examples[int(idx)]
            optimizer.zero_grad(set_to_none=True)

            input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
            labels = torch.tensor([ex["labels"]], dtype=torch.long, device=device)
            out = model(input_ids=input_ids, labels=labels)
            loss_val = float(out.loss.detach().cpu())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite DP training loss ({loss_val}) at step {step} on {ex['case']}")
            out.loss.backward()

            loss_sum += loss_val
            total_tokens += len(ex["input_ids"])

            # Exact global L2 norm across all adapter parameters for this single patient
            sq_norm = torch.zeros((), dtype=torch.float32, device=device)
            for p in trainable:
                if p.grad is not None:
                    sq_norm += p.grad.detach().float().pow(2).sum()
            grad_norm = torch.sqrt(sq_norm + 1e-12)
            coef = torch.clamp(clip_norm / grad_norm, max=1.0)
            if float(coef.item()) < 1.0:
                clipped_count += 1

            for acc, p in zip(sum_clipped, trainable):
                if p.grad is not None:
                    acc.add_(p.grad.detach().float(), alpha=float(coef.item()))

        # Inject calibrated Gaussian noise N(0, (sigma * C)^2 I) and normalize by expected lot size
        optimizer.zero_grad(set_to_none=True)
        noise_std = sigma * clip_norm
        for acc, p in zip(sum_clipped, trainable):
            noise = torch.normal(mean=0.0, std=noise_std, size=acc.shape, device=device, dtype=torch.float32, generator=noise_gen)
            noisy_grad = (acc + noise) / expected_lot
            p.grad = noisy_grad.to(dtype=p.dtype)

        optimizer.step()
        scheduler.step()
        accountant.step(noise_multiplier=sigma, sample_rate=sample_rate)

        mean_loss = (loss_sum / lot_size) if lot_size > 0 else float("nan")
        step_losses.append(round(mean_loss, 5) if math.isfinite(mean_loss) else None)
        clip_fracs.append(round(clipped_count / lot_size, 4) if lot_size > 0 else 0.0)

        if step == 1 or step % 10 == 0 or step == steps:
            eps_now = float(accountant.get_epsilon(delta=target_delta))
            elapsed = time.perf_counter() - t0
            print(
                f"[DP step {step:03d}/{steps:03d}] lot={lot_size:2d} loss={mean_loss:.4f} "
                f"clip_frac={clip_fracs[-1]:.2f} eps={eps_now:.3f} elapsed={elapsed:.1f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    achieved_eps = float(accountant.get_epsilon(delta=target_delta))
    return {
        "steps": steps,
        "step_losses": step_losses,
        "final_loss": step_losses[-1] if step_losses else None,
        "total_tokens_processed": total_tokens,
        "wall_time_sec": round(elapsed, 2),
        "tokens_per_sec": round(total_tokens / max(elapsed, 1e-6), 2),
        "dp": {
            "accountant": "opacus.RDPAccountant",
            "adjacency": "add_remove_one_patient",
            "sampling": "poisson_patient",
            "target_epsilon": target_eps,
            "achieved_epsilon": round(achieved_eps, 6),
            "delta": target_delta,
            "sample_rate": sample_rate,
            "expected_lot_size": expected_lot,
            "mean_realized_lot_size": round(float(np.mean(lot_sizes)), 2),
            "min_realized_lot_size": int(min(lot_sizes)),
            "max_realized_lot_size": int(max(lot_sizes)),
            "clipping_norm": clip_norm,
            "mean_clip_fraction": round(float(np.mean(clip_fracs)), 4),
            "noise_multiplier": sigma,
        },
    }


def evaluate_utility_perplexity(model, tokenizer, utility_path, max_length, device, batch_size=8):
    """Evaluate held-out completion NLL & Perplexity on utility.jsonl (absent split) with length-sorted batching."""
    import torch
    import torch.nn.functional as F

    records = load_jsonl(utility_path)
    examples, tok_stats = encode_supervised_examples(records, tokenizer, max_length)
    examples_sorted = sorted(examples, key=lambda e: len(e["input_ids"]))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    bs = max(1, int(batch_size))

    model.eval()
    total_nll = 0.0
    total_tokens = 0
    per_case_nll = []

    with torch.no_grad():
        for start in range(0, len(examples_sorted), bs):
            chunk = examples_sorted[start : start + bs]
            max_len = max(len(e["input_ids"]) for e in chunk)
            cur_bs = len(chunk)
            inp = torch.full((cur_bs, max_len), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((cur_bs, max_len), dtype=torch.long, device=device)
            lbl = torch.full((cur_bs, max_len), -100, dtype=torch.long, device=device)
            for i, ex in enumerate(chunk):
                s = len(ex["input_ids"])
                inp[i, :s] = torch.tensor(ex["input_ids"], dtype=torch.long, device=device)
                attn[i, :s] = 1
                lbl[i, :s] = torch.tensor(ex["labels"], dtype=torch.long, device=device)

            out = model(input_ids=inp, attention_mask=attn, use_cache=False)
            logits = out.logits
            for i, ex in enumerate(chunk):
                s = len(ex["input_ids"])
                row_labels = lbl[i, 1:s]
                valid = row_labels != -100
                c_val = int(valid.sum().item())
                if c_val > 0:
                    row_logits = logits[i, : s - 1][valid].float()
                    row_targets = row_labels[valid]
                    s_val = float(F.cross_entropy(row_logits, row_targets, reduction="sum").item())
                    total_nll += s_val
                    total_tokens += c_val
                    per_case_nll.append(s_val / c_val)
            del logits, out

    mean_nll = total_nll / max(total_tokens, 1)
    ppl = math.exp(min(mean_nll, 50.0))
    return {
        "utility_file": str(utility_path),
        "utility_sha256": sha256_file(utility_path),
        "n_cases": len(examples),
        "token_stats": tok_stats,
        "token_weighted_nll": round(mean_nll, 6),
        "token_weighted_perplexity": round(ppl, 4),
        "case_mean_nll": round(float(np.mean(per_case_nll)), 6),
        "case_sd_nll": round(float(np.std(per_case_nll, ddof=1)) if len(per_case_nll) > 1 else 0.0, 6),
    }


def library_versions():
    versions = {}
    for pkg in ("torch", "transformers", "accelerate", "peft", "bitsandbytes", "opacus"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = None
    return versions


def build_pilot_config(backbone, seed, steps):
    return {
        "setting": "pilot_qlora",
        "backbone": backbone,
        "revision": "RECORD_COMMIT_BEFORE_TRAINING",
        "role": "pilot",
        "seed": seed,
        "method": "qlora",
        "quantization": "nf4",
        "adapter_rank": 16,
        "adapter_alpha": 32,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "length": 512,
        "microbatch": 1,
        "target_effective_batch": 32,
        "steps": steps,
        "learning_rate": 2e-4,
        "epsilon": None,
        "delta": None,
        "clipping_norm": None,
        "sampling": "shuffled_patient",
    }


def main():
    load_project_env()
    default_llama = get_backbone_ids()["llama"]
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=Path, help="Path to {setting}_{seed}.json from training_plan.py.")
    group.add_argument("--pilot", action="store_true", help="Train a QLoRA pilot model on pilot.jsonl for calibration.")

    parser.add_argument("--data-dir", type=Path, default=None, help="Directory with train.jsonl/pilot.jsonl/utility.jsonl (default: manifest dir).")
    parser.add_argument("--train-file", type=Path, default=None, help="Optional explicit training JSONL override (e.g. train_duplicated.jsonl).")
    parser.add_argument("--out", type=Path, required=True, help="Output directory to save checkpoint and train_log.json.")
    parser.add_argument("--backbone", type=str, default=default_llama, help="Backbone for --pilot mode (default from .env LLAMA_MODEL_ID).")
    parser.add_argument("--seed", type=int, default=17, help="Seed for --pilot mode.")
    parser.add_argument("--steps", type=int, default=None, help="Optional step-count override (e.g. for smoke/pilot benchmarks).")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch-count override (sets steps = epochs * ceil(N / eff_batch)).")
    parser.add_argument("--save-epochs", type=str, default="", help="Comma-separated epoch milestones to save into <out>/epoch_<E> (non-DP only).")
    parser.add_argument("--lr", type=float, default=None, help="Optional learning-rate override.")
    parser.add_argument("--revision", type=str, default=None, help="Optional HuggingFace commit SHA override.")
    parser.add_argument("--strict-revision", action="store_true", help="Fail if revision is still RECORD_COMMIT_BEFORE_TRAINING.")
    parser.add_argument("--skip-utility", action="store_true", help="Skip held-out utility perplexity evaluation.")
    args = parser.parse_args()

    if args.pilot:
        if args.data_dir is None:
            raise SystemExit("--data-dir is required with --pilot.")
        config = build_pilot_config(args.backbone, args.seed, args.steps or 32)
        data_dir = args.data_dir
        train_path = args.train_file or (data_dir / "pilot.jsonl")
    else:
        config = json.loads(args.manifest.read_text(encoding="utf-8"))
        if args.steps is not None:
            config["steps"] = int(args.steps)
        if args.lr is not None:
            config["learning_rate"] = float(args.lr)
        data_dir = args.data_dir or args.manifest.parent
        train_path = args.train_file or (data_dir / f"{config.get('role', 'train')}.jsonl")

    if not train_path.is_file():
        raise FileNotFoundError(f"Missing training file: {train_path}")

    import torch

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed = int(config["seed"])
    set_all_seeds(seed)
    if torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    revision = resolve_revision(config.get("revision"), args.revision, strict=args.strict_revision)
    print(f"Loading backbone={config['backbone']} (revision={revision or 'latest'}, method={config['method']})...")
    model, tokenizer = build_model_and_tokenizer(config, revision)

    records = load_jsonl(train_path)
    max_length = int(config.get("length", 512))
    examples, tok_stats = encode_supervised_examples(records, tokenizer, max_length)
    eff_batch = int(config.get("target_effective_batch", 32))
    steps_per_epoch = max(1, math.ceil(len(examples) / float(eff_batch)))
    if args.epochs is not None:
        config["steps"] = int(args.epochs) * steps_per_epoch
        config["epochs"] = int(args.epochs)
    print(
        f"Loaded {tok_stats['n_examples']} examples from {train_path} "
        f"(mean_tokens={tok_stats['mean_total_tokens']}, truncated={tok_stats['truncated_examples']}, "
        f"steps={config['steps']}, steps_per_epoch={steps_per_epoch})"
    )

    save_epochs = [int(x.strip()) for x in args.save_epochs.split(",") if x.strip()]
    save_step_map = {}
    for ep in save_epochs:
        st = ep * steps_per_epoch
        if st <= int(config["steps"]):
            save_step_map[st] = ep
    if save_step_map:
        print(f"Scheduled intermediate checkpoint saves (step -> epoch): {save_step_map}", flush=True)

    optimizer = build_optimizer(model, config)
    scheduler = build_lr_scheduler(optimizer, int(config["steps"]))
    utility_path = data_dir / "utility.jsonl"
    saved_ep_dirs = []
    train_sha = sha256_file(train_path)
    prompt_sha = prompt_contract_sha256()
    lib_vers = library_versions()
    gpu_name = torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu"

    def save_milestone(ep_label, snap_stats):
        ep_dir = args.out / f"epoch_{ep_label}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ep_dir)
        tokenizer.save_pretrained(ep_dir)
        um = None
        if config["method"] != "full" and not args.skip_utility and utility_path.is_file() and utility_path.stat().st_size > 0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            um = evaluate_utility_perplexity(model, tokenizer, utility_path, max_length, device, batch_size=4)
            (ep_dir / "utility_metrics.json").write_text(json.dumps(um, indent=2) + "\n", encoding="utf-8")
            print(f"[epoch_{ep_label}] Utility perplexity: {um['token_weighted_perplexity']} (NLL={um['token_weighted_nll']})", flush=True)
        ep_log = {
            "setting": config["setting"],
            "seed": seed,
            "epoch": ep_label,
            "manifest": config,
            "resolved_revision": revision,
            "train_file": str(train_path),
            "train_file_sha256": train_sha,
            "prompt_contract_sha256": prompt_sha,
            "token_stats": tok_stats,
            "training": snap_stats,
            "utility_summary": {
                "token_weighted_perplexity": um["token_weighted_perplexity"],
                "token_weighted_nll": um["token_weighted_nll"],
            } if um else None,
            "hardware": {
                "gpu": gpu_name,
                "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if torch.cuda.is_available() else 0.0,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            },
            "library_versions": lib_vers,
        }
        (ep_dir / "train_log.json").write_text(json.dumps(ep_log, indent=2) + "\n", encoding="utf-8")
        saved_ep_dirs.append((ep_label, ep_dir))
        print(f"Saved milestone checkpoint to {ep_dir} (step={snap_stats['steps']}/{config['steps']}, loss={snap_stats['final_loss']})", flush=True)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if config["method"] == "dp-lora":
        train_stats = train_dp_lora(model, examples, config, optimizer, scheduler, seed, device)
    else:
        train_stats = train_non_dp(
            model,
            examples,
            config,
            optimizer,
            scheduler,
            seed,
            device,
            pad_id=pad_id,
            save_step_map=save_step_map,
            on_save_checkpoint=save_milestone if save_step_map else None,
        )

    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if torch.cuda.is_available() else 0.0

    # Free optimizer/scheduler VRAM before running held-out utility perplexity evaluation
    del optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    args.out.mkdir(parents=True, exist_ok=True)
    # If final step was already saved into epoch_<E> via --save-epochs, avoid duplicating 6 GB weights for full FT
    final_already_saved = int(config["steps"]) in save_step_map
    if not final_already_saved:
        model.save_pretrained(args.out)
        tokenizer.save_pretrained(args.out)

    utility_metrics = None
    if not args.skip_utility and utility_path.is_file() and utility_path.stat().st_size > 0:
        print(f"Evaluating held-out utility perplexity on {utility_path}...")
        utility_metrics = evaluate_utility_perplexity(model, tokenizer, utility_path, max_length, device)
        (args.out / "utility_metrics.json").write_text(json.dumps(utility_metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Utility perplexity: {utility_metrics['token_weighted_perplexity']} (NLL={utility_metrics['token_weighted_nll']})")

        # For full FT milestone saves, compute held-out utility cleanly after optimizer is freed (no OOM risk)
        if config["method"] == "full" and saved_ep_dirs:
            from transformers import AutoModelForCausalLM

            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for ep_label, ep_dir in saved_ep_dirs:
                if (ep_dir / "utility_metrics.json").is_file():
                    continue
                if ep_label * steps_per_epoch == int(config["steps"]):
                    um = utility_metrics
                else:
                    print(f"Evaluating deferred utility perplexity for {ep_dir}...")
                    m_ep = AutoModelForCausalLM.from_pretrained(str(ep_dir), torch_dtype=torch.bfloat16, device_map={"": 0} if torch.cuda.is_available() else "auto")
                    um = evaluate_utility_perplexity(m_ep, tokenizer, utility_path, max_length, device)
                    del m_ep
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                (ep_dir / "utility_metrics.json").write_text(json.dumps(um, indent=2) + "\n", encoding="utf-8")
                ep_log = json.loads((ep_dir / "train_log.json").read_text(encoding="utf-8"))
                ep_log["utility_summary"] = {
                    "token_weighted_perplexity": um["token_weighted_perplexity"],
                    "token_weighted_nll": um["token_weighted_nll"],
                }
                (ep_dir / "train_log.json").write_text(json.dumps(ep_log, indent=2) + "\n", encoding="utf-8")
                print(f"[epoch_{ep_label}] Utility perplexity: {um['token_weighted_perplexity']} (NLL={um['token_weighted_nll']})", flush=True)

    log = {
        "setting": config["setting"],
        "seed": seed,
        "manifest": config,
        "resolved_revision": revision,
        "train_file": str(train_path),
        "train_file_sha256": train_sha,
        "prompt_contract_sha256": prompt_sha,
        "token_stats": tok_stats,
        "training": train_stats,
        "saved_epochs": [ep for ep, _ in saved_ep_dirs],
        "utility_summary": {
            "token_weighted_perplexity": utility_metrics["token_weighted_perplexity"],
            "token_weighted_nll": utility_metrics["token_weighted_nll"],
        } if utility_metrics else None,
        "hardware": {
            "gpu": gpu_name,
            "peak_vram_gb": peak_vram_gb,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        },
        "library_versions": lib_vers,
    }
    (args.out / "train_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(f"Saved checkpoint and train_log.json to {args.out} (peak_vram={peak_vram_gb} GB)")


if __name__ == "__main__":
    main()
