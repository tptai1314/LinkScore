"""30-second Cloud GPU / EC2 pre-flight readiness check before starting LinkScore Phase 3 runs.

Verifies:
1. CUDA GPU presence, VRAM (>= 22 GB recommended), BF16 and FP8 (sm_89+) support.
2. Free disk space on run directory mount (>= 150 GB recommended).
3. Python ML libraries (torch, transformers, accelerate, peft, bitsandbytes, opacus, vllm).
4. Frozen dataset files in RUN_DIR (patients.csv, manifest.txt, training/train.jsonl, utility.jsonl, manifests).
5. .env HF_TOKEN and live Hugging Face access to Llama-3.2-3B-Instruct and Qwen2.5-7B-Instruct.
"""
import argparse
import importlib
import importlib.util
from pathlib import Path
import shutil
import sys

from env_config import get_backbone_ids, get_env_str, get_hf_token, load_project_env


def main():
    load_project_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(get_env_str("LINKSCORE_RUN_DIR", "runs/run1")))
    parser.add_argument("--skip-hf-check", action="store_true", help="Skip live Hugging Face Hub access check.")
    parser.add_argument("--allow-small-gpu", action="store_true", help="Do not fail if GPU VRAM < 22 GB.")
    parser.add_argument("--allow-low-disk", action="store_true", help="Do not fail if free disk < 150 GB.")
    args = parser.parse_args()

    errors = []
    warnings = []

    print("=== LinkScore Cloud GPU Pre-Flight Check ===")

    # 1. Libraries
    required = ["torch", "transformers", "accelerate", "peft", "bitsandbytes", "opacus", "huggingface_hub", "numpy", "scipy", "tqdm"]
    optional = ["vllm"]
    versions = {}
    for pkg in required + optional:
        if importlib.util.find_spec(pkg) is None:
            versions[pkg] = None
            if pkg in required:
                errors.append(f"Missing required package: {pkg}")
            else:
                warnings.append("vllm not installed (queries.csv will need --backend hf, which is much slower)")
        else:
            mod = importlib.import_module(pkg)
            versions[pkg] = getattr(mod, "__version__", "ok")
    print("Packages :", versions)

    # 2. GPU & VRAM
    if versions.get("torch"):
        import torch

        if not torch.cuda.is_available():
            errors.append("CUDA GPU not available")
        else:
            name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
            cc = (props.major, props.minor)
            bf16_ok = torch.cuda.is_bf16_supported()
            fp8_ok = cc >= (8, 9)
            print(f"GPU      : {name} | VRAM={vram_gb:.1f} GB | CC={cc[0]}.{cc[1]} | BF16={bf16_ok} | FP8_KV={fp8_ok}")
            if not bf16_ok:
                errors.append(f"GPU {name} lacks native BF16 support (avoid T4/g4dn)")
            if vram_gb < 22.0 and not args.allow_small_gpu:
                errors.append(f"GPU VRAM {vram_gb:.1f} GB < 22 GB minimum for full LinkScore run (use g6e.xlarge 48 GB or g6.2xlarge 24 GB)")
            elif vram_gb < 40.0:
                warnings.append(f"GPU VRAM is {vram_gb:.1f} GB (llama_full is tight; 48 GB L40S is recommended)")

    # 3. Disk space
    run_dir = args.run_dir
    check_path = run_dir if run_dir.exists() else Path.cwd()
    free_gb = shutil.disk_usage(check_path).free / (1024**3)
    print(f"Disk     : {free_gb:.1f} GB free at {check_path.resolve()}")
    if free_gb < 150.0 and not args.allow_low_disk:
        errors.append(f"Low disk space ({free_gb:.1f} GB free < 150 GB recommended for models + 21 checkpoints + traces)")

    # 4. Dataset files
    needed_files = [
        run_dir / "manifest.txt",
        run_dir / "patients.csv",
        run_dir / "training" / "train.jsonl",
        run_dir / "training" / "pilot.jsonl",
        run_dir / "training" / "calibration.jsonl",
        run_dir / "training" / "nonmember.jsonl",
        run_dir / "training" / "absent.jsonl",
        run_dir / "training" / "utility.jsonl",
    ]
    missing = [str(p) for p in needed_files if not p.is_file() or p.stat().st_size == 0]
    if missing:
        errors.append(f"Missing or empty dataset files: {missing}")
    else:
        print(f"Dataset  : OK ({run_dir} has all splits + utility.jsonl)")

    # 5. HF_TOKEN & Hub access
    token = get_hf_token()
    print(f"HF_TOKEN : {'SET' if token else 'NOT SET (fill HF_TOKEN in .env for gated Llama-3.2-3B-Instruct)'}")
    if not token:
        warnings.append("HF_TOKEN is not set in .env; gated meta-llama/Llama-3.2-3B-Instruct will fail to download")

    if not args.skip_hf_check and versions.get("huggingface_hub"):
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        for family, repo_id in get_backbone_ids().items():
            try:
                info = api.model_info(repo_id)
                print(f"HF Hub   : OK {family:5s} -> {repo_id} (sha={info.sha[:12]}...)")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Cannot access {repo_id} on Hugging Face ({type(exc).__name__}: {exc})")

    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  [WARN] {w}")
    if errors:
        print("\nErrors:")
        for e in errors:
            print(f"  [FAIL] {e}")
        sys.exit(1)

    print("\nPRE-FLIGHT PASSED: Ready to launch paper/code/run_cloud_gpu.sh inside tmux.")


if __name__ == "__main__":
    main()
