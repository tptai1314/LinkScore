"""Unified .env loader and configuration helpers for LinkScore training, inference, and auditing."""
import os
from pathlib import Path

PLACEHOLDER_VALUES = frozenset({
    "",
    "your_hf_token_here",
    "your_openai_api_key_here",
    "your_openrouter_api_key_here",
})


def _parse_env_fallback(env_path):
    """Minimal dependency-free .env parser used if python-dotenv is not installed."""
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def find_env_file():
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_project_env():
    """Load repository .env and normalize Hugging Face & cache environment variables."""
    env_path = find_env_file()
    if env_path is not None:
        try:
            from dotenv import load_dotenv

            load_dotenv(env_path, override=False)
        except ImportError:
            _parse_env_fallback(env_path)

    # Normalize HF token across all ecosystem env names (transformers, huggingface_hub, vLLM)
    token = get_hf_token()
    if token:
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
        os.environ["HUGGINGFACE_HUB_TOKEN"] = token
    else:
        for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
            if os.environ.get(var, "").strip() in PLACEHOLDER_VALUES:
                os.environ.pop(var, None)

    # Remove blank HF_HOME so libraries fall back to standard cache dir
    if not os.environ.get("HF_HOME", "").strip():
        os.environ.pop("HF_HOME", None)

    return env_path


def get_hf_token():
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(var, "").strip()
        if val and val not in PLACEHOLDER_VALUES:
            return val
    return None


def get_env_str(key, default=""):
    val = os.environ.get(key, "").strip()
    if not val or val in PLACEHOLDER_VALUES:
        return default
    return val


def get_env_float(key, default):
    val = os.environ.get(key, "").strip()
    if not val:
        return float(default)
    return float(val)


def get_env_int(key, default):
    val = os.environ.get(key, "").strip()
    if not val:
        return int(default)
    return int(val)


def get_backbone_ids():
    return {
        "llama": get_env_str("LLAMA_MODEL_ID", "meta-llama/Llama-3.2-3B-Instruct"),
        "qwen": get_env_str("QWEN_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct"),
    }
