"""Query Hugging Face Hub for exact backbone commit SHAs and pin them across all training manifests."""
import argparse
import json
from pathlib import Path

from env_config import get_backbone_ids, get_hf_token, load_project_env


def main():
    load_project_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True, help="Directory containing {setting}_{seed}.json manifests.")
    parser.add_argument("--out", type=Path, default=None, help="Path to write model_revisions.json (default: <training-dir>/model_revisions.json).")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    api = HfApi(token=get_hf_token())
    revisions = {}
    for family, repo_id in get_backbone_ids().items():
        info = api.model_info(repo_id)
        revisions[family] = {
            "repo_id": repo_id,
            "sha": info.sha,
            "last_modified": str(getattr(info, "last_modified", "")),
        }
        print(f"Pinned {family:5s} ({repo_id}): {info.sha}")

    updated = 0
    for cfg_path in sorted(args.training_dir.glob("*.json")):
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "setting" not in data or "backbone" not in data:
            continue
        family = data["setting"].split("_")[0]
        if family in revisions:
            data["revision"] = revisions[family]["sha"]
            cfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            updated += 1

    out_path = args.out or (args.training_dir / "model_revisions.json")
    out_path.write_text(json.dumps(revisions, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {updated} run manifests and saved {out_path}")


if __name__ == "__main__":
    main()
