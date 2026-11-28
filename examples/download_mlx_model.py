"""Download the pinned public model to an explicit local directory."""

import argparse
import os
from pathlib import Path

from memory_router.mlx_policy import MODEL_REPO, MODEL_REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import snapshot_download

    args.directory.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MODEL_REPO,
        revision=MODEL_REVISION,
        local_dir=args.directory,
        token=False,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "LICENSE"],
    )
    (args.directory / ".memory-router-revision").write_text(MODEL_REVISION + "\n", encoding="utf-8")
    print(args.directory)


if __name__ == "__main__":
    main()
