"""从 Hugging Face（或 hf-mirror）拉取开源歌唱与歌词对齐数据集到工作区 data/downloads/。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="下载开源歌唱歌词对齐数据集")
    parser.add_argument(
        "--dataset",
        choices=["jam-alt", "m4singer", "opencpop"],
        default="jam-alt",
        help="选择要下载的数据集",
    )
    parser.add_argument(
        "--endpoint",
        default="https://hf-mirror.com",
        help="Hugging Face 镜像或官方地址",
    )
    args = parser.parse_args()

    os.environ["HF_HOME"] = str(PROJECT_ROOT / ".cache" / "huggingface")
    os.environ["HF_ENDPOINT"] = args.endpoint
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    from huggingface_hub import snapshot_download

    repo_map = {
        "jam-alt": "jamendolyrics/jam-alt",
        "m4singer": "umoubuton/m4singer",
        "opencpop": "espnet/ace-opencpop-segments",
    }
    repo_id = repo_map[args.dataset]
    local_dir = PROJECT_ROOT / "data" / "downloads" / args.dataset
    local_dir.mkdir(parents=True, exist_ok=True)

    print(f"开始下载 {repo_id} -> {local_dir} (via {args.endpoint})")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_dir),
        max_workers=2,
    )
    print(f"下载完成: {local_dir}")


if __name__ == "__main__":
    main()
