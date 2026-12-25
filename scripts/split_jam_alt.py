"""将 jam_alt.jsonl 中已选入 data/dev_clean/ 的 16 首验证曲目严格剔除，
分别生成无泄露的 jam_alt_train.jsonl 与 jam_alt_dev.jsonl。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    dev_dir = PROJECT_ROOT / "data" / "dev_clean"
    manifest_dir = PROJECT_ROOT / "data" / "manifests"
    src_manifest = manifest_dir / "jam_alt.jsonl"
    train_out = manifest_dir / "jam_alt_train.jsonl"
    dev_out = manifest_dir / "jam_alt_dev.jsonl"

    dev_ids: set[str] = set()
    for p in dev_dir.glob("*.mp3"):
        # 去掉前缀如 01_
        clean_id = re.sub(r"^\d+_", "", p.stem)
        dev_ids.add(clean_id)

    train_rows: list[str] = []
    dev_rows: list[str] = []
    with src_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row["id"] in dev_ids:
                dev_rows.append(line)
            else:
                train_rows.append(line)

    train_out.write_text("\n".join(train_rows) + "\n", encoding="utf-8")
    dev_out.write_text("\n".join(dev_rows) + "\n", encoding="utf-8")

    print(f"已严格分离: 训练集 {len(train_rows)} 首 -> {train_out.name}")
    print(f"            验证集 {len(dev_rows)} 首 -> {dev_out.name}")


if __name__ == "__main__":
    main()
