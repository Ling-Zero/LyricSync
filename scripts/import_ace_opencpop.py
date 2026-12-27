"""流式拉取并整理开源中文精确音素对齐歌唱数据集（espnet/ace-opencpop-segments）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.text.phoneme import save_vocab


def pull_split(
    split_name: str,
    max_count: int,
    out_wav_dir: Path,
    out_manifest: Path,
    vocab: dict[str, int],
) -> None:
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("espnet/ace-opencpop-segments", split=split_name, streaming=True)
    records: list[dict] = []
    total_sec = 0.0

    for idx, row in enumerate(ds):
        if len(records) >= max_count:
            break
        phns = [p for p in row["phn"] if p not in ("SP", "AP", "sil", "")]
        if len(phns) < 3:
            continue
        try:
            wav_arr = row["audio"]["array"]
            sr = int(row["audio"]["sampling_rate"])
        except Exception:
            continue
        dur = len(wav_arr) / sr
        if dur < 1.0 or dur > 18.0:
            continue

        wav_path = out_wav_dir / f"ace_{split_name}_{idx:05d}.wav"
        if not wav_path.exists():
            sf.write(str(wav_path), wav_arr, sr)

        token_ids = [vocab.get(p, vocab["<unk>"]) for p in phns]
        total_sec += dur
        records.append({
            "id": row["segment_id"],
            "dataset": "ace-opencpop",
            "language": "zh",
            "is_clean_vocal": True,
            "audio_path": str(wav_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "duration_sec": round(dur, 3),
            "phonemes": phns,
            "token_ids": token_ids,
        })

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"ace-opencpop [{split_name}] 整理完成: {len(records)} 条片段, 总时长 {total_sec / 3600:.2f} 小时 -> {out_manifest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="流式拉取 espnet/ace-opencpop-segments 中文数据集")
    parser.add_argument("--train-count", type=int, default=2500)
    parser.add_argument("--test-count", type=int, default=150)
    args = parser.parse_args()

    vocab = save_vocab(PROJECT_ROOT / "data" / "manifests" / "vocab.json")
    pull_split(
        "train",
        args.train_count,
        PROJECT_ROOT / "data" / "ace_opencpop" / "train_wavs",
        PROJECT_ROOT / "data" / "manifests" / "ace_opencpop_train.jsonl",
        vocab,
    )
    pull_split(
        "test",
        args.test_count,
        PROJECT_ROOT / "data" / "ace_opencpop" / "test_wavs",
        PROJECT_ROOT / "data" / "manifests" / "dev_zh_unseen.jsonl",
        vocab,
    )


if __name__ == "__main__":
    main()
