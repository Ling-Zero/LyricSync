"""流式拉取并整理开源中文精确音素对齐歌唱数据集（espnet/ace-opencpop-segments）。"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import soundfile as sf
from datasets import Audio, load_dataset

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
    ds = ds.cast_column("audio", Audio(decode=False))
    records: list[dict] = []
    total_sec = 0.0

    for idx, row in enumerate(ds):
        if len(records) >= max_count:
            break
        raw_phns = row["phn"]
        raw_starts = row["phn_start_time"]
        raw_ends = row["phn_end_time"]

        phns: list[str] = []
        phn_starts: list[float] = []
        phn_ends: list[float] = []
        for p, ps, pe in zip(raw_phns, raw_starts, raw_ends):
            if p not in ("SP", "AP", "sil", ""):
                phns.append(p)
                phn_starts.append(round(float(ps), 4))
                phn_ends.append(round(float(pe), 4))
        if len(phns) < 3:
            continue
        try:
            audio_obj = row["audio"]
            if "bytes" in audio_obj and audio_obj["bytes"] is not None:
                wav_arr, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
            elif "path" in audio_obj and audio_obj["path"]:
                wav_arr, sr = sf.read(audio_obj["path"], dtype="float32")
            else:
                wav_arr = audio_obj["array"]
                sr = int(audio_obj["sampling_rate"])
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
        try:
            rel_wav = str(wav_path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
        except ValueError:
            rel_wav = str(wav_path).replace("\\", "/")
        records.append({
            "id": row["segment_id"],
            "dataset": "ace-opencpop",
            "language": "zh",
            "is_clean_vocal": True,
            "audio_path": rel_wav,
            "duration_sec": round(dur, 3),
            "phonemes": phns,
            "token_ids": token_ids,
            "phn_start_time": phn_starts,
            "phn_end_time": phn_ends,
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
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data")
    args = parser.parse_args()

    vocab = save_vocab(PROJECT_ROOT / "data" / "manifests" / "vocab.json")
    pull_split(
        "train",
        args.train_count,
        args.out_dir / "ace_opencpop" / "train_wavs",
        args.out_dir / "manifests" / "ace_opencpop_train.jsonl",
        vocab,
    )
    pull_split(
        "test",
        args.test_count,
        args.out_dir / "ace_opencpop" / "test_wavs",
        args.out_dir / "manifests" / "dev_zh_unseen.jsonl",
        vocab,
    )


if __name__ == "__main__":
    main()
