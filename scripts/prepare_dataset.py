"""数据集整理脚本：扫描原始音频与歌词，校验格式并生成训练/验证清单与音素词表。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf

# 允许直接作为脚本运行
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.text.normalizer import normalize_lyrics
from src.text.phoneme import build_vocab, save_vocab, text_to_phonemes

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
LYRIC_EXTS = (".lrc", ".txt")


def find_lyric_file(audio_path: Path) -> Path | None:
    for ext in LYRIC_EXTS:
        candidate = audio_path.with_suffix(ext)
        if candidate.exists():
            return candidate
    return None


def get_audio_duration(audio_path: Path) -> float | None:
    try:
        info = sf.info(str(audio_path))
        return float(info.duration)
    except Exception:
        return None


def scan_directory(raw_dir: Path, vocab: dict[str, int]) -> list[dict]:
    records: list[dict] = []
    if not raw_dir.exists():
        return records

    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTS:
            continue
        lyric_path = find_lyric_file(path)
        if lyric_path is None:
            print(f"[跳过] 缺少同名歌词文件: {path.name}")
            continue

        duration = get_audio_duration(path)
        if duration is None or duration <= 0.5:
            print(f"[跳过] 音频无法读取或时长过短: {path.name}")
            continue

        raw_text = lyric_path.read_text(encoding="utf-8", errors="ignore")
        norm_text = normalize_lyrics(raw_text)
        if not norm_text:
            print(f"[跳过] 规范化后歌词为空: {lyric_path.name}")
            continue

        phonemes = text_to_phonemes(norm_text)
        token_ids = [vocab.get(p, vocab["<unk>"]) for p in phonemes]

        records.append({
            "id": path.stem,
            "audio_path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "lyric_path": str(lyric_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "duration_sec": round(duration, 3),
            "normalized_text": norm_text.replace("\n", " "),
            "phonemes": phonemes,
            "token_ids": token_ids,
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="整理音频与歌词数据集并生成 manifest")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--dev-dir", type=Path, default=PROJECT_ROOT / "data" / "dev_clean")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "manifests")
    args = parser.parse_args()

    for sub in ("raw", "vocals", "dev_clean", "manifests"):
        (PROJECT_ROOT / "data" / sub).mkdir(parents=True, exist_ok=True)

    vocab_path = args.out_dir / "vocab.json"
    vocab = save_vocab(vocab_path)
    print(f"已生成音素词表: {vocab_path} (共 {len(vocab)} 个 Token)")

    train_records = scan_directory(args.raw_dir, vocab)
    dev_records = scan_directory(args.dev_dir, vocab)

    train_manifest = args.out_dir / "train_raw.jsonl"
    dev_manifest = args.out_dir / "dev_clean.jsonl"

    with train_manifest.open("w", encoding="utf-8") as f:
        for item in train_records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with dev_manifest.open("w", encoding="utf-8") as f:
        for item in dev_records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    total_train_hrs = sum(r["duration_sec"] for r in train_records) / 3600.0
    total_dev_hrs = sum(r["duration_sec"] for r in dev_records) / 3600.0
    print(f"训练集整理完成: {len(train_records)} 首 ({total_train_hrs:.2f} 小时) -> {train_manifest}")
    print(f"验证集整理完成: {len(dev_records)} 首 ({total_dev_hrs:.2f} 小时) -> {dev_manifest}")


if __name__ == "__main__":
    main()
