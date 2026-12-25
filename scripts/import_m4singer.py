"""将下载的 M4Singer 数据集整理为项目标准 manifest（data/manifests/m4singer.jsonl）。"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.text.normalizer import normalize_lyrics
from src.text.phoneme import save_vocab, text_to_phonemes


def extract_archives_if_needed(m4_dir: Path) -> None:
    """若下载目录包含 zip 压缩包则自动解压到同级目录。"""
    for zpath in sorted(m4_dir.rglob("*.zip")):
        marker = zpath.with_suffix(".extracted")
        if marker.exists():
            continue
        print(f"正在解压: {zpath.name} ...")
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(m4_dir)
        marker.write_text("ok", encoding="utf-8")


def parse_meta_json(meta_path: Path) -> dict[str, str]:
    """解析 M4Singer 的 meta.json，返回 item_name -> 歌词文本映射。"""
    text_map: dict[str, str] = {}
    if not meta_path.exists():
        return text_map
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        for item in data:
            name = item.get("item_name") or item.get("name")
            txt = item.get("txt") or item.get("text") or ""
            if name and txt:
                text_map[str(name)] = str(txt)
    return text_map


def main() -> None:
    parser = argparse.ArgumentParser(description="整理 M4Singer 数据集为标准 manifest")
    parser.add_argument("--m4-dir", type=Path, default=PROJECT_ROOT / "data" / "downloads" / "m4singer")
    parser.add_argument("--out-path", type=Path, default=PROJECT_ROOT / "data" / "manifests" / "m4singer.jsonl")
    args = parser.parse_args()

    if not args.m4_dir.exists():
        raise FileNotFoundError(f"未找到 M4Singer 目录: {args.m4_dir}，请先运行 download_open_datasets.py --dataset m4singer")

    extract_archives_if_needed(args.m4_dir)
    vocab = save_vocab(PROJECT_ROOT / "data" / "manifests" / "vocab.json")

    # 收集所有 meta.json 里的歌词
    meta_texts: dict[str, str] = {}
    for mp in args.m4_dir.rglob("meta.json"):
        meta_texts.update(parse_meta_json(mp))

    records: list[dict] = []
    total_sec = 0.0

    for wav_path in sorted(args.m4_dir.rglob("*.wav")):
        stem = wav_path.stem
        rel_key = f"{wav_path.parent.name}#{stem}"
        raw_text = meta_texts.get(rel_key) or meta_texts.get(stem)

        # 回退：检查同名 .txt 或 .lab
        if not raw_text:
            for ext in (".txt", ".lab"):
                cand = wav_path.with_suffix(ext)
                if cand.exists():
                    raw_text = cand.read_text(encoding="utf-8", errors="ignore")
                    break
        if not raw_text:
            continue

        try:
            info = sf.info(str(wav_path))
            duration = float(info.duration)
        except Exception:
            continue
        if duration < 0.8 or duration > 30.0:
            continue

        norm_text = normalize_lyrics(raw_text).replace("\n", " ").strip()
        if not norm_text:
            continue
        phonemes = text_to_phonemes(norm_text)
        if len(phonemes) < 2:
            continue

        total_sec += duration
        records.append({
            "id": rel_key,
            "dataset": "m4singer",
            "language": "zh",
            "is_clean_vocal": True,
            "audio_path": str(wav_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "duration_sec": round(duration, 3),
            "normalized_text": norm_text,
            "phonemes": phonemes,
            "token_ids": [vocab.get(p, vocab["<unk>"]) for p in phonemes],
        })

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    with args.out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"M4Singer 整理完成: {len(records)} 条片段, 总时长 {total_sec / 3600:.2f} 小时 -> {args.out_path}")


if __name__ == "__main__":
    main()
