"""将已下载的 jamendolyrics/jam-alt 数据集整理为项目标准 manifest（data/manifests/jam_alt.jsonl）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.text.normalizer import normalize_lyrics
from src.text.phoneme import save_vocab, text_to_phonemes, _get_g2p


def main() -> None:
    jam_dir = PROJECT_ROOT / "data" / "downloads" / "jam-alt"
    meta_path = jam_dir / "metadata.jsonl"
    out_dir = PROJECT_ROOT / "data" / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = save_vocab(out_dir / "vocab.json")
    g2p = _get_g2p()

    records: list[dict] = []
    lang_counts: dict[str, int] = {}
    total_sec = 0.0

    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            audio_rel = item["file_name"]
            audio_path = jam_dir / audio_rel
            if not audio_path.exists():
                # 回退到 audio/<basename>
                audio_path = jam_dir / "audio" / Path(audio_rel).name
            if not audio_path.exists():
                print(f"[跳过] 找不到音频: {audio_rel}")
                continue

            duration = float(librosa.get_duration(path=str(audio_path)))
            lang = item.get("language", "unknown")
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
            total_sec += duration

            norm_lines: list[dict] = []
            full_phonemes: list[str] = []
            for seg in item.get("lines", []):
                seg_text = normalize_lyrics(seg.get("text", "")).replace("\n", " ").strip()
                if not seg_text:
                    continue
                phs = text_to_phonemes(seg_text, g2p_model=g2p)
                full_phonemes.extend(phs)
                norm_lines.append({
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg_text,
                    "phonemes": phs,
                    "token_ids": [vocab.get(p, vocab["<unk>"]) for p in phs],
                })

            records.append({
                "id": item["name"],
                "dataset": "jam-alt",
                "language": lang,
                "genre": item.get("genre", ""),
                "audio_path": str(audio_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "duration_sec": round(duration, 3),
                "normalized_text": " ".join(l["text"] for l in norm_lines),
                "phonemes": full_phonemes,
                "token_ids": [vocab.get(p, vocab["<unk>"]) for p in full_phonemes],
                "lines": norm_lines,
            })

    out_path = out_dir / "jam_alt.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"整理完成: {len(records)} 首歌曲, 总时长 {total_sec / 3600:.2f} 小时 ({total_sec / 60:.1f} 分钟)")
    print(f"语言分布: {lang_counts}")
    print(f"输出清单: {out_path}")


if __name__ == "__main__":
    main()
