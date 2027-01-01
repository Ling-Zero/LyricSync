"""利用 JamendoLyrics 人工逐词标注（annotations/words + lyrics/*.words.txt）切片生成真实带伴奏逐词/音素训练集。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import librosa
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.infer_streaming import tokenize_lyrics_with_spans


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 JamendoLyrics 人工逐词带伴奏切片训练集")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "manifests" / "jam_alt_train.jsonl")
    parser.add_argument("--words-dir", type=Path, default=PROJECT_ROOT / "data" / "downloads" / "jamendolyrics_words")
    parser.add_argument("--out-wav-dir", type=Path, default=PROJECT_ROOT / "data" / "segments" / "jam_words_train")
    parser.add_argument("--out-manifest", type=Path, default=PROJECT_ROOT / "data" / "manifests" / "jam_words_train.jsonl")
    parser.add_argument("--vocab", type=Path, default=PROJECT_ROOT / "data" / "manifests" / "vocab.json")
    parser.add_argument("--sr", type=int, default=16000)
    args = parser.parse_args()

    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))
    wdir = args.words_dir / "annotations" / "words"
    ldir = args.words_dir / "lyrics"
    args.out_wav_dir.mkdir(parents=True, exist_ok=True)
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)

    songs = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    records: list[dict] = []
    matched_songs = 0

    for song_idx, s in enumerate(songs):
        audio_path = Path(s["audio_path"])
        if not audio_path.is_absolute():
            audio_path = PROJECT_ROOT / audio_path
        stem = audio_path.stem
        csv_p = wdir / f"{stem}.csv"
        wtxt_p = ldir / f"{stem}.words.txt"
        if not audio_path.exists() or not csv_p.exists() or not wtxt_p.exists():
            continue

        with open(csv_p, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        words = [ln.strip() for ln in wtxt_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) != len(words):
            continue

        wav_full, _ = librosa.load(str(audio_path), sr=args.sr, mono=True)
        matched_songs += 1

        # 按 line_end 切分为行片段（若某行过长 >16s 则拆段）
        lines: list[list[dict]] = []
        cur: list[dict] = []
        for w, r in zip(words, rows):
            ws, we = float(r["word_start"]), float(r["word_end"])
            if we <= ws:
                we = ws + 0.05
            cur.append({"word": w, "start": ws, "end": we})
            le = (r.get("line_end") or "").strip().lower()
            if le not in ("", "nan", "none") or (cur and we - cur[0]["start"] > 12.0):
                lines.append(cur)
                cur = []
        if cur:
            lines.append(cur)

        for seg_idx, seg_words in enumerate(lines):
            seg_s = max(0.0, seg_words[0]["start"] - 0.15)
            seg_e = min(len(wav_full) / args.sr, seg_words[-1]["end"] + 0.15)
            dur = seg_e - seg_s
            if dur < 1.0 or dur > 18.0:
                continue

            seg_text = " ".join(w["word"] for w in seg_words)
            lines_meta, flat_ids = tokenize_lyrics_with_spans(seg_text, vocab)
            if not lines_meta or len(lines_meta[0]["words"]) != len(seg_words):
                continue

            # 为每个词线性插值音素起止时间
            phns: list[str] = []
            token_ids: list[int] = []
            phn_starts: list[float] = []
            phn_ends: list[float] = []
            rev_vocab = {v: k for k, v in vocab.items()}

            for wm, gw in zip(lines_meta[0]["words"], seg_words):
                ps = max(0.0, gw["start"] - seg_s)
                pe = max(ps + 0.02, gw["end"] - seg_s)
                t_slice = flat_ids[wm["ph_start"] : wm["ph_end"]]
                n_p = max(1, len(t_slice))
                step = (pe - ps) / n_p
                for k_idx, tid in enumerate(t_slice):
                    token_ids.append(int(tid))
                    phns.append(rev_vocab.get(int(tid), "<unk>"))
                    phn_starts.append(round(ps + k_idx * step, 4))
                    phn_ends.append(round(ps + (k_idx + 1) * step, 4))

            if len(token_ids) < 2:
                continue

            s_samp = int(round(seg_s * args.sr))
            e_samp = int(round(seg_e * args.sr))
            seg_wav = wav_full[s_samp:e_samp]
            out_wav = args.out_wav_dir / f"jamw_{song_idx:03d}_{seg_idx:03d}.wav"
            if not out_wav.exists():
                sf.write(str(out_wav), seg_wav, args.sr)

            try:
                rel_wav = str(out_wav.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
            except ValueError:
                rel_wav = str(out_wav).replace("\\", "/")

            records.append({
                "id": f"{stem}_{seg_idx:03d}",
                "dataset": "jam-words",
                "language": s.get("language", "en"),
                "is_clean_vocal": False,
                "audio_path": rel_wav,
                "duration_sec": round(len(seg_wav) / args.sr, 3),
                "phonemes": phns,
                "token_ids": token_ids,
                "phn_start_time": phn_starts,
                "phn_end_time": phn_ends,
            })

    with args.out_manifest.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"生成完成: {matched_songs}/{len(songs)} 首歌曲, {len(records)} 条人工逐词带伴奏片段 -> {args.out_manifest}")


if __name__ == "__main__":
    main()
