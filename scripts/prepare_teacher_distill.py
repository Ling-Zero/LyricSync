"""离线教师清洗流水线：
1. （可选）调用 Demucs 从带伴奏原曲提取人声干声与伴奏轨
2. 使用 Wav2Vec2-base 教师模型在干声上微调并计算对齐置信度
3. 过滤最低置信度脏样本，导出教师帧级后验概率供学生模型蒸馏
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import Wav2Vec2Model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class Wav2Vec2Teacher(nn.Module):
    """基于 Wav2Vec2-base 的非流式高精教师模型（含音素 CTC 头）。"""

    def __init__(self, pretrained_name: str, vocab_size: int) -> None:
        super().__init__()
        self.encoder = Wav2Vec2Model.from_pretrained(pretrained_name)
        hidden = self.encoder.config.hidden_size
        self.ctc_head = nn.Linear(hidden, vocab_size)

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_values).last_hidden_state  # (B, T_w2v, D)
        return self.ctc_head(out)


def separate_with_demucs(audio_path: Path, out_root: Path) -> Path:
    """使用 Demucs htdemucs 提取双轨（vocals / no_vocals），返回 vocals.wav 路径。"""
    expected = out_root / "htdemucs" / audio_path.stem / "vocals.wav"
    if expected.exists():
        return expected
    out_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems=vocals",
        "-o", str(out_root),
        str(audio_path),
    ]
    subprocess.run(cmd, check=True)
    return expected


def load_segments(manifest_path: Path, max_items: int | None = None) -> list[dict]:
    items: list[dict] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "lines" in row and row["lines"]:
                for idx, seg in enumerate(row["lines"]):
                    dur = float(seg["end"]) - float(seg["start"])
                    if 1.0 <= dur <= 15.0 and len(seg.get("token_ids", [])) >= 2:
                        items.append({
                            "id": f"{row['id']}#L{idx}",
                            "audio_path": row["audio_path"],
                            "start": float(seg["start"]),
                            "end": float(seg["end"]),
                            "duration_sec": round(dur, 3),
                            "token_ids": seg["token_ids"],
                            "is_clean_vocal": row.get("is_clean_vocal", False),
                        })
            elif len(row.get("token_ids", [])) >= 2:
                items.append({
                    "id": row["id"],
                    "audio_path": row["audio_path"],
                    "start": 0.0,
                    "end": float(row["duration_sec"]),
                    "duration_sec": float(row["duration_sec"]),
                    "token_ids": row["token_ids"],
                    "is_clean_vocal": row.get("is_clean_vocal", False),
                    "phn_start_time": row.get("phn_start_time"),
                    "phn_end_time": row.get("phn_end_time"),
                })
            if max_items and len(items) >= max_items:
                break
    return items[:max_items] if max_items else items


def main() -> None:
    parser = argparse.ArgumentParser(description="离线教师清洗与蒸馏伪标签生成")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "manifests" / "jam_alt.jsonl")
    parser.add_argument("--out-manifest", type=Path, default=PROJECT_ROOT / "data" / "manifests" / "train_cleaned.jsonl")
    parser.add_argument("--teacher-dir", type=Path, default=PROJECT_ROOT / "data" / "teacher_posteriors")
    parser.add_argument("--pretrained", type=str, default="facebook/wav2vec2-base")
    parser.add_argument("--use-demucs", action="store_true", help="对非干声数据先运行 Demucs 分离")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--drop-ratio", type=float, default=0.2, help="剔除置信度最低样本比例")
    parser.add_argument("--max-items", type=int, default=None)
    args = parser.parse_args()

    vocab = json.loads((PROJECT_ROOT / "data" / "manifests" / "vocab.json").read_text(encoding="utf-8"))
    items = load_segments(args.manifest, max_items=args.max_items)
    if not items:
        raise RuntimeError(f"清单中没有可用片段: {args.manifest}")

    vocals_root = PROJECT_ROOT / "data" / "vocals"
    if args.use_demucs:
        seen_files: dict[str, str] = {}
        for item in tqdm(items, desc="Demucs 干声提取"):
            if item["is_clean_vocal"]:
                continue
            orig = item["audio_path"]
            if orig not in seen_files:
                vpath = separate_with_demucs(PROJECT_ROOT / orig, vocals_root)
                seen_files[orig] = str(vpath.relative_to(PROJECT_ROOT)).replace("\\", "/")
            item["vocal_path"] = seen_files[orig]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = Wav2Vec2Teacher(args.pretrained, vocab_size=len(vocab)).to(device)
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=5e-5)
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    sr = 16000
    teacher.train()
    for ep in range(args.epochs):
        ep_losses = []
        for item in tqdm(items, desc=f"微调教师 Epoch {ep + 1}/{args.epochs}"):
            ap = PROJECT_ROOT / item.get("vocal_path", item["audio_path"])
            wav, _ = librosa.load(
                str(ap), sr=sr, mono=True,
                offset=item["start"], duration=item["end"] - item["start"],
            )
            if len(wav) < sr // 2:
                continue
            wav = (wav - wav.mean()) / (wav.std() + 1e-6)
            wav_t = torch.from_numpy(wav).float().unsqueeze(0).to(device)
            logits = teacher(wav_t)
            log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)
            in_len = torch.tensor([log_probs.size(0)], dtype=torch.long, device=device)
            tgt = torch.tensor(item["token_ids"], dtype=torch.long, device=device)
            tgt_len = torch.tensor([len(item["token_ids"])], dtype=torch.long, device=device)
            if in_len.item() < tgt_len.item():
                continue
            loss = ctc_loss_fn(log_probs, tgt, in_len, tgt_len)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 5.0)
            optimizer.step()
            ep_losses.append(float(loss.item()))
        print(f"Teacher Epoch {ep + 1} avg loss: {np.mean(ep_losses):.4f}")

    # 置信度打分与后验导出
    args.teacher_dir.mkdir(parents=True, exist_ok=True)
    teacher.eval()
    scored_items = []
    with torch.no_grad():
        for item in tqdm(items, desc="生成教师后验与置信度"):
            ap = PROJECT_ROOT / item.get("vocal_path", item["audio_path"])
            wav, _ = librosa.load(
                str(ap), sr=sr, mono=True,
                offset=item["start"], duration=item["end"] - item["start"],
            )
            if len(wav) < sr // 2:
                continue
            wav = (wav - wav.mean()) / (wav.std() + 1e-6)
            wav_t = torch.from_numpy(wav).float().unsqueeze(0).to(device)
            logits = teacher(wav_t)  # (1, T_w2v, V)
            log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)
            in_len = torch.tensor([log_probs.size(0)], dtype=torch.long, device=device)
            tgt = torch.tensor(item["token_ids"], dtype=torch.long, device=device)
            tgt_len = torch.tensor([len(item["token_ids"])], dtype=torch.long, device=device)
            if in_len.item() < tgt_len.item():
                continue
            loss = ctc_loss_fn(log_probs, tgt, in_len, tgt_len)
            # 长度归一化负对数似然作为置信度（越小越干净，取负号越大越好）
            conf = -float(loss.item()) / max(len(item["token_ids"]), 1)

            safe_id = item["id"].replace("/", "_").replace("#", "_")
            post_path = (args.teacher_dir / f"{safe_id}.npy").resolve()
            np.save(post_path, logits.squeeze(0).half().cpu().numpy())

            item_copy = dict(item)
            item_copy["confidence"] = round(conf, 4)
            try:
                rel_post = post_path.relative_to(PROJECT_ROOT.resolve())
            except ValueError:
                rel_post = post_path
            item_copy["teacher_logits_path"] = str(rel_post).replace("\\", "/")
            scored_items.append(item_copy)

    scored_items.sort(key=lambda x: x["confidence"], reverse=True)
    keep_n = max(1, int(len(scored_items) * (1.0 - args.drop_ratio)))
    kept = scored_items[:keep_n]

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.out_manifest.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"清洗完成: 保留 {len(kept)}/{len(scored_items)} 条干净样本 -> {args.out_manifest}")


if __name__ == "__main__":
    main()
