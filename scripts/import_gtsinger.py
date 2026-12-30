"""按需拉取并整理开源现代多语种歌唱数据集 GTSinger（2024-2025，含人工音素起止时间标注）。"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import sys
from pathlib import Path

import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.text.phoneme import save_vocab

_SKIP_PHNS = {"<SP>", "<AP>", "SP", "AP", "sil", "pau", "br", ""}


def _parse_list_field(val) -> list:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        return ast.literal_eval(val)
    return []


def _norm_phoneme(phn: str, lang: str) -> str:
    p = phn.strip()
    if lang == "en":
        return re.sub(r"\d+$", "", p).upper()
    return p.lower()


def _process_pair(
    repo_id: str,
    jp: str,
    lang_code: str,
    out_dir: Path,
    vocab: dict[str, int],
) -> tuple[dict | None, float]:
    wp = jp[:-5] + ".wav"
    try:
        cand_json = out_dir / jp
        cand_wav = out_dir / wp
        local_json = cand_json if cand_json.exists() else Path(
            hf_hub_download(repo_id, filename=jp, repo_type="dataset", local_dir=str(out_dir))
        )
        local_wav = cand_wav if cand_wav.exists() else Path(
            hf_hub_download(repo_id, filename=wp, repo_type="dataset", local_dir=str(out_dir))
        )
        items = json.loads(local_json.read_text(encoding="utf-8"))
        dur = float(sf.info(str(local_wav)).duration)
    except Exception:
        return None, 0.0

    if dur < 1.0 or dur > 18.0:
        return None, 0.0

    phns: list[str] = []
    phn_starts: list[float] = []
    phn_ends: list[float] = []
    for word_obj in items:
        raw_phns = _parse_list_field(word_obj.get("ph", []))
        raw_starts = _parse_list_field(word_obj.get("ph_start", []))
        raw_ends = _parse_list_field(word_obj.get("ph_end", []))
        for p, ps, pe in zip(raw_phns, raw_starts, raw_ends):
            p_str = str(p).strip()
            if p_str in _SKIP_PHNS:
                continue
            norm_p = _norm_phoneme(p_str, lang_code)
            if norm_p in vocab:
                phns.append(norm_p)
                phn_starts.append(round(float(ps), 4))
                phn_ends.append(round(float(pe), 4))

    if len(phns) < 3:
        return None, 0.0

    token_ids = [vocab[p] for p in phns]
    try:
        rel_wav = str(local_wav.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        rel_wav = str(local_wav).replace("\\", "/")

    return {
        "id": f"gtsinger_{lang_code}_{wp[:-4]}",
        "dataset": "gtsinger",
        "language": lang_code,
        "is_clean_vocal": True,
        "audio_path": rel_wav,
        "duration_sec": round(dur, 3),
        "phonemes": phns,
        "token_ids": token_ids,
        "phn_start_time": phn_starts,
        "phn_end_time": phn_ends,
    }, dur


def pull_language(
    api: HfApi,
    repo_id: str,
    lang_dir: str,
    lang_code: str,
    max_segments: int,
    out_dir: Path,
    vocab: dict[str, int],
    workers: int = 8,
) -> list[dict]:
    if max_segments <= 0:
        return []

    print(f"正在检索 {repo_id}/{lang_dir} 文件列表...")
    tree = api.list_repo_tree(repo_id, repo_type="dataset", path_in_repo=lang_dir, recursive=True)
    all_paths = {item.path for item in tree if getattr(item, "size", None) is not None}
    json_paths = sorted(p for p in all_paths if p.endswith(".json") and (p[:-5] + ".wav") in all_paths)
    # 取略大于目标数的候选，过滤无效短片段后截断
    candidates = json_paths[: min(len(json_paths), int(max_segments * 1.25) + 50)]

    records: list[dict] = []
    total_sec = 0.0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_process_pair, repo_id, jp, lang_code, out_dir, vocab) for jp in candidates]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"GTSinger [{lang_code}]"):
            rec, dur = fut.result()
            if rec is not None and len(records) < max_segments:
                records.append(rec)
                total_sec += dur

    print(f"GTSinger [{lang_code}] 整理完成: {len(records)} 条片段, 总时长 {total_sec / 3600:.2f} 小时")
    return records


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    parser = argparse.ArgumentParser(description="按需拉取 GTSinger/GTSinger 中英现代歌唱数据集")
    parser.add_argument("--zh-count", type=int, default=2000, help="拉取中文片段上限")
    parser.add_argument("--en-count", type=int, default=2000, help="拉取英文片段上限")
    parser.add_argument("--workers", type=int, default=8, help="并发下载线程数")
    parser.add_argument("--endpoint", type=str, default="https://huggingface.co")
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "downloads" / "gtsinger",
        help="GTSinger 音频与标注下载目录",
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "manifests" / "gtsinger_train.jsonl",
    )
    args = parser.parse_args()

    os.environ["HF_ENDPOINT"] = args.endpoint
    vocab = save_vocab(PROJECT_ROOT / "data" / "manifests" / "vocab.json")
    out_dir = args.download_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi(endpoint=args.endpoint)
    all_records: list[dict] = []
    all_records.extend(pull_language(api, "GTSinger/GTSinger", "Chinese", "zh", args.zh_count, out_dir, vocab, workers=args.workers))
    all_records.extend(pull_language(api, "GTSinger/GTSinger", "English", "en", args.en_count, out_dir, vocab, workers=args.workers))

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.out_manifest.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"GTSinger 总计写入 {len(all_records)} 条片段 -> {args.out_manifest}")


if __name__ == "__main__":
    main()
