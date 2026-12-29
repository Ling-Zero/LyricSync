# LyricSync 集成与使用文档（接入指南）

本文档说明如何将当前已训练并验证通过的 **LyricSync** 纯 CPU 流式逐字歌词对齐模型接入外部软件工程。

---

## 一、 当前模型基线指标（第 3 轮 Epoch 15）

- **权重文件**：`checkpoints/student_streaming_int8.onnx`（`5.51 MB` INT8 量化 ONNX；FP32 版 `student_streaming.onnx` 为 `20.91 MB`）
- **结构规格**：6 层 Causal Conformer，`hidden_dim=256`，`num_heads=4`，`kernel_size=15`，`max_cache_len=150`（3.0s 滑动窗口），`vocab_size=101`
- **纯 CPU 实测表现**（16 首未见过歌曲 / 2,876 词，`dev_unseen.jsonl`）：
  - 起音平均绝对误差（Start MAE）：`93.6 ms`（中位数 `20.0 ms`）
  - 尾音平均绝对误差（End MAE）：`144.2 ms`（中位数 `60.0 ms`）
  - `200ms` 误差内准确率：`88.94%`（`500ms` 内：`95.79%`）
  - 系统均值偏移（Pred - GT）：`+11.6 ms`（推荐推理时固定补偿 `--offset-ms -12`）
  - 纯 CPU 实时率（RTF）：`0.0185`（约 54 倍实时速度）

---

## 二、 最小部署文件清单

外部软件仅部署推理端时，**不需要** `torch` 训练数据集、`demucs` 或 `transformers`，只需携带以下文件（总计约 `6 MB`）：

- `checkpoints/student_streaming_int8.onnx`（核心流式声学模型）
- `data/manifests/vocab.json`（101 Token 音素词表）
- `configs/default.yaml`（音频与模型配置）
- 推理源码（若通过 Python 集成）：
  - `src/text/normalizer.py`
  - `src/text/phoneme.py`
  - `src/audio/features.py`
  - `src/aligner/online_ctc.py`
  - `scripts/infer_streaming.py`

**纯 CPU 推理依赖**：
`onnxruntime`、`numpy`、`scipy`、`soundfile`、`librosa`、`pypinyin`、`g2p-en`、`cn2an`、`opencc-python-reimplemented`、`pyyaml`（若直接调用 `StreamingMelFrontend` 提取梅尔频谱，另需 CPU 版 `torch` 与 `torchaudio`）。

---

## 三、 接入方式 1：命令行子进程调用（生成增强型 `.lrc`）

适合桌面端/服务端通过子进程调用直接生成逐字 `.lrc` 文件：

```bash
python scripts/infer_streaming.py "歌曲路径.mp3" "纯文本歌词.txt" \
  --model checkpoints/student_streaming_int8.onnx \
  --config configs/default.yaml \
  --offset-ms -12 \
  --threads 2 \
  --out-lrc "输出逐字歌词.lrc"
```

- `--offset-ms -12`：补偿模型固有的 `+11.6 ms` 均值延迟。
- `--threads 2`：限制 ONNX Runtime 线程数，双核 CPU 即可稳跑实时流且占用极低。

---

## 四、 接入方式 2：Python 进程内集成

### 1. 歌词规范化与音素跨度映射

```python
import json
from pathlib import Path
import yaml
from scripts.infer_streaming import tokenize_lyrics_with_spans

cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
vocab = json.loads(Path("data/manifests/vocab.json").read_text(encoding="utf-8"))

raw_lyrics = "你发如雪 凄美了离别\nEvery morning you greet me"
lines_meta, flat_ids = tokenize_lyrics_with_spans(raw_lyrics, vocab)
# lines_meta[i]["words"] 中每项格式:
# {"word": "发", "ph_start": 2, "ph_end": 4} -> 对应 flat_ids[2:4]
```

### 2. 整首快速对齐（返回每个音素起止时间）

```python
from pathlib import Path
from scripts.infer_streaming import stream_align_audio

ph_times, audio_dur, cpu_sec = stream_align_audio(
    audio_path=Path("song.mp3"),
    token_ids=flat_ids,
    onnx_path=Path("checkpoints/student_streaming_int8.onnx"),
    cfg=cfg,
    offset_ms=-12.0,
    intra_threads=2,
)

for line in lines_meta:
    for w in line["words"]:
        word_start = ph_times[w["ph_start"]][0]
        word_end = ph_times[w["ph_end"] - 1][1]
        print(w["word"], word_start, word_end)
```

### 3. 边播边对齐（真·流式 Chunk 增量回调）

在播放器音频流回调中，每攒够 `240 ms`（`24` 帧 Mel，对应 `3840` 个 16kHz 采样点）送入一次：

```python
import numpy as np
import onnxruntime as ort
from src.aligner.online_ctc import OnlineCTCAligner

sess_opts = ort.SessionOptions()
sess_opts.intra_op_num_threads = 2
sess = ort.InferenceSession(
    "checkpoints/student_streaming_int8.onnx",
    sess_opts,
    providers=["CPUExecutionProvider"],
)

# 初始流式状态（6 层, 256 维, 4 头, head_dim=64, kernel_size=15）
conv_c = np.zeros((6, 1, 256, 14), dtype=np.float32)
k_c = np.zeros((6, 1, 4, 1, 64), dtype=np.float32)
v_c = np.zeros((6, 1, 4, 1, 64), dtype=np.float32)

aligner = OnlineCTCAligner(
    token_ids=flat_ids,
    blank_id=0,
    frame_sec=0.02,
    lookahead_frames=20,
)

# 每次送入 mel_chunk: shape (1, 24, 80), dtype float32
for mel_chunk in mel_stream_chunks:
    logits, conv_c, k_c, v_c = sess.run(
        None,
        {
            "log_mel_chunk": mel_chunk,
            "conv_caches": conv_c,
            "k_caches": k_c,
            "v_caches": v_c,
        },
    )
    lp = logits[0] - np.max(logits[0], axis=-1, keepdims=True)
    log_probs = lp - np.log(np.sum(np.exp(lp), axis=-1, keepdims=True))

    # 实时提交已稳定跨越 lookahead_frames 的音素时间戳
    newly_committed = aligner.step(log_probs, emit_incremental=True)
    for tok in newly_committed:
        start_sec = max(0.0, tok.start_sec - 0.012)
        end_sec = max(start_sec + 0.02, tok.end_sec - 0.012)
        # 触发前端高亮回调...

# 音频结束时提交剩余音素
remaining = aligner.finalize()
```

---

## 五、 接入方式 3：跨语言（C++ / C# / Rust / Node.js）直接接入 ONNX

若主工程不是 Python，可直接使用对应语言的 ONNX Runtime 加载 `student_streaming_int8.onnx`：

1. **声学前端规格**（见 `src/audio/features.py`）：
   - 重采样为 **16kHz 单声道** `float32`；
   - 提取 **80 维 Log-Mel**：`n_fft=512`，窗长 `400`（`25 ms`），帧移 `160`（`10 ms`），`f_min=50.0`，`f_max=8000.0`，`power=2.0`；
   - 取 `log(max(mel, 1e-6))`，并做均值方差归一化 `(x - mean) / (std + 1e-6)`。
2. **ONNX 输入张量（全部 `float32`）**：
   - `log_mel_chunk`：`(1, T_chunk, 80)`（建议 `T_chunk = 24` 即 `240 ms`，至少 `>= 2`）
   - `conv_caches`：`(6, 1, 256, 14)`（初始全 `0`）
   - `k_caches`：`(6, 1, 4, T_cache, 64)`（初始 `T_cache = 1` 全 `0`）
   - `v_caches`：`(6, 1, 4, T_cache, 64)`（初始 `T_cache = 1` 全 `0`）
3. **ONNX 输出张量**：
   - `logits`：`(1, T_sub, 101)`（`20 ms / 帧`，对最后一维做 `log_softmax` 后送入 CTC 强制对齐状态机；`0` 为 `<blank>`，其余索引见 `data/manifests/vocab.json`）
   - `new_conv_caches`、`new_k_caches`、`new_v_caches`：直接回传给下一 Chunk 作为输入缓存（模型内部已自动将 `k/v` 截断为最近 `150` 帧 = `3.0 秒`，推理内存恒定不增长）。
4. **音素映射与偏移补偿**：
   - 中文按字转为拼音声母+韵母，英文转为 ARPAbet（去掉重音数字），查 `vocab.json` 得到 `token_ids`；
   - 参照 `src/aligner/online_ctc.py` 实现前向 CTC Viterbi + 回溯状态机，并对最终时间戳统一加 `-0.012` 秒偏移补偿。
