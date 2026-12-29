"""LyricSync 桌面端实时流式测试软件：
自动捕获电脑系统播放音频（WASAPI Loopback）或麦克风音频，
加载流式 ONNX 模型实时逐字高亮歌词并生成增强型 .lrc 时间戳。
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import onnxruntime as ort
import soundcard as sc
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.infer_streaming import fmt_lrc, tokenize_lyrics_with_spans
from src.aligner.online_ctc import OnlineCTCAligner
from src.audio.features import StreamingMelFrontend


class OnlineMelNormalizer:
    """增量更新 Mel 均值与方差，避免实时流式场景等待整首歌。"""

    def __init__(self, n_mels: int = 80, momentum: float = 0.02) -> None:
        self.mean = np.zeros((1, 1, n_mels), dtype=np.float32)
        self.var = np.ones((1, 1, n_mels), dtype=np.float32)
        self.initialized = False
        self.momentum = momentum

    def normalize(self, raw_mel: np.ndarray) -> np.ndarray:
        # raw_mel: (1, T, 80)
        batch_mean = raw_mel.mean(axis=(0, 1), keepdims=True)
        batch_var = raw_mel.var(axis=(0, 1), keepdims=True) + 1e-5
        if not self.initialized:
            self.mean = batch_mean
            self.var = batch_var
            self.initialized = True
        else:
            m = self.momentum
            self.mean = (1.0 - m) * self.mean + m * batch_mean
            self.var = (1.0 - m) * self.var + m * batch_var
        return (raw_mel - self.mean) / (np.sqrt(self.var) + 1e-6)


class LyricSyncRealtimeApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("LyricSync 实时流式逐字对齐测试台")
        self.root.geometry("1120x720")
        self.root.configure(bg="#14161b")

        self.cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
        self.vocab = json.loads((PROJECT_ROOT / "data" / "manifests" / "vocab.json").read_text(encoding="utf-8"))

        self.ui_queue: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.devices_map: dict[str, object] = {}

        self.lines_meta: list[dict] = []
        self.word_tag_ranges: list[tuple[str, str]] = []
        self.word_times: dict[int, tuple[float, float]] = {}
        self.last_committed_word_idx = -1

        self._build_ui()
        self._refresh_devices()
        self.root.after(50, self._poll_ui_queue)

    def _build_ui(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#14161b")
        style.configure("TLabel", background="#14161b", foreground="#e5e7eb", font=("Microsoft YaHei UI", 10))
        style.configure("TButton", font=("Microsoft YaHei UI", 9))

        # 顶部控制栏
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill=tk.X)

        ttk.Label(top, text="ONNX 模型:").grid(row=0, column=0, sticky=tk.W, padx=(0, 6))
        default_model = PROJECT_ROOT / "checkpoints" / "student_streaming_int8.onnx"
        self.model_var = tk.StringVar(value=str(default_model))
        ttk.Entry(top, textvariable=self.model_var, width=48).grid(row=0, column=1, sticky=tk.W, padx=(0, 6))
        ttk.Button(top, text="选择模型...", command=self._browse_model).grid(row=0, column=2, padx=(0, 14))

        ttk.Label(top, text="音频源:").grid(row=0, column=3, sticky=tk.W, padx=(0, 6))
        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(top, textvariable=self.device_var, width=34, state="readonly")
        self.device_combo.grid(row=0, column=4, sticky=tk.W, padx=(0, 6))
        ttk.Button(top, text="刷新", command=self._refresh_devices).grid(row=0, column=5, padx=(0, 10))

        ttk.Label(top, text="偏移(ms):").grid(row=1, column=0, sticky=tk.W, pady=(8, 0))
        self.offset_var = tk.StringVar(value="-12")
        ttk.Entry(top, textvariable=self.offset_var, width=10).grid(row=1, column=1, sticky=tk.W, pady=(8, 0))

        self.status_var = tk.StringVar(value="就绪：选择模型与系统内录音频，粘贴纯文本歌词后点击「开始实时监听」")
        ttk.Label(top, textvariable=self.status_var, foreground="#38bdf8").grid(
            row=1, column=2, columnspan=4, sticky=tk.W, pady=(8, 0)
        )

        # 中间左右分栏
        mid = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        mid.pack(fill=tk.BOTH, expand=True)
        mid.columnconfigure(0, weight=1)
        mid.columnconfigure(1, weight=1)
        mid.rowconfigure(1, weight=1)

        # 左侧：歌词输入
        left_hdr = ttk.Frame(mid)
        left_hdr.grid(row=0, column=0, sticky=tk.EW, padx=(0, 8), pady=(0, 4))
        ttk.Label(left_hdr, text="1. 纯文本歌词（无时间戳）", font=("Microsoft YaHei UI", 10, "bold")).pack(side=tk.LEFT)
        ttk.Button(left_hdr, text="导入歌词文件", command=self._load_lyrics_file).pack(side=tk.RIGHT)

        self.lyrics_text = tk.Text(
            mid, bg="#1e222a", fg="#f3f4f6", insertbackground="#ffffff",
            font=("Microsoft YaHei UI", 11), wrap=tk.WORD, relief=tk.FLAT, padx=10, pady=10,
        )
        self.lyrics_text.grid(row=1, column=0, sticky=tk.NSEW, padx=(0, 8))
        self.lyrics_text.insert(
            "1.0",
            "你发如雪 凄美了离别\n我焚香感动了谁\n邀明月 让回忆皎洁\n爱在月光下完美",
        )

        # 右侧：实时逐字高亮 + LRC 输出
        right_hdr = ttk.Frame(mid)
        right_hdr.grid(row=0, column=1, sticky=tk.EW, padx=(8, 0), pady=(0, 4))
        ttk.Label(right_hdr, text="2. 实时逐字对齐与 .lrc 生成", font=("Microsoft YaHei UI", 10, "bold")).pack(side=tk.LEFT)
        ttk.Button(right_hdr, text="导出 .lrc", command=self._export_lrc).pack(side=tk.RIGHT)

        right_pane = ttk.Frame(mid)
        right_pane.grid(row=1, column=1, sticky=tk.NSEW, padx=(8, 0))
        right_pane.rowconfigure(0, weight=1)
        right_pane.rowconfigure(1, weight=1)
        right_pane.columnconfigure(0, weight=1)

        self.live_display = tk.Text(
            right_pane, bg="#181b22", fg="#9ca3af", font=("Microsoft YaHei UI", 13),
            wrap=tk.WORD, relief=tk.FLAT, padx=12, pady=12, state=tk.DISABLED,
        )
        self.live_display.grid(row=0, column=0, sticky=tk.NSEW, pady=(0, 6))
        self.live_display.tag_configure("done", foreground="#34d399")
        self.live_display.tag_configure("active", foreground="#facc15", background="#2d3340")

        self.lrc_output = tk.Text(
            right_pane, bg="#101217", fg="#a7f3d0", font=("Consolas", 10),
            wrap=tk.WORD, relief=tk.FLAT, padx=10, pady=10, state=tk.DISABLED,
        )
        self.lrc_output.grid(row=1, column=0, sticky=tk.NSEW)

        # 底部按钮与音量条
        bot = ttk.Frame(self.root, padding=10)
        bot.pack(fill=tk.X)

        self.start_btn = ttk.Button(bot, text="▶ 开始实时监听对齐", command=self._start)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.stop_btn = ttk.Button(bot, text="■ 停止并结算末尾", command=self._stop, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 14))

        ttk.Label(bot, text="输入电平:").pack(side=tk.LEFT, padx=(0, 6))
        self.level_bar = ttk.Progressbar(bot, orient=tk.HORIZONTAL, length=240, mode="determinate", maximum=100)
        self.level_bar.pack(side=tk.LEFT, padx=(0, 14))

        self.rt_info_var = tk.StringVar(value="时长: 00:00.0 | RTF: -")
        ttk.Label(bot, textvariable=self.rt_info_var).pack(side=tk.RIGHT)

    def _browse_model(self) -> None:
        p = filedialog.askopenfilename(filetypes=[("ONNX 模型", "*.onnx"), ("所有文件", "*.*")])
        if p:
            self.model_var.set(p)

    def _load_lyrics_file(self) -> None:
        p = filedialog.askopenfilename(filetypes=[("文本/歌词", "*.txt *.lrc"), ("所有文件", "*.*")])
        if p:
            txt = Path(p).read_text(encoding="utf-8", errors="ignore")
            self.lyrics_text.delete("1.0", tk.END)
            self.lyrics_text.insert("1.0", txt)

    def _refresh_devices(self) -> None:
        self.devices_map.clear()
        names = []
        try:
            default_spk = sc.default_speaker()
            for spk in sc.all_speakers():
                label = f"[系统内录] {spk.name}"
                mic = sc.get_microphone(id=str(spk.name), include_loopback=True)
                self.devices_map[label] = mic
                if spk.name == default_spk.name:
                    names.insert(0, label)
                else:
                    names.append(label)
            for mic in sc.all_microphones(include_loopback=False):
                label = f"[麦克风] {mic.name}"
                self.devices_map[label] = mic
                names.append(label)
        except Exception as e:
            names = [f"设备枚举失败: {e}"]
        self.device_combo["values"] = names
        if names:
            self.device_combo.current(0)

    def _prepare_live_display(self) -> None:
        self.live_display.configure(state=tk.NORMAL)
        self.live_display.delete("1.0", tk.END)
        self.word_tag_ranges.clear()

        for line in self.lines_meta:
            for idx_w, w in enumerate(line["words"]):
                start_pos = self.live_display.index(tk.INSERT)
                self.live_display.insert(tk.INSERT, w["word"])
                end_pos = self.live_display.index(tk.INSERT)
                self.word_tag_ranges.append((start_pos, end_pos))
                if idx_w < len(line["words"]) - 1:
                    self.live_display.insert(tk.INSERT, " ")
            self.live_display.insert(tk.INSERT, "\n")
        self.live_display.configure(state=tk.DISABLED)

        self.lrc_output.configure(state=tk.NORMAL)
        self.lrc_output.delete("1.0", tk.END)
        self.lrc_output.configure(state=tk.DISABLED)

    def _start(self) -> None:
        model_path = Path(self.model_var.get().strip())
        if not model_path.exists():
            messagebox.showerror("错误", f"找不到模型文件:\n{model_path}")
            return
        dev_name = self.device_var.get()
        if dev_name not in self.devices_map:
            messagebox.showerror("错误", "请选择有效的音频捕获设备")
            return
        raw_lyrics = self.lyrics_text.get("1.0", tk.END).strip()
        lines_meta, flat_ids = tokenize_lyrics_with_spans(raw_lyrics, self.vocab)
        if not flat_ids:
            messagebox.showerror("错误", "歌词为空或无法提取有效音素")
            return

        try:
            offset_ms = float(self.offset_var.get().strip())
        except ValueError:
            offset_ms = -12.0

        self.lines_meta = lines_meta
        self.word_times.clear()
        self.last_committed_word_idx = -1
        self._prepare_live_display()

        self.stop_event.clear()
        self.start_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)
        self.status_var.set("正在实时捕获音频并对齐...")

        mic = self.devices_map[dev_name]
        self.worker_thread = threading.Thread(
            target=self._audio_worker,
            args=(model_path, mic, flat_ids, offset_ms),
            daemon=True,
        )
        self.worker_thread.start()

    def _stop(self) -> None:
        self.stop_event.set()
        self.stop_btn.configure(state=tk.DISABLED)
        self.status_var.set("正在结算剩余歌词...")

    def _audio_worker(self, model_path: Path, mic: object, flat_ids: list[int], offset_ms: float) -> None:
        try:
            sr = int(self.cfg["audio"]["sample_rate"])
            chunk_ms = float(self.cfg["streaming"]["chunk_size_ms"])
            hop_ms = float(self.cfg["audio"]["hop_length_ms"])
            chunk_samples = int(round(sr * chunk_ms / 1000.0))  # 3840 @ 240ms
            hop_samples = int(round(sr * hop_ms / 1000.0))      # 160 @ 10ms

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 2
            sess = ort.InferenceSession(str(model_path), sess_opts=sess_opts, providers=["CPUExecutionProvider"])

            frontend = StreamingMelFrontend(
                sample_rate=sr,
                n_mels=int(self.cfg["audio"]["n_mels"]),
                win_length_ms=float(self.cfg["audio"]["win_length_ms"]),
                hop_length_ms=hop_ms,
            )
            normalizer = OnlineMelNormalizer(n_mels=int(self.cfg["audio"]["n_mels"]))

            num_layers = int(self.cfg["model"]["num_layers"])
            hidden_dim = int(self.cfg["model"]["hidden_dim"])
            num_heads = int(self.cfg["model"]["num_heads"])
            head_dim = hidden_dim // num_heads
            kernel_size = int(self.cfg["model"]["kernel_size"])

            conv_c = np.zeros((num_layers, 1, hidden_dim, kernel_size - 1), dtype=np.float32)
            k_c = np.zeros((num_layers, 1, num_heads, 1, head_dim), dtype=np.float32)
            v_c = np.zeros((num_layers, 1, num_heads, 1, head_dim), dtype=np.float32)

            aligner = OnlineCTCAligner(token_ids=flat_ids, blank_id=0, frame_sec=0.02, lookahead_frames=16)

            # 预建音素索引 -> 词索引查找表
            ph_to_word: dict[int, int] = {}
            word_spans: list[tuple[int, int]] = []
            w_counter = 0
            for line in self.lines_meta:
                for w in line["words"]:
                    word_spans.append((w["ph_start"], w["ph_end"]))
                    for p_idx in range(w["ph_start"], w["ph_end"]):
                        ph_to_word[p_idx] = w_counter
                    w_counter += 1

            ph_times: dict[int, tuple[float, float]] = {}
            audio_sec = 0.0
            started_audio = False
            offset_sec = offset_ms / 1000.0
            tail_overlap = np.zeros(hop_samples * 2, dtype=np.float32)

            with mic.recorder(samplerate=sr, channels=1, blocksize=chunk_samples) as recorder:
                while not self.stop_event.is_set():
                    block = recorder.record(numframes=chunk_samples)[:, 0].astype(np.float32)
                    rms = float(np.sqrt(np.mean(block * block) + 1e-12))
                    level = min(100.0, rms * 600.0)

                    # 若尚未开始播放声音，等待有音频信号再开始计时推进，避免静音期抢跑
                    if not started_audio:
                        if rms < 0.002:
                            self.ui_queue.put(("level", level, audio_sec, 0.0))
                            continue
                        started_audio = True

                    t0 = time.perf_counter()
                    wav_in = np.concatenate([tail_overlap, block])
                    tail_overlap = block[-len(tail_overlap):].copy()

                    with torch.no_grad():
                        raw_mel = frontend.mel_spec(torch.from_numpy(wav_in).unsqueeze(0))
                        raw_mel = torch.log(torch.clamp(raw_mel, min=1e-6)).transpose(1, 2).numpy()

                    # 取对应当前 block 的 24 帧 Mel
                    n_mel_frames = max(2, int(round(chunk_ms / hop_ms)))
                    mel_chunk = normalizer.normalize(raw_mel[:, -n_mel_frames:, :]).astype(np.float32)

                    logits, conv_c, k_c, v_c = sess.run(
                        None,
                        {
                            "log_mel_chunk": mel_chunk,
                            "conv_caches": conv_c,
                            "k_caches": k_c,
                            "v_caches": v_c,
                        },
                    )
                    logits_2d = logits[0]
                    logits_2d = logits_2d - np.max(logits_2d, axis=-1, keepdims=True)
                    log_probs = logits_2d - np.log(np.sum(np.exp(logits_2d), axis=-1, keepdims=True))

                    # 静音帧抑制抢跑
                    if rms < 0.004:
                        log_probs[:, 1:] -= 3.0

                    committed = aligner.step(log_probs, emit_incremental=True)
                    infer_sec = time.perf_counter() - t0
                    audio_sec += len(block) / sr
                    rtf = infer_sec / (len(block) / sr)

                    newly_words = []
                    for c in committed:
                        s = max(0.0, c.start_sec + offset_sec)
                        e = max(s + 0.02, c.end_sec + offset_sec)
                        ph_times[c.index] = (s, e)
                        wi = ph_to_word[c.index]
                        ps, pe = word_spans[wi]
                        if c.index == pe - 1 and ps in ph_times:
                            newly_words.append((wi, ph_times[ps][0], e))

                    self.ui_queue.put(("step", level, audio_sec, rtf, newly_words))

            # 结束结算剩余音素
            remaining = aligner.finalize()
            final_words = []
            for c in remaining:
                s = max(0.0, c.start_sec + offset_sec)
                e = max(s + 0.02, c.end_sec + offset_sec)
                ph_times[c.index] = (s, e)
                wi = ph_to_word[c.index]
                ps, pe = word_spans[wi]
                if c.index == pe - 1 and ps in ph_times:
                    final_words.append((wi, ph_times[ps][0], e))

            self.ui_queue.put(("done", final_words))
        except Exception as e:
            self.ui_queue.put(("error", str(e)))

    def _poll_ui_queue(self) -> None:
        try:
            while True:
                msg = self.ui_queue.get_nowait()
                kind = msg[0]
                if kind == "level":
                    _, level, a_sec, rtf = msg
                    self.level_bar["value"] = level
                    self.rt_info_var.set(f"等待音频播放... | 电平: {level:.0f}%")
                elif kind == "step":
                    _, level, a_sec, rtf, newly_words = msg
                    self.level_bar["value"] = level
                    self.rt_info_var.set(f"时长: {fmt_lrc(a_sec)} | RTF: {rtf:.4f}")
                    if newly_words:
                        self._apply_word_updates(newly_words)
                elif kind == "done":
                    _, final_words = msg
                    if final_words:
                        self._apply_word_updates(final_words)
                    self.start_btn.configure(state=tk.NORMAL)
                    self.stop_btn.configure(state=tk.DISABLED)
                    self.status_var.set("对齐已停止并完成结算，可点击「导出 .lrc」保存。")
                elif kind == "error":
                    _, err = msg
                    self.start_btn.configure(state=tk.NORMAL)
                    self.stop_btn.configure(state=tk.DISABLED)
                    self.status_var.set(f"运行出错: {err}")
                    messagebox.showerror("运行时错误", err)
        except queue.Empty:
            pass
        self.root.after(50, self._poll_ui_queue)

    def _apply_word_updates(self, updates: list[tuple[int, float, float]]) -> None:
        self.live_display.configure(state=tk.NORMAL)
        self.live_display.tag_remove("active", "1.0", tk.END)
        for wi, ws, we in updates:
            self.word_times[wi] = (ws, we)
            if wi < len(self.word_tag_ranges):
                s_pos, e_pos = self.word_tag_ranges[wi]
                self.live_display.tag_add("done", s_pos, e_pos)
                self.live_display.tag_add("active", s_pos, e_pos)
                self.live_display.see(e_pos)
        self.live_display.configure(state=tk.DISABLED)

        # 刷新实时 .lrc 预览
        lrc_lines = []
        wi_cursor = 0
        for line in self.lines_meta:
            parts = []
            line_s = None
            for w in line["words"]:
                if wi_cursor in self.word_times:
                    ws = self.word_times[wi_cursor][0]
                    if line_s is None:
                        line_s = ws
                    parts.append(f"<{fmt_lrc(ws)}>{w['word']}")
                wi_cursor += 1
            if line_s is not None and parts:
                lrc_lines.append(f"[{fmt_lrc(line_s)}]{' '.join(parts)}")

        self.lrc_output.configure(state=tk.NORMAL)
        self.lrc_output.delete("1.0", tk.END)
        self.lrc_output.insert("1.0", "\n".join(lrc_lines))
        self.lrc_output.see(tk.END)
        self.lrc_output.configure(state=tk.DISABLED)

    def _export_lrc(self) -> None:
        content = self.lrc_output.get("1.0", tk.END).strip()
        if not content:
            messagebox.showinfo("提示", "当前还没有生成的歌词时间戳。")
            return
        p = filedialog.asksaveasfilename(defaultextension=".lrc", filetypes=[("LRC 歌词", "*.lrc")])
        if p:
            Path(p).write_text(content + "\n", encoding="utf-8")
            messagebox.showinfo("导出成功", f"已保存到:\n{p}")


def main() -> None:
    root = tk.Tk()
    LyricSyncRealtimeApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
