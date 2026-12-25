"""在线帧同步 CTC 强制对齐解码器（带局部/全局 Viterbi 回溯指针，精确锁定每个音素的起止帧）。"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class TokenTimestamp:
    index: int
    token_id: int
    start_sec: float
    end_sec: float


class OnlineCTCAligner:
    """帧同步 CTC 强制对齐状态机（支持流式前向推进与精确回溯）。"""

    def __init__(
        self,
        token_ids: list[int],
        blank_id: int = 0,
        frame_sec: float = 0.02,
        lookahead_frames: int = 20,
    ) -> None:
        self.token_ids = token_ids
        self.blank_id = blank_id
        self.frame_sec = frame_sec
        self.lookahead_frames = lookahead_frames

        # 扩展序列: [blank, t0, blank, t1, ..., blank]
        self.ext_seq: list[int] = [blank_id]
        for tid in token_ids:
            self.ext_seq.append(tid)
            self.ext_seq.append(blank_id)

        self.num_states = len(self.ext_seq)
        self.dp = np.full(self.num_states, -1e9, dtype=np.float64)
        self.dp[0] = 0.0
        if self.num_states > 1:
            self.dp[1] = 0.0

        self.frame_idx = 0
        self.backpointers: list[np.ndarray] = []
        self.committed_idx = -1

    def step(self, log_probs: np.ndarray) -> list[TokenTimestamp]:
        """
        处理单帧或一个 Chunk 的帧级 log_probs: (T_frames, vocab_size) 或 (vocab_size,)。
        """
        if log_probs.ndim == 1:
            log_probs = log_probs[None, :]

        for frame_lp in log_probs:
            new_dp = np.full(self.num_states, -1e9, dtype=np.float64)
            bp = np.zeros(self.num_states, dtype=np.int32)

            for s in range(self.num_states):
                tok = self.ext_seq[s]
                best_prev = self.dp[s]
                best_s = s
                if s >= 1 and self.dp[s - 1] > best_prev:
                    best_prev = self.dp[s - 1]
                    best_s = s - 1
                if (
                    s >= 2
                    and tok != self.blank_id
                    and tok != self.ext_seq[s - 2]
                    and self.dp[s - 2] > best_prev
                ):
                    best_prev = self.dp[s - 2]
                    best_s = s - 2
                new_dp[s] = best_prev + float(frame_lp[tok])
                bp[s] = best_s

            self.dp = new_dp
            self.backpointers.append(bp)
            self.frame_idx += 1

        # 流式局部回溯：从当前最优状态回溯，提交已稳定越过 lookahead_frames 的音素
        return self._partial_commit()

    def _traceback_path(self, end_state: int) -> list[int]:
        T = len(self.backpointers)
        path = [0] * T
        s = end_state
        for t in range(T - 1, -1, -1):
            path[t] = s
            s = int(self.backpointers[t][s])
        return path

    def _extract_token_spans(self, path: list[int]) -> dict[int, tuple[float, float]]:
        spans: dict[int, tuple[float, float]] = {}
        for t, s in enumerate(path):
            if s % 2 == 1:
                tok_idx = s // 2
                t_start = t * self.frame_sec
                t_end = (t + 1) * self.frame_sec
                if tok_idx not in spans:
                    spans[tok_idx] = (t_start, t_end)
                else:
                    spans[tok_idx] = (spans[tok_idx][0], t_end)
        return spans

    def _partial_commit(self) -> list[TokenTimestamp]:
        if not self.backpointers:
            return []
        best_end_s = int(np.argmax(self.dp))
        path = self._traceback_path(best_end_s)
        spans = self._extract_token_spans(path)
        stable_cutoff = max(0.0, (self.frame_idx - self.lookahead_frames) * self.frame_sec)

        newly_committed: list[TokenTimestamp] = []
        while self.committed_idx + 1 < len(self.token_ids):
            nxt = self.committed_idx + 1
            if nxt in spans and spans[nxt][1] <= stable_cutoff:
                self.committed_idx = nxt
                s_t, e_t = spans[nxt]
                newly_committed.append(
                    TokenTimestamp(
                        index=nxt,
                        token_id=self.token_ids[nxt],
                        start_sec=round(s_t, 3),
                        end_sec=round(e_t, 3),
                    )
                )
            else:
                break
        return newly_committed

    def finalize(self) -> list[TokenTimestamp]:
        """音频结束时回溯最优路径并提交所有剩余音素。"""
        if not self.backpointers:
            return []
        # 优先从最后两个有效结束状态（末音素或末 blank）选最优
        if self.num_states >= 2:
            end_s = self.num_states - 1 if self.dp[-1] >= self.dp[-2] else self.num_states - 2
        else:
            end_s = 0

        path = self._traceback_path(end_s)
        spans = self._extract_token_spans(path)
        end_t = self.frame_idx * self.frame_sec

        remaining: list[TokenTimestamp] = []
        last_t = 0.0
        for idx in range(len(self.token_ids)):
            if idx <= self.committed_idx:
                if idx in spans:
                    last_t = spans[idx][1]
                continue
            if idx in spans:
                s_t, e_t = spans[idx]
                last_t = e_t
            else:
                s_t = last_t
                e_t = min(end_t, s_t + self.frame_sec)
            self.committed_idx = idx
            remaining.append(
                TokenTimestamp(
                    index=idx,
                    token_id=self.token_ids[idx],
                    start_sec=round(s_t, 3),
                    end_sec=round(max(e_t, s_t + self.frame_sec), 3),
                )
            )
        return remaining
