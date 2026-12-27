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

        self.ext_seq_arr = np.asarray(self.ext_seq, dtype=np.int32)
        self.num_states = len(self.ext_seq)
        # 预先计算可从 s-2 跳转过来的状态掩码（非 blank 且不同于 s-2 状态）
        self._can_skip2 = np.zeros(self.num_states, dtype=bool)
        if self.num_states > 2:
            self._can_skip2[2:] = (self.ext_seq_arr[2:] != blank_id) & (
                self.ext_seq_arr[2:] != self.ext_seq_arr[:-2]
            )
        self._state_indices = np.arange(self.num_states, dtype=np.int32)

        self.dp = np.full(self.num_states, -1e9, dtype=np.float64)
        self.dp[0] = 0.0
        if self.num_states > 1:
            self.dp[1] = 0.0

        self.frame_idx = 0
        self.backpointers: list[np.ndarray] = []
        self.committed_idx = -1

    def step(self, log_probs: np.ndarray, emit_incremental: bool = True) -> list[TokenTimestamp]:
        """
        处理单帧或一个 Chunk 的帧级 log_probs: (T_frames, vocab_size) 或 (vocab_size,)。
        向量化 NumPy 实现，避免逐状态 Python 循环。
        """
        if log_probs.ndim == 1:
            log_probs = log_probs[None, :]

        n_s = self.num_states
        ext_arr = self.ext_seq_arr
        can_skip2 = self._can_skip2
        idx_arr = self._state_indices

        for frame_lp in log_probs:
            prev_dp = self.dp
            best_prev = prev_dp.copy()
            best_s = idx_arr.copy()

            if n_s > 1:
                from_s1 = prev_dp[:-1] > best_prev[1:]
                best_prev[1:] = np.where(from_s1, prev_dp[:-1], best_prev[1:])
                best_s[1:] = np.where(from_s1, idx_arr[:-1], best_s[1:])

            if n_s > 2:
                from_s2 = can_skip2[2:] & (prev_dp[:-2] > best_prev[2:])
                best_prev[2:] = np.where(from_s2, prev_dp[:-2], best_prev[2:])
                best_s[2:] = np.where(from_s2, idx_arr[:-2], best_s[2:])

            self.dp = best_prev + frame_lp[ext_arr]
            self.backpointers.append(best_s)
            self.frame_idx += 1

        if not emit_incremental:
            return []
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
