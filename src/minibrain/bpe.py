"""Pure Python 3 stdlib Byte-Level BPE tokenizer with fixed <BOS> token (ID 256)."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

BOS_ID = 256
FIRST_MERGE_ID = 257
CHUNK_RE = re.compile(r"\S+[ \t]*|[ \t]+|\n+")


def _apply_merge_to_seq(seq: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    out: list[int] = []
    i = 0
    n = len(seq)
    a, b = pair
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


class ByteBPETokenizer:
    """Lossless UTF-8 Byte-Pair Encoding tokenizer.

    IDs 0..255 represent raw bytes.
    ID 256 is reserved for <BOS>/<EOS>.
    IDs >= 257 represent learned byte-pair merges.
    """

    def __init__(self, merges: list[tuple[int, int, int]]) -> None:
        self.merges: list[tuple[int, int, int]] = [(int(a), int(b), int(nid)) for a, b, nid in merges]
        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {
            (a, b): (rank, nid) for rank, (a, b, nid) in enumerate(self.merges)
        }
        self.bos_id: int = BOS_ID
        self.vocab_size: int = FIRST_MERGE_ID + len(self.merges)

        token_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        token_bytes[BOS_ID] = b""
        for a, b, nid in self.merges:
            token_bytes[nid] = token_bytes[a] + token_bytes[b]
        self.token_bytes: dict[int, bytes] = token_bytes
        self._token_lens: dict[int, int] = {
            k: (1 if k == BOS_ID else len(v)) for k, v in token_bytes.items()
        }

    @classmethod
    def train(cls, text: str, vocab_size: int = 512, min_freq: int = 2) -> ByteBPETokenizer:
        if vocab_size < FIRST_MERGE_ID:
            raise ValueError(f"vocab_size must be >= {FIRST_MERGE_ID}, got {vocab_size}")
        target_merges = vocab_size - FIRST_MERGE_ID

        chunk_counts: Counter[tuple[int, ...]] = Counter()
        for ch in CHUNK_RE.findall(text):
            seq = tuple(ch.encode("utf-8"))
            if seq:
                chunk_counts[seq] += 1

        merges: list[tuple[int, int, int]] = []
        for step in range(target_merges):
            pair_stats: dict[tuple[int, int], int] = {}
            for seq, freq in chunk_counts.items():
                if len(seq) < 2:
                    continue
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    pair_stats[pair] = pair_stats.get(pair, 0) + freq
            if not pair_stats:
                break
            best_pair, best_freq = max(pair_stats.items(), key=lambda kv: (kv[1], kv[0]))
            if best_freq < min_freq:
                break
            new_id = FIRST_MERGE_ID + step
            merges.append((best_pair[0], best_pair[1], new_id))

            next_counts: Counter[tuple[int, ...]] = Counter()
            for seq, freq in chunk_counts.items():
                if len(seq) >= 2:
                    merged = _apply_merge_to_seq(seq, best_pair, new_id)
                else:
                    merged = seq
                next_counts[merged] += freq
            chunk_counts = next_counts

        return cls(merges)

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            best_pair: tuple[int, int] | None = None
            best_rank = 10**9
            best_nid = -1
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                info = self.merge_ranks.get(pair)
                if info is not None and info[0] < best_rank:
                    best_rank, best_nid = info
                    best_pair = pair
            if best_pair is None:
                break
            ids = list(_apply_merge_to_seq(tuple(ids), best_pair, best_nid))
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        for chunk in CHUNK_RE.findall(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        if add_eos:
            ids.append(self.bos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = bytearray()
        for tid in ids:
            if tid == self.bos_id:
                continue
            raw.extend(self.token_bytes.get(int(tid), b""))
        return raw.decode("utf-8", errors="replace")

    def token_byte_len(self, token_id: int) -> int:
        return self._token_lens.get(int(token_id), 1)

    def total_byte_len(self, ids: list[int]) -> int:
        return sum(self.token_byte_len(tid) for tid in ids)

    def to_dict(self) -> dict[str, Any]:
        return {"bos_id": self.bos_id, "merges": [list(m) for m in self.merges]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ByteBPETokenizer:
        return cls([(a, b, nid) for a, b, nid in data["merges"]])

    def save(self, path: Path) -> None:
        p = path.resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ByteBPETokenizer:
        return cls.from_dict(json.loads(path.resolve().read_text(encoding="utf-8")))
