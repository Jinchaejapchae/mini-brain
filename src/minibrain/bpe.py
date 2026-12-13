"""Pure Python 3 stdlib Byte-Level BPE tokenizer with incremental indexed pair updates."""

from __future__ import annotations

import heapq
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BOS_ID = 256
ENCODE_CACHE_MAX = 1_000_000  # per-tokenizer chunk cache entries; a 300 MB corpus has far more than 65k distinct chunks
FIRST_MERGE_ID = 257
HEAP_REBUILD_SLACK = 100_000  # training heap is rebuilt from live counts when stale entries exceed 2x live + this
CHUNK_RE = re.compile(r"\S+[ \t]*|[ \t]+|\n+")
PRETOK_KINDS = ("legacy", "gpt2")  # "legacy" = CHUNK_RE above (the default, unchanged); "gpt2" = GPT-2 regex, see gpt2_chunks

# Unicode White_Space, the set llama.cpp's regex engine treats as `\s` (Python's str.isspace() would also take U+001C..U+001F)
_WS = frozenset(
    list(range(0x09, 0x0E)) + [0x20, 0x85, 0xA0, 0x1680] + list(range(0x2000, 0x200B)) + [0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
)
_CONTRACTIONS3 = ("re", "ve", "ll")


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "L"


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "N"


def gpt2_chunks(text: str) -> list[str]:
    """Pre-tokenization with the GPT-2 regex, character for character what llama.cpp does for `tokenizer.ggml.pre = "gpt-2"`:

        's|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+

    (stdlib only: `re` has no \\p classes, so this is a small scanner over unicodedata categories.)"""
    out: list[str] = []
    n = len(text)
    pos = 0
    while pos < n:
        ch = text[pos]
        if ch == "'" and pos + 1 < n:
            nxt = text[pos + 1]
            if nxt in "stmd":
                out.append(text[pos : pos + 2])
                pos += 2
                continue
            if text[pos + 1 : pos + 3] in _CONTRACTIONS3:
                out.append(text[pos : pos + 3])
                pos += 3
                continue
        start = pos
        q = pos + 1 if ch == " " and pos + 1 < n else pos  # optional single leading space
        c = text[q] if q < n else ""
        if c and _is_letter(c):
            while q < n and _is_letter(text[q]):
                q += 1
        elif c and _is_number(c):
            while q < n and _is_number(text[q]):
                q += 1
        elif c and ord(c) not in _WS:  # [^\s\p{L}\p{N}]
            while q < n and ord(text[q]) not in _WS and not _is_letter(text[q]) and not _is_number(text[q]):
                q += 1
        else:
            q = pos
            while q < n and ord(text[q]) in _WS:
                q += 1
            if q - pos > 1 and q < n:  # \s+(?!\S): leave the last whitespace char for the next token
                q -= 1
        out.append(text[start:q])
        pos = q
    return out


def _apply_merge_to_seq(seq: list[int] | tuple[int, ...], pair: tuple[int, int], new_id: int) -> list[int]:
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
    return out


class ByteBPETokenizer:
    """Lossless UTF-8 Byte-Pair Encoding tokenizer.

    IDs 0..255 represent raw bytes.
    ID 256 is reserved for <BOS>/<EOS>.
    IDs >= 257 represent learned byte-pair merges.
    """

    def __init__(self, merges: list[tuple[int, int, int]], pretok: str = "legacy") -> None:
        if pretok not in PRETOK_KINDS:
            raise ValueError(f"pretok must be one of {PRETOK_KINDS}, got {pretok!r}")
        self.pretok: str = pretok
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
        self._encode_cache: dict[bytes, tuple[int, ...]] = {}

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int = 512,
        min_freq: int = 2,
        pretok: str = "legacy",
        *,
        backend: str = "auto",
    ) -> ByteBPETokenizer:
        if pretok not in PRETOK_KINDS:
            raise ValueError(f"pretok must be one of {PRETOK_KINDS}, got {pretok!r}")
        if vocab_size < FIRST_MERGE_ID:
            raise ValueError(f"vocab_size must be >= {FIRST_MERGE_ID}, got {vocab_size}")
        if backend not in ("auto", "python", "rust"):
            raise ValueError(f"backend must be 'auto', 'python', or 'rust', got {backend!r}")
        if backend == "rust":
            from .rust_bpe import train_bpe_rust

            merges = train_bpe_rust(text, vocab_size=vocab_size, min_freq=min_freq, pretok=pretok)
            return cls(merges, pretok=pretok)
        if backend == "auto":
            from .rust_bpe import RUST_TRAIN_MIN_CHARS, find_rust_binary, train_bpe_rust

            if len(text) >= RUST_TRAIN_MIN_CHARS:
                exe = find_rust_binary()
                if exe is not None:
                    try:
                        merges = train_bpe_rust(
                            text,
                            vocab_size=vocab_size,
                            min_freq=min_freq,
                            pretok=pretok,
                            bin_path=exe,
                        )
                        return cls(merges, pretok=pretok)
                    except (OSError, RuntimeError):
                        pass
        target_merges = vocab_size - FIRST_MERGE_ID

        chunk_counts: Counter[tuple[int, ...]] = Counter()
        for ch in CHUNK_RE.findall(text) if pretok == "legacy" else gpt2_chunks(text):
            seq = tuple(ch.encode("utf-8"))
            if seq:
                chunk_counts[seq] += 1

        seqs: list[list[int]] = [list(s) for s in chunk_counts.keys()]
        freqs: list[int] = list(chunk_counts.values())

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_to_seqs: dict[tuple[int, int], set[int]] = defaultdict(set)
        for idx, seq in enumerate(seqs):
            w = freqs[idx]
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                pair_counts[pair] += w
                pair_to_seqs[pair].add(idx)

        # Max-heap over (count, pair) via negated keys + lazy invalidation: every count change pushes a fresh entry and
        # a popped entry counts only if it still equals the live count. Same winner as a full scan: highest count,
        # ties broken by the larger pair tuple.
        heap: list[tuple[int, int, int]] = [(-cnt, -pair[0], -pair[1]) for pair, cnt in pair_counts.items() if cnt > 0]
        heapq.heapify(heap)

        merges: list[tuple[int, int, int]] = []
        for step in range(target_merges):
            best_pair: tuple[int, int] | None = None
            best_freq = 0
            while heap:
                neg_cnt, neg_a, neg_b = heap[0]
                cand = (-neg_a, -neg_b)
                if pair_counts.get(cand, 0) == -neg_cnt:
                    best_pair, best_freq = cand, -neg_cnt
                    break
                heapq.heappop(heap)  # stale: the count changed (or the pair was dropped) after this push
            if best_pair is None or best_freq < min_freq:
                break

            new_id = FIRST_MERGE_ID + step
            merges.append((best_pair[0], best_pair[1], new_id))

            touched: set[tuple[int, int]] = set()
            affected = list(pair_to_seqs.get(best_pair, ()))
            for idx in affected:
                old_seq = seqs[idx]
                w = freqs[idx]
                for i in range(len(old_seq) - 1):
                    p = (old_seq[i], old_seq[i + 1])
                    pair_counts[p] -= w
                    pair_to_seqs[p].discard(idx)
                    touched.add(p)

                new_seq = _apply_merge_to_seq(old_seq, best_pair, new_id)
                seqs[idx] = new_seq
                for i in range(len(new_seq) - 1):
                    p = (new_seq[i], new_seq[i + 1])
                    pair_counts[p] += w
                    pair_to_seqs[p].add(idx)
                    touched.add(p)

            for p in touched:
                cnt = pair_counts[p]
                if cnt > 0:
                    heapq.heappush(heap, (-cnt, -p[0], -p[1]))
                else:  # dropped pairs leave the tables (their stale heap entries are skipped on pop)
                    del pair_counts[p]
                    pair_to_seqs.pop(p, None)
            if len(heap) > 2 * len(pair_counts) + HEAP_REBUILD_SLACK:  # stale entries dominate: rebuild from the live counts
                heap = [(-cnt, -pair[0], -pair[1]) for pair, cnt in pair_counts.items() if cnt > 0]
                heapq.heapify(heap)

        return cls(merges, pretok=pretok)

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
            ids = _apply_merge_to_seq(ids, best_pair, best_nid)
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        cache = self._encode_cache
        for chunk in CHUNK_RE.findall(text) if self.pretok == "legacy" else gpt2_chunks(text):
            cb = chunk.encode("utf-8")
            cached = cache.get(cb)
            if cached is None:
                cached = tuple(self._encode_chunk(cb))
                if len(cache) < ENCODE_CACHE_MAX:
                    cache[cb] = cached
            ids.extend(cached)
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
        d: dict[str, Any] = {"bos_id": self.bos_id, "merges": [list(m) for m in self.merges]}
        if self.pretok != "legacy":  # key only for non-default tokenizers: legacy files and checkpoints stay byte-identical
            d["pretok"] = self.pretok
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ByteBPETokenizer:
        return cls([(a, b, nid) for a, b, nid in data["merges"]], pretok=str(data.get("pretok", "legacy")))

    def save(self, path: Path) -> None:
        p = path.resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ByteBPETokenizer:
        return cls.from_dict(json.loads(path.resolve().read_text(encoding="utf-8")))
