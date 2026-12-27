"""Dataset downloaders and binary uint32 token cache for fast repeatable Step 3/4 experiments."""

from __future__ import annotations

import argparse
import array
import email.utils
import hashlib
import http.client
import json
import os
import random
import re
import shutil
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import hw
from .bpe import ByteBPETokenizer
from .data import build_default_corpus, load_corpus, split_docs
from .safeio import EXIT_DISK_FULL, DiskFullError, cache_disk_message, is_disk_error, publish_cache_dir, remove_tree, sweep_stale_builds

if TYPE_CHECKING:  # numpy is only needed (and imported lazily) by the torch training path; core data prep stays dependency-free
    import numpy as np

    TokenStream = list[int] | np.ndarray  # token ids: Python list (legacy/MLX) or numpy uint16/uint32 array


def parse_wiki_response(payload: dict[str, Any]) -> list[str]:
    """Extract clean Korean/English plain-text paragraphs from a MediaWiki query JSON payload."""
    pages = (payload.get("query") or {}).get("pages") or {}
    if isinstance(pages, list):
        page_iter = pages
    elif isinstance(pages, dict):
        page_iter = pages.values()
    else:
        return []

    seen: set[str] = set()
    docs: list[str] = []
    for page in page_iter:
        if not isinstance(page, dict):
            continue
        extract = page.get("extract") or ""
        for raw_line in str(extract).splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            if len(line) < 20:
                continue
            if line.startswith("="):
                continue
            if line not in seen:
                seen.add(line)
                docs.append(line)
    return docs


EXIT_NETWORK = 69  # documented exit code: dataset download kept failing and too little data was collected

WIKI_MAX_ATTEMPTS = 5  # attempts per request (first try + 4 retries)
WIKI_MAX_TOTAL_FAILURES = 12  # failed attempts over the whole download before giving up
WIKI_BACKOFF_BASE_SEC = 2.0
WIKI_RETRY_CAP_SEC = 60.0  # never wait longer than this for one retry, whatever Retry-After says
WIKI_REQUEST_DELAY_SEC = 0.5  # polite pause between two successful requests
WIKI_MIN_USABLE_DOCS = 20  # keep a partial download only if at least this many lines were collected
_RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}
def _package_version() -> str:
    """Installed distribution version (e.g. 0.5.0) for the User-Agent; "0.5" when the package is not installed."""
    try:
        from importlib import metadata

        for dist in ("nouslet", "minibrain"):  # current distribution name first, then the pre-rename one
            try:
                return metadata.version(dist)
            except metadata.PackageNotFoundError:
                continue
    except Exception:  # noqa: BLE001
        pass
    return "0.5"


_jitter = random.Random()  # private: never touches the global random state


def _sleep(seconds: float) -> None:  # indirection so tests can run instantly
    time.sleep(seconds)


class CacheIncompleteError(FileNotFoundError):
    """The data cache dir lacks files (interrupted data_prep). Subclass of FileNotFoundError; CLIs print it without a traceback."""


class DataFetchError(RuntimeError):
    """The dataset download failed for good. `.message` is the bilingual user-facing text (no traceback needed)."""

    exit_code = EXIT_NETWORK

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
        return max(0.0, when.timestamp() - time.time())
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


def _retry_delay(attempt: int, retry_after: float | None) -> float:
    """Seconds to wait before retry number `attempt` (1-based): Retry-After if given, else exponential backoff + jitter."""
    backoff = WIKI_BACKOFF_BASE_SEC * (2 ** (attempt - 1))
    wait = retry_after if retry_after is not None else backoff
    wait = min(WIKI_RETRY_CAP_SEC, wait) * (1.0 + 0.25 * _jitter.random())  # jitter spreads clients; Retry-After is a minimum
    return min(WIKI_RETRY_CAP_SEC, wait) if retry_after is None else min(WIKI_RETRY_CAP_SEC, max(wait, retry_after))


def _fetch_json_with_retry(req: urllib.request.Request, timeout: float, label: str, failures: list[int]) -> dict[str, Any]:
    """urlopen + JSON parse with bounded retries for 429/5xx/timeouts/URLError. `failures[0]` counts failed attempts overall."""
    last = "unknown error"
    for attempt in range(1, WIKI_MAX_ATTEMPTS + 1):
        retry_after: float | None = None
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code} {exc.reason}"
            if exc.code not in _RETRY_STATUS:
                raise DataFetchError(_fetch_failed_message(label, last, retryable=False)) from None
            retry_after = _parse_retry_after(exc.headers.get("Retry-After") if exc.headers is not None else None)
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as exc:  # IncompleteRead, BadStatusLine...
            reason = getattr(exc, "reason", exc)
            last = f"{type(exc).__name__}: {reason}"
        except (ValueError, UnicodeDecodeError) as exc:  # garbage / HTML body from a proxy or captive portal
            last = f"unreadable response ({type(exc).__name__})"
        failures[0] += 1
        if attempt >= WIKI_MAX_ATTEMPTS or failures[0] >= WIKI_MAX_TOTAL_FAILURES:
            raise DataFetchError(_fetch_failed_message(label, last, retryable=True))
        delay = _retry_delay(attempt, retry_after)
        print(
            f"[{label}] 요청 실패({last}); {delay:.0f}초 후 재시도 {attempt}/{WIKI_MAX_ATTEMPTS - 1} "
            f"/ request failed ({last}); retry {attempt}/{WIKI_MAX_ATTEMPTS - 1} in {delay:.0f}s",
            file=sys.stderr,
            flush=True,
        )
        _sleep(delay)
    raise DataFetchError(_fetch_failed_message(label, last, retryable=True))  # pragma: no cover


def _fetch_failed_message(label: str, last: str, retryable: bool) -> str:
    return (
        f"[오류] {label} 데이터를 내려받지 못했습니다 (마지막 오류: {last}). "
        f"네트워크가 없거나 서버가 요청을 제한하고 있습니다. 잠시 후 다시 시도하거나, 인터넷 없이 쓰려면 "
        f"`--dataset starter` 또는 `--dataset local --corpus <파일>` 을 사용하세요.\n"
        f"[ERROR] Could not download the {label} data (last error: {last}). The network is down or the server is rate-limiting. "
        f"Try again later, or work offline with `--dataset starter` or `--dataset local --corpus <file>`."
    )


def fetch_wikipedia_docs(
    lang: str = "ko",
    target_articles: int = 60,
    batch_size: int = 20,
    timeout: float = 15.0,
    verbose: bool = False,
    min_docs: int = WIKI_MIN_USABLE_DOCS,
) -> list[str]:
    """Fetch plain-text article introductions via MediaWiki API (exintro=1&exlimit=20).

    Each request is retried with exponential backoff + jitter (Retry-After honoured, capped) on 429/5xx/timeouts/URLError.
    If the download still fails after the attempt limit, the docs collected so far are kept when there are at least
    `min_docs` of them (a WARNING with the count is printed); otherwise DataFetchError (bilingual message) is raised.
    """
    docs: list[str] = []
    seen_lines: set[str] = set()
    collected_articles = 0
    max_requests = max(8, (target_articles // 10) + 6)
    headers = {"User-Agent": f"Nouslet-Research/{_package_version()} (https://github.com/Jinchaejapchae/mini-brain)"}
    label = f"wiki-{lang}"
    failures = [0]

    for req_idx in range(max_requests):
        limit = min(20, max(1, batch_size))
        url = (
            f"https://{lang}.wikipedia.org/w/api.php?"
            f"action=query&generator=random&grnnamespace=0&grnlimit={limit}"
            f"&prop=extracts&exintro=1&explaintext=1&exlimit={limit}&format=json"
        )
        req = urllib.request.Request(url, headers=headers)
        if req_idx > 0:
            _sleep(WIKI_REQUEST_DELAY_SEC)  # be polite to the public API
        try:
            payload = _fetch_json_with_retry(req, timeout, label, failures)
        except DataFetchError as err:
            if len(docs) >= min_docs:
                print(
                    f"WARNING: {label} 다운로드가 중단되어 지금까지 모은 {len(docs)}개 문장({collected_articles}개 문서)으로 계속합니다 "
                    f"/ download interrupted; continuing with the {len(docs)} lines ({collected_articles} articles) collected so far",
                    file=sys.stderr,
                    flush=True,
                )
                return docs
            raise DataFetchError(err.message) from None

        pages = (payload.get("query") or {}).get("pages") or {}
        page_iter = pages if isinstance(pages, list) else pages.values() if isinstance(pages, dict) else []
        for page in page_iter:
            lines = parse_wiki_response({"query": {"pages": [page]}})
            added_any = False
            for ln in lines:
                if ln not in seen_lines:
                    seen_lines.add(ln)
                    docs.append(ln)
                    added_any = True
            if added_any:
                collected_articles += 1
        if verbose:
            print(
                f"[wiki-{lang}] 수집 진행: {collected_articles}/{target_articles} 문서 ({len(docs)} 문장)",
                flush=True,
            )
        if collected_articles >= target_articles:
            break
    return docs


CODE_SUFFIXES = {".py", ".md", ".ts", ".tsx", ".js", ".sh", ".rs", ".go"}
SKIP_CODE_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "dist", ".next"}


def _code_corpus_files(src_root: Path, max_files: int = 2000) -> list[Path]:
    files: list[Path] = []
    for path in sorted(src_root.rglob("*")):
        if len(files) >= max_files:
            break
        if not path.is_file() or path.suffix.lower() not in CODE_SUFFIXES:
            continue
        rel_parts = path.relative_to(src_root).parts[:-1]
        if any(part in SKIP_CODE_DIRS or part.startswith(".") for part in rel_parts):
            continue
        files.append(path)
    return files


def _sha256_file(path: Path) -> str:
    """Streaming sha256 (1 MiB chunks) so large corpora are never loaded into memory."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def corpus_identity(dataset: str, corpus: Path | None) -> dict[str, Any] | None:
    """Content identity of a local/code corpus for cache keying.

    sha256 over the sorted (relative path, file sha256) list of the files the loader reads, plus n_files and total_size.
    Absolute path and mtimes are deliberately excluded: a fresh `git clone` of the same content gives the same identity.
    """
    if dataset not in ("local", "code"):
        return None
    root = (corpus if corpus is not None else Path.cwd()).resolve()
    if not root.exists():
        return {"sha256": hashlib.sha256(b"").hexdigest(), "n_files": 0, "total_size": 0}
    if dataset == "code":
        files = _code_corpus_files(root)
    elif root.is_dir():
        files = sorted(list(root.glob("*.txt")) + list(root.glob("*.md")))
    else:
        files = [root]
    entries: list[tuple[str, str]] = []
    total = 0
    for f in files:
        rel = f.name if root.is_file() else f.relative_to(root).as_posix()
        entries.append((rel, _sha256_file(f)))
        total += f.stat().st_size
    entries.sort()
    top = hashlib.sha256()
    for rel, digest in entries:
        top.update(os.fsencode(rel) + b"\0" + digest.encode("ascii") + b"\n")
    return {"sha256": top.hexdigest(), "n_files": len(files), "total_size": total}


def load_code_corpus(
    root: Path,
    max_files: int = 2000,
    max_bytes_per_file: int = 200_000,
) -> list[str]:
    """Collect clean non-empty text lines from source/doc files while skipping caches and hidden dirs."""
    src_root = root.resolve()
    if not src_root.exists():
        raise FileNotFoundError(f"Code corpus directory not found: {src_root}")
    docs: list[str] = []
    for path in _code_corpus_files(src_root, max_files):
        raw = path.read_bytes()[:max_bytes_per_file].decode("utf-8", errors="ignore")
        for ln in raw.splitlines():
            clean = ln.strip()
            if clean:
                docs.append(clean)
    return docs


def fetch_hf_docs(
    dataset_name: str,
    config_name: str | None = None,
    split: str = "train",
    text_field: str = "text",
    max_docs: int = 20000,
) -> list[str]:
    """Stream text documents from Hugging Face Hub with lazy datasets import."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face datasets 패키지가 필요합니다. Colab/로컬에서 `pip install datasets` 후 실행하세요."
        ) from exc

    ds = (
        load_dataset(dataset_name, config_name, split=split, streaming=True)
        if config_name
        else load_dataset(dataset_name, split=split, streaming=True)
    )
    docs: list[str] = []
    for row in ds:
        if len(docs) >= max_docs:
            break
        if not isinstance(row, dict):
            continue
        val = row.get(text_field)
        if not isinstance(val, str):
            continue
        clean = re.sub(r"\s+", " ", val).strip()
        if len(clean) >= 20:
            docs.append(clean)
    return docs


BPE_AUTO_CAP_THRESHOLD_BYTES = 16 * 1024 * 1024  # train text above this size gets an automatic BPE sample cap
BPE_AUTO_CAP_BYTES = 16 * 1024 * 1024


def _check_free(out: Path, needed: int, what: str) -> None:
    free = hw.free_disk_bytes(out)
    if free is not None and free < needed:
        raise DiskFullError(cache_disk_message(out, free, needed, what), out, free, needed)


def _sample_bpe_text(train_docs: list[str], bpe_sample_bytes: int) -> str:
    if bpe_sample_bytes <= 0:
        return "\n".join(train_docs)
    picked: list[str] = []
    used_bytes = 0
    for doc in train_docs:
        b_len = len(doc.encode("utf-8")) + 1
        if picked and used_bytes + b_len > bpe_sample_bytes:
            break
        picked.append(doc)
        used_bytes += b_len
        if used_bytes >= bpe_sample_bytes:
            break
    return "\n".join(picked)


_U32_CODE = "I" if array.array("I").itemsize == 4 else "L"


def _encode_stream_compact(
    docs: list[str],
    tok: ByteBPETokenizer,
    *,
    backend: str = "auto",
) -> tuple[array.array, int]:
    """Same stream as `data.encode_stream` (BOS-separated docs) but kept in a compact uint32 array('I') instead of a
    Python list (~4 bytes/token instead of ~36), with the target byte length summed per doc (no full-stream copy)."""
    if backend not in ("auto", "python", "rust"):
        raise ValueError(f"backend must be 'auto', 'python', or 'rust', got {backend!r}")
    if backend == "rust":
        from .rust_bpe import encode_docs_rust

        return encode_docs_rust(docs, tok)
    if backend == "auto" and docs and type(tok) is ByteBPETokenizer:
        from .rust_bpe import RUST_ENCODE_MIN_BYTES, encode_docs_rust, find_rust_binary

        exe = find_rust_binary()
        if exe is not None:
            approx_chars = 0
            for d in docs:
                approx_chars += len(d)
                if approx_chars >= RUST_ENCODE_MIN_BYTES:
                    try:
                        return encode_docs_rust(docs, tok, bin_path=exe)
                    except (OSError, RuntimeError):
                        break
    stream = array.array(_U32_CODE)
    nbytes = 0
    for doc in docs:
        ids = tok.encode(doc, add_bos=True, add_eos=False)
        stream.extend(ids)
        nbytes += tok.total_byte_len(ids)
    if len(stream):
        nbytes -= tok.token_byte_len(stream[0])  # original: total_byte_len(stream[1:])
    return stream, nbytes


def _write_u32(path: Path, ids: Any) -> None:
    """Write token ids as little-endian uint32 (the on-disk format is unchanged). Accepts a list or an array('I')."""
    arr = ids if isinstance(ids, array.array) and ids.typecode == _U32_CODE else array.array(_U32_CODE, ids)
    swap = sys.byteorder != "little"
    if swap:
        arr = array.array(_U32_CODE, arr)  # never byteswap the caller's array in place
        arr.byteswap()
    with open(path, "wb") as fh:
        arr.tofile(fh)  # streams from the array buffer: no bytes copy


def _read_u32(path: Path) -> list[int]:
    arr = array.array("I")
    arr.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        arr.byteswap()
    return list(arr)


def prepare_dataset(
    out_dir: Path,
    dataset: str = "starter",
    corpus: Path | None = None,
    vocab_size: int = 1024,
    seed: int = 42,
    val_ratio: float = 0.15,
    wiki_articles: int = 60,
    bpe_sample_bytes: int = 0,
    hf_dataset: str | None = None,
    hf_config: str | None = None,
    hf_split: str = "train",
    hf_text_field: str = "text",
    hf_max_docs: int = 20000,
    verbose: bool = False,
    pretok: str = "legacy",
    tokenizer_path: Path | None = None,
) -> dict[str, Any]:
    """`tokenizer_path` (a bpe.json, e.g. from an earlier cache) encodes with that tokenizer instead of training one,
    so a model trained on the earlier cache can keep training on the new one (`train_torch --load`)."""
    t0 = time.monotonic()
    given_tok = ByteBPETokenizer.load(Path(tokenizer_path)) if tokenizer_path is not None else None
    out = out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    corpus_id = corpus_identity(dataset, corpus)  # snapshot before reading, so a concurrent edit invalidates the cache
    if dataset == "starter":
        docs = build_default_corpus()
    elif dataset == "local":
        if corpus is None:
            raise ValueError("--corpus is required when --dataset local")
        docs = load_corpus(corpus)
    elif dataset == "code":
        docs = load_code_corpus(corpus if corpus is not None else Path.cwd())
    elif dataset == "wiki-ko":
        docs = fetch_wikipedia_docs(lang="ko", target_articles=wiki_articles, verbose=verbose)
    elif dataset == "wiki-en":
        docs = fetch_wikipedia_docs(lang="en", target_articles=wiki_articles, verbose=verbose)
    elif dataset == "hf":
        if not hf_dataset:
            raise ValueError("--hf-dataset is required when --dataset hf")
        docs = fetch_hf_docs(
            dataset_name=hf_dataset,
            config_name=hf_config,
            split=hf_split,
            text_field=hf_text_field,
            max_docs=hf_max_docs,
        )
    else:
        raise ValueError(
            f"Unknown dataset {dataset!r}; choose starter, local, code, wiki-ko, wiki-en, or hf"
        )

    if len(docs) < 6:
        raise RuntimeError(f"Too few clean documents collected ({len(docs)}) for dataset={dataset!r}")

    if verbose:
        print(f"[data_prep] 문서 {len(docs)}건 확보 → BPE(vocab={vocab_size}) 학습 시작...", flush=True)

    raw_bytes = sum(len(d.encode("utf-8")) for d in docs) + len(docs)  # == len(("\n".join(docs) + "\n").encode())
    build = out / f".build-{os.getpid()}"  # same filesystem as `out`: promoted by rename, meta.json last
    sweep_stale_builds(out)  # leftovers of killed runs (dead PID / >24 h) would eat a small disk
    remove_tree(build)
    try:
        build.mkdir(parents=True)
        _check_free(out, raw_bytes + 4 * raw_bytes // 2, "raw_corpus")  # rough early check (raw text + ~0.5 tokens/byte)
        with open(build / "raw_corpus.txt", "w", encoding="utf-8", newline="\n") as fh:  # streamed: no joined copy of the corpus
            for d in docs:
                fh.write(d)
                fh.write("\n")
        train_docs, val_docs = split_docs(docs, seed=seed, val_ratio=val_ratio)
        bpe_effective = bpe_sample_bytes
        auto_capped = False
        if bpe_sample_bytes <= 0:
            train_text_bytes = sum(len(d.encode("utf-8")) + 1 for d in train_docs)
            if train_text_bytes > BPE_AUTO_CAP_THRESHOLD_BYTES:  # only huge corpora; smaller ones are untouched
                bpe_effective = BPE_AUTO_CAP_BYTES
                auto_capped = True
                if verbose:
                    print(
                        f"[data_prep] 학습 텍스트 {train_text_bytes / 2**20:.0f} MiB > {BPE_AUTO_CAP_THRESHOLD_BYTES // 2**20} MiB: "
                        f"BPE는 결정적 샘플 {BPE_AUTO_CAP_BYTES // 2**20} MiB로 학습합니다 (--bpe-sample-bytes 로 조정) "
                        f"/ BPE trained on a deterministic {BPE_AUTO_CAP_BYTES // 2**20} MiB sample",
                        flush=True,
                    )
        if given_tok is not None:
            tok = given_tok
        else:
            bpe_text = _sample_bpe_text(train_docs, bpe_sample_bytes=bpe_effective)
            tok = ByteBPETokenizer.train(bpe_text, vocab_size=vocab_size, **({"pretok": pretok} if pretok != "legacy" else {}))
            del bpe_text

        if verbose:
            print("[data_prep] train/val 토큰 인코딩 중...", flush=True)
        train_ids, train_bytes = _encode_stream_compact(train_docs, tok)
        val_ids, val_bytes = _encode_stream_compact(val_docs, tok)

        tok.save(build / "bpe.json")
        _check_free(out, 4 * (len(train_ids) + len(val_ids)) + 65536, "token files")
        _write_u32(build / "train.bin", train_ids)
        _write_u32(build / "val.bin", val_ids)
        elapsed = max(1e-6, time.monotonic() - t0)
        meta = {
            "dataset": dataset,
            "docs_collected": len(docs),
            "raw_bytes": raw_bytes,
            "vocab_size": tok.vocab_size,
            "vocab_size_requested": vocab_size,
            "bpe_sample_bytes": bpe_sample_bytes,
            "seed": seed,
            "hf_dataset": hf_dataset if dataset == "hf" else None,
            "hf_config": hf_config if dataset == "hf" else None,
            "hf_max_docs": hf_max_docs if dataset == "hf" else None,
            "hf_split": hf_split if dataset == "hf" else None,
            "hf_text_field": hf_text_field if dataset == "hf" else None,
            "wiki_articles": wiki_articles if dataset in ("wiki-ko", "wiki-en") else None,
            "corpus_id": corpus_id,
            "val_ratio": val_ratio,
            "train_docs": len(train_docs),
            "val_docs": len(val_docs),
            "train_tokens": len(train_ids),
            "val_tokens": len(val_ids),
            "train_bytes": train_bytes,
            "val_bytes": val_bytes,
            "elapsed_sec": round(elapsed, 3),
        }
        if pretok != "legacy":  # recorded only for non-default tokenizers, so existing meta.json files are unchanged
            meta["pretok"] = pretok
        if given_tok is not None:  # recorded only when a tokenizer was reused, so existing meta.json files are unchanged
            meta["tokenizer_from"] = str(Path(tokenizer_path).resolve())
            meta["pretok"] = getattr(tok, "pretok", meta.get("pretok", pretok))
        if auto_capped:  # recorded next to the requested value; `bpe_sample_bytes` keeps the REQUEST so cache keys are unchanged
            meta["bpe_sample_bytes_effective"] = bpe_effective
            meta["bpe_auto_capped"] = True
        (build / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        publish_cache_dir(build, out)
    except OSError as exc:
        if is_disk_error(exc):
            raise DiskFullError(cache_disk_message(out, hw.free_disk_bytes(out), 0, type(exc).__name__), out) from exc
        raise
    finally:
        remove_tree(build)
    return {"out_dir": out, **meta}


_U32_READ_BLOCK = 1 << 26  # ids converted per step in read_u32_array (256 MB of u32)


def read_u32_array(path: Path, vocab_size: int | None = None) -> np.ndarray:
    """Read a little-endian u32 token file as a numpy array (uint16 when every id fits, else uint32).

    ~4x smaller than the Python list from `_read_u32` (75M tokens: ~2.7 GB -> ~150 MB as uint16).
    """
    try:
        import numpy as np
    except ModuleNotFoundError:
        raise RuntimeError(
            "[오류] numpy 가 설치되어 있지 않습니다. 설치: pip install numpy (또는 pip install -e .[torch]) "
            "/ [ERROR] numpy is not installed. Install it with: pip install numpy (or pip install -e .[torch])"
        ) from None

    arr = np.memmap(path, dtype="<u4", mode="r") if Path(path).stat().st_size else np.zeros(0, dtype="<u4")
    if arr.size == 0:
        return np.zeros(0, dtype=np.uint16 if (vocab_size or 0) <= 0xFFFF else np.uint32)
    # Convert block by block from the mapped file, so a multi-GB cache never sits in memory twice
    # (an 8 GB u32 file used to need 8 GB + 4 GB at once).
    block = _U32_READ_BLOCK
    if vocab_size is None or vocab_size <= 0xFFFF:
        if all(int(arr[i:i + block].max()) <= 0xFFFF for i in range(0, arr.size, block)):
            out16 = np.empty(arr.size, dtype=np.uint16)
            for i in range(0, arr.size, block):
                out16[i:i + block] = arr[i:i + block]
            return out16
    out32 = np.empty(arr.size, dtype=np.uint32)
    for i in range(0, arr.size, block):
        out32[i:i + block] = arr[i:i + block]
    return out32


def read_u16_array(path: Path) -> np.ndarray:
    """A little-endian 2-byte token file, memory-mapped read-only: training reads it from disk as it goes, so a
    multi-GB cache costs page cache, not a second copy in RAM."""
    import numpy as np

    if Path(path).stat().st_size == 0:
        return np.zeros(0, dtype=np.uint16)
    return np.memmap(path, dtype="<u2", mode="r")


def load_cached_dataset(
    data_dir: Path, as_numpy: bool = False
) -> tuple[ByteBPETokenizer, TokenStream, TokenStream, dict[str, Any]]:
    """Load tokenizer + train/val streams. `as_numpy=True` returns numpy arrays instead of Python lists."""
    d = data_dir.resolve()
    # A cache unpacked by scripts/token_cache_pack.py holds 2-byte ids (train.u16.bin / val.u16.bin) instead.
    u16 = (d / "train.u16.bin").is_file() and (d / "val.u16.bin").is_file()
    bins = ("train.u16.bin", "val.u16.bin") if u16 else ("train.bin", "val.bin")
    missing = [n for n in ("meta.json", "bpe.json", *bins) if not (d / n).is_file()]
    if missing:
        raise CacheIncompleteError(
            f"[오류] 데이터 캐시가 불완전합니다 ({d}: 없는 파일 {', '.join(missing)}). 만들던 중 중단된 캐시일 수 있습니다. "
            f"`python -m minibrain.data_prep --out {d} ...` 를 다시 실행하세요.\n"
            f"[ERROR] The data cache is incomplete ({d}: missing {', '.join(missing)}); a previous data_prep run may have been "
            f"interrupted. Rerun `python -m minibrain.data_prep --out {d} ...`."
        )
    tok = ByteBPETokenizer.load(d / "bpe.json")
    if u16:
        train_ids: TokenStream = read_u16_array(d / bins[0])
        val_ids: TokenStream = read_u16_array(d / bins[1])
        if not as_numpy:
            train_ids, val_ids = train_ids.tolist(), val_ids.tolist()
    elif as_numpy:
        train_ids = read_u32_array(d / "train.bin", tok.vocab_size)
        val_ids = read_u32_array(d / "val.bin", tok.vocab_size)
    else:
        train_ids = _read_u32(d / "train.bin")
        val_ids = _read_u32(d / "val.bin")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return tok, train_ids, val_ids, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare cached binary token streams for MiniBrain Step 3/4/5.")
    parser.add_argument(
        "--dataset",
        default="starter",
        choices=["starter", "local", "code", "wiki-ko", "wiki-en", "hf"],
    )
    parser.add_argument("--out", type=Path, required=True, help="Output cache directory")
    parser.add_argument("--corpus", type=Path, default=None, help="Input file or dir when --dataset local or code")
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--bpe-sample-bytes", type=int, default=0, help="Sample prefix bytes for fast BPE training (0=all)")
    parser.add_argument("--hf-dataset", default=None, help="HF dataset repo ID when --dataset hf")
    parser.add_argument("--hf-config", default=None)
    parser.add_argument("--hf-split", default="train")
    parser.add_argument("--hf-text-field", default="text")
    parser.add_argument("--hf-max-docs", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--wiki-articles", type=int, default=60)
    parser.add_argument(
        "--pretok",
        choices=["legacy", "gpt2"],
        default="legacy",
        help="pre-tokenizer: legacy (default, unchanged) or gpt2 (GPT-2 regex; needed for the exact tokenization in llama.cpp / GGUF)",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Reuse this bpe.json instead of training a tokenizer (to keep training a model on new data); --vocab-size/--pretok are then ignored",
    )
    args = parser.parse_args(argv)

    try:
        info = _prepare_from_args(args)
    except DataFetchError as err:
        print(err.message, file=sys.stderr, flush=True)
        return EXIT_NETWORK
    except DiskFullError as err:
        print(err.message, file=sys.stderr, flush=True)
        return EXIT_DISK_FULL
    print(f"DATA_DIR={info['out_dir']}")
    print(f"DATASET={info['dataset']}")
    print(f"DOCS_COLLECTED={info['docs_collected']}")
    print(f"RAW_BYTES={info['raw_bytes']}")
    print(f"VOCAB_SIZE={info['vocab_size']}")
    print(f"TRAIN_TOKENS={info['train_tokens']}")
    print(f"VAL_TOKENS={info['val_tokens']}")
    print(f"VAL_BYTES={info['val_bytes']}")
    print(f"ELAPSED_SEC={info['elapsed_sec']:.2f}")
    return 0


def _prepare_from_args(args: argparse.Namespace) -> dict[str, Any]:
    info = prepare_dataset(
        out_dir=args.out,
        dataset=args.dataset,
        corpus=args.corpus,
        vocab_size=args.vocab_size,
        seed=args.seed,
        val_ratio=args.val_ratio,
        wiki_articles=args.wiki_articles,
        bpe_sample_bytes=args.bpe_sample_bytes,
        hf_dataset=args.hf_dataset,
        hf_config=args.hf_config,
        hf_split=args.hf_split,
        hf_text_field=args.hf_text_field,
        hf_max_docs=args.hf_max_docs,
        verbose=True,
        pretok=args.pretok,
        tokenizer_path=args.tokenizer,
    )
    return info


if __name__ == "__main__":
    from .cli_common import make_stdio_safe

    make_stdio_safe()
    sys.exit(main())
