"""Local Wikipedia lookup for Nouslet: find the article a question names and put its lead in the prompt.

A small model cannot memorize hundreds of thousands of facts, but it can copy a definition from text it is
shown. SFT records made with `posttrain_data --wiki-context-examples` teach that format; this module builds
the same prompt at answer time from an index kept on the device.

    python -m minibrain.wiki_rag build --articles train_articles.jsonl val_articles.jsonl --out wiki_index.jsonl
    python -m minibrain.wiki_rag ask --index wiki_index.jsonl --model high_chat_q4.gguf --question "폴리에틸렌이 뭐야?"

The lookup is exact: the longest article title that appears in the question. No title found means the
question goes to the model as it is (and the model answers from memory, which is often wrong). With an
article found, `ask` makes the runtime copy-only (`minibrain-rs run --copy-from`): the model picks the
passage and where to stop, and the words come from the article, so they cannot be misspelled."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from .posttrain_data import (
    CHAT_SYSTEM_PROMPT,
    _wiki_title,
    format_chat_prompt,
    format_context_question,
    read_wiki_jsonl,
    wiki_context_passage,
)

MIN_NAME_CHARS = 2
MAX_NAME_CHARS = 60
_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")


def build_index(records: Any) -> dict[str, str]:
    """name -> lead passage; the first article with a given name wins."""
    index: dict[str, str] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        title, text = rec.get("title"), rec.get("text")
        if not isinstance(title, str) or not isinstance(text, str):
            continue
        name = _wiki_title(title)
        if not MIN_NAME_CHARS <= len(name) <= MAX_NAME_CHARS or name in index:
            continue
        passage = wiki_context_passage(text)
        if passage:
            index[name] = passage
    return index


def save_index(index: dict[str, str], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for name, passage in index.items():
            fh.write(json.dumps({"name": name, "passage": passage}, ensure_ascii=False) + "\n")


def load_index(path: str | Path) -> WikiIndex:
    index: dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                index.setdefault(row["name"], row["passage"])
    return WikiIndex(index)


# What may follow a Korean title inside the same word: particles and short endings ("폴리에틸렌이", "서울은").
_KO_TAILS = frozenset(
    "이 가 은 는 을 를 의 에 란 이란 이야 야 이에요 예요 이라는 라는 와 과 도 로 으로 에서 이랑 랑 에게 께 이고 고 "
    "이지 지 이니 니 이며 며 에는 에도 이다 다 하고".split()
)
_TRIM = "?!.,~·\"'()[] "


_EN_ASK_RE = re.compile(
    r"^\s*(?:what|who|where)\s+(?:is|are|was|were)\s+(?:an?\s+|the\s+)?(.+?)[\s?.!]*$"
    r"|^\s*(?:tell\s+me\s+about|explain|describe|define)\s+(?:an?\s+|the\s+)?(.+?)[\s?.!]*$",
    re.IGNORECASE,
)


def _key(name: str) -> str:
    return name.casefold()


def _ok_edges(q: str, start: int, end: int) -> bool:
    before = q[start - 1] if start > 0 else " "
    if before.isalnum():
        return False  # the match starts inside a word
    rest = q[end:]
    tail = rest.split(" ", 1)[0].strip(_TRIM) if rest[:1] not in ("", " ") else ""
    if not tail:
        return True
    return bool(_HANGUL_RE.search(q[end - 1])) and tail in _KO_TAILS


def find_articles(question: str, index: dict[str, str], k: int = 1) -> list[tuple[str, str]]:
    """Up to `k` (name, passage) pairs for the longest titles that appear in `question` as whole words
    (a Korean title may carry a particle: "서울은"), longest first. Latin titles match without case."""
    q = question.strip()
    if not _HANGUL_RE.search(q):
        m = _EN_ASK_RE.match(q)
        if m:
            q = m.group(1) or m.group(2)  # search only the subject of "What is X?" / "Tell me about X."
    keys = getattr(index, "_casefold_keys", None)
    if keys is None:
        keys = {}
        for name in index:
            keys.setdefault(_key(name), name)
    found: list[tuple[int, int, str]] = []
    for start in range(len(q)):
        for end in range(min(len(q), start + MAX_NAME_CHARS), start + MIN_NAME_CHARS - 1, -1):
            name = keys.get(_key(q[start:end]))
            if name is not None and _ok_edges(q, start, end):
                found.append((end - start, start, name))
                break
    found.sort(key=lambda t: (-t[0], t[1]))
    out: list[tuple[str, str]] = []
    for _, _, name in found:
        if any(name in kept for kept, _ in out):
            continue  # a shorter title inside one already chosen
        out.append((name, index[name]))
        if len(out) >= k:
            break
    return out


class WikiIndex(dict):
    """dict name -> passage that keeps its case-folded lookup table (build once, ask many times)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._casefold_keys: dict[str, str] = {}
        for name in self:
            self._casefold_keys.setdefault(_key(name), name)


def question_lang(question: str) -> str:
    return "ko" if _HANGUL_RE.search(question) else "en"


# A lookup is only for "what is X" questions: greetings, small talk and questions about the assistant itself
# ("안녕하세요", "너는 누구야?", "Who are you?") must not pull in an article that happens to share the words.
_KO_ASK_CUES = ("뭐야", "뭐예요", "뭐에요", "뭔가요", "뭐지", "뭐니", "무엇", "알려", "설명", "이란", "란?", "란 ", "뜻",
                "누구", "어떤 곳", "어디야", "어디에")
_KO_SELF_RE = re.compile(r"(^|\s)(너|넌|너는|니가|네가|당신|누슬렛|Nouslet)(\s|$|[은는이가의?])", re.IGNORECASE)
_EN_SELF_SUBJECTS = frozenset("you yourself u nouslet it this that me i we they he she".split())


def is_lookup_question(question: str) -> bool:
    """True for a question that asks what or who something is (the only kind the lookup answers)."""
    q = question.strip()
    if not q:
        return False
    if _HANGUL_RE.search(q):
        return any(c in q for c in _KO_ASK_CUES) and not _KO_SELF_RE.search(q)
    m = _EN_ASK_RE.match(q)
    if not m:
        return False
    subject = (m.group(1) or m.group(2) or "").strip().casefold()
    return bool(subject) and subject not in _EN_SELF_SUBJECTS


def build_user_turn(question: str, index: dict[str, str], k: int = 1) -> tuple[str, list[str]]:
    """The user message for the model and the names of the articles put in it (empty: no article found,
    or the question is not one the lookup answers)."""
    if not is_lookup_question(question):
        return question, []
    hits = find_articles(question, index, k=k)
    if not hits:
        return question, []
    return format_context_question(question, [p for _, p in hits], question_lang(question)), [n for n, _ in hits]


END_MARK = "<|im_end|>"


def copy_constrained_generate(model: Any, tok: Any, prompt_ids: list[int], reference: str,
                              max_new_tokens: int = 96, top_k: int = 64, start: str = "passage") -> str:
    """Greedy decoding that may only copy: the answer must stay a contiguous piece of `reference` (bytes) that starts where one of its passages (or, with `start="sentence"`, sentences) starts, and
    may end with the turn's end mark once it has reached a sentence end. The model's best allowed token wins:
    first among its `top_k` choices, else among the whole vocabulary, so the model still picks where the answer
    starts, which way it goes and where it stops, but cannot misspell what it copies.

    A small model copies a definition with slips ("블루레이" -> "모레이..."); this removes the slips but not a
    wrong choice of sentence. Torch only (the Rust runtime has no such mode yet)."""
    import torch

    from .model_torch import DecodeCache

    ref = reference.encode("utf-8")
    end = END_MARK.encode("utf-8")
    sentence_ends = (b".", "다.".encode("utf-8"), "요.".encode("utf-8"))
    # The answer starts where a passage (one per line; its first sentence is the definition) or, with
    # start="sentence", any sentence of the reference starts, never in the middle of a word.
    pattern = rb"\n" if start == "passage" else rb"(?:\.\s+|\n)"
    starts = sorted({0} | {m.end() for m in re.finditer(pattern, ref)})
    vocab = [tok.token_bytes.get(i, b"") for i in range(model.cfg.vocab_size)]
    out = b""
    in_end = b""

    def allowed(t: int) -> bool:
        b = vocab[t]
        if not b:
            return False
        if in_end or out.rstrip().endswith(sentence_ends):
            if end.startswith(in_end + b):
                return True
            if in_end:
                return False
        piece = out + b
        return any(ref.startswith(piece, st) for st in starts)

    cache = DecodeCache(model.cfg)
    ids = torch.tensor([prompt_ids])
    if ids.size(1) >= model.cfg.block_size:
        raise ValueError("prompt does not fit the model's context")
    with torch.no_grad():
        logits = model.forward_cached(ids, cache)
        for _ in range(max_new_tokens):
            if len(prompt_ids) + _ >= model.cfg.block_size:
                break
            row = logits[0, -1].float()
            pick = next((t for t in torch.topk(row, top_k).indices.tolist() if allowed(t)), None)
            if pick is None:
                ok = [t for t in range(len(vocab)) if allowed(t)]
                if not ok:
                    break
                pick = max(ok, key=lambda t: float(row[t]))
            b = vocab[pick]
            if in_end or (end.startswith(in_end + b) and out.rstrip().endswith(sentence_ends)
                          and not any(ref.startswith(out + b, st) for st in starts)):
                in_end += b
                if in_end == end:
                    break
            else:
                out += b
            logits = model.forward_cached(torch.tensor([[pick]]), cache)
    return out.decode("utf-8", errors="ignore").strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local Wikipedia lookup for Nouslet answers")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="Make an index from titled article JSONL files (scripts/kowiki_corpus.py output)")
    b.add_argument("--articles", type=Path, nargs="+", required=True)
    b.add_argument("--out", type=Path, required=True)
    for name in ("prompt", "ask"):
        p = sub.add_parser(name)
        p.add_argument("--index", type=Path, required=True)
        p.add_argument("--question", required=True)
        p.add_argument("--k", type=int, default=1, help="Articles to put in the prompt (default 1)")
        p.add_argument("--system", default=CHAT_SYSTEM_PROMPT)
        if name == "ask":
            p.add_argument("--model", type=Path, required=True, help="Nouslet GGUF")
            p.add_argument("--runtime", type=Path, default=Path("rust/target/release/minibrain-rs"))
            p.add_argument("--max-tokens", type=int, default=96)
            p.add_argument("--free", action="store_true",
                           help="Let the model write freely instead of copying from the found article")
    args = parser.parse_args(argv)
    if args.cmd == "build":
        index: dict[str, str] = {}
        for path in args.articles:
            for name, passage in build_index(read_wiki_jsonl(path)).items():
                index.setdefault(name, passage)
        save_index(index, args.out)
        print(f"WIKI_INDEX={args.out} ARTICLES={len(index)}")
        return 0
    index = load_index(args.index)
    turn, names = build_user_turn(args.question, index, k=args.k)
    print(f"WIKI_HITS={','.join(names) if names else '-'}", file=sys.stderr)
    prompt = format_chat_prompt(turn, args.system)
    if args.cmd == "prompt":
        print(prompt)
        return 0
    cmd = [str(args.runtime), "run", "--model", str(args.model), "--prompt", prompt,
           "--max-tokens", str(args.max_tokens), "--temperature", "0"]
    if names and not args.free:
        cmd += ["--copy-from", "\n".join(index[n] for n in names)]
    done = subprocess.run(cmd, check=False, capture_output=True, text=True)
    print(done.stdout.split(END_MARK)[0].strip())  # free decoding can write the end mark as text
    if done.returncode != 0:
        print(done.stderr.strip(), file=sys.stderr)
    return done.returncode


if __name__ == "__main__":
    raise SystemExit(main())
