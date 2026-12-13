#!/usr/bin/env python3
"""Privacy / secret audit for a repository that is about to become public (standard library only).

    python scripts/audit_public.py              # scan every tracked file (`git ls-files`)
    python scripts/audit_public.py --history    # also scan commit metadata and every line ever added
    python scripts/audit_public.py --root PATH  # audit another checkout
    python scripts/audit_public.py --include-untracked   # also files not yet added to git (before the first commit)

Looks for: e-mail addresses (also `%40` and `[at]` spellings), GitHub / Hugging Face / OpenAI / AWS / Slack / Google
API-key style tokens, absolute home paths (/Users/<name>, /home/<name>, C:\\Users\\<name>), private-key blocks,
Google Drive / Colab file ids (notebook provenance), and names of private repositories.
Exit code 1 when anything is found, 0 when clean. Findings are MASKED in the output (the audit must not copy the secret it
finds into your terminal or CI log): only location and kind are exact, a token shows its prefix kind (`sk-***`), an
e-mail is just `<email>`. Only the exact fixtures listed in ALLOW_VALUES are allowed; there is no file-wide allowlist.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Iterator, NamedTuple

_DOMAIN = r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@" + _DOMAIN)
EMAIL_OBFUSCATED_RE = re.compile(r"[A-Za-z0-9._+-]+(?:%40|\s?\[at\]\s?|\s?\(at\)\s?)" + _DOMAIN, re.IGNORECASE)
TOKEN_RES = [
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b"),  # GitHub classic tokens
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b"),  # GitHub fine-grained
    re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),  # Hugging Face
    re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}"),  # OpenAI / Anthropic style
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),  # AWS access key id
    re.compile(r"\bxox[abprso]-[A-Za-z0-9-]{10,}"),  # Slack
    re.compile(r"\bxoxe(?:\.xox[a-z])?-[A-Za-z0-9-]{10,}"),  # Slack refresh / config tokens
    re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}"),  # GitLab personal access token
    re.compile(r"\bnpm_[A-Za-z0-9]{36}\b"),  # npm token
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),  # JWT
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),  # Google API key
]
TOKEN_PREFIX_RE = re.compile(r"^(?:ghp_|gho_|ghu_|ghs_|ghr_|github_pat_|hf_|sk-ant-|sk-proj-|sk-|AKIA|ASIA|xoxe\.xox[a-z]-|xox[a-z]-|AIza|glpat-|npm_|eyJ)")
DRIVE_ID_RES = [
    re.compile(r'"file_id"\s*:\s*"[A-Za-z0-9_-]{15,}"'),  # Colab/Jupyter provenance
    re.compile(r"drive\.google\.com/(?:file/d/|drive/(?:u/\d+/)?folders/|open\?id=)[A-Za-z0-9_-]{15,}"),
    re.compile(r"colab\.research\.google\.com/drive/[A-Za-z0-9_-]{15,}"),
]
PRIVATE_NAME_RES = [re.compile(r"claude[-_ ]?config", re.IGNORECASE)]  # private repositories that must not be named in public files
PRIVATE_KEY_RE = re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----")
HOME_PATH_RES = [
    re.compile(r"/Users/([A-Za-z0-9._-]+)"),
    re.compile(r"/home/([A-Za-z0-9._-]+)"),
    re.compile(r"[A-Za-z]:\\+Users\\+([A-Za-z0-9._ -]+)"),
    re.compile(r"\\\\+[^\\\s/]+\\+[^\\\s/]+\\+Users\\+([A-Za-z0-9._ -]+)"),  # UNC: \\host\share\Users\<name>
    re.compile(r"(?<![\w.~-])(/root)(?=/)"),  # root's home
]

# Generic placeholders and platform system noreply addresses are not personal data.
ALLOW_EMAILS = {"test@example.com", "noreply@anthropic.com", "noreply@github.com"}
ALLOW_EMAIL_DOMAINS = ("example.com", "example.org", "example.net", "users.noreply.github.com")  # and their subdomains
ALLOW_EMAIL_SUFFIXES = (".invalid", ".test", ".localhost", ".example")
ALLOW_HOME_NAMES = {"you", "yourname", "username", "name"}  # obvious placeholders only; a real-looking name is a finding

# Exact (path, kind, value) fixtures that are allowed. Nothing else in these files is, and a changed value is a new finding.
ALLOW_VALUES: set[tuple[str, str, str]] = {
    ("tests/test_step5_scale_and_posttrain.py", "token", "sk-" + "testSecretKey1234567890abcdef"),  # fake key the export filter must remove
}
BINARY_EXT = {".pt", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".zip", ".gz", ".npz", ".safetensors", ".gguf", ".bin"}


class Finding(NamedTuple):
    where: str
    kind: str
    masked: str
    key: str = ""  # the raw value: only used to tell findings apart, never printed


def safe_where(text: str) -> str:
    """A path / ref name that is safe to print: if it contains an e-mail, token, home path ... only a hash is shown."""
    kinds = sorted({k for k, _ in scan_text(text)})
    if not kinds:
        return text
    return f"<flagged-name {'+'.join(kinds)} #{hashlib.sha256(text.encode('utf-8', 'surrogateescape')).hexdigest()[:8]}>"


def scan_name(text: str, where_label: str) -> list[Finding]:
    """Findings for a file path, branch or tag name (the name itself, not its content)."""
    return [Finding(where_label, kind, _mask(kind, raw), raw) for kind, raw in scan_text(text)]


def _mask(kind: str, text: str) -> str:
    if kind == "email":
        return "<email>"
    if kind in ("drive-id", "private-name"):
        return f"<{kind}>"
    if kind == "home-path":
        for rx in HOME_PATH_RES:
            m = rx.search(text)
            if m:
                return text[: m.start(1)] + "<redacted>"
        return "<redacted>"
    m = TOKEN_PREFIX_RE.match(text)
    return (m.group(0) if m else "") + "***"


def _email_ok(addr: str) -> bool:
    a = addr.lower()
    if a.startswith("x-access-token@"):  # URL userinfo placeholder (https://x-access-token@host/...), not an address
        return True
    if a in ALLOW_EMAILS:
        return True
    domain = a.rpartition("@")[2]
    return any(domain == d or domain.endswith("." + d) for d in ALLOW_EMAIL_DOMAINS) or domain.endswith(ALLOW_EMAIL_SUFFIXES)


def scan_text(text: str) -> Iterator[tuple[str, str]]:
    """Yield (kind, raw match) for every issue in `text` (before the path allowlist)."""
    for m in EMAIL_RE.finditer(text):
        if not _email_ok(m.group(0)):
            yield "email", m.group(0)
    for m in EMAIL_OBFUSCATED_RE.finditer(text):
        addr = re.sub(r"%40|\s?\[at\]\s?|\s?\(at\)\s?", "@", m.group(0), flags=re.IGNORECASE)
        if not _email_ok(addr):
            yield "email", m.group(0)
    for rx in DRIVE_ID_RES:
        for m in rx.finditer(text):
            yield "drive-id", m.group(0)
    for rx in PRIVATE_NAME_RES:
        for m in rx.finditer(text):
            yield "private-name", m.group(0)
    for rx in TOKEN_RES:
        for m in rx.finditer(text):
            yield "token", m.group(0)
    for m in PRIVATE_KEY_RE.finditer(text):
        yield "private-key", m.group(0)
    for rx in HOME_PATH_RES:
        for m in rx.finditer(text):
            if m.group(1).lower() not in ALLOW_HOME_NAMES:
                yield "home-path", m.group(0)


def allowed(path: str, kind: str, raw: str) -> bool:
    return (path, kind, raw) in ALLOW_VALUES


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=False)


def decode_text(data: bytes) -> str | None:
    """Text of a file, or None for binary. UTF-16 (BOM, or NUL in every other byte) is decoded instead of skipped."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", "replace")
    head = data[:4096]
    if b"\0" in head:
        if len(head) >= 4 and head[1::2].count(0) > len(head) // 4:
            return data.decode("utf-16-le", "replace")
        if len(head) >= 4 and head[0::2].count(0) > len(head) // 4:
            return data.decode("utf-16-be", "replace")
        return None
    return data.decode("utf-8", "replace")


def scan_tree(root: Path, include_untracked: bool = False) -> tuple[list[Finding], int]:
    """Scan every tracked file (plus untracked, non-ignored ones on request). Returns (findings, allowlisted hit count)."""
    proc = _git(root, "ls-files", "-z", *(["--cached", "--others", "--exclude-standard"] if include_untracked else []))
    if proc.returncode != 0:
        raise SystemExit(f"git ls-files failed: {proc.stderr.decode(errors='replace').strip()}")
    findings: list[Finding] = []
    skipped = 0
    for rel in filter(None, proc.stdout.decode("utf-8", "surrogateescape").split("\0")):
        shown = safe_where(rel)
        findings += scan_name(rel, f"path {shown}")
        path = root / rel
        if path.suffix.lower() in BINARY_EXT or not path.is_file():
            continue
        text = decode_text(path.read_bytes())
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for kind, raw in scan_text(line):
                if allowed(rel, kind, raw):
                    skipped += 1
                else:
                    findings.append(Finding(f"{shown}:{lineno}", kind, _mask(kind, raw), raw))
    return findings, skipped


def _unquote_git_path(p: str) -> str:
    """Undo git's C-style quoting of unusual path names (`"a\\tb"`), best effort; also drops the TAB git appends after spaces."""
    p = p.rstrip("\t")
    if len(p) >= 2 and p[0] == '"' and p[-1] == '"':
        try:
            return p[1:-1].encode("latin-1", "backslashreplace").decode("unicode_escape").encode("latin-1", "replace").decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            return p[1:-1]
    return p


def _run_git(root: Path, *args: str) -> str:
    proc = _git(root, "-c", "core.quotepath=false", *args)
    if proc.returncode != 0:
        raise SystemExit(f"git {args[0]} failed: {proc.stderr.decode(errors='replace').strip()}")
    return proc.stdout.decode("utf-8", "replace")


def scan_history(root: Path, rev_range: str | None = None) -> tuple[list[Finding], int]:
    """Scan history: author/committer names+emails, messages, branch/tag names, annotated-tag messages and tagger e-mails,
    file names, every line ever added (merge-only additions included, via `--cc`) and UTF-16 blobs.

    `rev_range` (e.g. `origin/main..HEAD`) limits the commit walk, for pull requests and pushes; default: every ref."""
    findings: list[Finding] = []
    skipped = 0
    revs = [rev_range] if rev_range else ["--all"]

    for rec in _run_git(root, "log", *revs, "--format=%H%x00%an%x00%ae%x00%cn%x00%ce%x00%B%x01").split("\x01"):
        rec = rec.strip("\n")
        if not rec:
            continue
        sha, *fields = rec.split("\0")
        labels = ("author-name", "author-email", "committer-name", "committer-email", "message")
        for i, field in enumerate(fields):
            label = labels[i] if i < len(labels) else "message"
            for kind, raw in scan_text(field):
                findings.append(Finding(f"commit {sha[:8]} {label}", kind, _mask(kind, raw), raw))

    if not rev_range:  # refs and annotated tags are only meaningful for a whole-repository audit
        refs = _run_git(root, "for-each-ref", "--format=%(refname)%00%(taggername)%00%(taggeremail)%00%(contents)%01")
        for rec in refs.split("\x01"):
            rec = rec.strip("\n")
            if not rec:
                continue
            ref, *fields = rec.split("\0")
            findings += scan_name(ref, f"ref {safe_where(ref)}")
            for label, field in zip(("tagger-name", "tagger-email", "tag-message"), fields):
                for kind, raw in scan_text(field):
                    findings.append(Finding(f"ref {safe_where(ref)} {label}", kind, _mask(kind, raw), raw))

    # new blob id of every added/modified file, to read files that git shows only as "Binary files differ" (UTF-16)
    blobs: dict[tuple[str, str], str] = {}
    sha = ""
    for line in _run_git(root, "log", *revs, "--no-renames", "--raw", "--no-abbrev", "--format=%x00%H").splitlines():
        if line.startswith("\0"):
            sha = line[1:9]
        elif line.startswith(":") and "\t" in line:
            meta, _, name = line.partition("\t")
            name = _unquote_git_path(name)
            findings += scan_name(name, f"history {sha} path {safe_where(name)}")
            fields = meta.split()
            if fields and fields[-1][:1] in "AM":
                blobs[(sha, name)] = fields[3]

    diff = _run_git(root, "log", *revs, "--cc", "-p", "-U0", "--no-color", "--no-renames", "--format=%x00%H")
    sha, path, in_hunk, combined = "", "", False, False
    for line in diff.splitlines():
        if line.startswith("\0"):
            sha, path, in_hunk = line[1:9], "", False
            continue
        if line.startswith("diff "):
            in_hunk = False
            continue
        if line.startswith("@@"):
            in_hunk, combined = True, line.startswith("@@@")
            continue
        if not in_hunk:
            if line.startswith("+++ "):
                path = "" if line.startswith("+++ /dev/null") else _unquote_git_path(line[4:])
                path = path[2:] if path.startswith("b/") else path
            elif line.startswith("Binary files ") and line.endswith(" differ"):
                name = _unquote_git_path(line[len("Binary files "):-len(" differ")].rpartition(" and ")[2])
                name = name[2:] if name.startswith("b/") else name
                blob = blobs.get((sha, name))
                if blob:
                    data = _git(root, "cat-file", "blob", blob).stdout
                    text = decode_text(data) if Path(name).suffix.lower() not in BINARY_EXT else None
                    if text is not None:
                        for kind, raw in scan_text(text):
                            findings.append(Finding(f"history {sha} {safe_where(name)} (binary-diff blob)", kind, _mask(kind, raw), raw))
            continue
        # content line: a plain diff marks added lines with "+", a combined (merge) diff with "++" (new in the result)
        added = line.startswith("++") if combined else line.startswith("+")
        if added:
            for kind, raw in scan_text(line[2:] if combined else line[1:]):
                if allowed(path, kind, raw):
                    skipped += 1
                else:
                    findings.append(Finding(f"history {sha} {safe_where(path)}", kind, _mask(kind, raw), raw))
    return findings, skipped


def _dedupe(items: Iterable[Finding]) -> list[Finding]:
    seen: set[Finding] = set()
    out: list[Finding] = []
    for f in items:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit a repository for e-mails, tokens, home paths and private keys.")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="repository root (default: this checkout)")
    ap.add_argument("--include-untracked", action="store_true", help="also scan files that are not tracked yet (not ignored by .gitignore)")
    ap.add_argument("--history", action="store_true", help="also scan commit metadata and all added lines in history")
    ap.add_argument("--history-range", metavar="A..B", help="like --history but only for the commits in this git revision range (e.g. origin/main..HEAD)")
    args = ap.parse_args(argv)
    root = args.root.resolve()

    tree, tree_skipped = scan_tree(root, args.include_untracked)
    findings = _dedupe(tree)
    skipped = tree_skipped
    if args.history or args.history_range:
        hist, hist_skipped = scan_history(root, args.history_range)
        findings += _dedupe(hist)
        skipped += hist_skipped
    for f in findings:
        print(f"FINDING {f.kind}: {f.where}: {f.masked}")
    counts: dict[str, int] = {}
    for f in findings:
        counts[f.kind] = counts.get(f.kind, 0) + 1
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none"
    print(f"AUDIT_FINDINGS={len(findings)} ({summary}) allowlisted_hits={skipped} history={args.history_range or ('yes' if args.history else 'no')}")
    return 1 if findings else 0


def _stdio_safe() -> None:
    """Never crash on a console that cannot encode a character (only the error handler changes, not the encoding)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="replace")
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    _stdio_safe()
    sys.exit(main())
