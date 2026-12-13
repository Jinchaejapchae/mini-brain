"""scripts/audit_public.py: finds e-mails, tokens, home paths and private keys; allowlist; masking; --history; exit codes."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit_public", ROOT / "scripts" / "audit_public.py")
audit = importlib.util.module_from_spec(spec)
sys.modules["audit_public"] = audit
spec.loader.exec_module(audit)

# fixtures are assembled at run time so this file itself contains no secret-looking literal
GH = "ghp_" + "a1B2" * 9
HF = "hf_" + "x" * 34
OAI = "sk-" + "proj-" + "Z9" * 15
AWS = "AKIA" + "ABCDEFGHIJKLMNOP"
KEY = "-----BEGIN " + "RSA PRIVATE KEY-----"
MAIL = "jane.doe" + "@" + "corp-mail.io"
MAIL2 = "bob.smith" + "@" + "other-corp.io"
HOME_LINUX = "/home/" + "alice/projects"
HOME_MAC = "/Users/" + "bob/Desktop"
SLACK = "xox" + "b-" + "1234567890-abcdefghij"
GOOGLE = "AI" + "za" + "A" * 35
PRIVATE_REPO = "claude" + "-config"
DRIVE_ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
GITLAB = "glpat" + "-" + "A1b2C3d4E5f6G7h8I9j0"
NPM = "npm" + "_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
JWT = "ey" + "J" + "hbGciOiJIUzI1NiJ9" + "." + "ey" + "J" + "zdWIiOiIxMjM0NTY3ODkwIn0" + "." + "abcdefghijklmnop"
SLACK_E = "xo" + "xe-1-" + "abcdefghijklmnop"
ROOT_HOME = "/ro" + "ot/.ssh"
UNC = "\\\\" + "fileserver" + "\\" + "share" + "\\" + "Users" + "\\" + "dave"
HOME_WIN = "C:" + "\\Users\\" + "carol\\Documents"


def _git(cwd: Path, *args: str, env: dict | None = None) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, env=env)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.name", "Tester")
    _git(tmp_path, "config", "user.email", "tester@example.com")
    return tmp_path


def _commit(repo: Path, files: dict[str, str], msg: str = "c") -> None:
    for name, text in files.items():
        p = repo / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", msg)


@pytest.mark.parametrize(
    "text,kind",
    [
        (f"contact {MAIL}", "email"),
        (f"token = {GH}", "token"),
        (f"HF_TOKEN={HF}", "token"),
        (f"key: {OAI}", "token"),
        (f"aws {AWS}", "token"),
        (KEY, "private-key"),
        (f"key {SLACK}", "token"),
        (f"key {GOOGLE}", "token"),
        (f"key {GITLAB}", "token"),
        (f"key {NPM}", "token"),
        (f"jwt {JWT}", "token"),
        (f"key {SLACK_E}", "token"),
        (f"cat {ROOT_HOME}", "home-path"),
        (f"open {UNC}", "home-path"),
        ("mail jane.doe" + "%40" + "corp-mail.io", "email"),
        ("mail jane.doe" + " [at] " + "corp-mail.io", "email"),
        ("mail jane.doe" + "(at)" + "corp-mail.io", "email"),
        (f'"provenance": [{{"file_id": "{DRIVE_ID}"}}]', "drive-id"),
        (f"https://drive.google.com/file/d/{DRIVE_ID}/view", "drive-id"),
        (f"https://colab.research.google.com/drive/{DRIVE_ID}", "drive-id"),
        (f"see ~/{PRIVATE_REPO}/tools", "private-name"),
        ("/home/" + "user/x", "home-path"),  # a real-looking name is flagged even when it is generic
        ("/Users/" + "me/x", "home-path"),
        (f"path {HOME_LINUX}", "home-path"),
        (f"path {HOME_MAC}", "home-path"),
        (f"path {HOME_WIN}", "home-path"),
        ("contact someone" + "@" + "github.com", "email"),
    ],
)
def test_scan_text_detects(text, kind):
    assert kind in {k for k, _ in audit.scan_text(text)}


@pytest.mark.parametrize(
    "text",
    [
        "git config user.email test@example.com",
        "someone@mail.example.com",
        "someone@build.example.org",
        "Co-Authored-By: Claude <noreply@anthropic.com>",
        "GitHub <noreply@github.com>",
        "12345+someone@users.noreply.github.com",
        "~/mini-brain/.venv/bin/python and /home/you/x and /Users/you/x",
        "ghp_[A-Za-z0-9]{20,} is a regex, not a token",
        "https://x-access-token@",
        "https://x-access-token@github.com/owner/repo.git",
        "-----BEGIN [A-Z ]*PRIVATE KEY-----",
    ],
)
def test_scan_text_ignores_placeholders(text):
    assert list(audit.scan_text(text)) == []


def test_clean_repo_exit_0(repo, capsys):
    _commit(repo, {"a.py": "print('hi')\n", "README.md": "no secrets here\n"})
    assert audit.main(["--root", str(repo), "--history"]) == 0
    assert "AUDIT_FINDINGS=0" in capsys.readouterr().out


def test_findings_exit_1_and_are_masked(repo, capsys):
    _commit(repo, {"cfg.txt": f"mail {MAIL}\ntoken {GH}\nhome {HOME_LINUX}\n{KEY}\n"})
    assert audit.main(["--root", str(repo)]) == 1
    out = capsys.readouterr().out
    for kind in ("email", "token", "home-path", "private-key"):
        assert f"FINDING {kind}: cfg.txt:" in out
    for secret in (MAIL, GH, "alice", "jane.doe", GH[:6], "corp-mail"):
        assert secret not in out, "findings must be masked in the output"
    assert "ghp_***" in out and "<email>" in out


def test_allowlist_is_exact_value_not_whole_file(repo, capsys, monkeypatch):
    _commit(repo, {"fixture.txt": f"fake {GH}\n"})
    assert audit.main(["--root", str(repo)]) == 1
    capsys.readouterr()
    monkeypatch.setattr(audit, "ALLOW_VALUES", {("fixture.txt", "token", GH)})
    assert audit.main(["--root", str(repo)]) == 0
    assert "allowlisted_hits=1" in capsys.readouterr().out
    _commit(repo, {"fixture.txt": f"fake {GH}\nreal {HF}\n"})  # same file, another secret: still caught
    assert audit.main(["--root", str(repo)]) == 1
    monkeypatch.setattr(audit, "ALLOW_VALUES", {("fixture.txt", "email", GH)})  # wrong kind
    assert audit.main(["--root", str(repo)]) == 1


def test_include_untracked(repo, capsys):
    _commit(repo, {"a.txt": "clean\n"})
    (repo / "new.txt").write_text(f"token {GH}\n", encoding="utf-8")
    assert audit.main(["--root", str(repo)]) == 0
    capsys.readouterr()
    assert audit.main(["--root", str(repo), "--include-untracked"]) == 1
    assert "new.txt" in capsys.readouterr().out


def test_utf16_files_are_decoded(repo, capsys):
    p = repo / "u16.txt"
    p.write_bytes(("token " + GH + "\n").encode("utf-16"))
    q = repo / "u16le.txt"
    q.write_bytes(("mail " + MAIL + "\n").encode("utf-16-le"))  # no BOM
    _git(repo, "add", "-A")
    assert audit.main(["--root", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "u16.txt" in out and "u16le.txt" in out


def test_binary_files_are_skipped(repo):
    (repo / "blob.dat").write_bytes(b"\x00\x01\x02" * 400 + GH.encode())
    _git(repo, "add", "-A")
    assert audit.main(["--root", str(repo)]) == 0


def test_notebook_drive_id(repo, capsys):
    nb = '{"metadata": {"colab": {"provenance": [{"file_id": "%s", "timestamp": 1}]}}}\n' % DRIVE_ID
    _commit(repo, {"nb.ipynb": nb})
    assert audit.main(["--root", str(repo)]) == 1
    assert "FINDING drive-id: nb.ipynb" in capsys.readouterr().out


def test_history_sees_secret_added_in_a_renamed_and_modified_file(repo, capsys):
    body = "".join(f"line {i}\n" for i in range(40))
    _commit(repo, {"old_name.txt": body})
    _git(repo, "mv", "old_name.txt", "new_name.txt")
    (repo / "new_name.txt").write_text(body + f"token {GH}\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "rename and edit")
    _commit(repo, {"new_name.txt": body}, msg="scrub")
    assert audit.main(["--root", str(repo)]) == 0
    capsys.readouterr()
    assert audit.main(["--root", str(repo), "--history"]) == 1
    assert "history" in capsys.readouterr().out


def test_history_catches_removed_secret_and_author_metadata(repo, capsys):
    _commit(repo, {"a.txt": f"token {GH}\n"})
    _commit(repo, {"a.txt": "clean now\n"}, msg="remove secret")
    assert audit.main(["--root", str(repo)]) == 0  # working tree is clean ...
    capsys.readouterr()
    assert audit.main(["--root", str(repo), "--history"]) == 1  # ... history is not
    assert "history" in capsys.readouterr().out
    _git(repo, "config", "user.email", MAIL)
    _git(repo, "commit", "-q", "--allow-empty", "-m", "x")
    audit.main(["--root", str(repo), "--history"])
    out = capsys.readouterr().out
    assert "author-email" in out and MAIL not in out


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="not a git checkout (e.g. an sdist)")
def test_the_real_working_tree_is_clean():
    assert audit.main(["--root", str(ROOT)]) == 0


def test_same_line_different_values_are_not_merged(repo, capsys):
    _commit(repo, {"two.txt": f"a {GH} b {GITLAB}\n"})
    audit.main(["--root", str(repo)])
    out = capsys.readouterr().out
    assert out.count("FINDING token: two.txt:1") == 2  # ghp_*** and glpat-***
    assert "ghp_***" in out and "glpat-***" in out


def test_file_names_are_scanned_and_never_printed(repo, capsys):
    name = "report_" + MAIL + ".txt"
    _commit(repo, {name: "harmless\n", "my notes/한글 파일.txt": "harmless\n"})
    assert audit.main(["--root", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "FINDING email: path <flagged-name email #" in out
    assert MAIL not in out and "jane.doe" not in out
    # unusual (non-ASCII, spaces) names are read intact via -z and do not themselves cause findings
    assert "한글" not in out


def test_history_scans_names_in_history(repo, capsys):
    name = "x_" + MAIL + ".txt"
    _commit(repo, {name: "harmless\n"})
    _git(repo, "rm", "-q", name)
    _git(repo, "commit", "-q", "-m", "drop")
    assert audit.main(["--root", str(repo)]) == 0
    capsys.readouterr()
    assert audit.main(["--root", str(repo), "--history"]) == 1
    out = capsys.readouterr().out
    assert "history" in out and MAIL not in out


def _merge_with_secret_only_in_resolution(repo: Path) -> None:
    _commit(repo, {"cfg.txt": "value = base\n"})
    _git(repo, "branch", "-M", "main")
    _git(repo, "checkout", "-q", "-b", "side")
    _commit(repo, {"cfg.txt": "value = side\n"}, msg="side")
    _git(repo, "checkout", "-q", "main")
    _commit(repo, {"cfg.txt": "value = main\n"}, msg="main")
    merge = subprocess.run(["git", "merge", "side"], cwd=repo, capture_output=True)
    assert merge.returncode != 0  # conflict
    (repo / "cfg.txt").write_text(f"value = resolved\nkey = {OAI}\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "merge")
    _commit(repo, {"cfg.txt": "value = resolved\n"}, msg="scrub")


def test_history_sees_secret_added_only_by_a_merge_resolution(repo, capsys):
    _merge_with_secret_only_in_resolution(repo)
    assert audit.main(["--root", str(repo)]) == 0
    capsys.readouterr()
    assert audit.main(["--root", str(repo), "--history"]) == 1
    out = capsys.readouterr().out
    assert "FINDING token: history" in out and "sk-proj-***" in out and OAI not in out


def test_history_scans_annotated_tag_message_and_tagger(repo, capsys):
    _commit(repo, {"a.txt": "clean\n"})
    env = dict(__import__("os").environ, GIT_COMMITTER_NAME="Tagger", GIT_COMMITTER_EMAIL=MAIL)
    _git(repo, "tag", "-a", "v1", "-m", f"release notes, ask {MAIL2}", env=env)
    assert audit.main(["--root", str(repo)]) == 0
    capsys.readouterr()
    assert audit.main(["--root", str(repo), "--history"]) == 1
    out = capsys.readouterr().out
    assert "tagger-email" in out and "tag-message" in out
    assert MAIL not in out and MAIL2 not in out


def test_history_reads_utf16_blobs(repo, capsys):
    (repo / "u.txt").write_bytes(("token " + GH + "\n").encode("utf-16"))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "utf16")
    _commit(repo, {"u.txt": "clean\n"}, msg="scrub")
    assert audit.main(["--root", str(repo)]) == 0
    capsys.readouterr()
    assert audit.main(["--root", str(repo), "--history"]) == 1
    assert "binary-diff blob" in capsys.readouterr().out


def test_history_range_limits_the_commits(repo, capsys):
    _commit(repo, {"a.txt": f"token {GH}\n"}, msg="old leak")
    _commit(repo, {"a.txt": "clean\n"}, msg="scrub")
    _git(repo, "tag", "base")
    _commit(repo, {"b.txt": "fine\n"}, msg="new work")
    assert audit.main(["--root", str(repo), "--history-range", "base..HEAD"]) == 0
    capsys.readouterr()
    _commit(repo, {"c.txt": f"token {HF}\n"}, msg="new leak")
    assert audit.main(["--root", str(repo), "--history-range", "base..HEAD"]) == 1
    assert audit.main(["--root", str(repo), "--history"]) == 1
