"""Turnkey Unsloth + TRL Qwen3.5 SFT + GRPO fine-tuning & GGUF export for PocketPal AI / Qwen AI.app."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from minibrain.gguf_compat import (  # stdlib only, no torch
    GGUFError,
    is_mmproj,
    unfuse,
)
from minibrain.posttrain_data import (
    DEFAULT_SYSTEM_PROMPT,
    GRPO_GENERATOR_VERSION,
    concise_korean_reward,
    correctness_reward,
    format_reward,
    score_reasoning_response,
    write_grpo_jsonl,
    write_posttrain_jsonl,
    write_sft_jsonl,
)


def resolve_precision(precision: str, vram_gb: float) -> tuple[bool, str]:
    """Return (load_in_4bit, mode_label) respecting Unsloth Qwen3.5 quantization guidance."""
    if precision == "bf16":
        return False, "bf16"
    if precision == "4bit":
        return True, "4bit"
    if vram_gb >= 20.0:
        return False, "bf16"
    return True, "4bit_t4_fallback"


def _completion_to_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, list):
        parts: list[str] = []
        for msg in item:
            if isinstance(msg, dict) and msg.get("content") is not None:
                parts.append(str(msg["content"]))
        return "\n".join(parts)
    if isinstance(item, dict) and item.get("content") is not None:
        return str(item["content"])
    return str(item)


def build_trl_reward_funcs() -> list[Any]:
    """Build TRL GRPOTrainer-compatible verifiable reward callables backed by minibrain.posttrain_data."""

    def trl_format_reward(completions: list[Any], **kwargs: Any) -> list[float]:
        return [format_reward(_completion_to_text(c)) for c in completions]

    def trl_correctness_reward(
        completions: list[Any],
        answer: list[str] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        golds = answer or [""] * len(completions)
        return [
            correctness_reward(_completion_to_text(c), str(g))
            for c, g in zip(completions, golds)
        ]

    def trl_korean_style_reward(completions: list[Any], **kwargs: Any) -> list[float]:
        return [concise_korean_reward(_completion_to_text(c)) for c in completions]

    trl_format_reward.__name__ = "format_reward"
    trl_correctness_reward.__name__ = "correctness_reward"
    trl_korean_style_reward.__name__ = "concise_korean_reward"
    return [trl_format_reward, trl_correctness_reward, trl_korean_style_reward]


def _detect_gpu_caps() -> tuple[float, bool]:
    try:
        import torch

        if torch.cuda.is_available():
            vram = round(float(torch.cuda.get_device_properties(0).total_memory) / float(1024**3), 2)
            return vram, bool(torch.cuda.is_bf16_supported())
    except Exception:
        pass
    return 0.0, False


def resolve_finetune_target(
    requested_model: str,
    vram_gb: float,
    bf16_supported: bool,
) -> dict[str, Any]:
    """Resolve base model and step defaults by GPU tier (T4 falls back to fast native fp16 Qwen2.5-3B on auto)."""
    if requested_model == "auto":
        if bf16_supported and vram_gb >= 20.0:
            return {
                "base_model": "unsloth/Qwen3.5-4B",
                "sft_steps": 80,
                "grpo_steps": 40,
                "max_seq_length": 2048,
                "max_completion_length": 384,
            }
        return {
            "base_model": "unsloth/Qwen2.5-3B-Instruct",
            "sft_steps": 40,
            "grpo_steps": 20,
            "max_seq_length": 1024,
            "max_completion_length": 256,
        }
    if bf16_supported and vram_gb >= 20.0:
        return {
            "base_model": requested_model,
            "sft_steps": 120,
            "grpo_steps": 100,
            "max_seq_length": 2048,
            "max_completion_length": 512,
        }
    return {
        "base_model": requested_model,
        "sft_steps": 40,
        "grpo_steps": 20,
        "max_seq_length": 1024,
        "max_completion_length": 256,
    }


def _count_jsonl_rows(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


SYNTHETIC_MARKER = "posttrain_sources.json"
_PAIR_FILES = {"sft": ("train.jsonl", "valid.jsonl"), "grpo": ("grpo_train.jsonl", "grpo_valid.jsonl")}


def _file_sig(path: Path) -> dict[str, Any]:
    """Content signature (size + sha256, streamed). Independent of mtime, which Google Drive may truncate."""
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            size += len(chunk)
    return {"size": size, "sha256": h.hexdigest()}


def _read_synthetic_marker(d: Path) -> dict[str, dict[str, Any]]:
    try:
        raw = json.loads((d / SYNTHETIC_MARKER).read_text(encoding="utf-8"))
        syn = raw["synthetic"]
        return {k: v for k, v in syn.items() if k in _PAIR_FILES and isinstance(v, dict)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def _read_grpo_generator(d: Path) -> str | None:
    """Generator version recorded for the synthetic GRPO files (None = legacy marker without a version)."""
    try:
        raw = json.loads((d / SYNTHETIC_MARKER).read_text(encoding="utf-8"))
        gen = raw["grpo_generator"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return gen if isinstance(gen, str) and gen else None


def _write_synthetic_marker(
    d: Path, marker: dict[str, dict[str, Any]], grpo_generator: str | None = None
) -> bool:
    """Atomic (tmp file in the same dir + os.replace); a read-only dir only produces a WARNING, never a crash.
    Returns True when the marker is in its intended state on disk."""
    f = d / SYNTHETIC_MARKER
    tmp: Path | None = None
    try:
        if not marker:
            f.unlink(missing_ok=True)
            return True
        fd, tmp_name = tempfile.mkstemp(dir=d, prefix="posttrain_sources.", suffix=".tmp")
        tmp = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            doc: dict[str, Any] = {"synthetic": marker}
            if grpo_generator is not None and "grpo" in marker:
                doc["grpo_generator"] = grpo_generator
            fh.write(json.dumps(doc, indent=2, sort_keys=True))
        os.replace(tmp, f)
        return True
    except OSError as exc:
        print(
            f"WARNING: {f} 를 갱신하지 못했습니다(읽기 전용?) / could not update synthetic-data marker: {exc}",
            flush=True,
        )
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        return False


def _marker_matches(entry: Any, names: tuple[str, ...], cur: dict[str, dict[str, Any]]) -> str:
    """'match' (sha256 entry equal), 'migrate' (old size+mtime entry whose sizes match), or 'no'."""
    if not isinstance(entry, dict) or set(entry) != set(names):
        return "no"
    vals = [entry[n] for n in names]
    if all(isinstance(v, dict) and "sha256" in v for v in vals):
        return "match" if entry == cur else "no"
    if all(isinstance(v, list) and len(v) == 2 for v in vals):  # old format: [size, mtime_ns]
        return "migrate" if all(entry[n][0] == cur[n]["size"] for n in names) else "no"
    return "no"


_KNOWN_OLDER_GRPO_GENERATORS: frozenset[str] = frozenset()  # besides "missing" (legacy); add names when v2 ships


_REGEN_TMP_PREFIX = ".grpo_regen."
_REGEN_JOURNAL = ".grpo_regen.journal.json"  # file (the temp-dir sweep only removes directories)
_REGEN_JOURNAL_TMP = ".grpo_regen.journal.json.tmp"


def _sha_or_none(path: Path) -> str | None:
    try:
        return str(_file_sig(path)["sha256"]) if path.is_file() else None
    except OSError:
        return None


def _write_regen_journal(d: Path, doc: dict[str, Any]) -> None:
    """Atomic and durable: temp file + fsync + os.replace. Written before the first rename of a regeneration."""
    tmp = d / _REGEN_JOURNAL_TMP
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(doc, fh, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, d / _REGEN_JOURNAL)


def _read_regen_journal(d: Path, name: str = _REGEN_JOURNAL) -> dict[str, Any] | None:
    try:
        doc = json.loads((d / name).read_text(encoding="utf-8"))
        files = doc["files"]
        for n in _PAIR_FILES["grpo"]:
            if not (isinstance(files[n]["old"], str) and isinstance(files[n]["new"], str)):
                return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return doc if isinstance(doc, dict) else None


def _refresh_grpo_marker(d: Path, generator: str | None) -> bool:
    """Record the current GRPO pair as synthetic (keeps the SFT entry). Only called when the journal proves the pair."""
    marker = _read_synthetic_marker(d)
    marker["grpo"] = {n: _file_sig(d / n) for n in _PAIR_FILES["grpo"]}
    return _write_synthetic_marker(d, marker, generator)


def _regenerate_synthetic_grpo(d: Path, n_examples: int, seed: int) -> bool:
    """Replace the synthetic GRPO pair with the current generator's output, all or nothing (best effort).

    A journal (`.grpo_regen.journal.json`: old/new sha256 per file) is written before the first rename and stays until
    the caller (`_ensure_posttrain_data`) has refreshed the synthetic marker and deletes it. Old files are first moved to backups in the
    same dir; if anything fails both are restored and False is returned (the old pair is then still in place).
    """
    tmp_dir: Path | None = None
    backups: dict[str, Path] = {}
    ok = False
    try:
        tmp_dir = Path(tempfile.mkdtemp(dir=d, prefix=_REGEN_TMP_PREFIX))
        write_grpo_jsonl(out_dir=tmp_dir, n_examples=n_examples, seed=seed)
        # journal first: after a kill, recovery decides from these hashes alone (never from the next run's arguments)
        _write_regen_journal(
            d,
            {
                "version": 1,
                "generator": GRPO_GENERATOR_VERSION,
                "n_examples": n_examples,
                "seed": seed,
                "files": {
                    n: {"old": _sha_or_none(d / n), "new": _sha_or_none(tmp_dir / n)} for n in _PAIR_FILES["grpo"]
                },
            },
        )
        for name in _PAIR_FILES["grpo"]:
            bak = d / f"{name}.regen-bak"
            os.replace(d / name, bak)
            backups[name] = bak
        for name in _PAIR_FILES["grpo"]:
            os.replace(tmp_dir / name, d / name)
        ok = True
        return True
    except OSError as exc:
        rolled_back = True
        for name, bak in backups.items():
            try:
                os.replace(bak, d / name)
            except OSError:
                rolled_back = False
        if rolled_back:  # the old pair is back in place: nothing left to recover from
            (d / _REGEN_JOURNAL).unlink(missing_ok=True)
        (d / _REGEN_JOURNAL_TMP).unlink(missing_ok=True)
        print(
            f"WARNING: GRPO 데이터를 새로 만들지 못했습니다(읽기 전용?) / could not regenerate synthetic GRPO data: {exc}",
            flush=True,
        )
        return False
    finally:
        if ok:
            for bak in backups.values():
                bak.unlink(missing_ok=True)
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _same_bytes(d: Path, ref: Path, names: list[str]) -> bool:
    for n in names:  # cheap size filter first, then content hash
        if (d / n).stat().st_size != (ref / n).stat().st_size:
            return False
    return all(_file_sig(d / n) == _file_sig(ref / n) for n in names)


def _grpo_origin(d: Path, n_examples: int, seed: int, allow_current: bool) -> str | None:
    """'legacy-easy' if d's GRPO files equal, byte for byte, the pre-marker easy generator output (exactly `seed`);
    'current' (only when allow_current) if they equal today's generator output; else None (treat as user data)."""
    names = [n for n in _PAIR_FILES["grpo"] if (d / n).is_file()]
    if not names:
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="grpo_legacy_") as tmp:
            ref = Path(tmp)
            write_grpo_jsonl(out_dir=ref, n_examples=n_examples, seed=seed, difficulty="easy", seed_offset=0)
            if _same_bytes(d, ref, names):
                return "legacy-easy"
        if allow_current:
            with tempfile.TemporaryDirectory(prefix="grpo_current_") as tmp:
                ref = Path(tmp)
                write_grpo_jsonl(out_dir=ref, n_examples=n_examples, seed=seed)
                if _same_bytes(d, ref, names):
                    return "current"
    except OSError:
        pass
    return None


def _recover_with_journal(d: Path, journal: dict[str, Any]) -> list[str]:
    """The journal is the authority (hashes only; the current n_examples/seed play no role).

    All targets equal their "new" hash -> the regeneration completed: drop the backups that equal "old", refresh the
    marker (the pair is synthetic) and delete the journal. Otherwise roll back to the proven-synthetic OLD pair: a missing
    or "new" target gets its backup back (only if the backup equals "old"); a target matching neither hash is a user file
    and is never touched. A backup left next to such a user file is dropped only when it equals "old" (regenerable
    synthetic data); any other backup stays untouched (NOTE naming it). Nothing is left for the journal to roll back
    after that, so it is retired (the only exception: a failed marker refresh, retried on the next run), which keeps
    the same WARNING from repeating on every run."""
    names = _PAIR_FILES["grpo"]
    files = journal["files"]
    generator = journal.get("generator") if isinstance(journal.get("generator"), str) else GRPO_GENERATOR_VERSION
    tgt = {n: _sha_or_none(d / n) for n in names}
    bak_sha = {n: _sha_or_none(d / f"{n}.regen-bak") for n in names}
    restored: list[str] = []
    try:
        if all(tgt[n] == files[n]["new"] for n in names):
            removed: list[str] = []
            for n in names:
                if bak_sha[n] is None:
                    continue
                if bak_sha[n] == files[n]["old"]:
                    (d / f"{n}.regen-bak").unlink()
                    removed.append(n)
                else:
                    bak_f = d / f"{n}.regen-bak"
                    print(
                        f"WARNING: {bak_f} 은(는) 재생성 전 원본이 아니어서 그대로 둡니다. 필요 없으면 직접 지우세요 "
                        f"/ {bak_f} is not the original backup; left in place, delete it yourself if it is not needed",
                        flush=True,
                    )
            if removed:
                print(
                    f"GRPO_REGEN_STALE_BACKUPS_REMOVED={','.join(removed)} "
                    "(재생성은 끝났고 정리만 중단되어 오래된 백업을 지웠습니다 / regeneration had completed; removed stale backups)",
                    flush=True,
                )
            if _refresh_grpo_marker(d, generator):
                (d / _REGEN_JOURNAL).unlink(missing_ok=True)
            return restored
        retire = True
        for n in names:
            old, new = files[n]["old"], files[n]["new"]
            bak = d / f"{n}.regen-bak"
            if tgt[n] == old:
                continue
            if tgt[n] is None or tgt[n] == new:
                if bak_sha[n] == old:
                    os.replace(bak, d / n)
                    restored.append(n)
                else:
                    print(f"WARNING: {d / n} 를 되돌릴 원본 백업 {bak} 이(가) 없거나 다릅니다 / no matching backup {bak} to restore {d / n}", flush=True)
            elif bak_sha[n] is None:
                continue  # a user's file and none of ours outstanding for it: nothing to protect or restore
            elif bak_sha[n] == old:
                bak.unlink()  # regenerable synthetic data; the user's file stays untouched
                print(
                    f"NOTE: {d / n} 은(는) 사용자 파일로 바뀌어 그대로 두고, 재생성 가능한 옛 합성 백업 {bak} 만 지웠습니다 "
                    f"/ {d / n} was replaced by a user file and is untouched; removed only the regenerable synthetic backup {bak}",
                    flush=True,
                )
            else:
                print(
                    f"NOTE: {d / n} 은(는) 사용자 파일이고 {bak} 은(는) 우리 백업이 아니어서 둘 다 건드리지 않습니다. "
                    f"필요 없으면 {bak} 을(를) 직접 지우세요 / {d / n} is a user file and {bak} is not our backup; both left "
                    f"untouched, delete {bak} yourself if it is not needed",
                    flush=True,
                )
        if all(_sha_or_none(d / n) == files[n]["old"] for n in names):
            # the old pair is the journal-proven synthetic pair
            retire = _refresh_grpo_marker(d, _read_grpo_generator(d))
        if retire:
            (d / _REGEN_JOURNAL).unlink(missing_ok=True)
    except OSError as exc:
        print(f"WARNING: 재생성 복구 중 오류 / regeneration recovery error: {exc}", flush=True)
    if restored:
        print(
            f"GRPO_REGEN_RECOVERED={','.join(restored)} "
            "(이전 실행이 GRPO 데이터 재생성 중 중단되어 백업에서 복구했습니다 / "
            "a previous run was interrupted while regenerating GRPO data; restored from backup)",
            flush=True,
        )
    return restored


def _recover_interrupted_regen(d: Path, n_examples: int, seed: int) -> list[str]:
    """Undo a GRPO regeneration that was killed mid-way and sweep its leftover `.grpo_regen.*` temp dirs.

    The regen journal (`.grpo_regen.journal.json`) is checked first: when it exists it is the authority and
    `_recover_with_journal` decides from its hashes alone. The rest of this docstring describes the fallback for crash
    states without a journal (older code).

    `.regen-bak` files only exist during `_regenerate_synthetic_grpo` and hold the old, proven-synthetic pair. The regen
    writes its targets atomically from the temp dir, so in a genuinely interrupted state a target is either missing or
    byte-identical to what the current generator produces (same n_examples/seed). Only then is the backup moved back; a
    target that is anything else is a user's file, which is kept (the backup stays, with a WARNING). Never raises on
    OSError. Returns the restored file names."""
    restored: list[str] = []
    try:
        jtmp = d / _REGEN_JOURNAL_TMP  # killed while writing the journal: no rename happened yet
        if jtmp.exists() and not (d / _REGEN_JOURNAL).exists() and _read_regen_journal(d, _REGEN_JOURNAL_TMP) is not None:
            os.replace(jtmp, d / _REGEN_JOURNAL)  # complete (fsynced) temp journal: it still proves the old pair
        else:
            jtmp.unlink(missing_ok=True)
    except OSError:
        pass
    for leftover in sorted(d.glob(f"{_REGEN_TMP_PREFIX}*")):  # temp dirs of a killed regeneration (our own prefix only)
        if leftover.is_dir() and not leftover.is_symlink():
            try:
                shutil.rmtree(leftover)
            except OSError as exc:
                print(f"WARNING: 임시 폴더를 지우지 못했습니다 / could not remove leftover {leftover}: {exc}", flush=True)
    if (d / _REGEN_JOURNAL).exists():
        journal = _read_regen_journal(d)
        if journal is not None:
            return _recover_with_journal(d, journal)
        print(f"WARNING: {d / _REGEN_JOURNAL} 를 읽을 수 없어 무시합니다 / unreadable regen journal ignored", flush=True)
        try:
            (d / _REGEN_JOURNAL).unlink()
        except OSError:
            pass
    baks = {name: d / f"{name}.regen-bak" for name in _PAIR_FILES["grpo"] if (d / f"{name}.regen-bak").is_file()}
    if not baks:
        return restored
    expected_dir: tempfile.TemporaryDirectory[str] | None = None
    marker_grpo = _read_synthetic_marker(d).get("grpo", {})

    def is_ours(name: str) -> bool:
        """target equals what the current generator writes for (n_examples, seed): a finished regeneration output"""
        nonlocal expected_dir
        if expected_dir is None:
            expected_dir = tempfile.TemporaryDirectory(prefix="grpo_expected_")
            write_grpo_jsonl(out_dir=Path(expected_dir.name), n_examples=n_examples, seed=seed)
        return _file_sig(d / name) == _file_sig(Path(expected_dir.name) / name)

    easy_dir: tempfile.TemporaryDirectory[str] | None = None

    def bak_is_synthetic(name: str, bak: Path) -> bool:
        """The backup's OWN content is proven generator output: it equals the marker's recorded hash, or the legacy easy
        generator's bytes (the pre-marker files). Never decided from the target, and a user's own *.regen-bak fails both."""
        nonlocal easy_dir
        if isinstance(marker_grpo.get(name), dict) and _file_sig(bak) == marker_grpo[name]:
            return True
        if easy_dir is None:
            easy_dir = tempfile.TemporaryDirectory(prefix="grpo_legacy_bak_")
            write_grpo_jsonl(out_dir=Path(easy_dir.name), n_examples=n_examples, seed=seed, difficulty="easy", seed_offset=0)
        return _file_sig(bak) == _file_sig(Path(easy_dir.name) / name)

    try:
        try:
            # Regeneration finished (every target present) and only the backup cleanup was cut short: the backups are
            # stale. Restoring them would mix old and new files, so delete only these .regen-bak files, and only when each
            # one is itself proven synthetic (the marker still holds the old hashes then: it is rewritten after the unlinks).
            if all((d / n).is_file() for n in _PAIR_FILES["grpo"]) and all(
                bak_is_synthetic(n, bak) for n, bak in baks.items()
            ):
                for bak in baks.values():
                    bak.unlink()
                print(
                    f"GRPO_REGEN_STALE_BACKUPS_REMOVED={','.join(baks)} "
                    "(재생성은 끝났고 백업 정리만 중단되어 오래된 백업을 지웠습니다 / regeneration had completed; removed stale backups)",
                    flush=True,
                )
                return restored
        except OSError as exc:
            print(f"WARNING: 백업 정리 실패 / could not clean up stale GRPO backups: {exc}", flush=True)
            return restored
        for name, bak in baks.items():
            target = d / name
            try:
                # moving a backup into a MISSING target cannot destroy anything, so only an existing target needs proof
                if target.exists() and not bak_is_synthetic(name, bak):
                    print(
                        f"WARNING: {bak} 이(가) 생성기 산출물임을 증명하지 못해 그대로 두고 {target} 도 유지합니다. "
                        "원래의 n_examples/seed로 다시 실행하거나, 필요 없으면 백업을 직접 지우세요 "
                        f"/ could not prove {bak} is generator output, so it was left in place and {target} was kept; "
                        "rerun with the original n_examples/seed, or delete the backup if it is not needed",
                        flush=True,
                    )
                    continue
                if target.exists() and not is_ours(name):
                    print(
                        f"WARNING: {target} 은(는) 재생성 산출물이 아니라 사용자 파일로 보여 백업 {bak} 로 덮어쓰지 않습니다 "
                        f"/ {target} is not the regenerator's output (user file?); keeping it and leaving backup {bak}",
                        flush=True,
                    )
                    continue
                os.replace(bak, target)
                restored.append(name)
            except OSError as exc:
                print(f"WARNING: {bak} 복구 실패 / could not restore {bak} -> {target}: {exc}", flush=True)
    finally:
        if expected_dir is not None:
            expected_dir.cleanup()
        if easy_dir is not None:
            easy_dir.cleanup()
    if restored:
        print(
            f"GRPO_REGEN_RECOVERED={','.join(restored)} "
            "(이전 실행이 GRPO 데이터 재생성 중 중단되어 백업에서 복구했습니다 / "
            "a previous run was interrupted while regenerating GRPO data; restored from backup)",
            flush=True,
        )
    return restored


def _ensure_posttrain_data(data_dir: Path, n_examples: int, seed: int) -> Path:
    """Fill in missing data pairs only; never overwrite or half-replace any user-supplied file.

    Exception: synthetic GRPO files (size+sha256 equal to the marker, i.e. untouched) written by an older generator
    (marker lacks `grpo_generator` or differs from GRPO_GENERATOR_VERSION) are regenerated with the current hard
    generator, because easy problems give zero reward variance and GRPO then learns nothing. SFT files and anything
    the user edited or supplied are never regenerated.

    Synthetic pairs written here are recorded (size+sha256) in posttrain_sources.json, so later runs still report them
    as synthetic; if the user replaces/edits a file the signature differs and the pair counts as user data.
    Old markers (size+mtime) are migrated to sha256 when the sizes still match, else the pair counts as user data.
    """
    d = data_dir.resolve()
    pairs = _PAIR_FILES
    _recover_interrupted_regen(d, n_examples, seed)  # before the pair check: a kill mid-regeneration can leave only backups
    present: dict[str, bool] = {}
    for kind, names in pairs.items():
        have = [(d / n).is_file() for n in names]
        if have[0] != have[1]:
            missing = names[1] if have[0] else names[0]
            raise FileNotFoundError(
                f"{d}: {names[0]}/{names[1]} 중 하나만 있습니다 ({missing} 없음). "
                "기존 파일을 덮어쓰지 않기 위해 중단합니다. 두 파일을 모두 두거나 둘 다 지워 주세요."
            )
        present[kind] = have[0]
    for name in ("train.jsonl", "valid.jsonl", "grpo_train.jsonl"):
        f = d / name
        if f.is_file() and _count_jsonl_rows(f) == 0:
            raise ValueError(f"{f}: 데이터 행이 0개입니다. 비어 있는 파일은 사용할 수 없습니다. 내용을 채우거나 파일을 지워 주세요.")
    marker = _read_synthetic_marker(d)
    old_gen = _read_grpo_generator(d)
    synthetic: dict[str, bool] = {}
    verdicts: dict[str, str] = {}
    for kind, names in pairs.items():
        synthetic[kind] = False
        if not present[kind]:
            continue
        cur = {n: _file_sig(d / n) for n in names}
        verdict = _marker_matches(marker.get(kind), names, cur)
        verdicts[kind] = verdict
        synthetic[kind] = verdict != "no"
        if verdict == "migrate":
            print(f"NOTE: {kind} 마커를 sha256 형식으로 갱신합니다 / migrating old mtime-based marker to sha256 ({kind})", flush=True)
    regen_done = False
    unmarked_legacy = False
    verdict = verdicts.get("grpo")
    origin: str | None = None
    if present["grpo"] and (verdict == "migrate" or (verdict == "no" and marker.get("grpo") is None)):
        # no sha256 proof from the marker: synthetic only if the bytes equal one of our own generators' output
        origin = _grpo_origin(d, n_examples, seed, allow_current=verdict == "migrate")
        synthetic["grpo"] = origin is not None
        unmarked_legacy = origin == "legacy-easy" and verdict == "no"
    grpo_gen: str | None = old_gen if synthetic["grpo"] else None
    if origin == "current":
        grpo_gen = GRPO_GENERATOR_VERSION  # already today's hard data written by this code; just record the version
    proven = verdict == "match" or origin == "legacy-easy"
    can_regen = old_gen is None or old_gen in _KNOWN_OLDER_GRPO_GENERATORS
    if present["grpo"] and proven and old_gen != GRPO_GENERATOR_VERSION:
        if not can_regen:
            print(
                f"NOTE: 알 수 없는 grpo_generator={old_gen!r} (더 새로운 버전?) — GRPO 파일을 그대로 둡니다 / "
                "unknown (newer?) generator version; keeping existing GRPO files",
                flush=True,
            )
        elif _regenerate_synthetic_grpo(d, n_examples, seed):
            old_label = "legacy-unmarked-easy" if unmarked_legacy else (old_gen or "legacy")
            print(f"GRPO_DATA_REGENERATED={GRPO_GENERATOR_VERSION} (old={old_label})", flush=True)
            grpo_gen = GRPO_GENERATOR_VERSION
            regen_done = True
    if not present["sft"] and not present["grpo"]:
        write_posttrain_jsonl(out_dir=d, n_examples=n_examples, seed=seed)
    elif not present["sft"]:
        write_sft_jsonl(out_dir=d, n_examples=n_examples, seed=seed)
    elif not present["grpo"]:
        write_grpo_jsonl(out_dir=d, n_examples=n_examples, seed=seed)
    new_marker: dict[str, dict[str, Any]] = {}
    for kind, names in pairs.items():
        if not present[kind]:
            synthetic[kind] = True  # just generated by this call
            if kind == "grpo":
                grpo_gen = GRPO_GENERATOR_VERSION
        if synthetic[kind]:
            new_marker[kind] = {n: _file_sig(d / n) for n in names}
    marker_ok = True
    if new_marker != marker or grpo_gen != old_gen:
        marker_ok = _write_synthetic_marker(d, new_marker, grpo_gen)
    if regen_done and marker_ok:  # last step: renames -> backup unlinks -> marker -> journal delete
        try:
            (d / _REGEN_JOURNAL).unlink(missing_ok=True)
        except OSError:
            pass
    sft_src = "synthetic" if synthetic["sft"] else "user"
    grpo_src = "synthetic" if synthetic["grpo"] else "user"
    print(f"POSTTRAIN_DATA={sft_src},{grpo_src}", flush=True)
    return d


ZERO_STD_THRESHOLD = 0.99


class ZeroStdMonitor:
    """Counts consecutive GRPO log lines where every group's completions got the same reward (no learning signal).

    Pure Python (no transformers): `update(logs)` reads `frac_reward_zero_std` (fallback: `reward_std` == 0) and returns
    True once `patience` consecutive such logs have been seen. patience <= 0 never stops but still counts.
    """

    def __init__(self, patience: int = 10, threshold: float = ZERO_STD_THRESHOLD) -> None:
        self.patience = patience
        self.threshold = threshold
        self.n_logged = 0
        self.n_zero = 0
        self.consecutive = 0
        self.stopped = False

    @staticmethod
    def _num(value: Any) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def is_zero_std(self, logs: dict[str, Any]) -> bool | None:
        """True/False for a GRPO reward log line, None when the line carries no reward-spread information."""
        frac = self._num(logs.get("frac_reward_zero_std"))
        if frac is not None:
            return frac >= self.threshold
        std = self._num(logs.get("reward_std"))
        if std is not None:
            return std == 0.0
        return None

    def update(self, logs: dict[str, Any] | None) -> bool:
        """Feed one log dict; True when training should stop now (only returned once)."""
        if not logs:
            return False
        flag = self.is_zero_std(logs)
        if flag is None:
            return False
        self.n_logged += 1
        if flag:
            self.n_zero += 1
            self.consecutive += 1
        else:
            self.consecutive = 0
        if self.patience > 0 and self.consecutive >= self.patience and not self.stopped:
            self.stopped = True
            return True
        return False

    @property
    def fraction(self) -> float:
        return self.n_zero / self.n_logged if self.n_logged else 0.0

    def stop_lines(self, global_step: int) -> list[str]:
        return [
            (
                f"GRPO_ZERO_STD_STOP=step {global_step}: {self.consecutive} consecutive logs with all completions "
                f"scoring the same; GRPO stopped early to save GPU time (window={self.patience} logs)"
            ),
            "[경고] GRPO 답이 모두 같은 점수라 학습이 안 되어 조기 종료합니다 — 문제가 너무 쉽거나 보상이 포화됨",
        ]

    def summary_lines(self) -> list[str]:
        lines = [
            f"GRPO_ZERO_STD_FRAC={self.fraction:.4f}",
            f"GRPO_ZERO_STD_COUNT={self.n_zero}/{self.n_logged}",
        ]
        if self.n_logged and self.fraction >= 0.9:
            lines.append("[경고] 거의 모든 GRPO 스텝에서 보상 분산이 0이었습니다 — 학습 신호가 거의 없습니다")
        return lines


def build_zero_std_callback(monitor: ZeroStdMonitor) -> Any:
    """Build a transformers.TrainerCallback around `monitor` (transformers is imported lazily, GRPO stage only)."""
    from transformers import TrainerCallback  # type: ignore[import-not-found]

    class ZeroStdStopCallback(TrainerCallback):  # type: ignore[misc]
        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
            if monitor.update(logs):
                for line in monitor.stop_lines(int(getattr(state, "global_step", 0))):
                    print(line, flush=True)
                control.should_training_stop = True
            return control

    return ZeroStdStopCallback()


def _load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        clean = line.strip()
        if clean:
            rows.append(json.loads(clean))
    return rows


_INTERMEDIATE_RE = re.compile(r"[.\-_](bf16|f16|f32)$")


def clear_stale_gguf(gguf_dir: Path) -> list[Path]:
    """Delete leftover *.gguf files (only those) from gguf_dir and `<gguf_dir>_gguf`."""
    gguf_dir = Path(gguf_dir)
    removed: list[Path] = []
    for root in (gguf_dir, Path(str(gguf_dir) + "_gguf")):
        if not root.is_dir():
            continue
        for f in sorted(root.rglob("*.gguf")):
            f.unlink()
            removed.append(f)
            print(f"STALE_GGUF_REMOVED={f}", flush=True)
    return removed


def _is_skipped_intermediate(f: Path, quant: str | None) -> bool:
    if quant is None:
        return False
    m = _INTERMEDIATE_RE.search(f.stem.lower())
    if not m or quant.lower() == m.group(1):
        return False
    return not is_mmproj(f)


def export_gguf_files(
    gguf_dir: Path, drive_dir: Path | None, pocketpal: bool = True, quant: str | None = None
) -> list[Path]:
    """Collect GGUFs under gguf_dir and its sibling `<gguf_dir>_gguf` (recursive), make
    PocketPal-compatible copies, copy to Drive.

    Newer Unsloth versions write the GGUFs to `<dir>_gguf`, not `<dir>`; both are searched.
    Raises FileNotFoundError when no .gguf file exists in any searched root.
    Returns the list of files copied (or that would be copied) to drive_dir.
    """
    gguf_dir = Path(gguf_dir)
    sibling = Path(str(gguf_dir) + "_gguf")
    roots = [gguf_dir] + ([sibling] if sibling.is_dir() else [])
    dest = None
    if drive_dir is not None:
        dest = Path(drive_dir).resolve()
        dest.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    root_of: dict[Path, Path] = {}
    for root in roots:
        found = []
        for f in sorted(root.rglob("*.gguf")):
            if f.stem.endswith("-pocketpal"):
                continue
            if _is_skipped_intermediate(f, quant):
                print(f"SKIP_INTERMEDIATE={f}", flush=True)
                continue
            found.append(f)
        if found:
            print(f"GGUF_EXPORT_DIR={root}", flush=True)
        for f in found:
            root_of[f] = root
        files.extend(found)
    if not files:
        searched = ", ".join(str(r) for r in (gguf_dir, sibling))
        msg = f"GGUF 파일을 찾지 못했습니다 / No .gguf files found in: {searched}"
        print(f"ERROR: {msg}", flush=True)
        print(f"[오류] {msg}", file=sys.stderr, flush=True)
        raise FileNotFoundError(msg)
    base_counts: dict[str, int] = {}
    for f in files:
        base_counts[f.name] = base_counts.get(f.name, 0) + 1
    used: set[str] = set()

    def dest_name(src: Path, stem_override: str | None = None) -> str:
        root = root_of[src]
        rel = src.relative_to(root)
        prefix = rel.parent.parts
        if root is not gguf_dir:
            prefix = (root.name, *prefix)
        name = src.name if stem_override is None else stem_override
        if base_counts.get(src.name, 0) > 1 and prefix:
            name = "__".join((*prefix, name))
        cand, n = name, 1
        while cand in used:  # never produce duplicate destination paths
            cand = f"{Path(name).stem}__{n}.gguf"
            n += 1
        used.add(cand)
        return cand

    copied: list[Path] = []
    made = compat = skipped = failed = 0
    for gguf_file in files:
        to_copy = [(gguf_file, dest_name(gguf_file))]
        if pocketpal and is_mmproj(gguf_file):
            skipped += 1
            print(f"POCKETPAL_SKIP_MMPROJ={gguf_file}", flush=True)
        elif pocketpal:
            target = gguf_file.with_name(f"{gguf_file.stem}-pocketpal.gguf")
            try:
                stats = unfuse(gguf_file, target)
            except (GGUFError, OSError) as exc:  # keep the original export usable
                failed += 1
                print(f"WARNING: PocketPal 호환 변환 실패 ({gguf_file.name}): {exc}", flush=True)
                print(f"[경고] PocketPal 호환 변환 실패 ({gguf_file.name}): {exc}", file=sys.stderr, flush=True)
            else:
                if stats["written"]:
                    made += 1
                    print(
                        f"POCKETPAL_UNFUSE tensors {stats['tensors_in']}->{stats['tensors_out']} "
                        f"split_pairs={stats['split_pairs']}",
                        flush=True,
                    )
                    print(f"POCKETPAL_GGUF={target}", flush=True)
                    root_of[target] = root_of[gguf_file]
                    to_copy.append((target, dest_name(gguf_file, target.name)))
                else:
                    compat += 1
                    print(f"POCKETPAL_GGUF={gguf_file}  (융합 텐서 없음: 원본이 이미 호환)", flush=True)
        if dest is not None:
            for f, name in to_copy:
                shutil.copy2(f, dest / name)
                copied.append(dest / name)
                print(f"DRIVE_COPIED={dest / name}", flush=True)
    if pocketpal:
        print(f"POCKETPAL_SUMMARY made={made} already_compatible={compat} skipped_mmproj={skipped} failed={failed}", flush=True)
        if failed:
            print(f"WARNING: {failed} GGUF file(s) could not be converted for PocketPal AI; only the originals were exported.", flush=True)
    return copied


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unsloth Qwen SFT + GRPO + GGUF export pipeline for Colab GPU.")
    parser.add_argument("--base-model", default="unsloth/Qwen3.5-4B", help="'auto' picks Qwen2.5-3B on T4 and Qwen3.5-4B on L4+")
    parser.add_argument("--stage", default="both", choices=["sft", "grpo", "both"])
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "4bit"])
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--n-examples", type=int, default=240)
    parser.add_argument("--max-seq-length", type=int, default=0, help="0 = auto by GPU tier")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--sft-steps", type=int, default=0, help="0 = auto by GPU tier")
    parser.add_argument("--grpo-steps", type=int, default=0, help="0 = auto by GPU tier")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument(
        "--zero-std-patience",
        type=int,
        default=10,
        help=(
            "stop GRPO after this many consecutive logs where all completions score the same (default 10; 0 = never stop early). "
            "With per_device_train_batch_size=1 one log is one prompt group, so keep it well above 5"
        ),
    )
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--max-completion-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--quant", default="q4_k_m", choices=["q4_k_m", "q5_k_m", "q8_0"])
    parser.add_argument("--drive-export-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-pocketpal-compat",
        action="store_true",
        default=False,
        help="skip the PocketPal AI un-fusing step (attn_qkv_gate / ssm_beta_alpha split)",
    )
    parser.add_argument("--dry-run", action="store_true", default=False)
    args = parser.parse_args(argv)
    if args.zero_std_patience < 0:
        parser.error(f"--zero-std-patience must be >= 0 (got {args.zero_std_patience})")

    out_dir = (args.out_dir or (REPO_ROOT / "runs" / "finetune_qwen35")).resolve()
    data_dir = _ensure_posttrain_data(
        args.data_dir or (out_dir / "data"),
        n_examples=args.n_examples,
        seed=args.seed,
    )
    vram_gb, bf16_supported = _detect_gpu_caps()
    target = resolve_finetune_target(args.base_model, vram_gb, bf16_supported)
    base_model = str(target["base_model"])
    sft_steps = args.sft_steps if args.sft_steps > 0 else int(target["sft_steps"])
    grpo_steps = args.grpo_steps if args.grpo_steps > 0 else int(target["grpo_steps"])
    max_seq_length = args.max_seq_length if args.max_seq_length > 0 else int(target["max_seq_length"])
    max_comp_len = args.max_completion_length if args.max_completion_length > 0 else int(target["max_completion_length"])

    load_in_4bit, precision_mode = resolve_precision(args.precision, vram_gb)
    reward_funcs = build_trl_reward_funcs()

    grpo_rows = _load_jsonl_rows(data_dir / "grpo_train.jsonl")
    sample = grpo_rows[0]
    probe_scores = score_reasoning_response(sample["response"], sample["answer"])

    print(f"BASE_MODEL={base_model}", flush=True)
    print(f"STAGE={args.stage}", flush=True)
    print(f"PRECISION_MODE={precision_mode} (load_in_4bit={load_in_4bit}, vram_gb={vram_gb}, bf16={bf16_supported})", flush=True)
    print(f"SFT_STEPS={sft_steps} | GRPO_STEPS={grpo_steps} | MAX_SEQ={max_seq_length}", flush=True)
    print(f"EXPORT_QUANT={args.quant}", flush=True)
    print(f"REWARD_FUNCS={len(reward_funcs)}", flush=True)
    print(f"DATA_DIR={data_dir}", flush=True)
    print(f"SAMPLE_GOLD_SCORE={probe_scores['total']:.2f}", flush=True)

    if args.base_model == "auto" and not bf16_supported and vram_gb > 0:
        print(
            "[안내] T4 GPU(bf16 미지원)에서는 float16 네이티브 가속이 되는 Qwen2.5-3B-Instruct로 빠르게 굽습니다 "
            "(Qwen3.5-4B는 --base-model unsloth/Qwen3.5-4B로 강제 지정 가능).",
            flush=True,
        )
    if load_in_4bit and "qwen3.5" in base_model.lower():
        print(
            "[안내] Qwen3.5는 Unsloth 권장 사항상 L4/A100에서 bf16 LoRA가 더 안정적이며, T4(16GB)에서는 4bit로 폴백합니다.",
            file=sys.stderr,
            flush=True,
        )

    if args.dry_run:
        print("DRY_RUN_OK=1", flush=True)
        return 0

    try:
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]
        import transformers
        from datasets import Dataset  # type: ignore[import-not-found]
        from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer  # type: ignore[import-not-found]
    except ImportError as exc:
        print(
            f"[오류] Colab GPU 실행 패키지가 누락되었습니다: {exc}\n"
            "설치 예시: pip install --upgrade unsloth trl 'transformers>=5.0.0' datasets",
            file=sys.stderr,
            flush=True,
        )
        return 2

    if "qwen3.5" in base_model.lower():
        major = int(str(transformers.__version__).split(".", 1)[0])
        if major < 5:
            print(
                f"[오류] {base_model}는 transformers>=5가 필요합니다 (현재: {transformers.__version__}).",
                file=sys.stderr,
                flush=True,
            )
            return 2

    print(f"[1/4] 모델 로드 시작: {base_model} (max_seq_length={max_seq_length})...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
        fast_inference=False,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=args.lora_rank,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("sft", "both"):
        print(f"[2/4] SFT 학습 시작 (max_steps={sft_steps}, logging_steps={args.logging_steps})...", flush=True)
        sft_raw = _load_jsonl_rows(data_dir / "train.jsonl")

        def _fmt_row(row: dict[str, Any]) -> dict[str, str]:
            return {
                "text": tokenizer.apply_chat_template(
                    row["messages"],
                    tokenize=False,
                    add_generation_prompt=False,
                )
            }

        sft_ds = Dataset.from_list([_fmt_row(r) for r in sft_raw])
        sft_trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=sft_ds,
            args=SFTConfig(
                output_dir=str(out_dir / "sft_out"),
                max_steps=sft_steps,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=4,
                learning_rate=args.lr,
                logging_steps=args.logging_steps,
                save_strategy="no",
                seed=args.seed,
                dataset_text_field="text",
            ),
        )
        sft_trainer.train()

    if args.stage in ("grpo", "both"):
        print(
            f"[3/4] GRPO 학습 시작 (max_steps={grpo_steps}, group_size={args.group_size}, max_completion_length={max_comp_len})...",
            flush=True,
        )
        grpo_ds = Dataset.from_list(
            [
                {
                    "prompt": [
                        {"role": "system", "content": str(r.get("system") or DEFAULT_SYSTEM_PROMPT)},
                        {"role": "user", "content": str(r["prompt"])},
                    ],
                    "answer": str(r["answer"]),
                }
                for r in grpo_rows
            ]
        )
        grpo_trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=reward_funcs,
            train_dataset=grpo_ds,
            args=GRPOConfig(
                output_dir=str(out_dir / "grpo_out"),
                max_steps=grpo_steps,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=4,
                num_generations=args.group_size,
                max_prompt_length=384,
                max_completion_length=max_comp_len,
                learning_rate=args.lr * 0.1,
                logging_steps=args.logging_steps,
                save_strategy="no",
                seed=args.seed,
            ),
        )
        zero_std = ZeroStdMonitor(patience=args.zero_std_patience)
        grpo_trainer.add_callback(build_zero_std_callback(zero_std))
        grpo_trainer.train()
        for line in zero_std.summary_lines():
            print(line, flush=True)

    print(f"[4/4] GGUF({args.quant}) 변환 시작...", flush=True)
    gguf_dir = out_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    clear_stale_gguf(gguf_dir)
    model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method=args.quant)

    export_gguf_files(gguf_dir, args.drive_export_dir, pocketpal=not args.no_pocketpal_compat, quant=args.quant)

    return 0


if __name__ == "__main__":
    from minibrain.cli_common import make_stdio_safe

    make_stdio_safe()
    sys.exit(main())
