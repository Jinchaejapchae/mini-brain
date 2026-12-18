"""Hardware tiers (low / mid / high): fixed model size per tier, defaults, budgets and the open-core plugin hook.

A tier is a frozen `TierProfile`: the model preset and architecture, default training hyper-parameters, and a
`TierBudget` (parameters, training RAM, Q4 file size, generation cost). A tier's model size is FIXED: new skills go in
as data or merged LoRA weights, never as extra runtime cost, and tests/test_tier_budgets.py fails when a preset grows past
its budget unless the budget is raised on purpose.

    python -m minibrain.train_torch --tier auto ...      # also sft_torch / grpo_torch; explicit flags still win
    python -m minibrain.tiers                            # print the detected tier and all profiles

Nothing changes without ``--tier``: the CLIs keep their old defaults.

Open-core extension point
-------------------------
The core ships ``low`` completely plus default ``mid`` / ``high`` PROFILES (sizes only, no trained weights, no premium
data). A separate package can add or override profiles and register extra resources, without editing this repo, through
the entry-point group ``minibrain.tiers``. In its pyproject.toml::

    [project.entry-points."minibrain.tiers"]
    pro = "minibrain_pro:register"

``register()`` (or a module-level dict/list) returns ``{"profiles": {"mid": TierProfile(...), ...}, "resources": {"name": obj}}``
(either key optional; ``profiles`` may also be a list, and a single TierProfile is accepted). Names are lower-cased; every
profile is validated (known preset/attn/mlp/norm/pos/optim/amp, positive sizes) and an invalid one skips that plugin. A profile named ``mid`` or ``high`` replaces the
core default (one ``TIER_OVERRIDDEN=`` line is printed); ``low`` is the open-source tier and cannot be replaced (the plugin is
skipped with a reason); a new name adds a tier (``rank`` orders it for ``auto``). Look resources up with ``get_resource(name)``. A broken
plugin prints one warning and is skipped; it never stops the low tier. There is deliberately no licence check here.
"""

from __future__ import annotations

import argparse
import copy
import math
import platform
import sys
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

from . import hw
from .brand import PRODUCT_NAME
from .config import PRESETS, ModelConfig, build_config

ENTRY_POINT_GROUP = "minibrain.tiers"
PROTECTED_TIER = "low"  # the open-source tier: plugins may not replace it
MB = 1024 * 1024
GIB = 1024**3
TORCH_BASELINE_MB = 220  # interpreter + torch import, measured; mem_plan.estimate_bytes excludes it (see mem_plan docstring)
LOW_FLOOR_RAM_GB = 1.0  # NOT the recommendation (low.min_device says 2 GB): the floor under which even nano's <1 GB training barely fits; below it `auto` adds a TIER_NOTE
Q4_0_BYTES_PER_32 = 18  # ggml Q4_0: 32 weights = 16 bytes of nibbles + one fp16 scale


@dataclass(frozen=True)
class TierBudget:
    """Upper limits for one tier. Tests assert the profile's computed numbers stay inside them."""

    max_params: int
    max_train_ram_mb: float  # mem_plan estimate + torch baseline, at the profile's batch/eval batch
    max_q4_mb: float  # Q4_0 file size estimate
    max_gflops_per_token: float  # decode cost proxy at full context
    max_kv_cache_kb: float  # decode state (K/V or SDA state, fp32) at block_size


@dataclass(frozen=True)
class TierProfile:
    name: str
    rank: int  # larger = bigger machine; `auto` picks the highest rank that fits
    title: str
    audience: str
    min_device: str  # human-readable minimum device (tier_report / README)
    # hardware gate used by `auto`
    min_ram_gb: float  # GiB of RAM visible to the process (cgroup limit applied)
    min_cpus: int
    min_vram_gb: float  # > 0: needs CUDA with at least this much GPU memory
    apple_ok: bool  # an Apple M chip (MPS) satisfies min_cpus
    # model
    preset: str
    vocab_size: int
    attn: str
    mlp: str
    norm: str
    pos: str
    # pretraining defaults
    optim: str
    amp: str
    lr: float
    batch_size: int
    grad_accum: int
    steps: int
    time_budget: float
    eval_every: int
    eval_batch_size: int
    max_val_tokens: int
    # post-training defaults
    sft_steps: int
    sft_batch_size: int
    grpo_steps: int
    grpo_group_size: int
    grpo_max_new_tokens: int
    kv_cache: bool  # decode with the KV cache under this tier
    budget: TierBudget
    note: str = ""
    resources: dict[str, Any] = field(default_factory=dict, compare=False)
    # > 0: a CUDA GPU with at least this much memory satisfies the core-count gate AND replaces the RAM minimum by
    # `gpu_bypass_ram_gb` (the old 'GPU with 16 GB' rule: a 2-core Colab T4 is still a `high` machine)
    gpu_bypass_vram_gb: float = 0.0
    gpu_bypass_ram_gb: float = 0.0
    # a CUDA GPU below `gpu_bypass_vram_gb` still trains on the GPU when it has at least this much VRAM (0 = rule off). VRAM unknown
    # or smaller: the training would still run on that CUDA device, so the tier is not met (no fallback to the CPU gate).
    gpu_small_vram_gb: float = 0.0
    # True: on a machine without CUDA (CPU or Apple MPS) `auto` only picks this tier when the CPU really does fast bf16
    # (AMX / AVX512-BF16 + a short matmul check); without it a 49 M-token run takes 17 h+ in fp32 and phones/ARM boards must
    # stay below. `--tier <name>` by hand always works.
    needs_fast_bf16_cpu: bool = False
    # LR schedule shape (pretraining): fraction of the run spent warming up, and the floor of the cosine decay as a fraction of
    # `lr`. Defaults are the schedule every tier used before these fields existed; only `low` overrides them (see _LOW).
    warmup_ratio: float = 0.1
    min_lr_ratio: float = 0.1
    # Optional step-count-dependent recipe: anchors (steps, lr, warmup_ratio, min_lr_ratio) with strictly increasing steps. A run of N
    # steps uses the anchors interpolated linearly in log(N), clamped at both ends (see `recipe_for_steps`). Empty = the fixed fields above.
    recipe_by_steps: tuple[tuple[int, float, float, float], ...] = ()

    @property
    def block_size(self) -> int:
        return int(PRESETS[self.preset]["block_size"])

    def model_config(self, vocab_size: int | None = None) -> ModelConfig:
        return build_config(
            preset=self.preset,
            vocab_size=self.vocab_size if vocab_size is None else vocab_size,
            norm=self.norm,  # type: ignore[arg-type]
            pos=self.pos,  # type: ignore[arg-type]
            mlp=self.mlp,  # type: ignore[arg-type]
            attn=self.attn,  # type: ignore[arg-type]
        )


# ----------------------------------------------------------------------------------------------- core profiles
# Sizes come from MEASUREMENTS on a 1-core CPU (scripts/tier_report.py reproduces them; fp32 AdamW, batch as listed):
#   nano  v2048  2.0 M params  train ~460-540 MB RSS @ b8, ~5-7k tok/s, decode ~350 tok/s, Q4 ~1.1 MB
#   small v8192 26.4 M params  b8 est ~2.4 GB (b2 measured 0.87-0.93 GB), decode ~44 tok/s on 1 core, Q4 ~14 MB
#   base  v16384 88 M params  b4 x accum 8 measured 4.2 GB (bf16) / 4.9 GB (fp32) total RSS of the whole CLI run on 4 cores, decode 12 tok/s on 1 core, Q4 ~47 MB
# CPU-only update (mid/high no longer need a GPU; measured on a 4-core AMX CPU, torch 2.15, adamw, 2 repeats; journal in the PR text):
#   small b8 4 cores: fp32 2400 tok/s, bf16 autocast 4700-5300 tok/s, whole-CLI RSS 1.8 GB (bf16) / 2.1 GB (fp32); base b4 4 cores bf16 1500-1850 tok/s, RSS 4.2 GB
#   (fp32 base b4 ~700 tok/s); muon costs -55..-67% tok/s on CPU, so high uses adamw.
# low recipe: lr 2e-3 with a long warmup (40%) and a 30% LR floor. The old lr 3e-3 / warmup 10% / floor 10% was unstable on a 2M model
# (one of three seeds regularly lagged by up to 0.09 val BPB); on a fixed Korean-wiki validation set the new recipe is ~0.2 BPB
# lower at 300-600 steps. A single fixed recipe is WORSE than the old one at 2400 steps (still under-trained: wants the higher lr),
# so `recipe_by_steps` moves from the short recipe to exactly the old one by 1800 steps (no gain beyond that) (journal: quality/journal.md).
# low = nano: the only preset that trains on ONE core in well under 1 GB (small needs 780+ MB for batch 1 alone, 612 tok/s)
# and it leaves the phone budget (3-4 GB RAM, ~2 GB app limit, Q4 well under 150 MB) almost untouched, so skills (LoRA/data)
# can be added without leaving the tier. mid = small (4+ GB RAM, 4+ cores / Apple M). high = base (8+ GB RAM, 4+ cores; CPU-only since the CPU update above).
_LOW = TierProfile(
    name="low", rank=0, title="Low", audience="No GPU, 2-4 GB RAM, 1-2 cores; runs on an old phone (3-4 GB RAM)",
    min_device="1 CPU core, 2 GB RAM (train < 1 GB; phone: 3-4 GB RAM, ~2 GB app limit)",
    min_ram_gb=0.0, min_cpus=1, min_vram_gb=0.0, apple_ok=True,
    preset="nano", vocab_size=2048, attn="gqa", mlp="swiglu", norm="rms", pos="rope",
    optim="adamw", amp="none", lr=2e-3, batch_size=8, grad_accum=1, steps=300, time_budget=0.0,
    eval_every=100, eval_batch_size=4, max_val_tokens=8192,
    sft_steps=60, sft_batch_size=4, grpo_steps=6, grpo_group_size=4, grpo_max_new_tokens=48, kv_cache=True,
    budget=TierBudget(max_params=2_100_000, max_train_ram_mb=580, max_q4_mb=1.2, max_gflops_per_token=0.0049, max_kv_cache_kb=420),
    note="Fixed 2M-parameter model; fits any phone. Skills are added as data or merged LoRA.",
    warmup_ratio=0.4, min_lr_ratio=0.3,
    # short runs want a gentle lr and a long warmup; from 1800 steps on the recipe IS the old one (3e-3 / 0.1 / 0.1): no measured gain there
    recipe_by_steps=((600, 2e-3, 0.4, 0.3), (1200, 2.5e-3, 0.2, 0.2), (1800, 3e-3, 0.1, 0.1)),
)
_MID = TierProfile(
    name="mid", rank=1, title="Mid", audience="Laptop or desktop, no GPU needed: 8-16 GB RAM, 4+ cores or an Apple M chip",
    min_device="8 GB RAM (auto picks it from 7 GiB; `--tier mid` also runs on 4 GB, train ~2 GB), 4 cores or Apple M (MPS); no GPU",
    min_ram_gb=7.0, min_cpus=4, min_vram_gb=0.0, apple_ok=True,
    preset="small", vocab_size=8192, attn="gqa", mlp="swiglu", norm="rms", pos="rope",
    optim="adamw", amp="auto", lr=1e-3, batch_size=8, grad_accum=2, steps=1000, time_budget=0.0,
    eval_every=200, eval_batch_size=16, max_val_tokens=32768,
    sft_steps=100, sft_batch_size=8, grpo_steps=10, grpo_group_size=4, grpo_max_new_tokens=48, kv_cache=True,
    # budget 2600->2900 MB: steady-state recalibration (mem_plan large fit, incl. the independent verifier points): estimate (fp32, b8, eval 16, +220 MB torch) is ~2650 MB, whole-CLI RSS measured 1.77 GB (bf16) .. 2.10 GB (fp32), i.e. the budget has >= 33% headroom over the measured worst case
    budget=TierBudget(max_params=27_500_000, max_train_ram_mb=2900, max_q4_mb=15.5, max_gflops_per_token=0.063, max_kv_cache_kb=2250),
    note="Default size profile only: no trained weights or premium data in the core.",
)
_HIGH = TierProfile(
    name="high", rank=2, title="High", audience="Desktop or laptop CPU, no GPU needed: 13+ GB RAM, 4+ cores (a GPU, e.g. Colab, only makes it faster)",
    min_device="12.5 GiB RAM for auto (train ~5 GB RSS; `--tier high` by hand works from ~8 GiB), 4 CPU cores (AMX/AVX512-BF16 recommended: bf16 is ~2x faster); no GPU. A CUDA GPU with 14 GiB+ also counts without the core minimum",
    # auto gate 12.5 GiB keeps a 12 GB laptop on mid in auto (user may relax; manual --tier high always works); phones stay on low in auto (DeviceInfo.phone)
    min_ram_gb=12.5, min_cpus=4, min_vram_gb=0.0, apple_ok=False, gpu_bypass_vram_gb=14.0, gpu_bypass_ram_gb=7.0, gpu_small_vram_gb=7.5, needs_fast_bf16_cpu=True,
    preset="base", vocab_size=16384, attn="gqa", mlp="swiglu", norm="rms", pos="rope",
    optim="adamw", amp="auto", lr=6e-4, batch_size=4, grad_accum=8, steps=3000, time_budget=0.0,
    eval_every=250, eval_batch_size=8, max_val_tokens=32768,
    sft_steps=200, sft_batch_size=16, grpo_steps=20, grpo_group_size=8, grpo_max_new_tokens=64, kv_cache=True,
    # budget 8900->6650 MB: high is CPU-only now (b4 x accum 8, eval 8, adamw): estimate ~6070 MB (fp32), whole-CLI RSS measured 4.15-4.19 GB (bf16) / 4.87 GB (fp32): >= 31% headroom (was a 16 GB VRAM profile)
    budget=TierBudget(max_params=92_500_000, max_train_ram_mb=6650, max_q4_mb=52.0, max_gflops_per_token=0.215, max_kv_cache_kb=13500),
    note="Default size profile only: no trained weights or premium data in the core.",
)
CORE_PROFILES: dict[str, TierProfile] = {p.name: p for p in (_LOW, _MID, _HIGH)}


# ----------------------------------------------------------------------------------------------- plugin registry
def _iter_entry_points() -> Iterable[Any]:
    """Entry points of group `minibrain.tiers` (a seam so tests can inject fake ones)."""
    from importlib import metadata

    try:
        return list(metadata.entry_points(group=ENTRY_POINT_GROUP))
    except Exception:  # noqa: BLE001 - discovery must never break the CLIs
        return []


_ATTN, _MLP, _NORM, _POS, _OPTIM, _AMP = ("gqa", "sda", "hybrid"), ("swiglu", "relu", "moe"), ("rms", "layer"), ("rope", "learned"), ("adamw", "muon", "adafactor"), ("auto", "bf16", "fp16", "none")


def _is_int(v: Any, minimum: int) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= minimum


def _is_num(v: Any, *, positive: bool = False) -> bool:
    """Finite real number (not bool/str/nan/inf), >= 0 (or > 0 when `positive`)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return False
    return v > 0 if positive else v >= 0


def recipe_for_steps(profile: TierProfile, steps: int) -> tuple[float, float, float]:
    """(lr, warmup_ratio, min_lr_ratio) for a run of `steps` optimizer steps: the profile's `recipe_by_steps` anchors interpolated
    linearly in log(steps), clamped to the first/last anchor; a profile without anchors returns its fixed fields."""
    pts = profile.recipe_by_steps
    if not pts:
        return profile.lr, profile.warmup_ratio, profile.min_lr_ratio
    if steps <= pts[0][0]:
        return pts[0][1:]
    if steps >= pts[-1][0]:
        return pts[-1][1:]
    for (s0, *v0), (s1, *v1) in zip(pts, pts[1:]):
        if s0 <= steps <= s1:
            t = math.log(steps / s0) / math.log(s1 / s0)
            return (v0[0] * (v1[0] / v0[0]) ** t, v0[1] + (v1[1] - v0[1]) * t, v0[2] + (v1[2] - v0[2]) * t)
    return pts[-1][1:]  # pragma: no cover


def validate_profile(p: TierProfile) -> TierProfile:
    """Return `p` with a lower-cased name, or raise ValueError/TypeError for an unusable profile (strict types: no bool/str/nan)."""
    if not isinstance(p, TierProfile):
        raise TypeError(f"expected TierProfile, got {type(p).__name__}")
    if not isinstance(p.name, str):
        raise TypeError(f"tier name must be a str, got {type(p.name).__name__}")
    name = p.name.strip().lower()
    if not name or name == "auto":
        raise ValueError(f"invalid tier name {p.name!r}")
    bad = lambda what: ValueError(f"profile {name!r}: {what}")  # noqa: E731
    if p.preset not in PRESETS:
        raise bad(f"unknown preset {p.preset!r}")
    for field_name, allowed in (("attn", _ATTN), ("mlp", _MLP), ("norm", _NORM), ("pos", _POS), ("optim", _OPTIM), ("amp", _AMP)):
        if getattr(p, field_name) not in allowed:
            raise bad(f"{field_name}={getattr(p, field_name)!r} not in {allowed}")
    for field_name in ("batch_size", "grad_accum", "steps", "eval_batch_size", "sft_steps", "sft_batch_size", "grpo_steps", "grpo_group_size", "grpo_max_new_tokens", "vocab_size"):
        if not _is_int(getattr(p, field_name), 1):
            raise bad(f"{field_name} must be an int >= 1, got {getattr(p, field_name)!r}")
    for field_name in ("rank", "min_cpus", "eval_every", "max_val_tokens"):
        if not _is_int(getattr(p, field_name), 0 if field_name != "rank" else -(10**6)):
            raise bad(f"{field_name} must be an int >= 0, got {getattr(p, field_name)!r}")
    for field_name in ("min_ram_gb", "min_vram_gb", "time_budget", "gpu_bypass_vram_gb", "gpu_bypass_ram_gb", "gpu_small_vram_gb"):
        if not _is_num(getattr(p, field_name)):
            raise bad(f"{field_name} must be a finite number >= 0, got {getattr(p, field_name)!r}")
    if not _is_num(p.lr, positive=True):
        raise bad(f"lr must be a finite number > 0, got {p.lr!r}")
    if not (_is_num(p.warmup_ratio) and p.warmup_ratio < 1.0):
        raise bad(f"warmup_ratio must be a finite number in [0, 1), got {p.warmup_ratio!r}")
    if not (_is_num(p.min_lr_ratio) and p.min_lr_ratio <= 1.0):
        raise bad(f"min_lr_ratio must be a finite number in [0, 1], got {p.min_lr_ratio!r}")
    if not isinstance(p.recipe_by_steps, tuple):
        raise bad("recipe_by_steps must be a tuple of (steps, lr, warmup_ratio, min_lr_ratio)")
    prev = 0
    for anchor in p.recipe_by_steps:
        if not (isinstance(anchor, tuple) and len(anchor) == 4 and _is_int(anchor[0], prev + 1) and _is_num(anchor[1], positive=True)
                and _is_num(anchor[2]) and anchor[2] < 1.0 and _is_num(anchor[3]) and anchor[3] <= 1.0):
            raise bad(f"bad recipe_by_steps anchor {anchor!r}: need (steps strictly increasing, lr > 0, warmup in [0,1), min_lr in [0,1])")
        prev = anchor[0]
    if p.recipe_by_steps and (p.lr, p.warmup_ratio, p.min_lr_ratio) != tuple(p.recipe_by_steps[0][1:]):
        # the fixed fields are the first anchor's values; if they differ (e.g. a plugin did replace(low, lr=...)) the anchors would
        # silently override what the plugin asked for
        raise bad("lr / warmup_ratio / min_lr_ratio differ from the first recipe_by_steps anchor, which would override them: "
                  "set recipe_by_steps=() (fixed recipe) or change the anchors too")
    for field_name in ("apple_ok", "kv_cache", "needs_fast_bf16_cpu"):
        if not isinstance(getattr(p, field_name), bool):
            raise bad(f"{field_name} must be a bool, got {getattr(p, field_name)!r}")
    for field_name in ("title", "audience", "min_device", "note"):
        if not isinstance(getattr(p, field_name), str):
            raise bad(f"{field_name} must be a str")
    b = p.budget
    if not isinstance(b, TierBudget) or not all(_is_num(getattr(b, f), positive=True) for f in ("max_params", "max_train_ram_mb", "max_q4_mb", "max_gflops_per_token", "max_kv_cache_kb")):
        raise bad("budget must be a TierBudget with finite positive limits")
    out = replace(p, name=name)
    out.model_config()  # raises ValueError for impossible architectures (vocab < 257, head dims, ...)
    # dry run of everything the CLIs do with a profile, so a late surprise cannot escape as a traceback
    for probe in (DeviceInfo(None, 1, "cpu"), DeviceInfo(1 << 33, 8, "cuda", 1 << 34), DeviceInfo(1 << 33, 2, "mps")):
        unmet(out, probe)
    for mapping in (PRETRAIN_MAPPING, SFT_MAPPING, GRPO_MAPPING):
        for attr in mapping.values():
            getattr(out, attr)
    return out


def _normalise_plugin(obj: Any) -> tuple[dict[str, TierProfile], dict[str, Any]]:
    if callable(obj) and not isinstance(obj, (dict, TierProfile)):
        obj = obj()
    if isinstance(obj, dict):
        raw_profiles = obj.get("profiles", {})
        resources = dict(obj.get("resources", {}) or {})
    else:
        raw_profiles, resources = obj, {}
    if isinstance(raw_profiles, TierProfile):
        items = [raw_profiles]
    elif isinstance(raw_profiles, dict):
        items = list(raw_profiles.values())
    else:
        items = list(raw_profiles or [])
    profiles: dict[str, TierProfile] = {}
    for p in items:
        v = validate_profile(p)
        profiles[v.name] = v
    return profiles, resources


_REGISTRY_CACHE: dict[tuple, tuple[dict[str, TierProfile], dict[str, Any]]] = {}


def _copy_resources(resources: dict[str, Any]) -> dict[str, Any]:
    """Deep copy per key so a caller cannot change what the cache holds; only a resource that cannot be copied (a lock, a
    handle) is shared as is, the others are still copied."""
    out: dict[str, Any] = {}
    for k, v in resources.items():
        try:
            out[k] = copy.deepcopy(v)
        except Exception:  # noqa: BLE001
            out[k] = v
    return out


def reset_registry_cache() -> None:
    """Forget the cached registry (tests, or a long-lived process that installs a plugin at run time)."""
    _REGISTRY_CACHE.clear()


def _registry_key(eps: list[Any]) -> tuple:
    """Cache key: the entry point OBJECTS themselves (the cache keeps them alive, so a freed object's id can never be reused and
    hit a stale entry) plus the current contents of CORE_PROFILES (patching it later is noticed)."""
    return (tuple(eps), tuple(CORE_PROFILES.items()))


def load_registry() -> tuple[dict[str, TierProfile], dict[str, Any]]:
    """(profiles by name, resources by name): the core profiles, then every plugin's additions on top.

    Cached per process, keyed on the set of installed entry points, so the TIER_PLUGIN_SKIPPED / TIER_OVERRIDDEN lines are
    printed once per process rather than once per call; `reset_registry_cache()` clears it. Callers get copies.
    A plugin that failed (TIER_PLUGIN_SKIPPED) is not retried within the process either, until `reset_registry_cache()`.

    Policy: the open-source ``low`` tier is protected: a plugin that tries to replace it is rejected as a whole
    (TIER_PLUGIN_SKIPPED with the reason). ``mid``/``high`` are default size profiles meant to be replaced by a private
    package: that works and prints one ``TIER_OVERRIDDEN=<name> by <plugin>`` line. New names simply add tiers.
    """
    eps = list(_iter_entry_points())
    key: tuple | None = _registry_key(eps)
    try:
        hit = _REGISTRY_CACHE.get(key)  # type: ignore[arg-type]
    except TypeError:  # an unhashable entry point: no caching, the old behaviour
        key, hit = None, None
    if hit is not None:
        return dict(hit[0]), _copy_resources(hit[1])
    profiles = dict(CORE_PROFILES)
    resources: dict[str, Any] = {}
    for ep in eps:
        ep_name = getattr(ep, "name", "?")
        try:
            add_p, add_r = _normalise_plugin(ep.load())
            if PROTECTED_TIER in add_p:
                raise ValueError(f"the core tier {PROTECTED_TIER!r} cannot be overridden by a plugin")
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # noqa: BLE001 - includes SystemExit from a plugin's import-time code
            print(f"TIER_PLUGIN_SKIPPED={ep_name}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            continue
        for name in add_p:
            if name in profiles:
                print(f"TIER_OVERRIDDEN={name} by {ep_name}", file=sys.stderr, flush=True)
        profiles.update(add_p)
        resources.update(add_r)
    if key is not None:
        _REGISTRY_CACHE[key] = (dict(profiles), _copy_resources(resources))
    return profiles, resources


def get_profiles() -> dict[str, TierProfile]:
    return load_registry()[0]


def get_resource(name: str, default: Any = None) -> Any:
    """An extra resource registered by a plugin package (None/default when absent)."""
    return load_registry()[1].get(name, default)


# ----------------------------------------------------------------------------------------------- hardware -> tier
@dataclass(frozen=True)
class DeviceInfo:
    total_ram: int | None
    cpus: int
    accelerator: str
    vram_bytes: int | None = None
    machine: str | None = None  # platform.machine(); None = not known (hand-built DeviceInfo): the mps check then trusts the accelerator
    phone: bool = False  # Android/iOS: `auto` never goes above the low tier (decided 2026-12-19; `--tier mid` by hand still works)


APPLE_SILICON_MACHINES = frozenset({"arm64", "aarch64"})


def _is_apple_silicon(dev: DeviceInfo) -> bool:
    """MPS alone does not mean an M chip: Intel Macs with a Metal GPU report it too (and are slow, few-core machines)."""
    if dev.accelerator != "mps":
        return False
    return dev.machine is None or dev.machine.lower() in APPLE_SILICON_MACHINES


def probe_device() -> DeviceInfo:
    info = hw.probe()
    vram = None
    if info.accelerator == "cuda":
        try:
            import torch

            vram = int(torch.cuda.get_device_properties(0).total_memory)
        except Exception:  # noqa: BLE001
            vram = None
    return DeviceInfo(info.total_ram, info.cpus, info.accelerator, vram, platform.machine(), hw.is_phone())


def _cpu_fast_bf16() -> bool:
    """bf16 autocast is measurably faster on this machine's CPU (cached per process; any error means no)."""
    try:
        from .train_torch import cpu_bf16_native

        return bool(cpu_bf16_native())
    except Exception:  # noqa: BLE001
        return False


def _gpu_bypass(profile: TierProfile, dev: DeviceInfo) -> bool:
    return profile.gpu_bypass_vram_gb > 0 and dev.accelerator == "cuda" and dev.vram_bytes is not None and dev.vram_bytes >= profile.gpu_bypass_vram_gb * GIB


def _gpu_small_ok(profile: TierProfile, dev: DeviceInfo) -> bool:
    """A CUDA GPU with known VRAM >= gpu_small_vram_gb: the training runs on the GPU, not the CPU.

    Basis for high's 7.5 GiB: batch 4 / eval 8 estimate is 4.4 GiB (bf16) or 5.7 GiB (fp32) plus the CUDA context (~0.5 GiB),
    so it fits an 8 GB card (which reports ~7.7-7.9 GiB) in either precision; 2/4/6 GiB cards still fail the gate (the
    pre-flight RAM check does not cover the GPU).
    """
    return profile.gpu_small_vram_gb > 0 and dev.accelerator == "cuda" and dev.vram_bytes is not None and dev.vram_bytes >= profile.gpu_small_vram_gb * GIB


def unmet(profile: TierProfile, dev: DeviceInfo) -> list[str]:
    """Reasons `dev` does not meet `profile`'s hardware gate (empty list = fits)."""
    out: list[str] = []
    min_ram = profile.gpu_bypass_ram_gb if (profile.gpu_bypass_ram_gb > 0 and _gpu_bypass(profile, dev)) else profile.min_ram_gb
    if min_ram > 0:
        if dev.total_ram is None:
            out.append("RAM unknown")
        elif dev.total_ram < min_ram * GIB:
            out.append(f"RAM {dev.total_ram / GIB:.1f} GiB < {min_ram:g} GiB")
    if profile.min_vram_gb > 0:
        if dev.accelerator != "cuda" or dev.vram_bytes is None:
            out.append("no CUDA GPU")
        elif dev.vram_bytes < profile.min_vram_gb * GIB:
            out.append(f"GPU {dev.vram_bytes / GIB:.1f} GiB < {profile.min_vram_gb:g} GiB")
    elif dev.cpus < profile.min_cpus and not (profile.apple_ok and _is_apple_silicon(dev)) and not _gpu_bypass(profile, dev):
        out.append(f"{dev.cpus} CPU < {profile.min_cpus}")
    if profile.gpu_small_vram_gb > 0 and dev.accelerator == "cuda" and not _gpu_bypass(profile, dev) and not _gpu_small_ok(profile, dev):
        if dev.vram_bytes is None:
            out.append("GPU memory unknown")
        else:
            out.append(f"GPU {dev.vram_bytes / GIB:.1f} GiB < {profile.gpu_small_vram_gb:g} GiB")
    if not out and profile.needs_fast_bf16_cpu and not _gpu_small_ok(profile, dev) and not _gpu_bypass(profile, dev) and not _cpu_fast_bf16():
        out.append("no fast bf16 on this CPU (needs AMX or AVX512-BF16)")  # checked last: the 0.35 s benchmark only runs when RAM/cores pass
    return out


def describe_device(dev: DeviceInfo) -> str:
    ram = "unknown" if dev.total_ram is None else f"{dev.total_ram / GIB:.1f} GiB"
    gpu = f", GPU {dev.vram_bytes / GIB:.1f} GiB" if dev.vram_bytes else ""
    phone = ", phone" if dev.phone else ""
    return f"RAM {ram}, {dev.cpus} CPU, accelerator={dev.accelerator}{gpu}{phone}"


def resolve_tier(name_or_auto: str = "auto", *, dev: DeviceInfo | None = None, verbose: bool = True) -> TierProfile:
    """Return the profile for `low|mid|high|<plugin tier>`; `auto` = the largest tier whose hardware gate passes.

    Prints a ``TIER=<name> (<reason>)`` line (verbose). The mem_plan pre-flight of each CLI still runs on top.
    """
    profiles = get_profiles()
    key = "auto" if name_or_auto is None else str(name_or_auto).strip().lower()  # "" is an error, not auto
    if key != "auto":
        if key not in profiles:
            raise ValueError(f"unknown tier {name_or_auto!r}; choose from auto, {', '.join(sorted(profiles, key=lambda n: profiles[n].rank))}")
        prof = profiles[key]
        if verbose:
            print(f"TIER={prof.name} (explicit; model={prof.preset}, tier vocab {prof.vocab_size} unless --data-dir/--load set the tokenizer; needs {prof.min_device})", flush=True)
        return prof
    dev = dev or probe_device()
    ranked = sorted(profiles.values(), key=lambda p: -p.rank)
    skipped: list[str] = []
    chosen = ranked[-1]
    # A phone's app memory limit (~2 GB) is below mid's training budget even on an 8 GB phone, so `auto` stays on low there.
    phone_cap = profiles[PROTECTED_TIER].rank if dev.phone and PROTECTED_TIER in profiles else None
    for prof in ranked:
        if phone_cap is not None and prof.rank > phone_cap:
            skipped.append(f"{prof.name}: phone (auto stays on {PROTECTED_TIER}; pass --tier {prof.name} to force)")
            continue
        why = unmet(prof, dev)
        if not why:
            chosen = prof
            break
        skipped.append(f"{prof.name}: {'; '.join(why)}")
    if verbose:
        extra = f"; not {', '.join(skipped)}" if skipped and chosen is not ranked[0] else ""
        print(f"TIER={chosen.name} (auto: {describe_device(dev)}{extra})", flush=True)
        _note_below_minimum(chosen, ranked[-1], dev)
    return chosen


def _note_below_minimum(chosen: TierProfile, lowest: TierProfile, dev: DeviceInfo) -> None:
    """After `auto`: a one-line TIER_NOTE when this machine is too small for the tier it got. Never refuses.
    - the CORE `low` tier was chosen and RAM is under LOW_FLOOR_RAM_GB: training barely fits at all;
    - the lowest tier (a plugin may add one below `low`) was chosen although it fails its own gate."""
    if chosen is lowest:
        why = unmet(lowest, dev)
        if why:
            print(f"TIER_NOTE=this machine does not meet the {lowest.name} tier's minimum ({'; '.join(why)}); using {lowest.name} anyway, it may not fit", flush=True)
            return
    if chosen is CORE_PROFILES.get(PROTECTED_TIER) and dev.total_ram is not None and dev.total_ram < LOW_FLOOR_RAM_GB * GIB:
        print(
            f"TIER_NOTE=RAM {math.floor(dev.total_ram / GIB * 100) / 100:.2f} GiB is below the minimum recommended for {chosen.name} (about 2 GB recommended; "
            f"under {LOW_FLOOR_RAM_GB:g} GiB training barely fits at all); using {chosen.name} anyway, it may not fit",
            flush=True,
        )


# ----------------------------------------------------------------------------------------------- budgets
def param_inventory(cfg: ModelConfig) -> list[tuple[str, tuple[int, ...]]]:
    """(name, shape) of every distinct parameter tensor (tied weights once), from a meta-device model: no weights allocated."""
    import torch

    from .model_torch import ModernGPT

    with torch.device("meta"):
        m = ModernGPT(cfg)
    seen: set[int] = set()
    out: list[tuple[str, tuple[int, ...]]] = []
    for n, p in m.named_parameters():
        if id(p) not in seen:
            seen.add(id(p))
            out.append((n, tuple(p.shape)))
    return out


def count_params(cfg: ModelConfig) -> int:
    total = 0
    for _, shape in param_inventory(cfg):
        n = 1
        for d in shape:
            n *= d
        total += n
    return total


def q4_bytes(cfg: ModelConfig) -> int:
    """Estimated Q4_0 file size: every 2-D weight at 18 bytes / 32 weights, 1-D tensors (norms, SDA gates) kept in fp32."""
    total = 0
    for _, shape in param_inventory(cfg):
        n = 1
        for d in shape:
            n *= d
        if len(shape) >= 2 and shape[-1] % 32 == 0:
            total += n // 32 * Q4_0_BYTES_PER_32
        else:
            total += 4 * n
    return total


def decode_flops_per_token(cfg: ModelConfig, context: int | None = None) -> float:
    """Proxy for the cost of generating one token at `context` (default block_size): 2 FLOPs per used weight plus attention.

    Counts matmul weights actually used per token (MoE: router + top_k experts; embedding lookup excluded, lm_head
    included), attention scores/values over the cache (4 * heads * head_dim * context per gqa layer) and the SDA state
    update (~6 * heads * head_dim^2 per sda layer). Not a wall-clock prediction; a stable number to guard against growth.
    """
    ctx = cfg.block_size if context is None else context
    e, hd = cfg.n_embd, cfg.head_dim
    macs = 0.0
    attn_extra = 0.0
    for li in range(cfg.n_layer):
        if cfg.layer_attn_kind(li) == "gqa":
            macs += e * cfg.n_head * hd + 2 * e * cfg.n_kv_head * hd + e * e
            attn_extra += 4.0 * cfg.n_head * hd * ctx
        else:
            macs += 4 * e * e + e * cfg.n_head * cfg.sda_groups + e * cfg.n_head
            attn_extra += 6.0 * cfg.n_head * hd * hd
        if cfg.mlp == "swiglu":
            macs += 3 * e * cfg.swiglu_hidden
        elif cfg.mlp == "relu":
            macs += 2 * e * 4 * e
        else:
            macs += e * cfg.n_experts + cfg.moe_top_k * 3 * e * cfg.moe_hidden
    macs += e * cfg.vocab_size
    return 2.0 * macs + attn_extra


def decode_cache_bytes(cfg: ModelConfig, dtype_bytes: int = 4) -> int:
    """Decode state at block_size: K+V per gqa layer, the recurrent matrix per sda layer (what DecodeCache allocates)."""
    total = 0
    for li in range(cfg.n_layer):
        if cfg.layer_attn_kind(li) == "gqa":
            total += 2 * cfg.n_kv_head * cfg.head_dim * cfg.block_size * dtype_bytes
        else:
            total += cfg.n_head * cfg.head_dim * cfg.head_dim * dtype_bytes
    return total


def train_ram_bytes(cfg: ModelConfig, n_params: int, batch: int, eval_batch: int, optim: str = "adamw", gpu: bool = False) -> int:
    """Training memory for one micro-batch.

    CPU/MPS tiers: mem_plan's estimate plus the interpreter/torch baseline it leaves out. GPU tiers (`gpu=True`): the same
    model with activations counted at half precision (bf16/fp16 autocast, measured ~0.8x of that on a T4) and no host baseline;
    this is VRAM, and the mem_plan pre-flight does not run on CUDA.
    """
    from . import mem_plan

    states = {"adamw": 3, "muon": 2, "adafactor": 1}.get(optim, 3)
    if not gpu:
        return mem_plan.estimate_bytes(cfg, n_params, batch, eval_batch, state_floats_per_param=states) + TORCH_BASELINE_MB * MB
    n_tok = batch * cfg.block_size
    act = 0.5 * n_tok * 4 * (mem_plan.ACT_K * cfg.n_layer * cfg.n_embd + mem_plan.LOGIT_K * cfg.vocab_size)
    train = mem_plan.FIXED_BYTES + states * 4 * n_params + act
    n_e = eval_batch * cfg.block_size
    ev = mem_plan.EVAL_FIXED_BYTES + 0.5 * (mem_plan.EVAL_LOGIT_K * n_e * cfg.vocab_size * 4 + mem_plan.EVAL_ACT_K * n_e * cfg.n_embd * 4)
    return int((4 * n_params + max(train, ev + states * 4 * n_params)) * mem_plan.SAFETY)


@dataclass(frozen=True)
class TierMetrics:
    params: int
    train_ram_mb: float
    q4_mb: float
    gflops_per_token: float
    kv_cache_kb: float


def tier_metrics(profile: TierProfile) -> TierMetrics:
    cfg = profile.model_config()
    n = count_params(cfg)
    return TierMetrics(
        params=n,
        train_ram_mb=train_ram_bytes(cfg, n, profile.batch_size, profile.eval_batch_size, profile.optim, gpu=profile.min_vram_gb > 0) / MB,
        q4_mb=q4_bytes(cfg) / MB,
        gflops_per_token=decode_flops_per_token(cfg) / 1e9,
        kv_cache_kb=decode_cache_bytes(cfg) / 1024,
    )


def budget_violations(profile: TierProfile, m: TierMetrics | None = None) -> list[str]:
    m = m or tier_metrics(profile)
    b = profile.budget
    checks = [
        ("params", m.params, b.max_params),
        ("train_ram_mb", m.train_ram_mb, b.max_train_ram_mb),
        ("q4_mb", m.q4_mb, b.max_q4_mb),
        ("gflops_per_token", m.gflops_per_token, b.max_gflops_per_token),
        ("kv_cache_kb", m.kv_cache_kb, b.max_kv_cache_kb),
    ]
    return [f"{k}={v:.4g} > budget {lim:.4g}" for k, v, lim in checks if v > lim]


def measure_decode_tok_s(profile: TierProfile, threads: int = 1, new_tokens: int = 48, use_cache: bool = True, repeats: int = 2) -> float:
    """Measured generation speed (tokens/s, best of `repeats`) of the tier's model, random weights, on this CPU."""
    import time

    import torch

    from .model_torch import ModernGPT

    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        torch.manual_seed(0)
        model = ModernGPT(profile.model_config()).eval()
        prompt = torch.randint(0, profile.vocab_size, (1, 8))
        model.generate(prompt, 4, use_cache=use_cache)  # warm-up
        best = 0.0
        for _ in range(repeats):
            t0 = time.perf_counter()
            model.generate(prompt, new_tokens, top_k=40, use_cache=use_cache)
            best = max(best, new_tokens / (time.perf_counter() - t0))
        return best
    finally:
        torch.set_num_threads(prev)


# ----------------------------------------------------------------------------------------------- CLI glue
def add_tier_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tier",
        default=None,
        metavar="low|mid|high|auto",
        help="Hardware tier: sets model size and training defaults (explicit flags still win; auto = largest tier that fits "
        "this machine). Omitted: the old defaults, unchanged",
    )
    parser.add_argument(
        "--kv-cache",
        default="auto",
        choices=["auto", "on", "off"],
        help="Incremental decode for samples / GRPO rollouts. auto = on under --tier, off otherwise (old numbers). "
        "In fp32 the logits match the full forward to ~1e-6 and the tests produce identical tokens; in bf16/fp16 a near-tie can "
        "give a different sampled token",
    )


def explicit_dests(parser: argparse.ArgumentParser, argv: list[str] | None) -> set[str]:
    """Destinations the user set on the command line (abbreviations and `--flag=value` included)."""
    probe = copy.deepcopy(parser)
    for act in probe._actions:  # noqa: SLF001
        act.default = argparse.SUPPRESS
    probe._defaults = {}  # noqa: SLF001
    ns, _ = probe.parse_known_args(sys.argv[1:] if argv is None else argv)
    return set(vars(ns))


def apply_tier(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    argv: list[str] | None,
    mapping: dict[str, str],
    *,
    resolve: Any = None,
) -> TierProfile | None:
    """If --tier was given: fill every arg the user did not set from the profile (`mapping`: arg dest -> profile attribute).

    Also resolves --kv-cache (auto = on under a tier). Without --tier only the kv_cache default (off) is resolved.
    """
    tier_name = getattr(args, "tier", None)
    args.tier_profile = None
    if tier_name is None:
        args.kv_cache_on = args.kv_cache == "on"
        return None
    if not str(tier_name).strip():
        parser.error("--tier needs a value: low, mid, high or auto")
    try:
        profile = (resolve or resolve_tier)(tier_name)
    except ValueError as err:
        parser.error(str(err))
    given = explicit_dests(parser, argv)
    applied: list[str] = []
    for dest, attr in mapping.items():
        if dest in given or not hasattr(args, dest):
            continue
        setattr(args, dest, getattr(profile, attr))
        applied.append(f"{dest}={getattr(profile, attr)}")
    args.tier_profile = profile
    args.kv_cache_on = args.kv_cache == "on" or (args.kv_cache == "auto" and profile.kv_cache)
    print(f"TIER_DEFAULTS={profile.name} " + " ".join(applied) + f" kv_cache={'on' if args.kv_cache_on else 'off'}", flush=True)
    print(f"{PRODUCT_NAME} tier {profile.title}: {profile.audience}", flush=True)
    return profile


def _arch(cfg: ModelConfig) -> tuple:
    return (cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.n_kv_head, cfg.block_size, cfg.attn, cfg.mlp, cfg.norm, cfg.pos)


_VOCAB_CAUSE = {
    "load": "the vocabulary comes from the --load checkpoint's tokenizer",
    "data-dir": "the tokenizer in --data-dir decides the vocabulary (a bigger corpus or a larger --vocab-size in data_prep gives the tier's)",
    "corpus": "the tokenizer trained on --corpus decides the vocabulary (a larger corpus gives the tier's)",
    "builtin": "the built-in corpus decides the vocabulary (the tokenizer is trained on it and capped by its size)",
    "data": "the tokenizer trained on the post-training data decides the vocabulary",
}


def report_model(profile: TierProfile | None, cfg: ModelConfig, n_params: int, tok_vocab: int, source: str = "data-dir") -> None:
    """With --tier: print the model actually used, and one TIER_NOTE per reason it differs from the tier's nominal model.

    `source` says where the tokenizer/model came from: ``load`` (checkpoint), ``data-dir``, ``corpus``, ``builtin`` (no data
    given: the built-in corpus) or ``data`` (SFT/GRPO training data). A checkpoint or explicit flags can change the structure
    (layers/width/heads...), the tokenizer changes the vocabulary; each is explained separately and correctly.
    """
    if profile is None:
        return
    print(f"TIER_MODEL={profile.name} arch={cfg.n_layer}L/{cfg.n_embd}d vocab={tok_vocab} params={n_params:,}", flush=True)
    arch_diff = _arch(cfg) != _arch(profile.model_config(vocab_size=tok_vocab))
    vocab_diff = tok_vocab != profile.vocab_size
    if not (arch_diff or vocab_diff):
        return
    nominal = count_params(profile.model_config())
    size = f"{n_params / 1e6:.2f}M params instead of the tier's {nominal / 1e6:.2f}M"
    if arch_diff:
        why = (
            f"the model structure comes from the --load checkpoint and wins over the tier's {profile.preset}"
            if source == "load"
            else f"explicit flags (--preset/--attn/--mlp/...) override the tier's {profile.preset} structure"
        )
        print(f"TIER_NOTE=model is {cfg.n_layer}L/{cfg.n_embd}d, not the {profile.name} tier's {profile.preset} ({size}): {why}", flush=True)
    if vocab_diff:
        print(
            f"TIER_NOTE=vocab {tok_vocab} instead of the {profile.name} tier's {profile.vocab_size}: {_VOCAB_CAUSE.get(source, _VOCAB_CAUSE['data-dir'])}"
            + ("" if arch_diff else f" ({size})"),
            flush=True,
        )


PRETRAIN_MAPPING = {
    "preset": "preset", "vocab_size": "vocab_size", "attn": "attn", "mlp": "mlp", "norm": "norm", "pos": "pos",
    "optim": "optim", "amp": "amp", "lr": "lr", "batch_size": "batch_size", "grad_accum": "grad_accum", "steps": "steps",
    "time_budget": "time_budget", "eval_every": "eval_every", "eval_batch_size": "eval_batch_size",
    "max_val_tokens": "max_val_tokens", "warmup_ratio": "warmup_ratio", "min_lr_ratio": "min_lr_ratio",
}
SFT_MAPPING = {"preset": "preset", "vocab_size": "vocab_size", "steps": "sft_steps", "batch_size": "sft_batch_size", "amp": "amp"}
GRPO_MAPPING = {"preset": "preset", "vocab_size": "vocab_size", "steps": "grpo_steps", "group_size": "grpo_group_size",
                "max_new_tokens": "grpo_max_new_tokens"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"{PRODUCT_NAME} hardware tiers")
    parser.add_argument("--tier", default="auto")
    args = parser.parse_args(argv)
    prof = resolve_tier(args.tier)
    m = tier_metrics(prof)
    print(f"model={prof.preset} vocab={prof.vocab_size} params={m.params:,} train_ram~{m.train_ram_mb:.0f} MB q4~{m.q4_mb:.1f} MB "
          f"gflops/token={m.gflops_per_token:.4f} kv_cache={m.kv_cache_kb:.0f} KB")
    return 0


if __name__ == "__main__":
    # `python -m minibrain.tiers` runs this file as `__main__`, a second copy of the module: a plugin that imports
    # `minibrain.tiers.TierProfile` would then fail the isinstance check. Delegate to the canonical module instead.
    from minibrain.cli_common import make_stdio_safe
    from minibrain.tiers import main as _main

    make_stdio_safe()

    raise SystemExit(_main())
