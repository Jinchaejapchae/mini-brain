"""From-scratch PyTorch GRPO (Group Relative Policy Optimization / RLVR) trainer."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from . import mem_plan, tiers
from .brand import PRODUCT_NAME
from .bpe import ByteBPETokenizer
from .config import PRESETS, ModelConfig, build_config
from .model_torch import DecodeCache, ModernGPT
from .posttrain_data import (
    CHATML_END,
    DEFAULT_SYSTEM_PROMPT,
    format_chat_prompt,
    generate_reasoning_dataset,
    resolve_system_prompt,
    score_reasoning_response,
    system_prompt_arg,
)
from .safeio import CheckpointDiskError, exit_for_disk_error
from .train_torch import resolve_device, save_final_checkpoint, save_torch_checkpoint


def compute_group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """Normalize rewards within a rollout group; guard zero-variance groups to avoid NaN."""
    if not rewards:
        return []
    mean = sum(rewards) / float(len(rewards))
    var = sum((r - mean) ** 2 for r in rewards) / float(len(rewards))
    std = math.sqrt(var)
    if std < 1e-8:
        return [0.0] * len(rewards)
    return [(r - mean) / (std + eps) for r in rewards]


def schulman_kl_penalty(logp_new: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """Non-negative unbiased KL estimator exp(ref - new) - (ref - new) - 1."""
    diff = torch.clamp(logp_ref - logp_new, -20.0, 20.0)
    return torch.exp(diff) - diff - 1.0


def _completion_token_logprobs(
    model: ModernGPT,
    full_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Compute per-token log-probabilities for completion slice full_ids[:, prompt_len:]."""
    inputs = full_ids[:, :-1]
    target_comp = full_ids[:, prompt_len:]
    logits, _ = model(inputs)
    comp_logits = logits[:, prompt_len - 1 :, :]
    log_probs = F.log_softmax(comp_logits.float(), dim=-1)
    return torch.gather(log_probs, dim=-1, index=target_comp.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def _rollout_group(
    model: ModernGPT,
    prompt_ids: list[int],
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    eos_id: int,
    device: torch.device,
    kv_cache: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Generate group_size completions and return (full_ids, comp_mask, effective_prompt_len).

    `kv_cache=True` decodes incrementally instead of re-running the whole sequence per token (context never exceeds
    block_size here, so no sliding-window fallback is needed). Logits agree with the full forward to ~1e-6, so sampled
    tokens can in rare near-tie cases differ from the default path; hence it is opt-in (--kv-cache on / any --tier).
    """
    was_training = model.training
    model.eval()

    min_gen = min(max_new_tokens, max(4, model.cfg.block_size // 3))
    max_prompt = max(1, model.cfg.block_size - min_gen)
    p_ids = list(prompt_ids)
    if len(p_ids) > max_prompt:
        p_ids = [p_ids[0]] + p_ids[-(max_prompt - 1) :] if max_prompt > 1 else [p_ids[0]]

    prompt_len = len(p_ids)
    eff_new = max(1, min(max_new_tokens, model.cfg.block_size - prompt_len))
    cur = torch.tensor([p_ids] * group_size, dtype=torch.long, device=device)
    finished = torch.zeros(group_size, dtype=torch.bool, device=device)
    masks: list[torch.Tensor] = []

    temp = max(temperature, 1e-4)
    cache = DecodeCache(model.cfg) if kv_cache else None
    for step_i in range(eff_new):
        if cache is not None:
            logits = model.forward_cached(cur if step_i == 0 else cur[:, -1:], cache)
        else:
            logits, _ = model(cur)
        next_logits = logits[:, -1, :].float() / temp
        if top_k > 0:
            k = min(top_k, next_logits.size(-1))
            vals, _ = torch.topk(next_logits, k)
            next_logits = next_logits.masked_fill(next_logits < vals[:, [-1]], float("-inf"))
        probs = F.softmax(next_logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)

        active = ~finished
        masks.append(active.float())
        next_tok = torch.where(active.unsqueeze(1), next_tok, torch.full_like(next_tok, eos_id))
        cur = torch.cat([cur, next_tok], dim=1)
        finished = finished | (next_tok.squeeze(1) == eos_id)
        if bool(finished.all().item()):
            break

    if was_training:
        model.train()
    return cur, torch.stack(masks, dim=1), prompt_len


def load_grpo_records(
    grpo_data: Path | None = None,
    n_examples: int = 32,
    seed: int = 42,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """`system_prompt` applies to the synthetic records only; --grpo-data rows keep their own system field."""
    if grpo_data is not None:
        out: list[dict[str, str]] = []
        for line in grpo_data.resolve().read_text(encoding="utf-8").splitlines():
            clean = line.strip()
            if not clean:
                continue
            row = json.loads(clean)
            if "prompt" in row and "answer" in row:
                out.append(
                    {
                        "system": str(row.get("system") or DEFAULT_SYSTEM_PROMPT),
                        "prompt": str(row["prompt"]),
                        "answer": str(row["answer"]),
                        "response": str(row.get("response") or ""),
                    }
                )
        if not out:
            raise RuntimeError(f"No valid prompt/answer records found in {grpo_data}")
        return out

    # stays easy on purpose: hard tasks are far beyond a ~25M model (zero-std will be high either way)
    raw = generate_reasoning_dataset(n_examples=n_examples, seed=seed, system_prompt=system_prompt)
    return [
        {
            "system": r["system"],
            "prompt": r["prompt"],
            "answer": r["answer"],
            "response": r["response"],
        }
        for r in raw
    ]


def _decode_completion(tok: ByteBPETokenizer, token_ids: list[int], eos_id: int) -> str:
    clean: list[int] = []
    for tid in token_ids:
        if tid == eos_id:
            break
        clean.append(tid)
    return tok.decode(clean)


class _OomState:
    """Shared retry state of one GRPO run: current rollouts-per-forward chunk and the number of OOM retries used."""

    def __init__(self, chunk: int, group: int) -> None:
        self.chunk = chunk
        self.group = group
        self.retries = 0

    def on_oom(self, exc: BaseException, optimizer: torch.optim.Optimizer) -> None:
        """Halve the chunk (or raise `exc` when that is impossible / the retry limit is hit)."""
        self.retries += 1
        if self.chunk <= 1 or self.retries > mem_plan.MAX_OOM_RETRIES:
            print(mem_plan.oom_giveup_message("grpo"), file=sys.stderr, flush=True)
            raise exc
        new_chunk = next(d for d in [*mem_plan._divisors_desc(self.group), 1] if d < self.chunk)
        print(
            mem_plan.oom_retry_message(
                "grpo", self.chunk, new_chunk, self.group // self.chunk, self.group // new_chunk, self.retries, mem_plan.MAX_OOM_RETRIES
            ),
            flush=True,
        )
        self.chunk = new_chunk
        optimizer.zero_grad(set_to_none=True)
        mem_plan.release_memory()


def _grpo_update(
    model: ModernGPT,
    ref_model: ModernGPT,
    optimizer: torch.optim.Optimizer,
    cfg: ModelConfig,
    full_ids: torch.Tensor,
    comp_mask: torch.Tensor,
    adv: torch.Tensor,
    prompt_len: int,
    chunk: int | _OomState,
    ppo_epochs: int,
    clip_eps: float,
    kl_coef: float,
) -> tuple[float, float]:
    """Old/ref log-probs + PPO epochs for one rollout group. chunk >= group size is the plain full-group path; a smaller
    chunk processes `chunk` rollouts at a time (loss terms are sums over rollouts with a shared denominator, so the
    accumulated gradient equals the full-group gradient) to cut peak memory.

    Out-of-memory handling (when `chunk` is an _OomState): logp_old/logp_ref are computed once; each PPO epoch is retried
    on its own with a smaller chunk. An epoch is only retried if it failed BEFORE its optimizer.step (forward/backward),
    so no step is ever applied twice and logp_old always belongs to the policy the epoch started from."""
    group = full_ids.size(0)
    state = chunk if isinstance(chunk, _OomState) else _OomState(chunk, group)
    last_step_kl = 0.0
    last_step_loss = 0.0
    mask_denom = comp_mask.sum().clamp_min(1.0)

    def spans_for(c: int) -> list[tuple[int, int]]:
        return [(i, min(i + c, group)) for i in range(0, group, c)]

    while True:  # old/ref log-probs: no_grad, no state change, safe to redo with a smaller chunk
        try:
            with torch.no_grad():
                if state.chunk >= group:
                    logp_old = _completion_token_logprobs(model, full_ids, prompt_len)
                    logp_ref = _completion_token_logprobs(ref_model, full_ids, prompt_len)
                else:
                    sp = spans_for(state.chunk)
                    logp_old = torch.cat([_completion_token_logprobs(model, full_ids[a:b], prompt_len) for a, b in sp], dim=0)
                    logp_ref = torch.cat([_completion_token_logprobs(ref_model, full_ids[a:b], prompt_len) for a, b in sp], dim=0)
            break
        except Exception as exc:  # noqa: BLE001 - only OOM is handled
            if not mem_plan.is_oom_error(exc):
                raise
            err: BaseException = exc
        state.on_oom(err, optimizer)  # raises when it cannot shrink further
        del err

    model.train()
    for _ in range(max(1, ppo_epochs)):
        while True:  # one PPO epoch: forward + backward may be redone; the optimizer step below runs exactly once
            # NOTE: a retried epoch re-runs the forward pass, so any dropout masks are drawn again (and the global RNG advances).
            # GRPO trains with dropout 0 (see run_grpo_torch), so in practice this changes nothing; with dropout > 0 a retried
            # epoch would use different masks than the failed attempt.
            try:
                optimizer.zero_grad(set_to_none=True)
                if state.chunk >= group:
                    logp_new = _completion_token_logprobs(model, full_ids, prompt_len)
                    ratio = torch.exp(torch.clamp(logp_new - logp_old, -10.0, 10.0))
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                    pg_obj = torch.minimum(surr1, surr2)
                    kl = schulman_kl_penalty(logp_new, logp_ref)
                    per_tok_loss = -(pg_obj - kl_coef * kl)
                    loss = (per_tok_loss * comp_mask).sum() / mask_denom
                    if model.last_aux_loss is not None:
                        loss = loss + cfg.moe_aux_coef * model.last_aux_loss
                    loss.backward()
                    epoch_kl = float(((kl.detach() * comp_mask).sum() / mask_denom).item())
                    epoch_loss = float(loss.detach().item())
                else:
                    kl_sum = 0.0
                    loss_sum = 0.0
                    for a, b in spans_for(state.chunk):
                        logp_new = _completion_token_logprobs(model, full_ids[a:b], prompt_len)
                        ratio = torch.exp(torch.clamp(logp_new - logp_old[a:b], -10.0, 10.0))
                        surr1 = ratio * adv[a:b]
                        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv[a:b]
                        pg_obj = torch.minimum(surr1, surr2)
                        kl = schulman_kl_penalty(logp_new, logp_ref[a:b])
                        per_tok_loss = -(pg_obj - kl_coef * kl)
                        loss = (per_tok_loss * comp_mask[a:b]).sum() / mask_denom
                        if model.last_aux_loss is not None:
                            loss = loss + cfg.moe_aux_coef * model.last_aux_loss * ((b - a) / float(group))
                        loss.backward()
                        kl_sum += float(((kl.detach() * comp_mask[a:b]).sum() / mask_denom).item())
                        loss_sum += float(loss.detach().item())
                    epoch_kl, epoch_loss = kl_sum, loss_sum
                break
            except Exception as exc:  # noqa: BLE001 - only OOM is handled
                if not mem_plan.is_oom_error(exc):
                    raise
                err = exc
            logp_new = ratio = surr1 = surr2 = pg_obj = kl = per_tok_loss = loss = None  # drop the failed attempt's graph
            state.on_oom(err, optimizer)
            del err
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()  # exactly once per epoch
        last_step_kl, last_step_loss = epoch_kl, epoch_loss
    return last_step_kl, last_step_loss


def run_grpo_torch(
    load_path: Path | None = None,
    preset: str = "micro",
    vocab_size: int = 768,
    grpo_data: Path | None = None,
    n_examples: int = 32,
    steps: int = 6,
    group_size: int = 4,
    ppo_epochs: int = 2,
    max_new_tokens: int = 48,
    temp: float = 0.8,
    top_k: int = 40,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
    lr: float = 5e-4,
    device_str: str = "auto",
    seed: int = 42,
    save_path: Path | None = None,
    verbose: bool = False,
    skip_memory_check: bool = False,
    kv_cache: bool = False,
    tier_profile: Any = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = resolve_device(device_str)
    records = load_grpo_records(
        grpo_data=grpo_data, n_examples=n_examples, seed=seed, system_prompt=system_prompt
    )

    if load_path is not None:
        ckpt = torch.load(load_path.resolve(), map_location="cpu", weights_only=True)
        tok = ByteBPETokenizer.from_dict(ckpt["tokenizer"])
        cfg = ModelConfig.from_dict(ckpt["config"])
        if cfg.dropout > 0.0:
            # logp_old/logp_ref are computed without grad, logp_new with model.train(): dropout noise would make
            # ratio != 1 even on the first update, so RL always runs with dropout off.
            print(f"GRPO_DROPOUT_DISABLED={cfg.dropout}", flush=True)
            cfg.dropout = 0.0
        model = ModernGPT(cfg).to(device)
        model.load_state_dict(ckpt["weights"])
        del ckpt  # restored: do not keep a second copy of the weights (and optimizer state) alive
    else:
        corpus = "\n".join(
            format_chat_prompt(r["prompt"], r["system"]) + r.get("response", "") + CHATML_END
            for r in records
        )
        tok = ByteBPETokenizer.train(corpus, vocab_size=vocab_size)
        cfg = build_config(preset=preset, vocab_size=tok.vocab_size)
        model = ModernGPT(cfg).to(device)

    param_count = model.count_parameters()
    tiers.report_model(tier_profile, cfg, param_count, tok.vocab_size, source="load" if load_path is not None else "data")
    if verbose:
        print(
            f"{PRODUCT_NAME} GRPO | device={device} | params={param_count:,} "
            f"| steps={steps} | group_size={group_size}",
            flush=True,
        )

    chunk = group_size  # rollouts per forward/backward in the PPO update; == group_size normally (unchanged path)
    if device.type in ("cpu", "mps"):
        # pre-flight: the frozen reference model is a full extra copy of the weights (extra_param_copies=1)
        plan = mem_plan.plan_batch(
            cfg,
            param_count,
            group_size,
            1,
            0,
            held_bytes=4 * param_count,
            extra_param_copies=1,
            preset=None if load_path is not None else preset,
            stage="grpo",
            skip=skip_memory_check,
        )
        if plan.changed:
            print(plan.note, flush=True)
            chunk = plan.batch
    ref_model = copy.deepcopy(model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-8)

    reward_history: list[float] = []
    kl_history: list[float] = []
    loss_history: list[float] = []
    zero_std_groups = 0
    oom_state = _OomState(chunk, group_size)  # chunk shrinks (and stays small) only after a real OOM
    t0 = time.monotonic()

    for step_idx in range(steps):
        rec = records[rng.randrange(len(records))]
        prompt_text = format_chat_prompt(rec["prompt"], system_prompt=rec["system"])
        prompt_ids = tok.encode(prompt_text, add_bos=True, add_eos=False)

        full_ids, comp_mask, prompt_len = _rollout_group(
            model=model,
            prompt_ids=prompt_ids,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
            temperature=temp,
            top_k=top_k,
            eos_id=tok.bos_id,
            device=device,
            kv_cache=kv_cache,
        )

        rewards: list[float] = []
        for g_idx in range(group_size):
            comp_txt = _decode_completion(tok, full_ids[g_idx, prompt_len:].tolist(), eos_id=tok.bos_id)
            rewards.append(score_reasoning_response(comp_txt, rec["answer"])["total"])

        mean_reward = sum(rewards) / float(len(rewards))
        reward_history.append(mean_reward)
        adv_list = compute_group_advantages(rewards)
        if not any(adv_list):  # all rewards equal -> zero advantage -> no learning signal
            zero_std_groups += 1
        adv = torch.tensor(
            adv_list,
            dtype=torch.float32,
            device=device,
        ).unsqueeze(1)

        last_step_kl, last_step_loss = _grpo_update(
            model, ref_model, optimizer, cfg, full_ids, comp_mask, adv, prompt_len,
            chunk=oom_state, ppo_epochs=ppo_epochs, clip_eps=clip_eps, kl_coef=kl_coef,
        )

        kl_history.append(last_step_kl)
        loss_history.append(last_step_loss)
        if verbose:
            print(
                f"  grpo step {step_idx + 1:4d}/{steps:<4} | reward={mean_reward:.4f} | kl={last_step_kl:.5f} | loss={last_step_loss:.4f}",
                flush=True,
            )

    elapsed = max(1e-6, time.monotonic() - t0)
    init_mean_reward = reward_history[0] if reward_history else 0.0
    final_mean_reward = reward_history[-1] if reward_history else 0.0
    mean_kl = sum(kl_history) / float(max(1, len(kl_history)))
    zero_std_frac = zero_std_groups / float(steps) if steps > 0 else 0.0
    print(f"GRPO_ZERO_STD_FRAC={zero_std_frac:.4f}", flush=True)

    saved_path: Path | None = None
    if save_path is not None:
        saved_path, _ = save_final_checkpoint(
            save_path, cfg, tok, model, optimizer, {"stage": "grpo", "steps": steps, "mean_kl": mean_kl}
        )

    return {
        "model": model,
        "tokenizer": tok,
        "config": cfg,
        "device": str(device),
        "params": param_count,
        "steps_run": steps,
        "init_mean_reward": init_mean_reward,
        "final_mean_reward": final_mean_reward,
        "mean_kl": mean_kl,
        "zero_std_groups": zero_std_groups,
        "zero_std_frac": zero_std_frac,
        "last_loss": loss_history[-1] if loss_history else 0.0,
        "elapsed_sec": elapsed,
        "saved_path": saved_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"{PRODUCT_NAME} PyTorch GRPO / RLVR training CLI")
    parser.add_argument("--load", type=Path, default=None)
    parser.add_argument("--preset", default="micro", choices=sorted(PRESETS))
    parser.add_argument("--vocab-size", type=int, default=768)
    parser.add_argument("--grpo-data", type=Path, default=None)
    parser.add_argument("--n-examples", type=int, default=32)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temp", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-coef", type=float, default=0.04)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", type=Path, default=None)
    parser.add_argument("--skip-memory-check", action="store_true", default=False, help="Skip the pre-flight RAM estimate")
    parser.add_argument(
        "--system-prompt",
        type=system_prompt_arg,
        default="default",
        metavar="{default,compact,TEXT}",
        help="System prompt of the synthetic prompts (no --grpo-data): 'default' (unchanged), 'compact' (short, for "
        "1-4B/4k models) or literal text. With --grpo-data the file's own system field is used",
    )
    tiers.add_tier_args(parser)
    args = parser.parse_args(argv)
    if args.system_prompt != "default" and args.grpo_data is not None:
        parser.error("--system-prompt only applies to synthetic prompts; with --grpo-data write the system into the file "
                     "(posttrain_data --system-prompt ...)")
    tiers.apply_tier(args, parser, argv, tiers.GRPO_MAPPING)  # no --tier: nothing changes
    try:
        return _main_run(args)
    except mem_plan.MemoryPlanError as err:
        mem_plan.fail_exit(err.message, err.exit_code)
    except CheckpointDiskError as err:
        exit_for_disk_error(err)
    return 1  # pragma: no cover


def _main_run(args: argparse.Namespace) -> int:
    res = run_grpo_torch(
        load_path=args.load,
        preset=args.preset,
        vocab_size=args.vocab_size,
        grpo_data=args.grpo_data,
        n_examples=args.n_examples,
        steps=args.steps,
        group_size=args.group_size,
        ppo_epochs=args.ppo_epochs,
        max_new_tokens=args.max_new_tokens,
        temp=args.temp,
        top_k=args.top_k,
        clip_eps=args.clip_eps,
        kl_coef=args.kl_coef,
        lr=args.lr,
        device_str=args.device,
        seed=args.seed,
        save_path=args.save,
        verbose=True,
        skip_memory_check=args.skip_memory_check,
        system_prompt=resolve_system_prompt(args.system_prompt),
        kv_cache=args.kv_cache_on,
        tier_profile=args.tier_profile,
    )

    print(f"STEPS_RUN={res['steps_run']}")
    print(f"GRPO_INIT_REWARD={res['init_mean_reward']:.4f}")
    print(f"GRPO_FINAL_REWARD={res['final_mean_reward']:.4f}")
    print(f"GRPO_MEAN_KL={res['mean_kl']:.6f}")
    print(f"ELAPSED_SEC={res['elapsed_sec']:.2f}")
    if res["saved_path"] is not None:
        print(f"CHECKPOINT_SAVED={res['saved_path']}")
    return 0


if __name__ == "__main__":
    from .cli_common import make_stdio_safe

    make_stdio_safe()
    sys.exit(main())
