#!/usr/bin/env python
"""Print the tier table: tier | params | train RAM | Q4 MB | gen tok/s | min device.

    python scripts/tier_report.py [--threads 1] [--no-speed] [--new-tokens 48]

Params, train RAM, Q4 size and the budgets come from minibrain.tiers (deterministic). Generation speed is MEASURED here, on
this CPU with random weights and the KV cache on; the `no-cache` column shows the old full-recompute path for comparison.
Train RAM for CPU tiers is the mem_plan estimate plus the ~220 MB interpreter/torch baseline; for `high` it is GPU memory.
"""

from __future__ import annotations

import argparse

from minibrain import tiers
from minibrain.brand import PRODUCT_NAME


def main() -> int:
    ap = argparse.ArgumentParser(description=f"{PRODUCT_NAME} tier report")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads for the speed measurement (default 1)")
    ap.add_argument("--new-tokens", type=int, default=48)
    ap.add_argument("--no-speed", action="store_true", help="skip the measured generation speed (instant)")
    ap.add_argument("--compare", action="store_true", help="also measure the old no-cache path")
    args = ap.parse_args()

    profiles = sorted(tiers.get_profiles().values(), key=lambda p: p.rank)
    head = ["tier", "model", "params", "train RAM", "Q4 MB", "gen tok/s", "min device"]
    if args.compare:
        head.insert(6, "no-cache tok/s")
    rows = [head]
    for p in profiles:
        m = tiers.tier_metrics(p)
        speed = "-" if args.no_speed else f"{tiers.measure_decode_tok_s(p, args.threads, args.new_tokens):.1f}"
        row = [
            p.name, f"{p.preset}/v{p.vocab_size}", f"{m.params / 1e6:.2f} M",
            f"{m.train_ram_mb / 1024:.2f} GB" + (" (GPU)" if p.min_vram_gb > 0 else ""), f"{m.q4_mb:.1f}", speed, p.min_device,
        ]
        if args.compare:
            row.insert(6, "-" if args.no_speed else f"{tiers.measure_decode_tok_s(p, args.threads, args.new_tokens, use_cache=False):.1f}")
        rows.append(row)
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    for i, r in enumerate(rows):
        print(" | ".join(c.ljust(widths[j]) for j, c in enumerate(r)))
        if i == 0:
            print("-+-".join("-" * w for w in widths))
    gen = "" if args.no_speed else f"generation: {args.threads} thread(s), random weights, KV cache on; "
    print(f"({gen}train RAM at each profile's batch/eval batch; Q4 = pure Q4_0 weight bytes, no GGUF metadata)")
    return 0


if __name__ == "__main__":
    from minibrain.cli_common import make_stdio_safe

    make_stdio_safe()
    raise SystemExit(main())
