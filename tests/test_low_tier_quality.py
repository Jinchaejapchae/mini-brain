"""Low tier pretraining recipe (LR + schedule shape): pinned values, other tiers untouched, budgets untouched, CLI plumbing.

The values were chosen on a fixed Korean-wiki validation set (selection seeds 1-3 and 7-10, partly selection 11-12,
confirmation 13-18, seed 4 only in the final comparison; see the work journal), so the measured gains are partly in-sample; they only change the
schedule of a `--tier low` run. Model size, vocab and every budget stay exactly as before.
"""

from __future__ import annotations

import pytest

from minibrain import tiers, train_torch
from minibrain.cli_common import cosine_lr, cosine_lr_progress

OLD_SCHEDULE = (0.1, 0.1)  # warmup_ratio, min_lr_ratio every tier used before the fields existed


def test_low_recipe_is_pinned():
    low = tiers.CORE_PROFILES["low"]
    assert (low.lr, low.warmup_ratio, low.min_lr_ratio) == (2e-3, 0.4, 0.3)
    assert (low.optim, low.batch_size, low.grad_accum, low.steps, low.vocab_size) == ("adamw", 8, 1, 300, 2048)


@pytest.mark.parametrize("name,lr", [("mid", 1e-3), ("high", 6e-4)])
def test_other_tiers_keep_their_recipe(name, lr):
    prof = tiers.CORE_PROFILES[name]
    assert prof.lr == lr and (prof.warmup_ratio, prof.min_lr_ratio) == OLD_SCHEDULE


def test_low_stays_inside_every_budget():
    low = tiers.CORE_PROFILES["low"]
    assert tiers.budget_violations(low) == []
    assert tiers.count_params(low.model_config()) == 2_016_960  # recipe-only change: the model itself is untouched


@pytest.mark.parametrize("bad", [dict(warmup_ratio=1.0), dict(warmup_ratio=-0.1), dict(min_lr_ratio=1.5), dict(min_lr_ratio=float("nan")), dict(warmup_ratio=True)])
def test_profile_validation_rejects_bad_schedule(bad):
    from dataclasses import replace

    with pytest.raises((ValueError, TypeError)):
        tiers.validate_profile(replace(tiers.CORE_PROFILES["low"], **bad))


def _parse(argv, monkeypatch):
    """Run the REAL train_torch.main() parser + apply_tier, stopping before any training; returns the parsed namespace."""
    seen = []
    monkeypatch.setattr(train_torch, "_main_run", lambda args: seen.append(args) or 0)
    assert train_torch.main(argv) == 0
    return seen[0]


def test_tier_low_fills_schedule_and_explicit_flags_win(monkeypatch):
    args = _parse(["--tier", "low"], monkeypatch)
    assert (args.lr, args.warmup_ratio, args.min_lr_ratio) == (2e-3, 0.4, 0.3)
    args = _parse(["--tier", "low", "--lr", "3e-3", "--warmup-ratio", "0.1", "--min-lr-ratio", "0.1"], monkeypatch)
    assert (args.lr, args.warmup_ratio, args.min_lr_ratio) == (3e-3, 0.1, 0.1)


def test_no_tier_keeps_the_old_schedule_defaults(monkeypatch):
    args = _parse([], monkeypatch)
    assert (args.warmup_ratio, args.min_lr_ratio) == OLD_SCHEDULE


def test_cli_exposes_the_flags_with_old_defaults():
    # the real train_torch parser: defaults are the old behaviour, and bad values are refused before any work starts
    with pytest.raises(SystemExit):
        train_torch.main(["--warmup-ratio", "1.0", "--steps", "1"])
    with pytest.raises(SystemExit):
        train_torch.main(["--min-lr-ratio", "-0.5", "--steps", "1"])
    import inspect

    sig = inspect.signature(train_torch.run_training_torch)
    assert sig.parameters["warmup_ratio"].default == 0.1 and sig.parameters["min_lr_ratio"].default == 0.1


def test_schedule_shape_matches_the_recipe():
    lr, wu, floor = 2e-3, 0.4, 0.3
    total = 1000
    peak = max(cosine_lr(s, total, lr, floor, wu) for s in range(total))
    assert peak == pytest.approx(lr, rel=1e-3)
    assert cosine_lr(0, total, lr, floor, wu) < lr * 0.01  # starts near zero
    assert cosine_lr(total - 1, total, lr, floor, wu) == pytest.approx(lr * floor, rel=0.02)  # ends at the floor, not 0.1*lr
    # time-budget (progress) variant has the same endpoints
    assert cosine_lr_progress(wu, lr, floor, wu) == pytest.approx(lr)
    assert cosine_lr_progress(1.0, lr, floor, wu) == pytest.approx(lr * floor)


def test_default_arguments_reproduce_the_old_schedule():
    for s in (0, 5, 50, 99, 150, 299):
        assert cosine_lr(s, 300, 3e-3) == cosine_lr(s, 300, 3e-3, *OLD_SCHEDULE)
    for p in (0.0, 0.05, 0.1, 0.5, 1.0):
        assert cosine_lr_progress(p, 3e-3) == cosine_lr_progress(p, 3e-3, *OLD_SCHEDULE)


def test_training_uses_the_given_schedule(monkeypatch):
    """run_training_torch forwards warmup/min-lr to the schedule: the lr of step 0 follows warmup_ratio."""
    seen: list[float] = []
    real = train_torch.set_optimizer_lr
    monkeypatch.setattr(train_torch, "set_optimizer_lr", lambda opt, lr: (seen.append(lr), real(opt, lr))[1])
    train_torch.run_training_torch(preset="micro", vocab_size=300, steps=10, batch_size=2, lr=1e-3, warmup_ratio=0.5, min_lr_ratio=0.5, seed=1)
    assert len(seen) == 10
    assert seen[0] == pytest.approx(1e-3 * 1 / 5)  # warmup = 5 steps
    assert seen[4] == pytest.approx(1e-3)  # peak at the end of warmup
    assert min(seen[4:]) >= 1e-3 * 0.5 - 1e-12  # after warmup it never goes below the floor
    seen.clear()
    train_torch.run_training_torch(preset="micro", vocab_size=300, steps=10, batch_size=2, lr=1e-3, seed=1)
    assert seen == [pytest.approx(cosine_lr(s, 10, 1e-3)) for s in range(10)]  # defaults == the old schedule


# ---- step-count dependent recipe: short runs want lr 2e-3 / long warmup, from 1800 steps on the recipe is the old one (3e-3 / 0.1 / 0.1)
def test_recipe_anchors_and_clamping():
    low = tiers.CORE_PROFILES["low"]
    assert low.recipe_by_steps == ((600, 2e-3, 0.4, 0.3), (1200, 2.5e-3, 0.2, 0.2), (1800, 3e-3, 0.1, 0.1))
    for n in (1, 300, 600):
        assert tiers.recipe_for_steps(low, n) == (2e-3, 0.4, 0.3)  # the profile's own fixed fields, also the default 300 steps
    assert tiers.recipe_for_steps(low, 1200) == pytest.approx((2.5e-3, 0.2, 0.2))
    for n in (1800, 2100, 2400, 10_000):  # from 1800 steps on: exactly the old recipe (no measured gain there)
        assert tiers.recipe_for_steps(low, n) == (3e-3, 0.1, 0.1)
    lrs = [tiers.recipe_for_steps(low, n)[0] for n in (600, 800, 1200, 1500, 1800)]
    assert lrs == sorted(lrs)  # monotone between the anchors
    mid, high = tiers.CORE_PROFILES["mid"], tiers.CORE_PROFILES["high"]
    for prof in (mid, high):
        assert prof.recipe_by_steps == () and tiers.recipe_for_steps(prof, 50) == (prof.lr, 0.1, 0.1)


def test_recipe_by_steps_validation():
    from dataclasses import replace

    low = tiers.CORE_PROFILES["low"]
    for bad in ([(600, 2e-3, 0.4, 0.3)], ((600, 2e-3, 0.4, 0.3), (600, 3e-3, 0.2, 0.1)), ((600, -1.0, 0.4, 0.3),), ((600, 2e-3, 1.0, 0.3),), ((600, 2e-3, 0.4),)):
        with pytest.raises((ValueError, TypeError)):
            tiers.validate_profile(replace(low, recipe_by_steps=bad))


def test_cli_picks_the_recipe_from_steps_unless_flags_are_given(monkeypatch):
    monkeypatch.setattr(tiers, "_iter_entry_points", lambda: [])
    low = tiers.CORE_PROFILES["low"]
    a = _parse(["--tier", "low", "--steps", "2400"], monkeypatch)
    assert (a.lr, a.warmup_ratio, a.min_lr_ratio) == (3e-3, 0.1, 0.1)
    a = _parse(["--tier", "low", "--steps", "1200", "--lr", "1e-3"], monkeypatch)  # explicit flag wins, the rest still follows steps
    assert (a.lr, a.warmup_ratio, a.min_lr_ratio) == (1e-3, 0.2, 0.2)
    a = _parse(["--tier", "low", "--steps", "2400", "--warmup-ratio", "0.05", "--min-lr-ratio", "0.5"], monkeypatch)
    assert (a.lr, a.warmup_ratio, a.min_lr_ratio) == (3e-3, 0.05, 0.5)
    a = _parse(["--tier", "low", "--steps", "2400", "--time-budget", "60"], monkeypatch)  # steps unknown under a time budget: profile values
    assert (a.lr, a.warmup_ratio, a.min_lr_ratio) == (low.lr, low.warmup_ratio, low.min_lr_ratio)
    a = _parse(["--tier", "mid", "--steps", "2400"], monkeypatch)  # other tiers: unchanged
    assert (a.lr, a.warmup_ratio, a.min_lr_ratio) == (1e-3, 0.1, 0.1)


def test_resume_prints_that_the_schedule_is_not_restored(monkeypatch, capsys):
    _parse(["--tier", "low", "--resume", "--load", "x.pt"], monkeypatch)
    assert "--resume does not restore lr/warmup/min-lr" in capsys.readouterr().out
    _parse(["--tier", "low"], monkeypatch)
    assert "does not restore" not in capsys.readouterr().out


def test_tier_recipe_line_shows_the_applied_values(monkeypatch, capsys):
    _parse(["--tier", "low", "--steps", "1500"], monkeypatch)
    line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("TIER_RECIPE="))
    lr, wu, fl = tiers.recipe_for_steps(tiers.CORE_PROFILES["low"], 1500)
    assert line == f"TIER_RECIPE=low steps=1500 lr={lr:g} warmup_ratio={wu:g} min_lr_ratio={fl:g}"
    _parse(["--steps", "5"], monkeypatch)  # no tier: no line
    assert "TIER_RECIPE=" not in capsys.readouterr().out


def test_cloned_profile_with_other_lr_is_rejected_not_silently_overridden():
    from dataclasses import replace

    low = tiers.CORE_PROFILES["low"]
    with pytest.raises(ValueError, match="first recipe_by_steps anchor"):
        tiers.validate_profile(replace(low, name="mylow", lr=1e-3))  # plugin copies low and only changes lr
    tiers.validate_profile(replace(low, name="mylow", lr=1e-3, recipe_by_steps=()))  # the documented way: fixed recipe
    tiers.validate_profile(replace(low, name="mylow"))  # an untouched clone is fine


def test_tier_recipe_line_under_time_budget_and_after_range_checks(monkeypatch, capsys):
    _parse(["--tier", "low", "--time-budget", "30"], monkeypatch)
    line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("TIER_RECIPE="))
    assert "time-budget: short-run recipe" in line and "steps=" not in line
    with pytest.raises(SystemExit):  # invalid value: refused before any TIER_RECIPE line is printed
        _parse(["--tier", "low", "--warmup-ratio", "1.5"], monkeypatch)
    assert "TIER_RECIPE=" not in capsys.readouterr().out
