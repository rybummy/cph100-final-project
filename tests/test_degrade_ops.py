"""Unit tests for src/degrade/ops.py on synthetic days only (no participant data).

Run: python -m tests.test_degrade_ops   (or pytest, if installed)
"""

from __future__ import annotations

import numpy as np

from src.degrade import ops

PARAMS = {"charge_gap": {"p_drop_by_hour": [0.5] * 24}, "sparse_hr": {"keep_rate": 0.6}}


def synthetic_day(seed=0, sleep=True, watch=True):
    r = np.random.default_rng(seed)
    x = np.zeros((19, 1440), np.float32)
    x[0] = r.poisson(3, 1440) * (r.random(1440) < 0.4)
    x[1] = x[0] * 0.7
    x[2] = (r.random(1440) < 0.01).astype(np.float32)
    if watch:
        x[3] = r.poisson(4, 1440) * (r.random(1440) < 0.5)
        x[4] = x[3] * 0.7
        x[5] = (r.random(1440) < 0.2) * r.uniform(0.8, 2.0, 1440)
        x[6] = r.uniform(0, 5, 1440)
        x[9:] = 0
        x[9, 600:640] = 1
    else:
        x[3:7] = np.nan
        x[9:] = np.nan
    if sleep:
        x[7] = 0
        x[7, :360] = 1
        x[8] = 0
        x[8, :400] = 1
    else:
        x[7:9] = np.nan
    return x


def library():
    masks = np.array([sum(1 << h for h in range(8, 24)), sum(1 << h for h in range(12, 24))], np.int64)
    return {c: (masks, np.array([0.5, 0.5])) for c in ("T3_16h", "T3_12h", "T3_8h")}


def degrade(x, cond, seed=1):
    row = ops.draw(cond, np.random.default_rng(seed), PARAMS, library())
    return ops.apply(x, row, np.random.default_rng(seed + 100)), row


def test_remove_only():
    for cond in ops.CONDITIONS:
        for s in range(5):
            x = synthetic_day(s)
            y, _ = degrade(x, cond, s)
            same = (y == x) | (np.isnan(y) & np.isnan(x))
            # every changed value became a missing code (0 or NaN) and was not already NaN
            changed = ~same
            assert np.all((y[changed] == 0) | np.isnan(y[changed])), cond
            assert not np.any(np.isnan(x[changed]) & (y[changed] == 0)), cond
            # nothing became observed or larger in magnitude
            assert np.all(np.nan_to_num(np.abs(y)) <= np.nan_to_num(np.abs(x)) + 1e-9), cond


def test_phone_untouched():
    for cond in ops.CONDITIONS:
        x = synthetic_day(3)
        y, _ = degrade(x, cond)
        assert np.array_equal(y[:3], x[:3]), cond


def test_deterministic():
    for cond in ops.CONDITIONS:
        x = synthetic_day(4)
        a, ra = degrade(x, cond, 7)
        b, rb = degrade(x, cond, 7)
        assert ra == rb and np.array_equal(a, b, equal_nan=True), cond


def test_identity_and_unit_keep():
    x = synthetic_day(5)
    y, row = degrade(x, "T1_ref")
    assert np.array_equal(x, y, equal_nan=True) and row["drop_hours"] == 0
    row = dict(drop_hours=0, sleep_removed=False, watch_removed=False, hr_keep=1.0)
    assert np.array_equal(ops.apply(x, row), x, equal_nan=True)


def test_wear_mask_hours():
    x = synthetic_day(6)
    for cond in ("T3_16h", "T3_12h", "T3_8h"):
        y, row = degrade(x, cond)
        worn = ops.FULL_DAY & ~row["drop_hours"]
        assert ops.day_metrics(y)["watch_any_hours"] <= bin(worn).count("1")


def test_channel_removals():
    x = synthetic_day(7)
    y, _ = degrade(x, "T4_phone")
    assert np.isnan(y[3:]).all()
    y, _ = degrade(x, "T2b_nosleep")
    assert np.isnan(y[7:9]).all() and np.array_equal(y[3:7], x[3:7])


def test_sparse_hr_rate():
    x = synthetic_day(8)
    y, _ = degrade(x, "T2c_sparsehr")
    kept = (y[5] > 0).sum() / (x[5] > 0).sum()
    assert abs(kept - PARAMS["sparse_hr"]["keep_rate"]) < 0.08
    assert np.array_equal(np.delete(y, 5, 0), np.delete(x, 5, 0), equal_nan=True)


def test_nonwear_runs():
    x = np.zeros((19, 1440), np.float32)
    x[0, ::20] = 1           # activity every 20 min -> gaps of 19 min -> no non-wear
    assert ops.nonwear_vector(x).sum() == 0
    x = np.zeros((19, 1440), np.float32)
    x[0, 100] = 1
    x[0, 131] = 1            # gap of exactly 30 -> wear; leading 100 and trailing runs -> non-wear
    nv = ops.nonwear_vector(x)
    assert not nv[101:131].any() and nv[:100].all() and nv[132:].all()


def test_hourly_encoding():
    x = synthetic_day(9, watch=False, sleep=False)
    v, m = ops.to_hourly(x)
    assert m[3:].all() and (v[3:] == 0).all() and not m[0].any()
    x = synthetic_day(9)
    x[7] = 0
    x[7, 60:120] = 1         # 60 asleep minutes (< 180): hours with no sleep become missing
    v, m = ops.to_hourly(x)
    assert m[7, 1] == 0 and m[7, 5] == 1 and v[7, 1] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
