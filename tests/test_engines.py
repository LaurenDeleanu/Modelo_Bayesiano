import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))

from scripts.engine_study import calibrated, garch_variance, prepare


def market(n, freq, seed=3):
    rng = np.random.default_rng(seed)
    vol = 0.01 * np.exp(0.5 * np.sin(np.arange(n) / 60))
    close = 100 * np.exp((rng.standard_t(5, n) * vol).cumsum())
    open_ = np.r_[100, close[:-1]] * np.exp(rng.normal(0, 0.001, n))
    index = pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({"Open": open_, "High": np.maximum(open_, close) * 1.003, "Low": np.minimum(open_, close) * 0.997,
                         "Close": close, "RelativeVol": rng.lognormal(0, 0.3, n)}, index=index)


def test_no_engine_sees_the_future():
    """Cambiar lo que ocurre desde la vela 600 no altera ninguna predicción hasta la 600 incluida."""
    for interval, freq in (("1d", "D"), ("1h", "h")):
        df = market(700, freq)
        changed = df.copy()
        changed.iloc[600:] *= np.linspace(1.2, 3, 100)[:, None]
        days = df.index.tz_localize(None).normalize().unique()
        vix = pd.Series(np.linspace(15, 30, len(days)), days) if interval == "1d" else None
        other = vix.where(vix.index < days[600], 80) if interval == "1d" else None
        a, b = prepare(("A", interval, df, vix)), prepare(("A", interval, changed, other))
        columns = [c for c in a if c not in ("r", "ticker", "interval")]
        assert a.loc[590:600, ["bayes", "ewma", "garch", "har", "har_vix"]].notna().all().all()
        pd.testing.assert_frame_equal(a.loc[:600, columns], b.loc[:600, columns])


def test_calibration_reaches_the_target_with_a_badly_scaled_engine():
    rng = np.random.default_rng(1)
    panel = pd.DataFrame({"series": "A", "r": rng.standard_t(4, 6000) * 0.01, "wrong": 0.05})
    half = calibrated(panel, "wrong", 0.775)
    assert abs((panel["r"].abs() <= half)[200:].mean() - 0.775) < 0.02


def test_garch_filter_matches_its_recursion():
    r = np.random.default_rng(2).normal(size=50)
    alpha, gamma, beta, usual = 0.05, 0.1, 0.8, 1.3
    s2 = [usual]
    for x in r:
        s2.append(usual * (1 - alpha - gamma / 2 - beta) + (alpha + gamma * (x < 0)) * x**2 + beta * s2[-1])
    np.testing.assert_allclose(garch_variance((alpha, gamma, beta, 6), r, usual), s2)


def test_no_direction_engine_sees_the_future():
    from scripts.direction_study import prepare as direction_inputs
    df = market(700, "D")
    changed = df.copy()
    changed.iloc[600:] *= np.linspace(1.2, 3, 100)[:, None]
    a, b = (direction_inputs(("A", "1d", d, {})).loc[:600].drop(columns=["r", "outside"]) for d in (df, changed))
    assert len(a) > 300
    pd.testing.assert_frame_equal(a, b)
