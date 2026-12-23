import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))

from scripts.pattern_study import PatternEngine, alerts, tags
from src.patterns import PATTERNS, detect


def table(last, start=100.0, step=-1.0, n=20):
    """Velas en tendencia (cuerpo 1, mechas de 0,25) seguidas de las velas `last`, relativas al último cierre."""
    rows, price = [], start
    for _ in range(n):
        rows.append((price, max(price, price + step) + 0.25, min(price, price + step) - 0.25, price + step))
        price += step
    rows += [tuple(price + v for v in candle) for candle in last]
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=pd.date_range("2025-01-01", periods=len(rows)))


EXAMPLES = {  # (apertura, máximo, mínimo, cierre) tras una caída
    "hammer": [(0, 0.35, -2, 0.3)],
    "inverted_hammer": [(0, 2, -0.05, 0.3)],
    "engulfing_up": [(0, 0.2, -1.2, -1), (-1.1, 0.6, -1.3, 0.5)],
    "harami_up": [(0, 0.2, -2.2, -2), (-1.5, -0.9, -1.6, -1)],
    "piercing_line": [(0, 0.2, -2.2, -2), (-2.1, -0.4, -2.4, -0.5)],
    "morning_star": [(0, 0.2, -2.2, -2), (-2.1, -1.8, -2.5, -2.2), (-2, 0, -2.1, -0.1)],
    "three_soldiers": [(0, 1.3, -0.1, 1.2), (0.6, 2.3, 0.5, 2.2), (1.6, 3.4, 1.5, 3.3)],
    "marubozu_up": [(0, 2.05, -0.05, 2)],
}
MIRROR = {"hammer": "shooting_star", "inverted_hammer": "hanging_man", "engulfing_up": "engulfing_down", "harami_up": "harami_down",
          "piercing_line": "dark_cloud", "morning_star": "evening_star", "three_soldiers": "three_crows", "marubozu_up": "marubozu_down"}


def test_recognises_textbook_examples_and_their_mirror():
    for name, last in EXAMPLES.items():
        df = table(last)
        assert detect(df)[name].iloc[-1], name
        mirrored = pd.DataFrame({"Open": 200 - df["Open"], "High": 200 - df["Low"], "Low": 200 - df["High"], "Close": 200 - df["Close"]})
        found = detect(mirrored).iloc[-1]
        assert found[MIRROR[name]] and not found[name], name


def test_patterns_do_not_look_ahead():
    rng = np.random.default_rng(5)
    close = 100 + rng.normal(size=400).cumsum() * 0.5
    open_ = np.r_[close[0], close[:-1]] + rng.normal(size=400) * 0.1
    df = pd.DataFrame({"Open": open_, "High": np.maximum(open_, close) + rng.random(400) * 0.3,
                       "Low": np.minimum(open_, close) - rng.random(400) * 0.3, "Close": close})
    changed = df.copy()
    changed.iloc[300:] *= 1.5
    pd.testing.assert_frame_equal(detect(df)[:300], detect(changed)[:300])
    assert set(detect(df).columns) == set(PATTERNS)


def test_alerts_start_after_the_pattern_and_expire():
    found = pd.DataFrame({"hammer": [False, True, False, False, False, False]})
    assert alerts(found, {"hammer": (1, 3)}).tolist() == [0, 0, 1, 1, 1, 0]
    assert tags(found, {"hammer": (-1, 2)}).tolist() == [0, 0, 1, 1, 0, 0]


def test_engine_learns_the_size_that_follows_a_pattern():
    """Las velas avisadas se mueven el doble: el factor aprendido debe estabilizarse cerca de 2 desviaciones."""
    rng = np.random.default_rng(8)
    engine = PatternEngine(1e-4)
    for i in range(4000):
        engine.tag = int(i % 10 == 0)
        engine.update(rng.normal() * (0.02 if engine.tag else 0.01))
    engine.tag = 1
    assert 1.6 < np.sqrt(engine._tag_factor()) < 2.2
