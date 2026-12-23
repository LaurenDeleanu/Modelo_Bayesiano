import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parents[1]))

import api
from src.fetch_news import _parse_item
from src.predictor import evaluate, forecast, walk_forward


def candles(n=300, seed=1, vol=0.01, scale=70.0, freq="D"):
    returns = np.random.default_rng(seed).standard_normal(n) * vol
    close = scale * np.exp(returns.cumsum())
    index = pd.date_range("2025-06-01", periods=n, freq=freq, tz="America/New_York")
    df = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                       "Volume": 1000, "RelativeVol": 1.0}, index=index)
    df.attrs["last_open"] = False
    return df


def test_no_look_ahead():
    """Cambiar el último cierre no puede alterar ninguna predicción ya hecha."""
    df = candles()
    changed = df.copy()
    changed.iloc[-1, changed.columns.get_loc("Close")] *= 2
    columns = ["predicted", "low", "high", "prob_up"]
    pd.testing.assert_frame_equal(walk_forward(df)[1][columns], walk_forward(changed)[1][columns])


def test_calibrated_when_volatility_changes():
    vol = np.where(np.arange(3000) // 500 % 2, 0.02, 0.005)
    m = evaluate(walk_forward(candles(3000, vol=vol))[1])
    assert m["coverage_68"] == pytest.approx(0.68, abs=0.05)
    assert m["coverage_95"] == pytest.approx(0.95, abs=0.02)


def test_range_68_adapts_to_peaked_moves():
    """Muchas velas casi quietas y algún salto: sin corregir, el rango del 68 % contiene de más."""
    rng = np.random.default_rng(3)
    vol = np.where(rng.random(3000) < 0.15, 0.03, 0.005)
    df = candles(3000, vol=vol)
    engine, steps = walk_forward(df, since=df.index[500])
    f = engine.predict()
    low, high = engine.range_68(f)
    assert high - low < 0.9 * (f.quantile(0.84) - f.quantile(0.16))
    m = evaluate(steps)
    assert m["coverage_68"] == pytest.approx(0.68, abs=0.03)
    assert ((steps["percentile"] - 0.5).abs() <= 0.34).mean() > 0.74


def test_price_scale_is_irrelevant():
    small, big = forecast(candles(scale=1)), forecast(candles(scale=1000))
    assert big["range_95"][0] == pytest.approx(1000 * small["range_95"][0], rel=1e-6)
    assert big["prob_up"] == pytest.approx(small["prob_up"])


def test_open_candle_is_not_learned():
    df = candles()
    df.iloc[-1, df.columns.get_loc("Close")] *= 1.2
    width = lambda f: f["range_68"][1] / f["range_68"][0]
    assert width(forecast(df, last_open=True)) < width(forecast(df, last_open=False))


def test_overnight_gap_widens_range():
    df = candles(24 * 60, vol=0.002, freq="h")
    df = df[(df.index.hour >= 9) & (df.index.hour < 16)]  # la noche acumula 18 h de movimiento
    width = lambda f: f["range_68"][1] / f["range_68"][0] - 1
    at_close = df[: df.index.get_loc(df.index[df.index.hour == 15][-1]) + 1]
    assert width(forecast(at_close)) > 2 * width(forecast(at_close.iloc[:-1]))


def test_learns_busy_hours():
    """Un mercado continuo que se mueve el triple a las 15:00."""
    index = pd.date_range("2025-06-01", periods=24 * 90, freq="h")
    df = candles(24 * 90, vol=np.where(index.hour == 15, 0.006, 0.002), freq="h")
    width = lambda f: f["range_68"][1] / f["range_68"][0] - 1
    until = lambda hour: df[: df.index.get_loc(df.index[df.index.hour == hour][-1]) + 1]
    assert width(forecast(until(14))) > 2 * width(forecast(until(12)))  # prevén las 15:00 y las 13:00


def test_flat_and_negative_prices():
    assert np.isfinite(forecast(candles(vol=0))["predicted_price"])
    with pytest.raises(ValueError):
        walk_forward(candles() - 1000)


def test_parses_both_news_formats():
    new = _parse_item({"content": {"title": "A", "pubDate": "2026-12-22T17:50:00Z",
                                   "canonicalUrl": {"url": "https://x.com"}, "provider": {"displayName": "P"}}})
    old = _parse_item({"title": "B", "providerPublishTime": 1700000000, "publisher": "Q", "link": "https://y.com"})
    assert (new["title"], new["source"], new["link"]) == ("A", "P", "https://x.com")
    assert old["datetime"].year == 2023
    assert _parse_item({"content": {"title": "sin fecha"}}) is None


@pytest.fixture
def client(monkeypatch):
    recent = candles()
    recent.index = pd.date_range(end=pd.Timestamp.now(tz="America/New_York").normalize(), periods=300, freq="D").as_unit("s")  # la unidad que da Yahoo
    recent.attrs["last_open"] = False
    news = pd.DataFrame([{"datetime": pd.Timestamp("2026-01-01", tz="UTC"), "link": "", "source": "P",
                          "title": "Profit rose sharply", "clean_title": ""}])
    monkeypatch.setattr(api.LiveDataProvider, "get_market_data", lambda self, *a: recent)
    monkeypatch.setattr(api.LiveDataProvider, "get_latest_news", lambda self: news)
    monkeypatch.setattr(api, "journal_loop", lambda stop: None)  # no tocar el registro real
    api._cache.clear()
    with TestClient(api.app) as c:
        yield c
    api._cache.clear()


def test_api(client):
    body = client.get("/api/predict/ko").json()
    assert body["ticker"] == "KO" and len(body["candles"]) == 60 and body["range_95"][0] < body["range_68"][0] and len(body["news"]) == 1
    assert len(client.get("/api/backtest/KO?days=180").json()["series"]) in (180, 181)
    assert client.get("/api/predict/K$O").status_code == 400
    assert client.get("/api/predict/KO?interval=3m").status_code == 422
    assert client.get("/api/backtest/KO?interval=15m&days=400").status_code == 400
