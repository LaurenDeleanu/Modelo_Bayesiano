import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parents[1]))

import api
from src import direction
from src.fetch_news import _parse_item
from src.live_data import fill_daily
from src.news_db import connect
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
    pd.testing.assert_frame_equal(walk_forward(df)[columns], walk_forward(changed)[columns])


def test_calibrated_when_volatility_changes():
    vol = np.where(np.arange(3000) // 500 % 2, 0.02, 0.005)
    m = evaluate(walk_forward(candles(3000, vol=vol)))
    assert m["coverage"] == pytest.approx(0.775, abs=0.03)
    assert m["coverage_95"] == pytest.approx(0.95, abs=0.02)


def test_range_adapts_to_peaked_moves():
    """Muchas velas casi quietas y algún salto: sin corregir, el rango contendría de más."""
    rng = np.random.default_rng(3)
    vol = np.where(rng.random(3000) < 0.15, 0.03, 0.005)
    steps = walk_forward(candles(3000, vol=vol))[500:]
    assert evaluate(steps)["coverage"] == pytest.approx(0.775, abs=0.03)
    assert ((steps["percentile"] - 0.5).abs() <= 0.775 / 2).mean() > 0.82


def test_forecast_matches_the_walk():
    """La predicción de la próxima vela es la misma que hará la evaluación cuando esa vela exista."""
    for df in (candles(500), candles(24 * 40, freq="h", vol=0.003)):
        f, row = forecast(df.iloc[:-1]), walk_forward(df).iloc[-1]
        assert f["range"] == pytest.approx([row["low"], row["high"]])
        assert f["prob_up"] == pytest.approx(row["prob_up"])


def test_direction_uses_only_coefficients_older_than_the_candle(monkeypatch):
    df = candles(400)
    fit = lambda since, intercept: {"since": since, "coef": [0.0], "intercept": intercept}
    monkeypatch.setattr(direction, "_model", lambda: {"1d": {"features": ["trend_1"], "fits": [fit("2025-09-01", 1.0), fit("2026-01-01", -1.0)]}})
    p, day = direction.prob_up(df), df.index.tz_localize(None)
    assert (p[:-1][day < "2025-09-01"] == 0.5).all()
    assert (p[:-1][(day >= "2025-09-01") & (day < "2026-01-01")] > 0.7).all()
    assert (p[:-1][day >= "2026-01-01"] < 0.3).all() and p[-1] < 0.3


def test_price_scale_is_irrelevant():
    small, big = forecast(candles(scale=1)), forecast(candles(scale=1000))
    assert big["range_95"][0] == pytest.approx(1000 * small["range_95"][0], rel=1e-6)
    assert big["prob_up"] == pytest.approx(small["prob_up"])


def test_open_candle_is_not_learned():
    df = candles()
    df.iloc[-1, df.columns.get_loc("Close")] *= 1.2
    width = lambda f: f["range"][1] / f["range"][0]
    assert width(forecast(df, last_open=True)) < width(forecast(df, last_open=False))


def test_overnight_gap_widens_range():
    df = candles(24 * 60, vol=0.002, freq="h")
    df = df[(df.index.hour >= 9) & (df.index.hour < 16)]  # la noche acumula 18 h de movimiento
    width = lambda f: f["range"][1] / f["range"][0] - 1
    at_close = df[: df.index.get_loc(df.index[df.index.hour == 15][-1]) + 1]
    assert width(forecast(at_close)) > 2 * width(forecast(at_close.iloc[:-1]))


def test_learns_busy_hours():
    """Un mercado continuo que se mueve el triple a las 15:00."""
    index = pd.date_range("2025-06-01", periods=24 * 90, freq="h")
    df = candles(24 * 90, vol=np.where(index.hour == 15, 0.006, 0.002), freq="h")
    width = lambda f: f["range"][1] / f["range"][0] - 1
    until = lambda hour: df[: df.index.get_loc(df.index[df.index.hour == hour][-1]) + 1]
    assert width(forecast(until(14))) > 2 * width(forecast(until(12)))  # prevén las 15:00 y las 13:00


def test_flat_and_negative_prices():
    assert np.isfinite(forecast(candles(vol=0))["predicted_price"])
    with pytest.raises(ValueError):
        walk_forward(candles() - 1000)


def test_missing_daily_candle_is_rebuilt_from_hours():
    """Yahoo deja vacía la última vela de las acciones y, en los futuros, le pone los datos de la sesión siguiente."""
    def hours(start, periods, first):
        index = pd.date_range(start, periods=periods, freq="h", tz="America/New_York")
        close = first + np.arange(periods, dtype=float)
        return pd.DataFrame({"Open": close - 0.5, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 10}, index=index)
    days = pd.DatetimeIndex(["2026-12-18", "2026-12-21", "2026-12-22"]).tz_localize("America/New_York")
    daily = pd.DataFrame({k: [50.0, 51.0, np.nan] for k in ("Open", "High", "Low", "Close")} | {"Volume": [100, 100, 777]}, index=days)
    hourly = pd.concat([hours("2026-12-18 09:30", 7, 40), hours("2026-12-21 09:30", 7, 60), hours("2026-12-22 09:30", 7, 70)])
    df = fill_daily(daily, hourly, futures=False)
    assert df["Close"].tolist() == [50, 51, 76] and df["Open"].iloc[-1] == 69.5 and df["Volume"].iloc[-1] == 777
    assert fill_daily(daily.iloc[:2], hourly, futures=False)["Close"].tolist() == [50, 51, 76]

    hourly = pd.concat([hours("2026-12-18 09:00", 7, 40), hours("2026-12-20 18:00", 23, 60), hours("2026-12-21 18:00", 23, 100), hours("2026-12-22 18:00", 2, 200)])
    df = fill_daily(daily.fillna(200.0), hourly, futures=True)
    assert df["Close"].tolist() == [50, 82, 122, 201]
    assert df.index[-1] == pd.Timestamp("2026-12-23", tz="America/New_York")


def test_parses_both_news_formats():
    new = _parse_item({"content": {"title": "A", "pubDate": "2026-12-22T17:50:00Z",
                                   "canonicalUrl": {"url": "https://x.com"}, "provider": {"displayName": "P"}}})
    old = _parse_item({"title": "B", "providerPublishTime": 1700000000, "publisher": "Q", "link": "https://y.com"})
    assert (new["title"], new["source"], new["link"]) == ("A", "P", "https://x.com")
    assert old["datetime"].year == 2023
    assert _parse_item({"content": {"title": "sin fecha"}}) is None


@pytest.fixture
def client(monkeypatch, tmp_path):
    recent = candles()
    recent.index = pd.date_range(end=pd.Timestamp.now(tz="America/New_York").normalize(), periods=300, freq="D").as_unit("s")  # la unidad que da Yahoo
    recent.attrs["last_open"] = False
    news = pd.DataFrame([{"datetime": pd.Timestamp("2026-01-01", tz="UTC"), "link": "", "source": "P",
                          "title": "Profit rose sharply", "clean_title": ""}])
    monkeypatch.setattr(api.LiveDataProvider, "get_market_data", lambda self, *a: recent)
    monkeypatch.setattr(api.LiveDataProvider, "get_latest_news", lambda self: news)
    monkeypatch.setattr(api, "journal_loop", lambda stop: None)  # no tocar el registro real
    monkeypatch.setattr(api, "connect", lambda: connect(tmp_path / "t.db"))
    api._cache.clear()
    with TestClient(api.app) as c:
        yield c
    api._cache.clear()


def test_api(client):
    body = client.get("/api/predict/ko").json()
    assert body["ticker"] == "KO" and len(body["candles"]) == 60 and body["range_95"][0] < body["range"][0] and len(body["news"]) == 1
    assert len(client.get("/api/backtest/KO?days=180").json()["series"]) in (180, 181)
    assert client.get("/api/predict/K$O").status_code == 400
    assert client.get("/api/predict/KO?interval=3m").status_code == 422
    assert client.get("/api/backtest/KO?interval=15m&days=400").status_code == 400
    assert client.get("/api/record/KO").json()["rows"] == []
    assert client.get("/api/record/KO?interval=15m").json()["all"]["pending"] == 0
