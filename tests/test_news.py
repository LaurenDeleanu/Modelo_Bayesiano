import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from scripts.import_news import publication_day, row_pattern, unquote
from scripts.news_study import build_panel
from src import journal
from src.news_db import connect, is_direct
from src.news_effect import clear_sign, slope


class FakeModel:
    def predict_sentiment(self, titles):
        return np.array([5 if "good" in t else 1 for t in titles])


def candles(n=80, tz="America/New_York"):
    close = 70 * np.exp(np.random.default_rng(3).normal(0, 0.01, n).cumsum())
    index = pd.date_range(end=pd.Timestamp("2026-12-18", tz=tz), periods=n, freq="B").as_unit("s")
    df = pd.DataFrame({"Open": close * 0.99, "High": close * 1.01, "Low": close * 0.98, "Close": close,
                       "Volume": 1000, "RelativeVol": 1.0}, index=index)
    df.attrs["last_open"] = False
    return df


def news(*rows):
    return pd.DataFrame([{"title": t, "link": f"https://x.com/{i}", "source": "X", "datetime": pd.Timestamp(when, tz="America/New_York")}
                         for i, (t, when) in enumerate(rows)])


def test_journal_uses_only_news_before_open(monkeypatch, tmp_path):
    full, state = candles(), {}
    monkeypatch.setattr(journal, "TICKERS", ("KO",))
    monkeypatch.setattr(journal.LiveDataProvider, "get_market_data", lambda self, *a: state["df"])
    monkeypatch.setattr(journal.LiveDataProvider, "get_latest_news", lambda self, days: news(
        ("Coca-Cola good before", "2026-12-17 18:00"),
        ("Coca-Cola bad during the target session", "2026-12-18 10:00"),
        ("Unrelated bad", "2026-12-17 18:00"),
        ("Coca-Cola bad and old", "2026-12-16 12:00")))
    path = tmp_path / "t.db"

    state["df"] = full.iloc[:-1].copy()
    state["df"].attrs["last_open"] = False
    first = journal.run(FakeModel(), path)
    assert (first["news"], first["predictions"], first["resolved"], first["errors"]) == (4, 1, 0, [])
    assert journal.run(FakeModel(), path)["predictions"] == 0  # repetir no duplica

    state["df"] = full
    assert journal.run(FakeModel(), path)["resolved"] == 1
    with connect(path) as db:
        row = db.execute("SELECT * FROM predictions WHERE actual_return IS NOT NULL").fetchone()
    assert (row["sentiment"], row["news_count"]) == (5, 1)
    assert row["actual_return"] == pytest.approx(np.log(full["Close"].iloc[-1] / full["Close"].iloc[-2]))
    assert row["actual_session"] == pytest.approx(np.log(1 / 0.99))


def test_record_checks_direction_against_reality(monkeypatch, tmp_path):
    """Cada predicción se guarda antes de su vela y se compara luego con lo que hizo el precio."""
    path, full = tmp_path / "t.db", candles()
    monkeypatch.setattr(journal.LiveDataProvider, "get_market_data", lambda self, days, interval: state)
    for n, prob in ((70, 0.55), (71, 0.55), (72, 0.45)):
        state = full.iloc[:n].copy()
        state.attrs["last_open"] = False
        monkeypatch.setattr(journal, "forecast", lambda df: {"range": [0.0, 1e9], "prob_up": prob})
        assert journal.run_intraday(["KO"], path)["errors"] == []
    state = full.iloc[:73].copy()
    state.attrs["last_open"] = True  # la última vela sigue abierta: aún no cuenta
    journal.run_intraday(["KO"], path)
    with connect(path) as db:
        record = journal.direction_record(db, "KO", "1h")
    json.dumps(record, allow_nan=False)  # como lo envía la web
    moves = np.sign(np.diff(full["Close"].iloc[69:72]))
    assert record["ticker"]["candles"] == 2 and record["ticker"]["pending"] == 1 and record["ticker"]["coverage"] == 1
    assert record["ticker"]["hit"] == pytest.approx((moves > 0).mean())
    assert record["rows"][0]["actual"] is None
    assert record["rows"][1]["actual"] == pytest.approx(full["Close"].iloc[71])


def test_record_scores_news_direction(monkeypatch, tmp_path):
    full = candles()
    with connect(tmp_path / "t.db") as db:
        journal.save_news(db, "KO", [{"title": "Coca-Cola good", "url": "u", "source": "X", "published_at": "2026-12-17T18:00:00+00:00"}], FakeModel(), "yahoo", False)
        journal.record_forecast(db, "KO", "1d", full.iloc[:-1], {"range": [0.0, 1e9], "prob_up": 0.4})
        assert journal.resolve_forecasts(db, "KO", "1d", full) == 1
        summary = journal.direction_record(db, "KO", "1d")["all"]
    rose = full["Close"].iloc[-1] > full["Close"].iloc[-2]
    assert (summary["hit"], summary["news"]["hit"]) == (float(not rose), float(rose))


def test_open_candle_is_not_recorded_as_base(monkeypatch, tmp_path):
    df = candles()
    df.attrs["last_open"] = True
    monkeypatch.setattr(journal, "TICKERS", ("KO",))
    monkeypatch.setattr(journal.LiveDataProvider, "get_market_data", lambda self, *a: df)
    monkeypatch.setattr(journal.LiveDataProvider, "get_latest_news", lambda self, days: news())
    journal.run(FakeModel(), tmp_path / "t.db")
    with connect(tmp_path / "t.db") as db:
        assert db.execute("SELECT base_candle FROM predictions").fetchone()[0] == df.index[-2].isoformat()


def test_study_aligns_news_with_following_session():
    index = pd.bdate_range("2015-01-01", periods=60).as_unit("s")
    close = 100 * np.exp(np.random.default_rng(0).normal(0, 0.01, 60).cumsum())
    prices = pd.DataFrame({"Open": close * 0.98, "Close": close, "volume": 1.0}, index=index)
    friday = index[(index.weekday == 4) & (np.arange(60) > 30)][0]
    items = pd.DataFrame({"published_at": [friday, friday + pd.Timedelta(days=1)], "title": ["a", "b"], "score": [5.0, 2.0]})
    panel = build_panel("KO", items, prices)
    assert len(panel) == 1  # viernes y sábado apuntan al mismo lunes
    assert panel["date"][0] == friday + pd.Timedelta(days=3)
    assert panel["sentiment"][0] == 3.5 and panel["count"][0] == 2


def test_slope_finds_a_real_effect_and_not_a_false_one():
    rng = np.random.default_rng(5)
    x = rng.choice([1.0, 3.0, 5.0], 4000)
    panel = pd.DataFrame({"ticker": np.tile(["A", "B"], 2000), "date": np.repeat(np.arange(2000), 2), "x": x,
                          "real": 0.1 * x + rng.normal(size=4000), "none": rng.normal(size=4000)})
    found = slope(panel, "x", "real")
    assert found["low"] < 0.1 < found["high"] and found["p"] < 0.001
    assert slope(panel, "x", "none")["p"] > 0.01


def test_import_parsing():
    text = ('1.0,2023-12-16 23:00:00 UTC,"Coke, ""the"" drink",KO,https://a.com/1,,,"line\nbreak",,,,\n'
            "2.0,2020-01-02 00:00:00 UTC,Plain,KO,https://a.com/2,Zacks,,x,,,,\n")
    rows = list(row_pattern(r"[\d.]*,").finditer(text))
    assert [unquote(m[2]) for m in rows] == ['Coke, "the" drink', "Plain"]
    assert str(publication_day(rows[0][1], "nasdaq_exteral_data.csv")) == "2023-12-17"
    assert str(publication_day(rows[1][1], "nasdaq_exteral_data.csv")) == "2020-01-02"


def test_live_check_separates_same_day_from_previous(tmp_path):
    from src.news_db import save_news
    with connect(tmp_path / "t.db") as db:
        save_news(db, "KO", [
            {"title": "Coca-Cola downgraded", "url": "u1", "source": "", "published_at": "2026-12-17T20:00:00+00:00"},
            {"title": "Coca-Cola upgraded", "url": "u2", "source": "", "published_at": "2026-12-18T15:00:00+00:00"},
            {"title": "Coca-Cola holds event", "url": "u3", "source": "", "published_at": "2026-12-18T15:00:00+00:00"},
        ], FakeModel(), "yahoo", False)
        done = pd.DataFrame([{"ticker": "KO", "base_candle": "2026-12-17T00:00:00-05:00", "target_candle": "2026-12-18T00:00:00-05:00",
                              "actual_return": 0.02, "actual_session": 0.01, "std": 0.01}])
        panel = journal._clear_news_panel(db, done)
        assert (panel["before"][0], panel["same_day"][0], panel["full"][0]) == (-1, 1, 2)
        assert journal.progress(db)["same_day"] == {"observations": 0, "effect": None}


@pytest.mark.parametrize("title, expected", [
    ("Citi upgrades Coca-Cola to Buy", 1), ("Duke Energy misses on Q1 earnings", -1),
    ("Lowers price target to $68", -1), ("Beats on EPS, cuts guidance", None), ("Coca-Cola at a conference", None)])
def test_clear_sign(title, expected):
    sign = clear_sign(title)
    assert np.isnan(sign) if expected is None else sign == expected


@pytest.mark.parametrize("ticker, title, expected", [
    ("KO", "Coca-Cola raises dividend", True), ("KO", "Why KO is up", True), ("KO", "PepsiCo wins", False),
    ("CL", "Options: CSX, CL, ALGN", False), ("GC=F", "Goldman Sachs upgrades", False), ("GC=F", "Gold hits record", True)])
def test_direct_mentions(ticker, title, expected):
    assert is_direct(ticker, title) == expected
