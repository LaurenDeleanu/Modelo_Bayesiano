import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parents[1]))

import api
from scripts.trading_study import simulate
from src import robot
from src.news_db import connect


def bars(n=700, seed=4):
    close = 100 * np.exp(np.random.default_rng(seed).normal(0, 0.002, n).cumsum())
    start = 1_780_000_000 // 3600 * 3600
    return [[start + 3600 * i, c, c * 1.002, c * 0.998, c, 1000.0] for i, c in enumerate(close.tolist())]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "journal_loop", lambda stop: None)
    monkeypatch.setattr(api, "connect", lambda: connect(tmp_path / "t.db"))
    with TestClient(api.app) as c:
        yield c


def ask(client, rows, **extra):
    price = rows[-1][4]
    return client.post("/api/robot/signal", json={"symbol": "XAUUSD", "bars": rows, "bid": price, "ask": price * 1.00005, "threshold": 0.5, **extra})


def test_decide():
    assert robot.decide(0.53, 99, 101, 100, 100.01, 0.52)[0] == "buy"
    assert robot.decide(0.47, 99, 101, 100, 100.01, 0.52)[0] == "sell"
    assert robot.decide(0.51, 99, 101, 100, 100.01, 0.52)[0] == "wait"
    assert robot.decide(0.53, 99, 101, 98, 98.01, 0.52)[0] == "wait"      # el precio ya se salió
    assert robot.decide(0.53, 99, 101, 100, 100.5, 0.52)[0] == "wait"     # diferencial enorme


def test_signal_is_recorded_and_checked_later(client):
    rows = bars()
    answer = ask(client, rows[:-1]).json()
    price = rows[-2][4]
    assert answer["action"] in ("buy", "sell")
    side = 1 if answer["action"] == "buy" else -1
    assert side * answer["stop"] < side * price < side * answer["target"]
    ask(client, rows[:-1])  # repetir la pregunta no duplica la señal
    assert client.get("/api/robot").json()["all"]["candles"] == 0
    ask(client, rows)
    result = client.get("/api/robot").json()["all"]
    assert result["candles"] == 1
    assert result["direction"] == float((rows[-1][4] > price) == (side > 0))
    assert result["spread"] == pytest.approx(0.5)


def test_backtests_leave_no_trace(client):
    assert ask(client, bars(), backtest=True).status_code == 200
    assert client.get("/api/robot").json() == {"started": False}


def test_rejects_bad_bars(client):
    assert ask(client, bars(100)).status_code == 422
    rows = bars()
    rows[5][4] = -1.0
    assert ask(client, rows).status_code == 422


def test_trades_are_not_duplicated(client):
    trade = {"position_id": 7, "symbol": "XAUUSD", "side": "sell", "opened_at": "2026-12-23T10:00:00+00:00", "closed_at": "2026-12-23T11:00:00+00:00",
             "entry": 99.99, "close": 99.0, "expected": 100.0, "gross": 10.0, "costs": -1.0, "net": 9.0}
    for equity in (1000, 1009):
        assert client.post("/api/robot/status", json={"balance": equity, "equity": equity, "currency": "EUR", "trades": [trade, {**trade, "position_id": 8, "expected": None}]}).status_code == 200
    report = client.get("/api/robot").json()
    assert (report["all"]["trades"], report["all"]["net"], report["equity"]) == (2, 18, 1009)
    assert report["all"]["slippage"] == pytest.approx(1.0)  # vendió 1 punto básico más barato de lo que veía


def test_simulation_of_a_single_candle():
    """Compra a 100: con objetivo en 101 y stop en 99."""
    steps = pd.DataFrame({"prev": [100.0], "low": [99.0], "high": [101.0], "prob_up": [0.6]})
    gross = lambda candle, exits="stop": simulate(steps, [candle], 0.5, 2.0, exits)[0]
    assert gross((100, 100.5, 99.5, 100.2))[0] == pytest.approx(1e4 * np.log(1.002))
    assert gross((100, 101.5, 98.5, 100))[0] == pytest.approx(1e4 * np.log(0.99))
    assert gross((100, 101.5, 98.5, 100), "target")[0] == pytest.approx(1e4 * np.log(1.01))
    assert gross((100, 101.5, 99.5, 100))[1] == 2.0  # entrar y salir: el coste completo


def test_the_robot_refuses_live_accounts():
    code = (Path(__file__).parents[1] / "ctrader" / "PredictorBayesiano.cs").read_text(encoding="utf-8")
    start, open_ = code.index("void OnStart()"), code.index("private void Open(")
    assert code.index("if (Account.IsLive)", start) < code.index("_allowed = true", start)
    assert code.index("Account.IsLive", open_) < code.index("ExecuteMarketOrder", open_)
    assert code.count("ExecuteMarketOrder(") == 1
