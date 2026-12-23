"""
Prueba del modelo en una cuenta demo de cTrader. Aquí se decide y se anota; el robot (ctrader/PredictorBayesiano.cs) solo
envía las velas de su bróker, ejecuta lo que se le responde y comunica sus operaciones.

Se predice con las velas del propio bróker, no con las de Yahoo: son los precios a los que se opera y llegan sin retraso.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.predictor import forecast

STUDY = Path(__file__).parents[1] / "data" / "estudio_robot.json"
MIN_BARS = 600
MAX_SPREAD = 0.25   # no se opera si el diferencial supera esta parte de la distancia al stop

SCHEMA = """
CREATE TABLE IF NOT EXISTS robot_signals (
    symbol TEXT NOT NULL,
    base_candle TEXT NOT NULL,    -- última vela cerrada (UTC); la señal es para la siguiente
    made_at TEXT NOT NULL,
    base_close REAL NOT NULL,
    low REAL NOT NULL, high REAL NOT NULL,
    prob_up REAL NOT NULL,
    action TEXT NOT NULL,         -- buy, sell o wait
    reason TEXT NOT NULL,
    spread REAL NOT NULL,         -- diferencial al decidir, en puntos básicos
    actual REAL,                  -- cierre de la vela prevista
    PRIMARY KEY (symbol, base_candle)
);
CREATE TABLE IF NOT EXISTS robot_trades (
    position_id INTEGER PRIMARY KEY,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    opened_at TEXT NOT NULL, closed_at TEXT NOT NULL,
    entry REAL NOT NULL, close REAL NOT NULL,
    expected REAL,                -- precio que se veía al enviar la orden
    gross REAL NOT NULL, costs REAL NOT NULL, net REAL NOT NULL  -- en la divisa de la cuenta; costs: comisión y financiación
);
CREATE TABLE IF NOT EXISTS robot_status (
    at TEXT PRIMARY KEY,
    balance REAL NOT NULL, equity REAL NOT NULL,
    currency TEXT NOT NULL,
    note TEXT NOT NULL
);
"""


def candles(bars):
    """`bars`: filas [segundos UTC, apertura, máximo, mínimo, cierre, volumen] de velas ya cerradas."""
    df = pd.DataFrame(bars, columns=["time", "Open", "High", "Low", "Close", "Volume"]).drop_duplicates("time").sort_values("time")
    if len(df) < MIN_BARS:
        raise ValueError(f"Hacen falta al menos {MIN_BARS} velas y han llegado {len(df)}.")
    if not np.isfinite(df.to_numpy(float)).all() or (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("Hay velas con precios que no son válidos.")
    df.index = pd.to_datetime(df.pop("time"), unit="s", utc=True).dt.tz_convert("America/New_York").rename(None)
    df["RelativeVol"] = (df["Volume"] / df["Volume"].rolling(20).mean()).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    return df


def decide(prob_up, low, high, bid, ask, threshold):
    """Qué hacer con esa predicción y ese precio, y por qué."""
    if max(prob_up, 1 - prob_up) < threshold:
        return "wait", "la dirección no está clara"
    action, price, stop = ("buy", ask, low) if prob_up > 0.5 else ("sell", bid, high)
    if not low < price < high:
        return "wait", "el precio ya está fuera del rango"
    if ask - bid > MAX_SPREAD * abs(price - stop):
        return "wait", "el diferencial es demasiado grande"
    return action, "dirección más probable"


def signal(db, symbol, bars, bid, ask, threshold, save=True):
    """Predice la vela que acaba de abrir y anota el resultado de las señales anteriores."""
    df = candles(bars)
    base = df.index[-1].tz_convert("UTC").isoformat()
    f = forecast(df)
    low, high = f["range"]
    action, reason = decide(f["prob_up"], low, high, bid, ask, threshold)
    if save:
        db.execute("INSERT INTO robot_signals (symbol, base_candle, made_at, base_close, low, high, prob_up, action, reason, spread)"
                   " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (symbol, base_candle) DO NOTHING",
                   (symbol, base, _now(), f["price"], low, high, f["prob_up"], action, reason, (ask - bid) / bid * 1e4))
        for row in db.execute("SELECT base_candle FROM robot_signals WHERE symbol = ? AND actual IS NULL", (symbol,)).fetchall():
            position = int(df.index.get_indexer([pd.Timestamp(row["base_candle"])])[0])
            if 0 <= position < len(df) - 1:
                db.execute("UPDATE robot_signals SET actual = ? WHERE symbol = ? AND base_candle = ?",
                           (float(df["Close"].iloc[position + 1]), symbol, row["base_candle"]))
    stop, target = (high, low) if action == "sell" else (low, high)
    return {"action": action, "reason": reason, "prob_up": f["prob_up"], "stop": stop, "target": target}


def save_trades(db, trades):
    db.executemany("INSERT OR REPLACE INTO robot_trades (position_id, symbol, side, opened_at, closed_at, entry, close, expected, gross, costs, net)"
                   " VALUES (:position_id, :symbol, :side, :opened_at, :closed_at, :entry, :close, :expected, :gross, :costs, :net)", trades)


def save_status(db, balance, equity, currency, note):
    db.execute("INSERT OR REPLACE INTO robot_status (at, balance, equity, currency, note) VALUES (?, ?, ?, ?, ?)", (_now(), balance, equity, currency, note))


def report(db):
    """Lo que enseña la web: cómo va la cuenta, cuánto cuesta operar y cuánto acierta el modelo con los precios del bróker."""
    signals, trades, status = (pd.read_sql(f"SELECT * FROM {t}", db) for t in ("robot_signals", "robot_trades", "robot_status"))
    if status.empty and signals.empty:
        return {"started": False}
    status = status.sort_values("at")
    done = signals[signals["actual"].notna()]

    def scores(s, t):
        moved, acted = s[s["actual"] != s["base_close"]], s[s["action"] != "wait"]
        side = np.where(t["side"] == "buy", 1, -1)
        slip = (side * (t["entry"] - t["expected"]) / t["expected"] * 1e4).dropna()
        return {
            "candles": len(s), "acted": len(acted), "trades": len(t), "net": float(t["net"].sum()), "costs": float(t["costs"].sum()),
            "winners": float((t["net"] > 0).mean()) if len(t) else None,
            "coverage": float(s["actual"].between(s["low"], s["high"]).mean()) if len(s) else None,
            "direction": float(((moved["prob_up"] > 0.5) == (moved["actual"] > moved["base_close"])).mean()) if len(moved) else None,
            "spread": float(s["spread"].mean()) if len(s) else None, "slippage": float(slip.mean()) if len(slip) else None}

    symbols = sorted(set(signals["symbol"]) | set(trades["symbol"]))
    last = status.iloc[-1] if len(status) else None
    hourly = status.assign(hour=status["at"].str[:13]).groupby("hour").last()
    return {
        "started": True,
        "since": min(list(status["at"]) + list(signals["made_at"])),
        "last_seen": None if last is None else last["at"],
        "note": "" if last is None else last["note"],
        "currency": "" if last is None else last["currency"],
        "start_balance": None if last is None else float(status["balance"].iloc[0]),
        "equity": None if last is None else float(last["equity"]),
        "curve": [{"t": r.at, "equity": r.equity} for r in hourly.itertuples()],
        "all": scores(done, trades),
        "symbols": {s: scores(done[done["symbol"] == s], trades[trades["symbol"] == s]) for s in symbols},
        "trades": trades.sort_values("closed_at", ascending=False).head(50).astype(object).where(trades.notna(), None).to_dict("records"),
        "expected": json.loads(STUDY.read_text(encoding="utf-8"))["0.52"]["todos"] if STUDY.exists() else None,
    }


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
