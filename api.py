import json
import re
import time
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import journal, robot
from src.journal import HISTORY_DAYS
from src.live_data import LiveDataProvider
from src.news_db import connect
from src.predictor import WARMUP, evaluate, forecast, sentiment_label, walk_forward
from src.range_model import TARGET
from src.sentiment_model import load_sentiment_model

ROOT = Path(__file__).parent

Interval = Literal["1d", "1h", "15m"]
WARMUP_DAYS = {"1d": 550, "1h": 90, "15m": 20}     # historia previa al periodo evaluado
CHART_CANDLES = 60
# Yahoo limita el histórico intradía: 730 días en 1h y 60 en 15m.
MAX_BACKTEST_DAYS = {"1d": 3650, "1h": 729, "15m": 59}
MIN_CANDLES = 60

ASSETS = [
    {"ticker": "KO", "name": "Coca-Cola", "group": "Baja volatilidad"},
    {"ticker": "JNJ", "name": "Johnson & Johnson", "group": "Baja volatilidad"},
    {"ticker": "PEP", "name": "PepsiCo", "group": "Baja volatilidad"},
    {"ticker": "SPY", "name": "S&P 500", "group": "Baja volatilidad"},
    {"ticker": "GC=F", "name": "Oro", "group": "Materias primas"},
    {"ticker": "SI=F", "name": "Plata", "group": "Materias primas"},
    {"ticker": "CL=F", "name": "Petróleo", "group": "Materias primas"},
    {"ticker": "NVDA", "name": "NVIDIA", "group": "Alta volatilidad"},
    {"ticker": "BTC-USD", "name": "Bitcoin", "group": "Alta volatilidad"},
]

state = {"sentiment": None}


def journal_loop(stop):
    """Con el servidor abierto: velas intradía cada cuarto de hora; noticias y velas diarias, cada hora."""
    turn = 0
    while not stop.is_set():
        try:
            print("Registro intradía:", journal.run_intraday([a["ticker"] for a in ASSETS]))
            if turn % 4 == 0 and state["sentiment"]:
                print("Registro diario:", journal.run(state["sentiment"]))
        except Exception as e:
            print(f"El registro ha fallado: {e!r}")
        turn += 1
        # Justo después de que cierre cada vela, con margen para que Yahoo la publique
        stop.wait(900 - (time.time() - 60) % 900)


@asynccontextmanager
async def lifespan(_):
    state["sentiment"] = load_sentiment_model()
    stop = Event()
    Thread(target=journal_loop, args=(stop,), daemon=True).start()
    yield
    stop.set()


app = FastAPI(title="Predictor Bayesiano", lifespan=lifespan)

_cache = {}
_cache_lock = Lock()


def cached(key, ttl, load):
    now = time.monotonic()
    with _cache_lock:
        for old in [k for k, (expires, _) in _cache.items() if expires <= now]:
            del _cache[old]
        if key in _cache:
            return _cache[key][1]
    value = load()
    with _cache_lock:
        _cache[key] = (time.monotonic() + ttl, value)
    return value


def clean_ticker(ticker):
    ticker = ticker.strip().upper()
    if not re.fullmatch(r"[A-Z0-9.^=\-]{1,15}", ticker):
        raise HTTPException(400, "El ticker no es válido.")
    return ticker


def load_market(ticker, interval, days):
    def load():
        try:
            return LiveDataProvider(ticker).get_market_data(days, interval)
        except ValueError:
            raise HTTPException(404, f"Yahoo Finance no tiene datos de {ticker} en este intervalo.")
        except Exception as e:
            print(f"Error de mercado en {ticker}: {e!r}")
            raise HTTPException(502, "Yahoo Finance no responde. Prueba de nuevo en unos segundos.")

    df = cached(("market", ticker, interval, days), 60, load)
    if len(df) < MIN_CANDLES:
        raise HTTPException(422, f"Solo hay {len(df)} velas de {ticker}: no bastan para el modelo.")
    if (df["Close"] <= 0).any():
        raise HTTPException(422, f"{ticker} cotizó a cero o en negativo en este periodo y el modelo no lo admite. Prueba uno más corto.")
    return df


def score_news(ticker):
    news = cached(("news", ticker), 600, lambda: LiveDataProvider(ticker).get_latest_news())
    model = state["sentiment"]
    if news.empty or model is None:
        return []
    scores = model.predict_sentiment(news["title"].tolist())
    return [
        {
            "title": row.title,
            "source": row.source,
            "link": row.link,
            "published": row.datetime.isoformat(),
            "score": float(score),
        }
        for row, score in zip(news.itertuples(), scores)
    ]


@app.get("/api/assets")
def assets():
    return ASSETS


@app.get("/api/predict/{ticker}")
@app.get("/predict/{ticker}", include_in_schema=False)  # ruta antigua, la usa app.py
def predict(ticker: str, interval: Interval = "1d"):
    ticker = clean_ticker(ticker)
    df = load_market(ticker, interval, HISTORY_DAYS[interval])
    news = score_news(ticker)
    sentiment = float(np.mean([n["score"] for n in news])) if news else 3.0
    prediction = forecast(df, df.attrs["last_open"])
    volume = float(df["RelativeVol"].iloc[-1])

    return {
        "ticker": ticker,
        "interval": interval,
        "current_price": float(df["Close"].iloc[-1]),
        **prediction,
        "sentiment_score": sentiment,
        "sentiment_label": sentiment_label(sentiment),
        "sentiment_available": state["sentiment"] is not None,
        "relative_volume": volume,
        "volume_analysis": f"{'Alto' if volume > 1.2 else 'Normal/Bajo'} ({volume:.2f}x)",
        "last_candle_open": df.attrs["last_open"],
        "candles": [
            {"t": i.isoformat(), "o": r.Open, "h": r.High, "l": r.Low, "c": r.Close, "v": float(r.Volume)}
            for i, r in zip(df.index[-CHART_CANDLES:], df.tail(CHART_CANDLES).itertuples())
        ],
        "news": news,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/backtest/{ticker}")
def backtest(ticker: str, interval: Interval = "1d", days: int = Query(365, ge=5)):
    ticker = clean_ticker(ticker)
    if days > MAX_BACKTEST_DAYS[interval]:
        raise HTTPException(400, f"El máximo para {interval} es {MAX_BACKTEST_DAYS[interval]} días.")
    history = min(days + WARMUP_DAYS[interval], MAX_BACKTEST_DAYS[interval])
    df = load_market(ticker, interval, history)
    if df.attrs["last_open"]:
        df = df.iloc[:-1]
    steps = walk_forward(df, since=pd.Timestamp.now(tz=df.index.tz) - pd.Timedelta(days=days))
    if len(steps) < WARMUP:
        raise HTTPException(422, f"Solo hay {len(steps)} velas de {ticker} en este periodo: no bastan para evaluarlo.")
    return {
        "ticker": ticker,
        "interval": interval,
        "metrics": evaluate(steps),
        "range_level": TARGET,
        "series": [
            {"t": i.isoformat(), "prev": r.prev, "actual": r.actual, "predicted": r.predicted, "low": r.low, "high": r.high, "prob_up": r.prob_up}
            for i, r in zip(steps.index, steps.itertuples())
        ],
    }


@app.get("/api/record/{ticker}")
def record(ticker: str, interval: Interval = "1d"):
    """La dirección y el rango guardados antes de cada vela, frente a lo que ocurrió."""
    with connect() as db:
        return journal.direction_record(db, clean_ticker(ticker), interval)


@app.get("/api/news-effect")
def news_effect():
    """Lo que dice el histórico sobre las noticias y cómo va la verificación con datos nuevos."""
    study = ROOT / "data" / "estudio_noticias.json"
    with connect() as db:
        live = journal.progress(db)
    return {"study": json.loads(study.read_text(encoding="utf-8")) if study.exists() else None, "live": live}


class SignalRequest(BaseModel):
    symbol: str = Field(pattern=r"^[A-Za-z0-9._#&/ \-]{1,30}$")
    bars: list[tuple[int, float, float, float, float, float]] = Field(max_length=6000)
    bid: float = Field(gt=0)
    ask: float = Field(gt=0)
    threshold: float = Field(ge=0.5, le=1)
    backtest: bool = False  # las pruebas con el histórico de cTrader no se anotan


class Trade(BaseModel):
    position_id: int
    symbol: str
    side: Literal["buy", "sell"]
    opened_at: str
    closed_at: str
    entry: float
    close: float
    expected: float | None = None
    gross: float
    costs: float
    net: float


class StatusRequest(BaseModel):
    balance: float
    equity: float
    currency: str = Field(max_length=10)
    note: str = Field(default="", max_length=200)
    trades: list[Trade] = Field(default=[], max_length=500)


@contextmanager
def robot_db():
    with connect() as db:
        db.executescript(robot.SCHEMA)
        yield db


@app.post("/api/robot/signal")
def robot_signal(request: SignalRequest):
    """El robot de cTrader pregunta al abrir cada vela qué hacer."""
    try:
        with robot_db() as db:
            return robot.signal(db, request.symbol, request.bars, request.bid, request.ask, request.threshold, save=not request.backtest)
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/api/robot/status")
def robot_status(request: StatusRequest):
    with robot_db() as db:
        robot.save_trades(db, [t.model_dump() for t in request.trades])
        robot.save_status(db, request.balance, request.equity, request.currency, request.note)
    return {"ok": True}


@app.get("/api/robot")
def robot_report():
    with robot_db() as db:
        return robot.report(db)


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
