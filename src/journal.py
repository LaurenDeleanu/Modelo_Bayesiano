"""
Registro diario: guarda las noticias nuevas y una predicción por activo y vela, y anota después
el resultado real. Sirve para verificar con datos nuevos lo que sugiera el histórico.

La predicción de una vela usa solo cierres anteriores y su sentimiento, solo noticias publicadas
antes de que abriera: da igual a qué hora se ejecute, nunca ve nada de lo que intenta predecir.

Uso: python -m src.journal
"""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.live_data import LiveDataProvider
from src.news_db import ALIASES, connect, save_news
from src.news_effect import REFERENCE_ONLY, clear_sign, slope
from src.predictor import forecast

TICKERS = tuple(ALIASES)  # los de la web y las acciones del estudio histórico
HISTORY_DAYS = 1095
MIN_OBSERVATIONS = 100  # con menos, el efecto medido con noticias nuevas es puro ruido


def collect_news(db, ticker, provider, model):
    news = provider.get_latest_news(days=7)
    rows = [{"title": n.title, "url": n.link, "source": n.source,
             "published_at": n.datetime.tz_convert("UTC").isoformat(timespec="seconds")} for n in news.itertuples()]
    return save_news(db, ticker, rows, model, "yahoo", date_only=False)


def news_before_open(db, ticker, base, target):
    """
    Sentimiento de las noticias publicadas desde el día de la vela base hasta la víspera de la
    prevista: la misma regla que scripts/news_study.py aplica al histórico.
    """
    # La sesión de los futuros empieza a las 18:00 del día anterior.
    early = pd.Timedelta(hours=6 if ticker.endswith("=F") else 0)
    start, end = ((t - early).tz_convert("UTC").isoformat(timespec="seconds") for t in (base, target))
    scores = [r["score"] for r in db.execute(
        "SELECT score FROM news WHERE ticker = ? AND origin = 'yahoo' AND direct = 1 AND published_at >= ? AND published_at < ?"
        " GROUP BY title", (ticker, start, end))]
    return (float(np.mean(scores)) if scores else None), len(scores)


def record_prediction(db, ticker, closed):
    f = forecast(closed)
    price = float(closed["Close"].iloc[-1])
    return db.execute(
        "INSERT INTO predictions (ticker, base_candle, made_at, base_close, predicted, low_68, high_68,"
        " low_95, high_95, prob_up, std) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (ticker, base_candle) DO NOTHING",
        (ticker, closed.index[-1].isoformat(), datetime.now(timezone.utc).isoformat(timespec="seconds"), price,
         f["predicted_price"], *f["range_68"], *f["range_95"], f["prob_up"], f["confidence_interval"] / price)).rowcount


def resolve(db, ticker, closed):
    """Anota el resultado de las predicciones cuya vela ya cerró."""
    pending = db.execute("SELECT base_candle FROM predictions WHERE ticker = ? AND actual_return IS NULL", (ticker,)).fetchall()
    done = 0
    for row in pending:
        position = int(closed.index.get_indexer([pd.Timestamp(row["base_candle"])])[0])
        if 0 <= position < len(closed) - 1:
            # Se usan los precios actuales de ambas velas: los dividendos reajustan los antiguos.
            before, after = closed.iloc[position], closed.iloc[position + 1]
            sentiment, count = news_before_open(db, ticker, closed.index[position], closed.index[position + 1])
            db.execute(
                "UPDATE predictions SET target_candle = ?, actual_return = ?, actual_session = ?, sentiment = ?, news_count = ?"
                " WHERE ticker = ? AND base_candle = ?",
                (closed.index[position + 1].isoformat(), float(np.log(after["Close"] / before["Close"])),
                 float(np.log(after["Close"] / after["Open"])), sentiment, count, ticker, row["base_candle"]))
            done += 1
    return done


def _clear_news_panel(db, resolved):
    """Signo medio de las noticias inequívocas de la víspera y del mismo día de cada vela resuelta."""
    news = pd.read_sql("SELECT ticker, title, published_at FROM news WHERE origin = 'yahoo' AND direct = 1", db)
    news["sign"] = news["title"].map(clear_sign).astype(float)
    news = news.dropna(subset=["sign"]).drop_duplicates(["ticker", "title"])
    news["published_at"] = pd.to_datetime(news["published_at"], utc=True, format="ISO8601")
    groups = dict(tuple(news.groupby("ticker")))
    rows = []
    for p in resolved.itertuples():
        items = groups.get(p.ticker)
        if items is None:
            continue
        base, target = pd.Timestamp(p.base_candle), pd.Timestamp(p.target_candle)
        when = items["published_at"]
        rows.append({
            "ticker": p.ticker, "date": p.target_candle[:10],
            "before": items["sign"][(when >= base) & (when < target)].mean(),
            "same_day": items["sign"][(when >= target) & (when < target + pd.Timedelta(days=1))].mean(),
            "full": p.actual_return / p.std, "session": p.actual_session / p.std,
        })
    return pd.DataFrame(rows, columns=["ticker", "date", "before", "same_day", "full", "session"])


def progress(db):
    """
    Estado del registro y verificación, solo con noticias nuevas, de los dos supuestos que dejó
    el estudio histórico (fijados el 22-12-2026, antes de tener ningún dato nuevo):
      1. Una noticia inequívoca mueve el precio en su dirección el mismo día.
      2. A la sesión siguiente ya no queda efecto aprovechable.
    """
    rows = pd.read_sql("SELECT * FROM predictions", db)
    done = rows[rows["actual_return"].notna()]
    inside = done["actual_return"].between(np.log(done["low_68"] / done["base_close"]), np.log(done["high_68"] / done["base_close"]))
    panel = _clear_news_panel(db, done[~done["ticker"].isin(REFERENCE_ONLY)])

    def check(x, y):
        data = panel.dropna(subset=[x])
        return {"observations": len(data), "effect": slope(data, x, y) if len(data) >= MIN_OBSERVATIONS else None}

    return {
        "since": rows["made_at"].min()[:10] if len(rows) else None,
        "news": db.execute("SELECT COUNT(*) FROM news WHERE origin = 'yahoo'").fetchone()[0],
        "predictions": len(rows),
        "resolved": len(done),
        "coverage_68": float(inside.mean()) if len(done) else None,
        "minimum": MIN_OBSERVATIONS,
        "same_day": check("same_day", "full"),
        "next_session": check("before", "session"),
    }


def run(model, path=None):
    """Una pasada completa. Un fallo con un activo no impide registrar los demás."""
    summary = {"news": 0, "predictions": 0, "resolved": 0, "errors": []}
    for ticker in TICKERS:
        try:
            provider = LiveDataProvider(ticker)
            df = provider.get_market_data(HISTORY_DAYS, "1d")
            closed = df.iloc[:-1] if df.attrs["last_open"] else df
            with connect(path) as db:
                summary["news"] += collect_news(db, ticker, provider, model)
                summary["resolved"] += resolve(db, ticker, closed)
                summary["predictions"] += record_prediction(db, ticker, closed)
        except Exception as e:
            summary["errors"].append(f"{ticker}: {e}")
    return summary


if __name__ == "__main__":
    from src.sentiment_model import load_sentiment_model

    result = run(load_sentiment_model())
    print(f"{result['news']} noticias nuevas, {result['predictions']} predicciones, {result['resolved']} resultados anotados.")
    for error in result["errors"]:
        print("Error en", error)
    raise SystemExit(1 if result["errors"] else 0)
