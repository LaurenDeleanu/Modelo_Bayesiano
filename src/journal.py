"""
Registro: guarda las noticias nuevas y una predicción por activo y vela, y anota después el resultado real.
Sirve para verificar con datos nuevos lo que sugiera el histórico:
  - `forecasts`: el rango del 77,5 % y la dirección que enseña la web, en las tres temporalidades.
  - `predictions`: solo en diario, lo que necesita la comprobación del efecto de las noticias.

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
HISTORY_DAYS = {"1d": 1825, "1h": 180, "15m": 59}  # con lo que aprende el motor, también en la web
BULLISH, BEARISH = 3.5, 2.5  # sentimiento de 1 a 5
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


def record_prediction(db, ticker, closed, f):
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


def record_forecast(db, ticker, interval, closed, f):
    return db.execute(
        "INSERT INTO forecasts (ticker, interval, base_candle, made_at, base_close, low, high, prob_up)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (ticker, interval, base_candle) DO NOTHING",
        (ticker, interval, closed.index[-1].isoformat(), datetime.now(timezone.utc).isoformat(timespec="seconds"),
         float(closed["Close"].iloc[-1]), *f["range"], f["prob_up"])).rowcount


def resolve_forecasts(db, ticker, interval, closed):
    """Anota hacia dónde fue de verdad cada vela prevista que ya cerró."""
    pending = db.execute("SELECT base_candle FROM forecasts WHERE ticker = ? AND interval = ? AND actual_return IS NULL",
                         (ticker, interval)).fetchall()
    done = 0
    for row in pending:
        position = int(closed.index.get_indexer([pd.Timestamp(row["base_candle"])])[0])
        if 0 <= position < len(closed) - 1:
            before, after = closed.index[position], closed.index[position + 1]
            sentiment = news_before_open(db, ticker, before, after)[0] if interval == "1d" else None
            db.execute(
                "UPDATE forecasts SET target_candle = ?, actual_return = ?, sentiment = ? WHERE ticker = ? AND interval = ? AND base_candle = ?",
                (after.isoformat(), float(np.log(closed["Close"].iloc[position + 1] / closed["Close"].iloc[position])), sentiment,
                 ticker, interval, row["base_candle"]))
            done += 1
    return done


def _direction_score(rows):
    """Aciertos de dirección, con su margen de error del 95 %. Las velas que cierran igual no cuentan."""
    rows = rows[rows["actual_return"] != 0]
    if rows.empty:
        return {"candles": 0}
    up = rows["actual_return"] > 0
    hit = ((rows["prob_up"] > 0.5) == up).astype(float)
    # Los activos se mueven juntos: cada día cuenta como una sola observación si eso da un margen mayor.
    by_day = (hit - hit.mean()).groupby(rows["target_candle"].str[:10]).sum()
    error = max(float(np.sqrt((by_day**2).sum())) / len(hit), 0.5 / np.sqrt(len(hit)))
    return {"candles": len(rows), "days": len(by_day), "hit": float(hit.mean()), "margin": float(1.96 * error), "up_rate": float(up.mean()),
            "promised": float((0.5 + (rows["prob_up"] - 0.5).abs()).mean())}


def direction_record(db, ticker, interval, limit=50):
    """Lo previsto frente a lo ocurrido: resumen de este activo y de todos, y las últimas velas de este."""
    rows = pd.read_sql("SELECT * FROM forecasts WHERE interval = ? ORDER BY datetime(base_candle)", db, params=(interval,))
    mine = rows[rows["ticker"] == ticker]

    def summary(part):
        done = part[part["actual_return"].notna()]
        move = done["actual_return"]
        inside = move.between(np.log(done["low"] / done["base_close"]), np.log(done["high"] / done["base_close"]))
        news = done[(done["sentiment"] > BULLISH) | (done["sentiment"] < BEARISH)]
        return {**_direction_score(done), "resolved": len(done), "pending": len(part) - len(done),
                "coverage": float(inside.mean()) if len(done) else None,
                "news": _direction_score(news.assign(prob_up=(news["sentiment"] > BULLISH).astype(float)))}

    return {"since": rows["made_at"].min() if len(rows) else None, "ticker": summary(mine), "all": summary(rows),
            "rows": [{"base": r.base_candle, "t": None if pd.isna(r.actual_return) else r.target_candle, "prev": r.base_close, "low": r.low, "high": r.high, "prob_up": r.prob_up,
                      "actual": None if pd.isna(r.actual_return) else r.base_close * float(np.exp(r.actual_return))}
                     for r in mine.iloc[::-1].head(limit).itertuples()]}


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
    """Una pasada completa en diario. Un fallo con un activo no impide registrar los demás."""
    summary = {"news": 0, "predictions": 0, "resolved": 0, "errors": []}
    for ticker in TICKERS:
        try:
            provider = LiveDataProvider(ticker)
            df = provider.get_market_data(HISTORY_DAYS["1d"], "1d")
            if not df.attrs.get("complete", True):  # podría faltar la vela que se va a predecir o a comprobar
                raise ValueError("Yahoo no da las últimas velas; se intentará en la próxima pasada")
            closed = df.iloc[:-1] if df.attrs["last_open"] else df
            f = forecast(closed)
            with connect(path) as db:
                summary["news"] += collect_news(db, ticker, provider, model)
                summary["resolved"] += resolve(db, ticker, closed)
                summary["predictions"] += record_prediction(db, ticker, closed, f)
                resolve_forecasts(db, ticker, "1d", closed)
                record_forecast(db, ticker, "1d", closed, f)
        except Exception as e:
            summary["errors"].append(f"{ticker}: {e}")
    return summary


def run_intraday(tickers, path=None):
    """Guarda y comprueba la dirección y el rango de las velas de 1 hora y 15 minutos."""
    summary = {"predictions": 0, "resolved": 0, "errors": []}
    for ticker in tickers:
        for interval in ("1h", "15m"):
            try:
                df = LiveDataProvider(ticker).get_market_data(HISTORY_DAYS[interval], interval)
                closed = df.iloc[:-1] if df.attrs["last_open"] else df
                with connect(path) as db:
                    summary["resolved"] += resolve_forecasts(db, ticker, interval, closed)
                    known = db.execute("SELECT 1 FROM forecasts WHERE ticker = ? AND interval = ? AND base_candle = ?",
                                       (ticker, interval, closed.index[-1].isoformat())).fetchone()
                if not known:  # con el mercado cerrado no hay nada nuevo que calcular
                    f = forecast(closed)
                    with connect(path) as db:
                        summary["predictions"] += record_forecast(db, ticker, interval, closed, f)
            except Exception as e:
                summary["errors"].append(f"{ticker} {interval}: {e}")
    return summary


if __name__ == "__main__":
    from src.sentiment_model import load_sentiment_model

    result = run(load_sentiment_model())
    print(f"{result['news']} noticias nuevas, {result['predictions']} predicciones, {result['resolved']} resultados anotados.")
    for error in result["errors"]:
        print("Error en", error)
    raise SystemExit(1 if result["errors"] else 0)
