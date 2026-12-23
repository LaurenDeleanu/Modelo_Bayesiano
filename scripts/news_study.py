"""
¿Anticipan las noticias la vela siguiente? Estudio con el histórico de data/registro.db.

Reglas, fijadas antes de ver resultados:
  - Solo cuentan titulares que nombran al activo. Sentimiento del día = media de sus titulares.
  - Las fechas no traen hora, así que una noticia del día D se da por conocida al acabar D.
    Lo que puede anticipar limpiamente es el tramo apertura->cierre de la sesión siguiente (D+1).
  - Los movimientos se miden en desviaciones típicas previstas por el motor ese día.
  - Se explora con 2009-2018 y se verifica con 2019-2023. Un efecto vale si es significativo
    (p < 0,05) al explorar y se repite, con el mismo signo y p < 0,05, al verificar.
  - Los errores se agrupan por fecha: un mismo día mueve a todos los activos a la vez.

Segunda prueba, añadida tras no encontrar efecto en la primera: repetir solo con titulares de
signo inequívoco, por si el fallo fuera del clasificador de sentimiento. Como es un segundo
intento, se le exige p < 0,025.

Uso: python -m scripts.news_study   ->  data/estudio_noticias.json
"""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from src.news_db import connect
from src.news_effect import REFERENCE_ONLY, clear_sign, slope
from src.return_engine import ReturnEngine

SPLIT = pd.Timestamp("2019-01-01")
OUTPUT = Path(__file__).parents[1] / "data" / "estudio_noticias.json"


def load_prices(ticker):
    df = yf.Ticker(ticker).history(start="2008-01-01", end="2024-03-01", auto_adjust=True)
    df = df.dropna(subset=["Open", "Close"])
    df.index = df.index.tz_localize(None).normalize().as_unit("s")
    df["volume"] = (df["Volume"] / df["Volume"].rolling(20).mean()).fillna(1.0)
    return df


def standardized_moves(df):
    """Movimientos de cada sesión divididos por la volatilidad que el motor preveía para ella."""
    returns = np.log(df["Close"]).diff().fillna(0).to_numpy()
    volume = df["volume"].to_numpy()
    engine = ReturnEngine(max(np.var(returns[1:21]), 1e-12))
    std = np.full(len(df), np.nan)
    for i in range(21, len(df)):
        std[i] = engine.predict().std
        engine.update(returns[i], volume[i])
    return pd.DataFrame({
        "full": returns / std,
        "night": np.log(df["Open"] / df["Close"].shift()) / std,
        "session": np.log(df["Close"] / df["Open"]) / std,
    }, index=df.index)


def build_panel(ticker, news, prices):
    """Una fila por día D con noticias: su sentimiento y los movimientos alrededor."""
    news = news.drop_duplicates(["published_at", "title"])
    days = news.groupby("published_at")["score"].agg(["mean", "size"])
    moves = standardized_moves(prices)
    dates = moves.index
    # Primera sesión posterior al día de la noticia (fines de semana y festivos incluidos).
    following = dates.searchsorted(days.index, side="right")
    keep = (following >= 1) & (following + 1 < len(dates))
    days, following = days[keep], following[keep]
    panel = pd.DataFrame({
        "ticker": ticker, "date": dates[following], "sentiment": days["mean"].to_numpy(), "count": days["size"].to_numpy(),
        "same_day": moves["full"].to_numpy()[following - 1],
        "next_night": moves["night"].to_numpy()[following],
        "next_session": moves["session"].to_numpy()[following],
        "next_full": moves["full"].to_numpy()[following],
        "second_day": moves["full"].to_numpy()[following + 1],
    })
    # Varios días sin mercado apuntan a la misma sesión: se juntan en una sola observación.
    weights = panel["count"]
    panel["sentiment"] *= weights
    grouped = panel.groupby(["ticker", "date"], as_index=False).agg(
        {"sentiment": "sum", "count": "sum", "same_day": "last", "next_night": "last",
         "next_session": "last", "next_full": "last", "second_day": "last"})
    grouped["sentiment"] /= grouped["count"]
    return grouped.dropna()


def verdict(explore, verify, threshold=0.05):
    same_sign = explore["effect"] * verify["effect"] > 0
    return bool(explore["p"] < threshold and verify["p"] < threshold and same_sign)


TESTS = {
    # Contraste principal
    "next_session": ("sentiment", "next_session", "Sesión siguiente, de apertura a cierre"),
    # Contexto: no se pueden aprovechar o mezclan reacción con anticipación
    "same_day": ("sentiment", "same_day", "Mismo día de la noticia"),
    "next_night": ("sentiment", "next_night", "Noche siguiente, de cierre a apertura"),
    "second_day": ("sentiment", "second_day", "Segunda sesión posterior"),
    "next_full": ("sentiment", "next_full", "Vela siguiente completa, de cierre a cierre"),
    # ¿Muchas noticias anticipan movimientos más grandes, en cualquier dirección?
    "size": ("log_count", "abs_session", "Tamaño del movimiento según el número de noticias"),
}


def main():
    with connect() as db:
        news = pd.read_sql("SELECT ticker, published_at, title, score FROM news WHERE origin = 'fnspid' AND direct = 1", db)
        counts = dict(db.execute("SELECT ticker, COUNT(*) FROM news WHERE origin = 'fnspid' GROUP BY ticker").fetchall())
    total = sum(n for ticker, n in counts.items() if ticker not in REFERENCE_ONLY)
    news["published_at"] = pd.to_datetime(news["published_at"])
    groups = {t: g for t, g in news.groupby("ticker")}
    with ThreadPoolExecutor(4) as pool:
        prices = dict(zip(groups, pool.map(load_prices, groups)))
    panel = pd.concat([build_panel(t, g, prices[t]) for t, g in groups.items()], ignore_index=True)
    panel["log_count"] = np.log(panel["count"])
    panel["abs_session"] = panel["next_session"].abs()

    pool_panel = panel[~panel["ticker"].isin(REFERENCE_ONLY)]
    signed = news.assign(score=news["title"].map(clear_sign)).dropna(subset=["score"])
    signed_panel = pd.concat([build_panel(t, g, prices[t]) for t, g in signed.groupby("ticker") if t not in REFERENCE_ONLY],
                             ignore_index=True)
    direct = int((~news["ticker"].isin(REFERENCE_ONLY)).sum())
    results = {}
    for key, (x, y, label) in TESTS.items():
        explore = slope(pool_panel[pool_panel["date"] < SPLIT], x, y)
        verify = slope(pool_panel[pool_panel["date"] >= SPLIT], x, y)
        results[key] = {"label": label, "explore": explore, "verify": verify, "confirmed": verdict(explore, verify)}
    for key, label in (("same_day", "Mismo día, solo noticias inequívocas"),
                       ("next_night", "Noche siguiente, solo noticias inequívocas"),
                       ("next_session", "Sesión siguiente, solo noticias inequívocas")):
        explore = slope(signed_panel[signed_panel["date"] < SPLIT], "sentiment", key)
        verify = slope(signed_panel[signed_panel["date"] >= SPLIT], "sentiment", key)
        results[f"clear_{key}"] = {"label": label, "explore": explore, "verify": verify,
                                   "confirmed": verdict(explore, verify, 0.025)}
    by_ticker = {t: slope(g, "sentiment", "next_session") for t, g in panel.groupby("ticker")}

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "headlines": int(total), "direct_headlines": direct, "tickers": sorted(set(pool_panel["ticker"])),
        "from": str(news["published_at"].min().date()), "to": str(news["published_at"].max().date()),
        "split": str(SPLIT.date()), "tests": results, "by_ticker": by_ticker,
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{total} titulares, {direct} nombran al activo, {len(pool_panel)} días-activo")
    for r in results.values():
        e, v = r["explore"], r["verify"]
        print(f"{r['label']:52} explorar {e['effect']:+.4f} (p={e['p']:.3f}, n={e['days']})"
              f"  verificar {v['effect']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}] (p={v['p']:.3f}, n={v['days']})"
              f"  {'CONFIRMADO' if r['confirmed'] else 'no confirmado'}")
    for t, s in by_ticker.items():
        print(f"  {t:5} {s['effect']:+.4f} (p={s['p']:.3f}, n={s['days']})")


if __name__ == "__main__":
    main()
