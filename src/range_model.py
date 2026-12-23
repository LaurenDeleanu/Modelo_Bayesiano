"""
Rango que contiene el 77,5 % de los cierres: media del motor bayesiano y de un HAR (scripts/engine_study.py).

El HAR es una regresión sobre la volatilidad de la última vela, semana y mes, medida con apertura, máximo, mínimo y cierre
(Garman-Klass), y en velas diarias también sobre el VIX. Aporta lo que el motor bayesiano no ve: los extremos de cada vela.
Tanto el HAR como la media se corrigen con sus aciertos recientes para acertar justo el 77,5 %.
"""
from bisect import bisect_left, insort
from collections import deque

import numpy as np
import pandas as pd
from scipy.stats import norm

TARGET = 0.775
MEMORY = 1000        # velas recientes con las que se corrige el ancho
START = 250          # velas antes del primer ajuste; hasta entonces decide solo el motor bayesiano
REFIT = {"1d": 125, "1h": 250, "15m": 125}
SEASON_PRIOR = 10
PRIOR = norm.ppf((1 + (np.arange(50) + 0.5) / 50) / 2)  # 50 velas ficticias en las que el modelo acierta lo debido


def volatility_inputs(df, interval, slots):
    """
    Lo que se sabe de la volatilidad antes de cada vela. `slots` trae la hora de cada vela y puede incluir una más, la
    siguiente a la última: entonces también se devuelve su fila.
    Devuelve volatilidad reciente, factor de la hora del día, varianza de cada vela sin ese factor y regresores.
    """
    o, h, l, c = (np.log(df[k].to_numpy(float)) for k in ("Open", "High", "Low", "Close"))
    r, n, rows = np.diff(c, prepend=c[0]), len(df), len(slots)
    ewma, season = np.empty(n), np.ones(rows)
    level, moves, total = max(np.var(r[1:21]), 1e-12), {}, [16.0, 20]
    for i in range(rows):
        if slots[i] is not None:
            s, k = moves.get(slots[i], (0.0, 0))
            season[i] = (SEASON_PRIOR + s / (total[0] / total[1])) / (SEASON_PRIOR + k)
        if i == n:
            break
        ewma[i] = np.sqrt(level)
        z = abs(r[i]) / ewma[i]
        if slots[i] is not None and i > 20:
            moves[slots[i]] = (s + z, k + 1)
            total = [total[0] + z, total[1] + 1]
        if i > 0:
            level = max(0.94 * level + 0.06 * (r[i] / season[i]) ** 2, 1e-14)
    ewma = np.r_[ewma, np.sqrt(level)]
    clean = r / season[:n]
    # Garman-Klass más el salto desde el cierre anterior
    gk = (o - np.r_[o[0], c[:-1]]) ** 2 + np.maximum(0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2, 0)
    gk = np.maximum(gk / season[:n] ** 2, (0.05 * ewma[:n]) ** 2)

    day = 1 if interval == "1d" else max(2, int(round(pd.Series(df.index.date).value_counts().median())))
    windows = (1, 5, 22, 125) if interval == "1d" else (1, 4, day, 5 * day)
    x = pd.DataFrame(index=range(rows))
    for k, w in enumerate(windows):
        x[f"gk_{k}"] = np.log(pd.Series(gk).rolling(w, min_periods=min(w, 20)).mean())
    x["ewma"] = pd.Series(2 * np.log(ewma[1:]))   # ya incluye esta vela
    x["fall"] = pd.Series(np.minimum(clean / ewma[:n], 0).clip(-5))
    x["move"] = pd.Series(np.abs(clean / ewma[:n]).clip(0, 5))
    x["volume"] = pd.Series(np.log(df["RelativeVol"].to_numpy().clip(0.05, 20)))
    if "VIX" in df and interval == "1d":
        x["vix"] = pd.Series(2 * np.log(df["VIX"].to_numpy() / 100 / np.sqrt(252)))
    return ewma[:rows], season, gk, x.shift()


def har(x, gk, interval):
    """Desviación típica prevista, sin el factor de la hora. NaN hasta tener datos para el primer ajuste."""
    columns = [c for c in x if c != "move"]
    values, out = np.column_stack([np.ones(len(x)), x[columns].to_numpy(float)]), np.full(len(x), np.nan)
    valid, y = np.isfinite(values).all(axis=1), np.log(gk)
    for start in range(START, len(x), REFIT[interval]):
        rows = np.flatnonzero(valid[:start])
        if len(rows) < 100:
            continue
        coef = np.linalg.lstsq(values[rows], y[rows], rcond=None)[0]
        stop = min(start + REFIT[interval], len(x))
        out[start:stop] = np.exp(values[start:stop] @ coef / 2)
    return out


def correction(ratio, prior):
    """Por cuánto multiplicar el ancho de cada vela (y de la siguiente) para haber acertado el objetivo en las anteriores."""
    ordered, recent, out = sorted(prior), deque(), np.empty(len(ratio) + 1)
    for i in range(len(ratio) + 1):
        place = TARGET * (len(ordered) - 1)
        low = int(place)
        out[i] = ordered[low] + (place - low) * (ordered[low + 1] - ordered[low])
        if i < len(ratio) and np.isfinite(ratio[i]):
            insort(ordered, ratio[i])
            recent.append(ratio[i])
            if len(recent) > MEMORY:
                ordered.pop(bisect_left(ordered, recent.popleft()))
    return out


def half_widths(df, interval, slots, bayes):
    """
    Medio ancho del rango, en rendimiento logarítmico, de cada vela y de la siguiente a la última.
    `bayes` es el medio ancho según el motor bayesiano, con NaN en las velas de calentamiento.
    """
    moves = np.abs(np.diff(np.log(df["Close"].to_numpy(float)), prepend=np.nan))
    _, season, gk, x = volatility_inputs(df, interval, slots)
    width = har(x, gk, interval) * season
    width = width * correction(moves / width[:-1], PRIOR)
    both = np.where(np.isfinite(width), np.sqrt(bayes * width), bayes)
    return both * correction(moves / both[:-1], PRIOR / norm.ppf((1 + TARGET) / 2))
