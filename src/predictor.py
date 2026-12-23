"""
Predicción y evaluación vela a vela: el rango del 77,5 % (range_model.py), el del 95 % (return_engine.py) y la dirección
más probable (direction.py).

El sentimiento de las noticias no interviene: con 67.000 titulares de 18 acciones (2009-2023) no se encontró
ningún efecto sobre la vela siguiente (scripts/news_study.py).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.direction import interval_of, prob_up
from src.range_model import TARGET, half_widths
from src.return_engine import ReturnEngine

WARMUP = 20  # velas para la volatilidad inicial; no se evalúan
CENTRAL_95 = (0.025, 0.975)


def sentiment_label(score):
    return "Alcista" if score > 3.5 else "Bajista" if score < 2.5 else "Neutral"


def _gaps(index):
    """Marca las velas intradía que abren tras un cierre de mercado."""
    elapsed = index.to_series().diff()
    typical = elapsed.median()
    if typical >= pd.Timedelta(hours=20):
        return np.zeros(len(index), dtype=bool)
    return (elapsed > 1.5 * typical).to_numpy()


def _slots(index):
    """Hora del día de cada vela intradía, en minutos y en el horario de su mercado."""
    if index.to_series().diff().median() >= pd.Timedelta(hours=20):
        return [None] * len(index)
    return (index.hour * 60 + index.minute).tolist()


def _next_slot(slots):
    """La hora que más veces ha seguido a la de la última vela."""
    following = [after for before, after in zip(slots, slots[1:]) if before == slots[-1]]
    return max(set(following), key=following.count) if following else None


def _next_is_gap(index, gaps):
    """¿Suele cerrar el mercado tras una vela con la hora de la última?"""
    same_hour = index[:-1].time == index[-1].time()
    return bool(same_hour.any() and gaps[1:][same_hour].mean() > 0.5)


def _walk(df, next_gap=False, next_slot=None):
    """
    Recorre las velas en orden: predice cada una antes de ver su cierre y luego actualiza.
    Devuelve el motor entrenado, las predicciones y el medio ancho del rango de la vela siguiente.
    """
    closes = df["Close"].to_numpy(dtype=float)
    if (closes <= 0).any():
        raise ValueError("El histórico contiene precios negativos o nulos.")
    if len(closes) < WARMUP + 2:
        raise ValueError("No hay velas suficientes.")
    volumes = df["RelativeVol"].to_numpy(dtype=float)
    returns = np.diff(np.log(closes), prepend=np.log(closes[0]))
    gaps, slots = _gaps(df.index), _slots(df.index)
    first = WARMUP + 1

    engine = ReturnEngine(max(np.var(returns[1:WARMUP + 1]), 1e-12))
    rows, bayes = [], np.full(len(closes) + 1, np.nan)
    for i in range(first, len(closes) + 1):
        f = engine.predict(gaps[i], slots[i]) if i < len(closes) else engine.predict(next_gap, next_slot)
        low, high = engine.central_range(f, TARGET)
        bayes[i] = (high - low) / 2
        if i < len(closes):
            rows.append((closes[i - 1], closes[i], closes[i - 1] * np.exp(f.mean), f.cdf(returns[i])))
            engine.update(returns[i], volumes[i], gaps[i], slots[i])
    half = half_widths(df, interval_of(df.index), slots + [next_slot], bayes)
    steps = pd.DataFrame(rows, columns=["prev", "actual", "predicted", "percentile"], index=df.index[first:])
    steps["low"], steps["high"] = (steps["prev"] * np.exp(sign * half[first:-1]) for sign in (-1, 1))
    steps["prob_up"] = prob_up(df)[first:-1]
    return engine, steps, half[-1]


def walk_forward(df, since=None):
    """Predicciones de todas las velas, o de las posteriores a `since`, cada una hecha solo con las anteriores."""
    _, steps, _ = _walk(df)
    return steps if since is None else steps[steps.index >= since]


def evaluate(steps):
    """Métricas fuera de muestra, siempre junto a la referencia 'la próxima vela cierra igual'."""
    change = steps["actual"] - steps["prev"]
    moved = change != 0
    went_up = change[moved] > 0
    prob_up = steps["prob_up"][moved]
    return {
        "candles": len(steps),
        "rmse": float(np.sqrt(((steps["actual"] - steps["predicted"]) ** 2).mean())),
        "naive_rmse": float(np.sqrt((change**2).mean())),
        "directional_accuracy": float((went_up == (prob_up > 0.5)).mean()) if len(went_up) else None,
        "up_rate": float(went_up.mean()) if len(went_up) else None,
        "auc": float(roc_auc_score(went_up, prob_up)) if went_up.nunique() == 2 else None,
        "coverage": float(steps["actual"].between(steps["low"], steps["high"]).mean()),
        "coverage_95": float(steps["percentile"].between(*CENTRAL_95).mean()),
    }


def forecast(df, last_open=False):
    """
    Predicción de la vela siguiente a la última de `df`, a partir de su precio más reciente.
    Si esa última vela sigue abierta, el motor no aprende de ella: aún está incompleta.
    """
    closed = df.iloc[:-1] if last_open else df
    gap, slot = _next_is_gap(df.index, _gaps(df.index)), _next_slot(_slots(df.index))
    engine, _, half = _walk(closed, gap, slot)
    f = engine.predict(gap, slot)
    price = float(df["Close"].iloc[-1])
    low, high = f.quantile(CENTRAL_95[0]), f.quantile(CENTRAL_95[1])
    return {
        "price": price,
        "predicted_price": price * float(np.exp(f.mean)),
        "confidence_interval": price * f.std,
        "range": [price * float(np.exp(q)) for q in (-half, half)],
        "range_level": TARGET,
        "range_68": [price * float(np.exp(q)) for q in engine.central_range(f, 0.68)],
        "range_95": [price * float(np.exp(q)) for q in (min(low, -half), max(high, half))],
        "prob_up": float(prob_up(closed)[-1]),
    }
