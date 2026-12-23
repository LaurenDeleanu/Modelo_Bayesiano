"""
Dirección más probable de la próxima vela.

Es una regresión logística sobre los movimientos recientes del propio activo: lo acumulado en varios plazos y los excesos
de las últimas velas. Los coeficientes salen de 18 activos (scripts/direction_study.py) y se guardan con la fecha desde la
que valen, de modo que una vela pasada nunca se predice con coeficientes que ya la habían visto.

Su ventaja sobre el azar es mínima: la probabilidad casi nunca se aleja del 50 %, y el registro comprueba si se cumple.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = Path(__file__).parents[1] / "data" / "modelo_direccion.json"
SPANS = {"1d": (1, 2, 5, 20, 60, 125, 250), "1h": (1, 2, 4, 7, 35, 140), "15m": (1, 2, 4, 13, 26, 130)}


def interval_of(index):
    typical = index.to_series().diff().median()
    return "1d" if typical >= pd.Timedelta(hours=20) else "1h" if typical >= pd.Timedelta(minutes=30) else "15m"


def features(df, interval):
    """Una fila por vela y otra para la siguiente, cada una solo con lo conocido antes de que empiece."""
    h, l, c = (np.log(df[k].to_numpy(float)) for k in ("High", "Low", "Close"))
    r = pd.Series(np.diff(c, prepend=c[0]))
    sd = np.sqrt((r**2).ewm(alpha=0.06).mean()).clip(lower=1e-7)
    x = pd.DataFrame(index=range(len(df) + 1))
    for k in SPANS[interval]:
        x[f"trend_{k}"] = (r.rolling(k).sum() / sd / k**0.5).clip(-5, 5)
    up, down = r.clip(lower=0).ewm(alpha=0.5).mean(), (-r).clip(lower=0).ewm(alpha=0.5).mean()
    x["back_rsi"] = up / (up + down).clip(lower=1e-12) - 0.5
    x["back_place"] = pd.Series((c - l) / np.maximum(h - l, 1e-9) - 0.5)
    path = r.cumsum()
    x["back_high"] = ((path - path.rolling(20).max()) / sd).clip(-15)
    x["back_low"] = ((path - path.rolling(20).min()) / sd).clip(upper=15)
    sign = np.sign(r)
    x["back_streak"] = (sign * (sign.groupby((sign != sign.shift()).cumsum()).cumcount() + 1)).clip(-6, 6)
    x["back_last"] = (r / sd).clip(-4, 4)
    return x.shift()


@lru_cache(maxsize=1)
def _model():
    return json.loads(MODEL.read_text(encoding="utf-8"))


def prob_up(df):
    """Probabilidad de subir de cada vela y, en último lugar, de la siguiente."""
    interval = interval_of(df.index)
    model = _model()[interval]
    x = features(df, interval)[model["features"]].fillna(0).to_numpy()
    dates = df.index.tz_localize(None)
    fit = np.searchsorted(pd.DatetimeIndex([f["since"] for f in model["fits"]]), dates.append(dates[-1:]), side="right") - 1
    coef = np.array([f["coef"] for f in model["fits"]])[np.maximum(fit, 0)]
    intercept = np.array([f["intercept"] for f in model["fits"]])[np.maximum(fit, 0)]
    p = 1 / (1 + np.exp(-(intercept + (coef * x).sum(axis=1))))
    return np.where(fit >= 0, p, 0.5)  # antes del primer ajuste no hay opinión
