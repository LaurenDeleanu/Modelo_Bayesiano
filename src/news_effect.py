"""Medida del efecto de las noticias, común al estudio histórico y a la verificación con datos nuevos."""
import re

import numpy as np
from scipy.stats import norm

# No son acciones de baja volatilidad: se registran, pero quedan fuera de la medición conjunta.
REFERENCE_ONLY = {"SPY", "NVDA", "GC=F", "SI=F", "CL=F", "BTC-USD"}

GOOD = re.compile(r"\bupgrade[sd]?\b|\bbeats?\b|\btops?\b.*\b(?:estimates?|earnings|eps|q[1-4])|\b(?:estimates?|earnings|q[1-4])\b.*\btops?\b"
                  r"|\braises? .*(?:guidance|outlook|forecast|dividend|price target|pt )|\bhikes? .*dividend", re.I)
BAD = re.compile(r"\bdowngrade[sd]?\b|\bmiss(?:es)?\b|\blags?\b.*\bestimates?|\brecalls?\b|\blawsuit\b|\bsued?\b"
                 r"|\b(?:cuts?|lowers?|slashes) .*(?:guidance|outlook|forecast|dividend|price target|pt )", re.I)


def clear_sign(title):
    """+1 o -1 si el titular describe un hecho claramente bueno o malo; NaN si no o si mezcla ambos."""
    good, bad = bool(GOOD.search(title)), bool(BAD.search(title))
    return np.nan if good == bad else 1.0 if good else -1.0


def slope(panel, x, y):
    """Pendiente con efecto fijo por activo y error típico agrupado por fecha."""
    data = panel[["ticker", "date", x, y]]
    dx = data[x] - data.groupby("ticker")[x].transform("mean")
    dy = data[y] - data.groupby("ticker")[y].transform("mean")
    sxx = float((dx**2).sum())
    if sxx == 0:
        return None
    beta = float((dx * dy).sum() / sxx)
    clusters = (dx * (dy - beta * dx)).groupby(data["date"]).sum()
    n = len(clusters)
    error = float(np.sqrt((clusters**2).sum() * n / (n - 1)) / sxx)
    return {"effect": beta, "low": beta - 1.96 * error, "high": beta + 1.96 * error,
            "p": float(2 * norm.sf(abs(beta / error))), "days": len(data)}
