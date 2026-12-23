"""
Patrones clásicos de velas japonesas.

Cada patrón se reconoce al cerrar su última vela, solo con esa vela y las anteriores. "Largo" y "pequeño" se miden
frente al cuerpo medio de las 10 velas previas, y la tendencia previa, con las 5 velas anteriores al patrón.
"""
import numpy as np
import pandas as pd

# clave: (nombre, sentido que le atribuye el análisis técnico: 1 alcista, -1 bajista, 0 indecisión)
PATTERNS = {
    "doji": ("Doji", 0),
    "inside_bar": ("Vela interior", 0),
    "marubozu_up": ("Marubozu alcista", 1),
    "marubozu_down": ("Marubozu bajista", -1),
    "hammer": ("Martillo", 1),
    "hanging_man": ("Hombre colgado", -1),
    "inverted_hammer": ("Martillo invertido", 1),
    "shooting_star": ("Estrella fugaz", -1),
    "engulfing_up": ("Envolvente alcista", 1),
    "engulfing_down": ("Envolvente bajista", -1),
    "harami_up": ("Harami alcista", 1),
    "harami_down": ("Harami bajista", -1),
    "piercing_line": ("Línea penetrante", 1),
    "dark_cloud": ("Nube oscura", -1),
    "tweezer_bottom": ("Pinzas en suelo", 1),
    "tweezer_top": ("Pinzas en techo", -1),
    "morning_star": ("Estrella de la mañana", 1),
    "evening_star": ("Estrella de la tarde", -1),
    "three_soldiers": ("Tres soldados blancos", 1),
    "three_crows": ("Tres cuervos negros", -1),
    "three_inside_up": ("Tres velas interiores alcistas", 1),
    "three_inside_down": ("Tres velas interiores bajistas", -1),
    "three_outside_up": ("Tres velas exteriores alcistas", 1),
    "three_outside_down": ("Tres velas exteriores bajistas", -1),
}


def _bullish(o, h, l, c):
    """Los patrones alcistas. Los bajistas son los mismos con los precios en espejo."""
    body, spread = (c - o).abs(), h - l
    usual_body, usual_spread = body.rolling(10).mean().shift(), spread.rolling(10).mean().shift()
    green, red = c > o, c < o
    upper, lower = h - np.maximum(o, c), np.minimum(o, c) - l
    long, small = body > 1.3 * usual_body, body < 0.6 * usual_body
    middle = (o + c) / 2

    def falling(candles):
        """El precio venía bajando antes de las `candles` velas del patrón."""
        return (c.shift(candles) - c.shift(candles + 5)) < -usual_spread

    o1, c1, o2, c2 = o.shift(1), c.shift(1), o.shift(2), c.shift(2)
    red1, red2 = red.shift(1, fill_value=False), red.shift(2, fill_value=False)
    long1, long2 = long.shift(1, fill_value=False), long.shift(2, fill_value=False)
    engulfing = green & red1 & (o <= c1) & (c >= o1) & (body > body.shift(1)) & (body.shift(1) > 0.1 * spread.shift(1)) & falling(2)
    harami = green & red1 & long1 & (o >= c1) & (c <= o1) & (body <= 0.5 * body.shift(1)) & falling(2)
    rising_body = green & (body > 0.8 * usual_body) & (upper <= 0.25 * spread)
    step = rising_body & (c > c1) & (o >= o1) & (o <= c1 + 0.1 * usual_spread)
    return {
        "marubozu": green & long & (body >= 0.9 * spread),
        "hammer": (lower >= 0.6 * spread) & (lower >= 2 * body) & (upper <= 0.1 * spread) & (spread > 0) & falling(1),
        "inverted_hammer": (upper >= 0.6 * spread) & (upper >= 2 * body) & (lower <= 0.1 * spread) & (spread > 0) & falling(1),
        "engulfing": engulfing,
        "harami": harami,
        "piercing": green & red1 & long1 & (o <= c1) & (c > middle.shift(1)) & (c < o1) & falling(2),
        "tweezer": green & red1 & ((l - l.shift(1)).abs() <= 0.05 * usual_spread) & falling(2),
        "star": green & small.shift(1, fill_value=False) & red2 & long2 & (c > middle.shift(2)) & falling(3),
        "three": step & step.shift(1, fill_value=False) & rising_body.shift(2, fill_value=False),
        "three_inside": harami.shift(1, fill_value=False) & green & (c > o2),
        "three_outside": engulfing.shift(1, fill_value=False) & green & (c > c1),
    }


def detect(df):
    """Una columna por patrón: True en la vela que lo completa."""
    o, h, l, c = (df[name].astype(float) for name in ("Open", "High", "Low", "Close"))
    up, down = _bullish(o, h, l, c), _bullish(-o, -l, -h, -c)
    names = {"marubozu": ("marubozu_up", "marubozu_down"), "hammer": ("hammer", "shooting_star"),
             "inverted_hammer": ("inverted_hammer", "hanging_man"), "engulfing": ("engulfing_up", "engulfing_down"),
             "harami": ("harami_up", "harami_down"), "piercing": ("piercing_line", "dark_cloud"),
             "tweezer": ("tweezer_bottom", "tweezer_top"), "star": ("morning_star", "evening_star"),
             "three": ("three_soldiers", "three_crows"), "three_inside": ("three_inside_up", "three_inside_down"),
             "three_outside": ("three_outside_up", "three_outside_down")}
    found = {"doji": ((c - o).abs() <= 0.1 * (h - l)) & (h > l), "inside_bar": (h < h.shift(1)) & (l > l.shift(1))}
    for key, (bullish, bearish) in names.items():
        found[bullish], found[bearish] = up[key], down[key]
    return pd.DataFrame(found, index=df.index)[list(PATTERNS)].astype(bool)
