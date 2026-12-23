"""
¿Se puede ajustar mejor el ancho del rango previsto? Compara el rango del motor con el mismo rango corregido
según los aciertos recientes de cada activo.

La corrección: tras cada vela se anota qué rango central habría bastado para contener su cierre (0 = clavado en el
centro, 1 = fuera de cualquier rango). El rango del 68 % pasa a ser el que ha contenido el 68 % de las últimas
`memory` velas. Para no fiarse de pocos datos, se añaden `prior` velas ficticias en las que el motor acierta justo.

Reglas, fijadas antes de ver resultados:
  - `memory` y `prior` se eligen solo con datos antiguos, los mismos para todos los activos y temporalidades.
  - Se mide con la puntuación de intervalos (Winkler): suma el ancho del rango y una multa por cada cierre que se
    sale, proporcional a cuánto. Menos es mejor, y estrechar o ensanchar por las buenas la empeora.
  - Se adopta si, en los datos recientes, la puntuación del 68 % mejora en conjunto (p < 0,05), no empeora de forma
    significativa en ninguna temporalidad, ni al 68 % ni al 95 %, y los aciertos se acercan al 68 % y al 95 %.

Primer intento: corregir los dos rangos a la vez NO cumplió las reglas. El del 68 % mejoró un 1,4 %, pero el del 95 %,
que ya acertaba lo debido, empeoró un 0,3 %. Segundo intento, el que queda aquí: cada rango se corrige solo si eso ya
mejoraba con los datos antiguos. Como los datos recientes de los 9 activos ya estaban vistos, la decisión se toma con
otros 9 activos que no se habían usado (FRESH) y las mismas reglas.

El motor aprende hoy además la hora del día (hour_study.py). Este estudio es anterior y se hizo sin ella: aquí no se usa.

Uso: python -m scripts.range_study   ->  data/estudio_rango.json
"""
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.special import stdtr
from scipy.stats import norm

from src.predictor import WARMUP, _gaps
from src.return_engine import ReturnEngine

ASSETS = ("KO", "JNJ", "PEP", "SPY", "GC=F", "SI=F", "CL=F", "NVDA", "BTC-USD")
FRESH = ("PG", "WMT", "MCD", "MSFT", "XOM", "ETH-USD", "EURUSD=X", "HG=F", "NG=F")  # sin mirar hasta fijar la corrección
PERIOD = {"1d": {"start": "2000-01-01"}, "1h": {"period": "730d"}, "15m": {"period": "60d"}}
SPLIT = {"1d": "2016-01-01", "1h": "2025-12-22", "15m": "2026-11-22"}
CLUSTER = {"1d": "W", "1h": "D", "15m": "D"}
CANDIDATES = tuple(product((250, 500, 1000), (50, 100, 200)))
LEVELS = (0.68, 0.95)
FIRST = 250  # velas previas antes de puntuar, como en la web
GRID = np.r_[np.linspace(0.30, 0.94, 33), np.linspace(0.95, 0.999, 15)]
Z = np.r_[np.linspace(-9, -3, 25)[:-1], np.linspace(-3, 3, 121), np.linspace(3, 9, 25)[1:]]
OUTPUT = Path(__file__).parents[1] / "data" / "estudio_rango.json"


def load(ticker, interval):
    df = yf.Ticker(ticker).history(interval=interval, auto_adjust=True, **PERIOD[interval])
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).iloc[:-1]
    df["RelativeVol"] = (df["Volume"] / df["Volume"].rolling(20).mean()).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    if ticker == "CL=F" and interval == "1d":  # precio negativo en abril de 2020
        dates = df.index.tz_localize(None)
        return [df[dates < "2020-04-01"], df[dates >= "2020-06-01"]]
    return [df]


def run(df):
    """Por vela: rendimiento, rango central que lo contiene y límites previstos para cada nivel de GRID."""
    returns = np.diff(np.log(df["Close"].to_numpy()), prepend=np.log(df["Close"].iloc[0]))
    volume, gaps = df["RelativeVol"].to_numpy(), _gaps(df.index)
    engine = ReturnEngine(max(np.var(returns[1:WARMUP + 1]), 1e-12), season_prior=None)
    needed, low, high, std = [], [], [], []
    for i in range(WARMUP + 1, len(df)):
        f = engine.predict(gaps[i])
        x = f.mean + f.std * Z
        cdf = stdtr(f.dofs, (x[:, None] - f.means) / f.scales) @ f.weights
        low.append(np.interp((1 - GRID) / 2, cdf, x))
        high.append(np.interp((1 + GRID) / 2, cdf, x))
        needed.append(abs(2 * f.cdf(returns[i]) - 1))
        std.append(f.std)
        engine.update(returns[i], volume[i], gaps[i])
    keep = slice(WARMUP + 1, None)
    return {"r": returns[keep], "gap": gaps[keep], "needed": np.array(needed), "low": np.array(low), "high": np.array(high),
            "std": np.array(std), "date": df.index[keep]}


def corrected_levels(needed, memory, prior):
    """Nivel que hay que pedir al motor en cada vela, sabiendo solo lo ocurrido antes."""
    fictitious = (np.arange(prior) + 0.5) / prior
    return np.array([np.quantile(np.r_[fictitious, needed[max(0, i - memory):i]], LEVELS) for i in range(len(needed))])


def score(job):
    df, = job
    data = run(df)
    n, rows = len(data["r"]), []
    index = np.arange(n)
    for name in (None, *CANDIDATES):
        levels = np.tile(LEVELS, (n, 1)) if name is None else corrected_levels(data["needed"], *name)
        for k, target in enumerate(LEVELS):
            at = np.clip(np.searchsorted(GRID, levels[:, k]) - 1, 0, len(GRID) - 2)
            share = np.clip((levels[:, k] - GRID[at]) / (GRID[at + 1] - GRID[at]), 0, 1)
            low, high = (s[index, at] * (1 - share) + s[index, at + 1] * share for s in (data["low"], data["high"]))
            r = data["r"]
            outside = np.maximum(low - r, 0) + np.maximum(r - high, 0)
            rows.append(pd.DataFrame({
                "method": "actual" if name is None else f"{name[0]}/{name[1]}", "level": target, "date": data["date"].tz_localize(None),
                "gap": data["gap"], "inside": outside == 0, "width": high - low, "std": data["std"],
                "score": high - low + 2 / (1 - target) * outside})[FIRST:])
    return pd.concat(rows)


def compare(panel, method):
    """Cambio relativo de la puntuación frente al rango actual, con error típico agrupado por fecha."""
    base, new = (panel[panel["method"] == m] for m in ("actual", method))
    unit = base.groupby("series")["score"].transform("mean").to_numpy()  # cada activo pesa según sus velas, no su volatilidad
    diff = (new["score"].to_numpy() - base["score"].to_numpy()) / unit
    keys = [i + str(p) for i, p in zip(base["interval"], base["cluster"])]
    groups = pd.Series(diff - diff.mean()).groupby(keys).sum()
    error = float(np.sqrt((groups**2).sum()) / len(diff))
    miss = lambda p: float((p.groupby("series")["inside"].mean() - p["level"].iloc[0]).abs().mean())
    return {"change": float(diff.mean()), "low": float(diff.mean() - 1.96 * error), "high": float(diff.mean() + 1.96 * error),
            "p": float(2 * norm.sf(abs(diff.mean() / error))), "width": float((new["width"].to_numpy() / base["width"].to_numpy()).mean() - 1),
            "coverage_before": float(base["inside"].mean()), "coverage_after": float(new["inside"].mean()),
            "miss_before": miss(base), "miss_after": miss(new), "candles": len(diff)}


def main():
    jobs = [(t, i) for i in SPLIT for t in ASSETS + FRESH]
    with ThreadPoolExecutor(4) as pool:
        loaded = list(pool.map(lambda j: load(*j), jobs))
    pieces = [(t, i, df) for (t, i), parts in zip(jobs, loaded) for df in parts]
    with ProcessPoolExecutor(10) as pool:
        scored = list(pool.map(score, [(p[2],) for p in pieces]))
    panel = pd.concat([s.assign(ticker=t, interval=i, series=f"{t} {i}", cluster=s["date"].dt.to_period(CLUSTER[i]).astype(str))
                       for (t, i, _), s in zip(pieces, scored)], ignore_index=True)
    recent = panel["date"] >= panel["interval"].map(SPLIT).pipe(pd.to_datetime)
    fresh = panel["ticker"].isin(FRESH)
    old, seen, new = panel[~recent & ~fresh], panel[recent & ~fresh], panel[recent & fresh]

    def by_level(data, level, interval=None):
        return data[(data["level"] == level) & (True if interval is None else data["interval"] == interval)]

    report = {"split": SPLIT, "assets": ASSETS, "fresh": FRESH, "levels": {}}
    accepted = True
    for level in LEVELS:
        # Media de las temporalidades, para que las series más largas no decidan solas
        explore = {f"{m}/{p}": float(np.mean([compare(by_level(old, level, i), f"{m}/{p}")["change"] for i in SPLIT])) for m, p in CANDIDATES}
        best = min(explore, key=explore.get)
        corrected = explore[best] < 0
        print(f"\n== {level:.0%}. Explorar:", {k: f"{v:+.2%}" for k, v in explore.items()}, "->", best if corrected else "no corregir")
        result = {"explore": explore, "chosen": best if corrected else None}
        for name, data in (("seen", seen), ("fresh", new)):
            result[name] = {"all": compare(by_level(data, level), best), **{i: compare(by_level(data, level, i), best) for i in SPLIT}}
            for part, v in result[name].items():
                print(f"  {name:5} {part:4} puntuación {v['change']:+.2%} [{v['low']:+.2%}, {v['high']:+.2%}] p={v['p']:.4f}  ancho {v['width']:+.1%}  "
                      f"aciertos {v['coverage_before']:.1%} -> {v['coverage_after']:.1%}  desvío por serie {v['miss_before']:.1%} -> {v['miss_after']:.1%}  n={v['candles']}")
        if corrected:
            checks = result["fresh"]
            accepted &= not any(v["change"] > 0 and v["p"] < 0.05 for v in checks.values())
            accepted &= checks["all"]["miss_after"] < checks["all"]["miss_before"]
        if level == 0.68:
            accepted &= corrected and result["fresh"]["all"]["change"] < 0 and result["fresh"]["all"]["p"] < 0.05
        report["levels"][str(level)] = result
    report["adopted"] = bool(accepted)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nADOPTAR" if accepted else "\nNO ADOPTAR")


if __name__ == "__main__":
    main()
