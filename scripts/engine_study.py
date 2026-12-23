"""
Torneo de motores: ¿cuál consigue que el 75-80 % de los cierres caiga en su rango con el rango más estrecho?

Acertar el 75-80 % es fácil si el rango se ensancha lo suficiente, así que el acierto se fija igual para todos (77,5 %,
con la misma corrección según las últimas 1.000 velas) y lo que se compara es el ancho. Cada motor solo aporta su idea
de cuánto se moverá la próxima vela:

  bayes    el motor actual: banco de modelos bayesianos sobre los cierres.
  ewma     RiskMetrics: media exponencial de los movimientos al cuadrado. Es la referencia sencilla.
  garch    GJR-GARCH con colas de Student: la volatilidad vuelve a su media y reacciona más a las caídas.
  har      HAR logarítmico (Corsi): regresión sobre la volatilidad de la última vela, semana y mes, medida con
           apertura, máximo, mínimo y cierre (Garman-Klass) en lugar de solo con el cierre.
  har_vix  lo mismo más el VIX, la volatilidad que descuentan las opciones (solo en velas diarias).
  boost    árboles de decisión (gradient boosting) que predicen directamente el ancho, con todos los datos anteriores
           y aprendiendo de todos los activos a la vez.
  mezcla   media de bayes, garch, har_vix y boost.
  duo      media de bayes y har_vix. Se añadió después de ver que har_vix casi igualaba a la mezcla, para saber cuánto se
           pierde con algo mucho más sencillo de mantener. No opta a ser el elegido: sus cifras son orientativas.

En intradía todos reciben la misma corrección por hora del día, salvo bayes, que aprende la suya.

Reglas, fijadas antes de ver resultados:
  - Nada usa datos posteriores a la vela que predice; los parámetros se reajustan periódicamente con lo ya ocurrido.
  - Se mide con la puntuación de intervalos (Winkler): ancho más multa por lo que se sale. Menos es mejor.
  - El ganador se elige con los datos antiguos (media de las tres temporalidades) y se confirma con los recientes.
  - Se adopta si con los datos recientes mejora al motor actual (p < 0,05) en los 9 activos de la web y en los de control,
    no empeora de forma significativa en ninguna temporalidad y acierta entre el 75 % y el 80 % en todas.

Uso: python -m scripts.engine_study   ->  data/estudio_motores.json
"""
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln
from scipy.stats import norm, rankdata
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts.range_study import ASSETS, CLUSTER, FRESH, SPLIT, load
from src.predictor import WARMUP, _gaps, _slots
from src.range_model import MEMORY, REFIT, START, TARGET, har, volatility_inputs
from src.return_engine import ReturnEngine

ENGINES = ("bayes", "ewma", "garch", "har", "har_vix", "boost", "mezcla", "duo")
MIXED = ("bayes", "garch", "har_vix", "boost")
BAD_DATA = {("EURUSD=X", "1d")}   # cierres diarios erróneos en Yahoo (ver pattern_study.py)
MIN_MEMORY = 100
OUTPUT = Path(__file__).parents[1] / "data" / "estudio_motores.json"


def prepare(job):
    """Variables de cada vela conocidas antes de que empiece, y las predicciones de los motores por activo."""
    ticker, interval, df, vix = job
    c = np.log(df["Close"].to_numpy(float))
    r = np.diff(c, prepend=c[0])
    slots, gaps = _slots(df.index), _gaps(df.index)

    if vix is not None:
        days = df.index.tz_localize(None).normalize()
        df = df.assign(VIX=vix.reindex(vix.index.union(days)).ffill().reindex(days).to_numpy())
    ewma, season, gk, x = volatility_inputs(df, interval, slots)
    clean = r / season
    x = x.assign(season=np.log(season), gap=gaps, weekday=df.index.day_of_week if interval == "1d" else 0)

    out = pd.DataFrame({"ticker": ticker, "interval": interval, "date": df.index.tz_localize(None), "r": r, "gap": gaps,
                        "ewma": ewma * season, "bayes": run_bayes(df, r, gaps, slots), "garch": run_garch(clean, interval) * season})
    lags = [f"gk_{k}" for k in range(4)] + ["ewma", "fall", "volume"]
    out["har"] = har(x[lags], gk, interval) * season
    out["har_vix"] = har(x[lags + ["vix"]], gk, interval) * season if vix is not None else out["har"]
    return pd.concat([out, x.add_prefix("x_")], axis=1)


def run_bayes(df, r, gaps, slots):
    volume, out = df["RelativeVol"].to_numpy(), np.full(len(r), np.nan)
    engine = ReturnEngine(max(np.var(r[1:WARMUP + 1]), 1e-12))
    for i in range(WARMUP + 1, len(r)):
        f = engine.predict(gaps[i], slots[i])
        out[i] = (f.quantile((1 + TARGET) / 2) - f.quantile((1 - TARGET) / 2)) / 2
        engine.update(r[i], volume[i], gaps[i], slots[i])
    return out


def garch_variance(params, r, usual):
    alpha, gamma, beta = params[:3]
    shock = usual * (1 - alpha - gamma / 2 - beta) + (alpha + gamma * (r < 0)) * r**2
    return np.maximum(np.r_[usual, lfilter([1.0], [1.0, -beta], shock, zi=[beta * usual])[0]], 1e-16)


def run_garch(r, interval):
    out, params = np.full(len(r), np.nan), np.array([0.05, 0.05, 0.88, 6.0])

    def loss(p, sample, usual):
        if min(p[0], p[2]) < 0 or p[0] + p[1] < 0 or p[0] + p[1] / 2 + p[2] > 0.999 or not 2.1 < p[3] < 60:
            return 1e10
        s2, v = garch_variance(p, sample, usual)[:-1], p[3]
        return -np.sum(gammaln((v + 1) / 2) - gammaln(v / 2) - 0.5 * np.log((v - 2) * s2) - (v + 1) / 2 * np.log1p(sample**2 / ((v - 2) * s2)))

    for start in range(START, len(r), REFIT[interval]):
        sample = r[max(1, start - 2000):start]
        usual = max(np.var(sample), 1e-14)
        fit = minimize(loss, params, args=(sample, usual), method="Nelder-Mead", options={"maxiter": 250, "xatol": 1e-3, "fatol": 0.1})
        params = fit.x if fit.fun < 1e9 else params
        stop = min(start + REFIT[interval], len(r))
        first = max(1, start - 2000)
        out[start:stop] = np.sqrt(garch_variance(params, r[first:stop], usual)[start - first:stop - first])
    return out


def boost_block(job):
    """Entrena con todo lo anterior a `cut` y predice hasta el siguiente reajuste."""
    train_x, train_y, test_x = job
    model = HistGradientBoostingRegressor(loss="quantile", quantile=TARGET, max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=200, l2_regularization=1.0, random_state=0)
    return model.fit(train_x, train_y).predict(test_x)


def run_boost(panel, pool):
    """Aprende de todos los activos juntos, con las volatilidades expresadas frente a la reciente de cada uno."""
    names = [c for c in panel if c.startswith("x_")]
    x = panel[names].copy()
    for name in [c for c in names if c.startswith("x_gk") or c == "x_vix"]:
        x[name] -= panel["x_ewma"]
    x = x.drop(columns="x_ewma").astype(float).to_numpy()
    y = np.log((panel["r"].abs() / panel["ewma"]).clip(lower=1e-3)).to_numpy()
    jobs, places = [], []
    for interval, first, step in (("1d", "2004-01-01", pd.DateOffset(years=1)), ("1h", "2024-08-01", pd.DateOffset(months=2)), ("15m", None, pd.DateOffset(days=7))):
        mine, dates = (panel["interval"] == interval).to_numpy(), panel["date"]
        cut = pd.Timestamp(first) if first else dates[mine].min().normalize() + pd.Timedelta(days=14)
        while cut < dates[mine].max():
            train, test = np.flatnonzero(mine & (dates < cut)), np.flatnonzero(mine & (dates >= cut) & (dates < cut + step))
            train = train[np.isfinite(y[train])]
            if len(test):
                jobs.append((x[train], y[train], x[test]))
                places.append(test)
            cut += step
    out = np.full(len(panel), np.nan)
    for place, prediction in zip(places, pool.map(boost_block, jobs)):
        out[place] = np.exp(prediction) * panel["ewma"].to_numpy()[place]
    return out


def calibrated(panel, engine, target=TARGET):
    """Medio ancho del rango: lo que dice el motor por el factor que habría acertado `target` en las últimas velas."""
    ratio = panel["r"].abs() / panel[engine]
    factor = ratio.groupby(panel["series"]).transform(lambda s: s.rolling(MEMORY, min_periods=MIN_MEMORY).quantile(target).shift())
    return panel[engine] * factor


def winkler(r, half):
    return 2 * half + 2 / (1 - TARGET) * np.maximum(np.abs(r) - half, 0)


def compare(d, engine, reference="bayes"):
    r = d["r"].to_numpy()
    base, new = winkler(r, d[f"w_{reference}"].to_numpy()), winkler(r, d[f"w_{engine}"].to_numpy())
    unit = pd.Series(base, d.index).groupby(d["series"]).transform("mean").to_numpy()
    diff = (new - base) / unit
    groups = pd.Series(diff - diff.mean()).groupby(d["cluster"].to_numpy()).sum()
    error = float(np.sqrt((groups**2).sum()) / len(diff))
    inside = np.abs(r) <= d[f"w_{engine}"]
    by_series = inside.groupby(d["series"]).mean()
    width = (d[f"w_{engine}"].groupby(d["series"]).mean() / d[f"w_{reference}"].groupby(d["series"]).mean() - 1)
    big = (d["r"].abs() > 2 * d["typical"]).to_numpy()
    auc = (rankdata(d[f"w_{engine}"] / d["typical"])[big].sum() - big.sum() * (big.sum() + 1) / 2) / (big.sum() * (~big).sum())
    return {"change": float(diff.mean()), "low": float(diff.mean() - 1.96 * error), "high": float(diff.mean() + 1.96 * error),
            "p": float(2 * norm.sf(abs(diff.mean()) / error)) if error else 1.0, "width": float(width.mean()),
            "inside": float(inside.mean()), "inside_range": [float(by_series.min()), float(by_series.max())], "auc": float(auc), "candles": len(d)}


def main():
    jobs = [(t, i) for i in SPLIT for t in ASSETS + FRESH if (t, i) not in BAD_DATA]
    with ThreadPoolExecutor(4) as threads:
        loaded = list(threads.map(lambda j: load(*j), jobs))
    vix = yf.Ticker("^VIX").history(start="1999-06-01")["Close"]
    vix.index = vix.index.tz_localize(None).normalize()
    pieces = [(t, i, df, vix if i == "1d" else None) for (t, i), parts in zip(jobs, loaded) for df in parts]
    with ProcessPoolExecutor(14) as pool:
        panel = pd.concat(list(pool.map(prepare, pieces)), ignore_index=True)
        panel["boost"] = run_boost(panel, pool)
    panel["series"] = panel["ticker"] + " " + panel["interval"]
    panel["typical"] = panel["r"].abs().groupby(panel["series"]).transform(lambda s: s.rolling(250, min_periods=100).median().shift())
    panel["cluster"] = panel["interval"] + pd.concat([panel.loc[panel["interval"] == i, "date"].dt.to_period(CLUSTER[i]).astype(str) for i in SPLIT])
    # Todos se calibran y se miden en las mismas velas
    panel = panel.dropna(subset=["bayes", "ewma", "garch", "har", "har_vix", "boost", "typical"]).reset_index(drop=True)
    for engine in ENGINES[:-2]:
        panel[f"w_{engine}"] = calibrated(panel, engine)
    panel["mezcla"] = np.exp(np.mean([np.log(panel[f"w_{e}"]) for e in MIXED], axis=0))
    panel["duo"] = np.sqrt(panel["w_bayes"] * panel["w_har_vix"])
    for engine in ("mezcla", "duo"):
        panel[f"w_{engine}"] = calibrated(panel, engine)
    panel["w68"] = calibrated(panel, "bayes", 0.68)
    panel = panel.dropna(subset=[f"w_{e}" for e in ENGINES] + ["w68"])
    recent = panel["date"] >= panel["interval"].map(SPLIT).pipe(pd.to_datetime)
    old, new = panel[~recent], panel[recent]

    explore = {e: {i: compare(old[old["interval"] == i], e) for i in SPLIT} for e in ENGINES}
    best = min(ENGINES[:-1], key=lambda e: np.mean([v["change"] for v in explore[e].values()]))
    groups = {"web": new["ticker"].isin(ASSETS), "control": ~new["ticker"].isin(ASSETS)}
    verify = {e: {**{i: compare(new[new["interval"] == i], e) for i in SPLIT}, **{g: compare(new[m], e) for g, m in groups.items()}} for e in ENGINES}
    v = verify[best]
    adopted = (all(v[g]["change"] < 0 and v[g]["p"] < 0.05 for g in groups) and all(0.75 <= v[i]["inside"] <= 0.80 for i in SPLIT)
               and not any(v[i]["change"] > 0 and v[i]["p"] < 0.05 for i in SPLIT))

    # ¿Cuánto cuesta en ancho pasar del 68 % al 77,5 %? ¿Y cuánto acertaría el ganador con el ancho del rango actual?
    web, cost = new[groups["web"]], {}
    for i in SPLIT:
        d = web[web["interval"] == i]
        scale = (d.groupby("series")["w68"].mean() / d.groupby("series")[f"w_{best}"].mean()).reindex(d["series"]).to_numpy()
        cost[i] = {"wider_bayes": float((d.groupby("series")["w_bayes"].mean() / d.groupby("series")["w68"].mean()).mean() - 1),
                   "wider_best": float((d.groupby("series")[f"w_{best}"].mean() / d.groupby("series")["w68"].mean()).mean() - 1),
                   "inside_68": float((d["r"].abs() <= d["w68"]).mean()), "inside_same_width": float((d["r"].abs() <= d[f"w_{best}"] * scale).mean())}
    report = {"target": TARGET, "split": SPLIT, "explore": explore, "chosen": best, "verify": verify, "cost": cost, "adopted": bool(adopted)}
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    for title, table in (("ANTIGUOS", explore), ("RECIENTES", verify)):
        print(f"\n{title}: puntuación frente al motor actual (menos es mejor), ancho, aciertos [mín-máx por activo], AUC de movimientos grandes")
        for e, parts in table.items():
            for part, x in parts.items():
                print(f"  {e:8} {part:8} {x['change']:+.2%} [{x['low']:+.2%}, {x['high']:+.2%}] p={x['p']:.4f}  ancho {x['width']:+.1%}  "
                      f"{x['inside']:.1%} [{x['inside_range'][0]:.1%}-{x['inside_range'][1]:.1%}]  AUC {x['auc']:.3f} n={x['candles']}")
    print("\nElegido con datos antiguos:", best, "->", "ADOPTAR" if adopted else "NO ADOPTAR")
    print(json.dumps(cost, indent=1))


if __name__ == "__main__":
    main()
