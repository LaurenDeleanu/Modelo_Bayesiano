"""
¿Se puede saber hacia dónde irá la próxima vela? Torneo de motores de dirección.

Cada motor da una probabilidad de subir usando solo lo conocido antes de que empiece la vela:

  base       la frecuencia con la que ese activo ha subido hasta entonces. Es la referencia: no mira la situación actual.
  bayes      la probabilidad del motor bayesiano de la web.
  tendencia  regresión logística sobre los movimientos acumulados (de 1 vela a 1 año en diario).
  rebote     regresión logística sobre los excesos recientes: RSI de 2 velas, posición en la vela, racha.
  mercado    regresión logística sobre lo que acaban de hacer la bolsa, el VIX, los tipos y el dólar (en intradía, la
             bolsa y el bitcoin).
  todo       regresión logística con todo lo anterior, el calendario y, en intradía, lo que hizo a esta hora otros días.
  arboles    árboles de decisión (gradient boosting) con todo lo anterior.
  parecidos  qué pasó después de las 500 situaciones pasadas más parecidas.
  mezcla     media de todos menos la base.
  precio     regresión logística con tendencia y rebote. Se añadió después de ver los resultados, como versión sencilla de
             la mezcla para la web (src/direction.py), y no opta a ser elegida: sus cifras son orientativas.

Reglas, fijadas antes de ver resultados:
  - Los parámetros se reajustan periódicamente con todos los activos y solo con velas anteriores.
  - Se mide la calidad de la probabilidad (Brier) frente a la base, y los aciertos. Las velas sin movimiento no cuentan.
  - En cada temporalidad se elige el mejor motor con los datos antiguos y se confirma con los recientes. Se adopta si la
    mejora se mantiene en los recientes con p < 0,05/3 (son tres temporalidades).
  - Se mide aparte el 10 % de velas en que el motor está más seguro (umbral fijado con los datos antiguos) y las velas que
    se salen del rango del 77,5 %.

Uso: python -m scripts.direction_study   ->  data/estudio_direccion.json y data/modelo_direccion.json
"""
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.engine_study import BAD_DATA, TARGET
from scripts.range_study import ASSETS, CLUSTER, FRESH, SPLIT, load
from src.direction import MODEL, SPANS, features
from src.predictor import WARMUP, _gaps, _slots
from src.return_engine import ReturnEngine

LEARNED = ("tendencia", "rebote", "mercado", "todo", "arboles", "parecidos")
ENGINES = ("base", "bayes", *LEARNED, "mezcla", "precio")
CONTEXT = {"spy": "SPY", "vix": "^VIX", "rates": "^TNX", "dollar": "DX-Y.NYB"}
FIRST_FIT = {"1d": ("2004-01-01", pd.DateOffset(years=1)), "1h": ("2024-08-01", pd.DateOffset(months=2)), "15m": (None, pd.DateOffset(days=7))}
LENGTH = {"1h": pd.Timedelta(hours=1), "15m": pd.Timedelta(minutes=15)}
BASE_PRIOR = 100   # velas ficticias, mitad al alza y mitad a la baja
OUTPUT = Path(__file__).parents[1] / "data" / "estudio_direccion.json"


def scaled_moves(close):
    """Últimos movimientos de un activo de contexto, en desviaciones típicas recientes."""
    r = np.log(close).diff()
    sd = r.ewm(alpha=0.06).std().shift()
    return pd.DataFrame({"1": (r / sd).clip(-5, 5), "5": (r.rolling(5).sum() / sd / 5**0.5).clip(-5, 5)})


def prepare(job):
    ticker, interval, df, context = job
    o, h, l, c = (np.log(df[k].to_numpy(float)) for k in ("Open", "High", "Low", "Close"))
    r = np.diff(c, prepend=c[0])
    slots, gaps, n = _slots(df.index), _gaps(df.index), len(df)
    s = pd.Series(r)
    sd = np.sqrt((s**2).ewm(alpha=0.06).mean()).clip(lower=1e-7)

    x = features(df, interval).iloc[:n]
    other = pd.DataFrame(index=x.index)
    other["other_night"] = ((o - np.r_[o[0], c[:-1]]) / sd).clip(-5, 5)
    other["other_volume"] = np.log(df["RelativeVol"].to_numpy().clip(0.05, 20))
    other["other_calm"] = np.log(sd / np.sqrt((s**2).rolling(100, min_periods=30).mean()).clip(lower=1e-7))
    x = pd.concat([x, other.shift()], axis=1)

    stamp = df.index.tz_convert("UTC") if interval != "1d" else df.index.tz_localize(None).normalize()
    for name, moves in context.items():
        # En diario, solo sesiones de días anteriores; en intradía, solo velas ya terminadas al abrir esta.
        known = moves.copy()
        known.index = known.index + (LENGTH[interval] if interval != "1d" else pd.Timedelta(days=1))
        place = known.index.searchsorted(stamp, side="right") - 1
        fresh = (place >= 0) & (stamp - known.index[np.maximum(place, 0)] < pd.Timedelta(days=5 if interval == "1d" else 1))
        for column in known:
            x[f"market_{name}_{column}"] = np.where(fresh, known[column].to_numpy()[np.maximum(place, 0)], np.nan)
    if interval == "1d":
        day = df.index.day
        x["other_month"] = ((day <= 3) | (day >= 29)).astype(float)
        for d in range(5):
            x[f"other_day{d}"] = (df.index.day_of_week == d).astype(float)
    else:
        same = pd.Series((s / sd.shift()).clip(-5, 5).to_numpy()).groupby(pd.Series(slots))
        x["other_same_hour"] = same.transform(lambda v: v.shift().rolling(20, min_periods=3).mean())
        x["other_yesterday"] = same.shift()
        x["other_hour"] = np.array(slots) / 1440
        x["other_opens"] = gaps.astype(float)
    x["other_stock"] = float(not any(m in ticker for m in "=-"))

    engine = ReturnEngine(max(np.var(r[1:WARMUP + 1]), 1e-12))
    bayes, low, high, ups, moved = *(np.full(n, np.nan) for _ in range(3)), 0, 0
    volume, base = df["RelativeVol"].to_numpy(), np.full(n, np.nan)
    for i in range(1, n):
        base[i] = (BASE_PRIOR / 2 + ups) / (BASE_PRIOR + moved)
        ups, moved = ups + (r[i] > 0), moved + (r[i] != 0)
        if i > WARMUP:
            f = engine.predict(gaps[i], slots[i])
            bayes[i] = 1 - f.cdf(0)
            level = np.quantile(np.r_[(np.arange(50) + 0.5) / 50, engine.needed], TARGET)
            low[i], high[i] = f.quantile((1 - level) / 2), f.quantile((1 + level) / 2)
            engine.update(r[i], volume[i], gaps[i], slots[i])
    out = pd.DataFrame({"ticker": ticker, "interval": interval, "date": df.index.tz_localize(None), "r": r, "sd": sd.shift().to_numpy(),
                        "base": base, "bayes": bayes, "outside": (r < low) | (r > high)})
    return pd.concat([out, x], axis=1).iloc[max(SPANS[interval]) + 1:]


def fit_block(job):
    name, train_x, train_y, test_x = job
    if name == "arboles":
        model = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.03, max_leaf_nodes=8, min_samples_leaf=300, l2_regularization=10, random_state=0)
    elif name == "parecidos":
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(500, algorithm="brute"))
    else:
        model = make_pipeline(StandardScaler(), LogisticRegression(alpha=100, max_iter=300))
    if name != "arboles":
        train_x, test_x = np.nan_to_num(train_x), np.nan_to_num(test_x)
    p = model.fit(train_x, train_y).predict_proba(test_x)[:, 1]
    if name != "precio":
        return p, None
    scaler, line = model[0], model[1]
    coef = line.coef_[0] / scaler.scale_
    return p, {"coef": coef.tolist(), "intercept": float(line.intercept_[0] - coef @ scaler.mean_)}


def learn(panel, pool):
    groups = {"tendencia": ("trend_",), "rebote": ("back_",), "mercado": ("market_",), "precio": ("trend_", "back_")}
    jobs, places = [], []
    for interval, (first, step) in FIRST_FIT.items():
        mine, dates = (panel["interval"] == interval).to_numpy(), panel["date"]
        cut = pd.Timestamp(first) if first else dates[mine].min().normalize() + pd.Timedelta(days=14)
        while cut <= dates[mine].max():
            train = np.flatnonzero(mine & (dates < cut) & (panel["r"] != 0))
            test = np.flatnonzero(mine & (dates >= cut) & (dates < cut + step))
            for name in (*LEARNED, "precio") if len(test) else ():
                wanted = groups.get(name, ("trend_", "back_", "market_", "other_"))
                if name == "parecidos":
                    wanted = ("trend_1", "trend_5", "trend_4", "trend_20", "trend_26", "back_rsi", "back_high", "market_spy_1", "market_vix_1")
                columns = [c for c in panel if c.startswith(wanted) and panel.loc[mine, c].notna().any()]
                x = panel[columns].to_numpy(float)
                keep = train[-60000:] if name == "parecidos" else train
                jobs.append((name, x[keep], (panel["r"].to_numpy()[keep] > 0).astype(int), x[test]))
                places.append((name, test, interval, str(cut), columns))
            cut += step
    result, model = {name: np.full(len(panel), np.nan) for name in (*LEARNED, "precio")}, {}
    for (name, test, interval, since, columns), (p, fit) in zip(places, pool.map(fit_block, jobs)):
        result[name][test] = p
        if fit:
            model.setdefault(interval, {"features": columns, "fits": []})["fits"].append({"since": since, **fit})
    MODEL.write_text(json.dumps(model), encoding="utf-8")
    return panel.assign(**result)


def clustered(values, clusters):
    mean = float(np.mean(values))
    groups = pd.Series(np.asarray(values) - mean).groupby(np.asarray(clusters)).sum()
    return mean, float(np.sqrt((groups**2).sum()) / len(values))


def measure(d, engine, sure):
    up, p, base = (d["r"] > 0).to_numpy(), d[engine].to_numpy(), d["base"].to_numpy()
    skill, error = clustered(((base - up) ** 2 - (p - up) ** 2) / 0.25, d["cluster"])
    hit, base_hit = (p > 0.5) == up, (base > 0.5) == up
    extra, extra_error = clustered(hit.astype(float) - base_hit, d["cluster"])
    confident, outside = np.abs(p - 0.5) >= sure, d["outside"].to_numpy()
    def part(mask):
        if mask.sum() < 50:
            return {"candles": int(mask.sum()), "hit": None, "base_hit": None}
        rate, e = clustered(hit[mask].astype(float), d["cluster"].to_numpy()[mask])
        return {"candles": int(mask.sum()), "hit": rate, "low": rate - 1.96 * e, "high": rate + 1.96 * e, "base_hit": float(base_hit[mask].mean())}
    return {"skill": skill, "p": float(2 * norm.sf(abs(skill) / error)) if error else 1.0, "hit": float(hit.mean()), "base_hit": float(base_hit.mean()),
            "up_rate": float(up.mean()), "extra": extra, "extra_low": extra - 1.96 * extra_error, "extra_high": extra + 1.96 * extra_error,
            "auc": float(roc_auc_score(up, p)), "candles": len(d), "sure": part(confident), "outside": part(outside)}


def main():
    jobs = [(t, i) for i in SPLIT for t in ASSETS + FRESH if (t, i) not in BAD_DATA]
    names = {"1d": CONTEXT, "1h": {"spy": "SPY", "btc": "BTC-USD"}, "15m": {"spy": "SPY", "btc": "BTC-USD"}}
    with ThreadPoolExecutor(4) as threads:
        loaded = list(threads.map(lambda j: load(*j), jobs))
        extra = {k: v for k, v in zip(CONTEXT, threads.map(lambda t: yf.Ticker(t).history(start="1999-01-01")["Close"].dropna(), CONTEXT.values()))}
    series = {j: parts[-1]["Close"] for j, parts in zip(jobs, loaded)}
    context = {}
    for i in SPLIT:
        context[i] = {}
        for k, t in names[i].items():
            close = extra[k] if i == "1d" else series[(t, i)]
            moves = scaled_moves(close)
            moves.index = moves.index.tz_localize(None).normalize() if i == "1d" else moves.index.tz_convert("UTC")
            context[i][k] = moves
    pieces = [(t, i, df, context[i]) for (t, i), parts in zip(jobs, loaded) for df in parts]
    with ProcessPoolExecutor(14) as pool:
        panel = pd.concat(list(pool.map(prepare, pieces)), ignore_index=True)
        panel = learn(panel, pool)
    logit = lambda p: np.log(p / (1 - p))
    panel["mezcla"] = 1 / (1 + np.exp(-np.mean([logit(panel[e].clip(0.01, 0.99)) for e in ENGINES[1:-2]], axis=0)))
    panel["cluster"] = panel["interval"] + pd.concat([panel.loc[panel["interval"] == i, "date"].dt.to_period(CLUSTER[i]).astype(str) for i in SPLIT])
    panel = panel[panel["r"] != 0].dropna(subset=list(ENGINES)).reset_index(drop=True)
    recent = panel["date"] >= panel["interval"].map(SPLIT).pipe(pd.to_datetime)

    report = {"split": SPLIT, "explore": {}, "verify": {}, "chosen": {}, "adopted": {}}
    for i in SPLIT:
        old, new = panel[(panel["interval"] == i) & ~recent], panel[(panel["interval"] == i) & recent]
        sure = {e: float((old[e] - 0.5).abs().quantile(0.9)) for e in ENGINES}
        report["explore"][i] = {e: measure(old, e, sure[e]) for e in ENGINES}
        report["verify"][i] = {e: measure(new, e, sure[e]) for e in ENGINES}
        report["verify"][i + " web"] = {e: measure(new[new["ticker"].isin(ASSETS)], e, sure[e]) for e in ENGINES}
        best = max(ENGINES[1:-1], key=lambda e: report["explore"][i][e]["skill"])
        v = report["verify"][i][best]
        report["chosen"][i], report["adopted"][i] = best, bool(report["explore"][i][best]["skill"] > 0 and v["skill"] > 0 and v["p"] < 0.05 / 3)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    show = lambda s: f"{s['hit']:.1%} [{s['low']:.1%},{s['high']:.1%}] base {s['base_hit']:.1%} n={s['candles']}" if s["hit"] else f"n={s['candles']}"
    for part in ("explore", "verify"):
        for i, table in report[part].items():
            print(f"\n{part} {i}: sube el {table['base']['up_rate']:.1%}")
            for e, m in table.items():
                print(f"  {e:9} mejora {m['skill']:+.3%} p={m['p']:.3f} AUC {m['auc']:.3f} acierto {m['hit']:.1%} (base {m['base_hit']:.1%}, dif {m['extra']:+.1%} [{m['extra_low']:+.1%},{m['extra_high']:+.1%}]) | seguro {show(m['sure'])} | fuera {show(m['outside'])}")
    print(report["chosen"], report["adopted"])


if __name__ == "__main__":
    main()
