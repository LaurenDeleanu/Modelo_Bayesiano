"""
¿Mejora el predictor si aprende a qué horas se mueve más cada activo? Solo afecta a velas de 1 hora y 15 minutos.

La corrección: el motor guarda, para cada hora del día, cuánto se ha movido el precio frente a lo que preveía, y
ensancha o estrecha el rango en consecuencia. `prior` son las velas ficticias "sin efecto de la hora" de las que
parte. También se probó a comparar el volumen con el habitual a esa hora, y con los datos antiguos fue algo peor con
los tres valores de `prior` (por ejemplo +0,0456 frente a +0,0466 nats en 1 hora con `prior` 10): se quitó del motor.

Reglas, fijadas antes de ver resultados:
  - La variante se elige solo con datos antiguos, la misma para todos los activos y para 1 hora y 15 minutos.
  - Se mide con la probabilidad que el modelo daba a lo ocurrido (nats por vela; más es mejor).
  - Se adopta si con los datos recientes mejora (p < 0,05) tanto en los 9 activos de la web como en los 9 de FRESH, y no
    empeora de forma significativa ni esa medida ni la puntuación del rango del 68 % en ninguna temporalidad.
  - Los errores se agrupan por día: los activos se mueven a la vez.

Uso: python -m scripts.hour_study   ->  data/estudio_hora.json
"""
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from scripts.range_study import ASSETS, FIRST, FRESH, SPLIT, load
from src.predictor import WARMUP, _gaps
from src.return_engine import ReturnEngine

INTERVALS = ("1h", "15m")
VARIANTS = {str(prior): {"season_prior": prior} for prior in (10, 30, 100)}
OUTPUT = Path(__file__).parents[1] / "data" / "estudio_hora.json"


def run(job):
    df, options, since = job
    returns = np.diff(np.log(df["Close"].to_numpy()), prepend=np.log(df["Close"].iloc[0]))
    volume, gaps = df["RelativeVol"].to_numpy(), _gaps(df.index)
    slots = (df.index.hour * 60 + df.index.minute).to_numpy()
    recent = np.asarray(df.index.tz_localize(None) >= pd.Timestamp(since))
    engine = ReturnEngine(max(np.var(returns[1:WARMUP + 1]), 1e-12), **options)
    rows = np.full((len(df), 4), np.nan)
    for i in range(WARMUP + 1, len(df)):
        f = engine.predict(gaps[i], slots[i])
        rows[i, 0] = f.logpdf(returns[i])
        if recent[i]:
            low, high = engine.central_range(f, 0.68)
            outside = max(low - returns[i], 0) + max(returns[i] - high, 0)
            rows[i, 1:] = high - low, outside == 0, high - low + 2 / 0.32 * outside
        engine.update(returns[i], volume[i], gaps[i], slots[i])
    typical = pd.Series(np.abs(returns)).rolling(250, min_periods=100).median().shift().to_numpy()
    out = pd.DataFrame(rows, columns=["score", "width", "inside", "interval_score"])
    return out.assign(date=df.index.tz_localize(None), r=returns, typical=typical, gap=gaps, recent=recent)[FIRST:]


def mean_change(diff, dates):
    diff = np.asarray(diff)
    groups = pd.Series(diff - diff.mean()).groupby(dates.dt.date.to_numpy()).sum()
    error = float(np.sqrt((groups**2).sum()) / len(diff))
    return {"change": float(diff.mean()), "low": float(diff.mean() - 1.96 * error), "high": float(diff.mean() + 1.96 * error),
            "p": float(2 * norm.sf(abs(diff.mean() / error))), "candles": len(diff)}


def big_move_auc(d):
    big = (d["r"].abs() > 2 * d["typical"]).to_numpy()
    ranks, n = rankdata(d["width"] / d["typical"]), big.sum()
    return float((ranks[big].sum() - n * (n + 1) / 2) / (n * (len(d) - n)))


def main():
    jobs = [(t, i) for i in INTERVALS for t in ASSETS + FRESH]
    with ThreadPoolExecutor(4) as pool:
        loaded = [parts[0] for parts in pool.map(lambda j: load(*j), jobs)]
    names = [None, *VARIANTS]
    with ProcessPoolExecutor(10) as pool:
        flat = list(pool.map(run, [(df, VARIANTS.get(n, {"season_prior": None}), SPLIT[i]) for n in names for (_, i), df in zip(jobs, loaded)]))
    panels = {}
    for k, name in enumerate(names):
        parts = flat[k * len(jobs):(k + 1) * len(jobs)]
        panels[name] = pd.concat([p.assign(ticker=t, interval=i) for (t, i), p in zip(jobs, parts)], ignore_index=True)
    base = panels[None]

    old = {n: {i: mean_change((panels[n]["score"] - base["score"])[m], base["date"][m])["change"]
               for i in INTERVALS for m in [~base["recent"] & (base["interval"] == i)]} for n in VARIANTS}
    best = max(old, key=lambda n: np.mean(list(old[n].values())))
    print("Explorar (nats/vela):", {n: {i: f"{v:+.4f}" for i, v in r.items()} for n, r in old.items()}, "->", best)

    new, verify, accepted = panels[best], {}, True
    for group, tickers in (("web", ASSETS), ("fresh", FRESH)):
        for part in ("all", *INTERVALS):
            m = base["recent"] & base["ticker"].isin(tickers) & (True if part == "all" else base["interval"] == part)
            b, n = base[m], new[m]
            unit = b.groupby(["ticker", "interval"])["interval_score"].transform("mean")
            r = {"score": mean_change(n["score"] - b["score"], b["date"]),
                 "range": mean_change((n["interval_score"] - b["interval_score"]) / unit, b["date"]),
                 "width": float((n["width"] / b["width"]).mean() - 1), "inside": [float(b["inside"].mean()), float(n["inside"].mean())],
                 "big_auc": [big_move_auc(b), big_move_auc(n)], "big_auc_no_gap": [big_move_auc(b[~b["gap"]]), big_move_auc(n[~n["gap"]])]}
            verify[f"{group} {part}"] = r
            s, w = r["score"], r["range"]
            print(f"  {group:5} {part:4} nats {s['change']:+.4f} [{s['low']:+.4f}, {s['high']:+.4f}] p={s['p']:.4f}  rango {w['change']:+.2%} (p={w['p']:.4f}) "
                  f"ancho {r['width']:+.1%} aciertos {r['inside'][0]:.1%}->{r['inside'][1]:.1%}  AUC grandes {r['big_auc'][0]:.3f}->{r['big_auc'][1]:.3f} "
                  f"(sin huecos {r['big_auc_no_gap'][0]:.3f}->{r['big_auc_no_gap'][1]:.3f}) n={s['candles']}")
            if part == "all":
                accepted &= s["change"] > 0 and s["p"] < 0.05
            else:
                accepted &= not (s["change"] < 0 and s["p"] < 0.05) and not (w["change"] > 0 and w["p"] < 0.05)
    report = {"split": SPLIT, "explore": old, "chosen": best, "verify": verify, "adopted": bool(accepted)}
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ADOPTAR" if accepted else "NO ADOPTAR")


if __name__ == "__main__":
    main()
