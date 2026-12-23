"""
¿Anticipan los patrones de velas lo que ocurre en las velas siguientes? Crea la base de datos de patrones, elige los
comunes y fiables y prueba a añadirlos al motor como sesgo durante varias velas. No modifica el predictor.

Reglas, fijadas antes de ver resultados:
  - 24 patrones clásicos (src/patterns.py) en 18 activos y velas de 1 día, 1 hora y 15 minutos.
  - Se mira la dirección y el tamaño del movimiento en las 1, 3, 5 y 10 velas posteriores, en desviaciones típicas
    previstas por el motor, descontando lo que ya dicen el último movimiento y la amplitud de la última vela.
  - Común: al menos 200 apariciones con los datos antiguos en esa temporalidad y en 12 activos o más.
  - Fiable: significativo con los datos antiguos tras corregir por la cantidad de pruebas (Benjamini-Hochberg, 10 %).
    Confirmado: además se repite, con el mismo signo y p < 0,05, con los datos recientes.
  - Los errores se agrupan por mes (1 día), semana (1 hora) o día (15 minutos), que cubren las velas solapadas.
  - Prueba en el motor, siempre con datos recientes y frente al motor actual:
      "manual":   todos los patrones comunes, con el sentido que les da el análisis técnico, durante 5 velas.
      "fiables":  solo los elegidos con datos antiguos, con el sentido y la duración que mejor les fue.
      "tamaño":   los elegidos por anticipar movimientos mayores o menores, que ensanchan o estrechan el rango.
    El motor aprende sobre la marcha cuánto caso hacerles. Como control, los mismos avisos desplazados al azar.
  - Se adopta una variante si mejora la probabilidad que el modelo daba a lo ocurrido (p < 0,05), supera a todos sus
    controles y no empeora de forma significativa ninguna temporalidad.

Cambios tras la primera pasada, que dio un falso positivo: cuatro patrones de mecha larga parecían anticipar la dirección
en diario, pero el efecto venía de EUR/USD (1,04 desviaciones típicas, frente a 0,1 en acciones) y ocurría entero entre
el cierre y la apertura siguiente. Los cierres diarios de esa serie en Yahoo no son fiables. Por eso se excluye, y a un
efecto de dirección se le exige además, para ser aprovechable, repetirse contando desde la apertura siguiente. La prueba
del motor se da también solo con los 9 activos de la web, y una variante tiene que mejorar también en ellos.

Uso: python -m scripts.pattern_study   ->  data/patrones.db y data/estudio_patrones.json
"""
import json
import sqlite3
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from scripts.range_study import ASSETS, FIRST, FRESH, SPLIT, load
from src.patterns import PATTERNS, detect
from src.predictor import WARMUP, _gaps, _slots
from src.return_engine import MEANS, ReturnEngine

HORIZONS = (1, 3, 5, 10)
MANUAL_HORIZON = 5
MIN_CASES, MIN_ASSETS, FDR = 200, 12, 0.10
CONTROLS = 5
BAD_DATA = {("EURUSD=X", "1d")}
CLUSTER = {"1d": "M", "1h": "W", "15m": "D"}
DATA = Path(__file__).parents[1] / "data"


class PatternEngine(ReturnEngine):
    """El motor actual con un sesgo de dirección (`signal`) y un aviso de tamaño (`tag`) conocidos antes de la vela."""

    def __init__(self, initial_variance):
        super().__init__(initial_variance, means=(*MEANS, "pattern"))
        self.signal, self.tag, self.tagged = 0.0, 0, {}
        self.usual = [0.8 * 20, 20]  # movimiento medio de todas las velas, en desviaciones típicas

    def _tag_factor(self):
        total, count = self.tagged.get(self.tag, (0.0, 0)) if self.tag else (0.0, 0)
        return ((self.season_prior + total) / (self.season_prior + count)) ** 2

    def _design(self, gap, slot):
        scale2, x = super()._design(gap, slot)
        return scale2 * self._tag_factor(), np.where(self.kind == "pattern", self.signal, x)

    def update(self, r, relative_volume=1.0, gap=False, slot=None):
        move = abs(r) / np.sqrt(float(self.weights @ (self.var * self._design(gap, slot)[0])) / self._tag_factor())
        if self.tag:
            total, count = self.tagged.get(self.tag, (0.0, 0))
            self.tagged[self.tag] = (total + move / (self.usual[0] / self.usual[1]), count + 1)
        self.usual = [self.usual[0] + move, self.usual[1] + 1]
        super().update(r, relative_volume, gap, slot)


def run(job):
    df, signal, tag = job
    returns = np.diff(np.log(df["Close"].to_numpy()), prepend=np.log(df["Close"].iloc[0]))
    volume, gaps, slots = df["RelativeVol"].to_numpy(), _gaps(df.index), _slots(df.index)
    variance = max(np.var(returns[1:WARMUP + 1]), 1e-12)
    engine = ReturnEngine(variance) if signal is None and tag is None else PatternEngine(variance)
    rows = np.full((len(df), 3), np.nan)
    for i in range(WARMUP + 1, len(df)):
        if signal is not None:
            engine.signal = float(signal[i])
        if tag is not None:
            engine.tag = int(tag[i])
        f = engine.predict(gaps[i], slots[i])
        rows[i] = f.logpdf(returns[i]), 1 - f.cdf(0), f.std
        engine.update(returns[i], volume[i], gaps[i], slots[i])
    return pd.DataFrame(rows, columns=["score", "prob_up", "std"]).assign(r=returns, date=df.index.tz_localize(None))


def build_panel(ticker, interval, df, steps, found):
    z = steps["r"] / steps["std"]
    out = pd.DataFrame({"ticker": ticker, "interval": interval, "date": steps["date"], "z": z,
                        "range": np.log(df["High"] / df["Low"]).to_numpy() / steps["std"]})
    night = (np.log(df["Open"] / df["Close"].shift()).to_numpy() / steps["std"]).shift(-1)
    for h in HORIZONS:
        out[f"open_{h}"] = (z.rolling(h).sum().shift(-h) - night) / np.sqrt(h)
        out[f"direction_{h}"] = z.rolling(h).sum().shift(-h) / np.sqrt(h)
        out[f"size_{h}"] = z.abs().rolling(h).mean().shift(-h)
    split = pd.Timestamp(SPLIT[interval])
    out["recent"] = out["date"] >= split
    # Los datos antiguos no deben asomarse a los recientes a través de las velas posteriores
    out["usable"] = out["recent"] | (out["date"].shift(-max(HORIZONS)) < split)
    return pd.concat([out, found.reset_index(drop=True)], axis=1)[FIRST:]


def effects(panel, interval, patterns):
    """Efecto de cada patrón a cada horizonte frente a las demás velas parecidas del mismo activo."""
    data = panel.dropna(subset=[f"direction_{max(HORIZONS)}", "z", "range"])
    z = data["z"].clip(-5, 5)
    controls = np.column_stack([pd.get_dummies(data["ticker"]).to_numpy(float), z, z.abs(), z**2, data["range"].clip(0, 10)])
    basis = np.linalg.qr(controls)[0]
    clean = lambda v: v - basis @ (basis.T @ v)
    codes = pd.factorize(data["date"].dt.to_period(CLUSTER[interval]))[0]
    targets = {(kind, h): clean(data[f"{kind}_{h}"].to_numpy()) for kind in ("direction", "size", "open") for h in HORIZONS}
    rows = []
    for name in patterns:
        flag = data[name].to_numpy()
        if flag.sum() < 10:
            continue
        dx = clean(flag.astype(float))
        opening = {}
        for (kind, h), dy in reversed(targets.items()):  # "open" primero: completa la fila de "direction"
            beta = float(dx @ dy / (dx @ dx))
            groups = np.bincount(codes, dx * (dy - beta * dx))
            error = float(np.sqrt((groups**2).sum() * len(groups) / (len(groups) - 1)) / (dx @ dx))
            if kind == "open":
                opening[h] = {"open_effect": beta, "open_p": float(2 * norm.sf(abs(beta / error)))}
                continue
            rows.append({**(opening[h] if kind == "direction" else {}), "interval": interval, "pattern": name, "kind": kind, "horizon": h, "effect": beta, "error": error,
                         "p": float(2 * norm.sf(abs(beta / error))), "cases": int(flag.sum())})
    return pd.DataFrame(rows)


def survive_fdr(p):
    """Benjamini-Hochberg: qué pruebas siguen siendo significativas teniendo en cuenta cuántas se han hecho."""
    order = np.argsort(p)
    passed = np.asarray(p)[order] <= FDR * np.arange(1, len(p) + 1) / len(p)
    keep = np.zeros(len(p), dtype=bool)
    if passed.any():
        keep[order[:np.flatnonzero(passed)[-1] + 1]] = True
    return keep


def alerts(found, chosen):
    """Suma, para cada vela, el sentido de los patrones completados en las velas anteriores que siguen vigentes."""
    out = np.zeros(len(found))
    for name, (sign, horizon) in chosen.items():
        flag = found[name].to_numpy(float)
        for h in range(1, horizon + 1):
            out[h:] += sign * flag[:-h]
    return np.clip(out, -2, 2)


def tags(found, chosen):
    """Para cada vela, el número del patrón de tamaño más reciente que sigue vigente (0: ninguno)."""
    out = np.zeros(len(found), dtype=int)
    for h in range(max((horizon for _, horizon in chosen.values()), default=0), 0, -1):
        for number, (name, (_, horizon)) in enumerate(chosen.items(), 1):
            if h <= horizon:
                out[np.flatnonzero(found[name].to_numpy()[:-h]) + h] = number
    return out


def compare(base, other):
    """Ganancia por vela frente al motor actual (nats), y dirección, con datos recientes."""
    diff = (other["score"] - base["score"]).to_numpy()
    groups = pd.Series(diff - diff.mean()).groupby((base["interval"] + base["date"].dt.date.astype(str)).to_numpy()).sum()
    error = float(np.sqrt((groups**2).sum()) / len(diff))
    moved = other["r"] != 0
    up, prob = (other["r"][moved] > 0).to_numpy(), other["prob_up"][moved].to_numpy()
    auc = (rankdata(prob)[up].sum() - up.sum() * (up.sum() + 1) / 2) / (up.sum() * (~up).sum())
    return {"gain": float(diff.mean()), "low": float(diff.mean() - 1.96 * error), "high": float(diff.mean() + 1.96 * error),
            "p": float(2 * norm.sf(abs(diff.mean()) / error)) if error else 1.0, "auc": float(auc),
            "accuracy": float(((prob > 0.5) == up).mean()), "candles": len(diff)}


def save_database(panel, stats):
    names = pd.DataFrame([(k, label, direction) for k, (label, direction) in PATTERNS.items()], columns=["pattern", "name", "direction"])
    columns = [f"{kind}_{h}" for kind in ("direction", "size") for h in HORIZONS]
    cases = pd.concat([panel.loc[panel[p], ["ticker", "interval", "date", "recent", *columns]].assign(pattern=p) for p in PATTERNS])
    cases["date"] = cases["date"].astype(str)
    with closing(sqlite3.connect(DATA / "patrones.db")) as db, db:
        names.to_sql("patterns", db, if_exists="replace", index=False)
        cases.round(4).to_sql("cases", db, if_exists="replace", index=False)
        stats.to_sql("effects", db, if_exists="replace", index=False)
        db.execute("CREATE INDEX cases_by_pattern ON cases (pattern, interval, ticker)")
    return len(cases)


def main():
    jobs = [(t, i) for i in SPLIT for t in ASSETS + FRESH if (t, i) not in BAD_DATA]
    with ThreadPoolExecutor(4) as pool:
        loaded = list(pool.map(lambda j: load(*j), jobs))
    pieces = [(t, i, df, detect(df)) for (t, i), parts in zip(jobs, loaded) for df in parts]
    rng = np.random.default_rng(24)

    with ProcessPoolExecutor(14) as pool:
        base = list(pool.map(run, [(df, None, None) for _, _, df, _ in pieces]))
        panel = pd.concat([build_panel(t, i, df, s, found) for (t, i, df, found), s in zip(pieces, base)], ignore_index=True)

        stats, chosen = [], {}
        for interval in SPLIT:
            part = panel[(panel["interval"] == interval)]
            old, new = part[~part["recent"] & part["usable"]], part[part["recent"]]
            common = [p for p in PATTERNS if old[p].sum() >= MIN_CASES and old["ticker"][old[p]].nunique() >= MIN_ASSETS]
            explore, verify = effects(old, interval, common), effects(new, interval, common)
            explore["reliable"] = survive_fdr(explore["p"].to_numpy())
            both = explore.merge(verify, on=["interval", "pattern", "kind", "horizon"], suffixes=("", "_recent"), how="left")
            both["confirmed"] = both["reliable"] & (both["effect"] * both["effect_recent"] > 0) & (both["p_recent"] < 0.05)
            # En el tamaño la apertura no cuenta: no hay que comprar ni vender nada para aprovecharlo
            both["usable"] = both["confirmed"] & ((both["kind"] == "size") | ((both["effect"] * both["open_effect_recent"] > 0) & (both["open_p_recent"] < 0.05)))
            stats.append(both)
            best = both[both["reliable"]].sort_values("p").drop_duplicates(["pattern", "kind"])
            chosen[interval] = {
                "manual": {p: (PATTERNS[p][1], MANUAL_HORIZON) for p in common if PATTERNS[p][1]},
                **{label: {r.pattern: (int(np.sign(r.effect)), int(r.horizon)) for r in best[best["kind"] == kind].itertuples()}
                   for label, kind in (("fiables", "direction"), ("tamaño", "size"))}}
        stats = pd.concat(stats, ignore_index=True)
        cases = save_database(panel, stats)

        def variant_jobs(label, shifted):
            out = []
            for _, interval, df, found in pieces:
                picked = chosen[interval][label]
                if not picked:
                    out.append((df, None, None))
                    continue
                alert = tags(found, picked) if label == "tamaño" else alerts(found, picked)
                if shifted:
                    alert = np.roll(alert, int(rng.integers(len(alert) // 5, 4 * len(alert) // 5)))
                out.append((df, None, alert) if label == "tamaño" else (df, alert, None))
            return out

        labels = [name for name in ("manual", "fiables", "tamaño") if any(chosen[i][name] for i in SPLIT)]
        plan = [(name, k) for name in labels for k in range(CONTROLS + 1)]
        flat = list(pool.map(run, [job for name, k in plan for job in variant_jobs(name, k > 0)], chunksize=4))

    def recent(runs):
        return pd.concat([s.assign(interval=i, ticker=t)[FIRST:][lambda d: d["date"] >= SPLIT[i]] for (t, i, _, _), s in zip(pieces, runs)], ignore_index=True)

    base = recent(base)
    current = compare(base, base)
    results = {name: {"controls": []} for name in labels}
    for n, (name, k) in enumerate(plan):
        other = recent(flat[n * len(pieces):(n + 1) * len(pieces)])
        if k:
            results[name]["controls"].append(compare(base, other)["gain"])
        else:
            results[name]["all"] = compare(base, other)
            results[name]["intervals"] = {i: compare(base[base["interval"] == i], other[base["interval"] == i]) for i in SPLIT}
            results[name]["web"] = compare(base[base["ticker"].isin(ASSETS)], other[base["ticker"].isin(ASSETS)])
    for r in results.values():
        r["adopted"] = bool(r["all"]["gain"] > max(r["controls"] + [0]) and r["all"]["p"] < 0.05
                            and r["web"]["gain"] > 0 and r["web"]["p"] < 0.05
                            and not any(v["gain"] < 0 and v["p"] < 0.05 for v in r["intervals"].values()))

    report = {"split": SPLIT, "cases": cases, "chosen": chosen, "effects": stats.to_dict("records"),
              "current": current, "engine": results}
    (DATA / "estudio_patrones.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{cases} apariciones en {len(panel)} velas")
    for kind in ("direction", "size"):
        for interval in SPLIT:
            s = stats[(stats["kind"] == kind) & (stats["interval"] == interval)]
            print(f"\n== {kind} {interval}: {s['pattern'].nunique()} comunes, {len(s)} pruebas, p<0,05: {(s['p'] < 0.05).sum()}, fiables: {s['reliable'].sum()}, "
                  f"confirmadas: {s['confirmed'].sum()}. Correlación antiguo-reciente: {s['effect'].corr(s['effect_recent']):+.2f}")
            for r in s[s["reliable"]].sort_values("p").head(14).itertuples():
                print(f"  {PATTERNS[r.pattern][0]:32} {r.horizon:2} velas  antiguo {r.effect:+.3f} (p={r.p:.4f}, n={r.cases})  reciente {r.effect_recent:+.3f} "
                      f"(p={r.p_recent:.3f}, n={r.cases_recent}) {'CONFIRMADO' if r.confirmed else ''}"
                      + (f"  desde la apertura {r.open_effect_recent:+.3f} (p={r.open_p_recent:.3f})" if kind == "direction" else ""))
    print(f"\nMotor actual: AUC {current['auc']:.4f}, acierto {current['accuracy']:.2%}")
    for name, r in results.items():
        for part, v in (("todas", r["all"]), *r["intervals"].items(), ("web", r["web"])):
            print(f"  {name:8} {part:5} nats {v['gain']:+.5f} [{v['low']:+.5f}, {v['high']:+.5f}] p={v['p']:.4f} AUC {v['auc']:.4f} acierto {v['accuracy']:.2%} n={v['candles']}")
        print("    controles:", " ".join(f"{g:+.5f}" for g in r["controls"]), "->", "ADOPTAR" if r["adopted"] else "NO ADOPTAR")


if __name__ == "__main__":
    main()
