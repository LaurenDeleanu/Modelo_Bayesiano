"""
¿Qué cabe esperar del robot de cTrader (ctrader/PredictorBayesiano.cs)? Simulación con costes.

En cada vela de 1 hora el robot se coloca en la dirección más probable, con el stop y el objetivo en los bordes del rango
del 77,5 %, y sale cuando la vela cierra. Si la siguiente apunta al mismo lado, mantiene la posición y solo mueve los bordes.

  - Las predicciones son las del motor de la web, cada una hecha solo con velas anteriores.
  - Si una vela toca el stop y el objetivo no se sabe cuál fue antes. Se calculan los dos casos y se da la media; `spread`
    es la mitad de la diferencia. `hold` es el resultado sin stop ni objetivo, que no tiene esa duda.
  - Los costes (diferencial más comisión, ida y vuelta) son supuestos habituales, no los de un bróker concreto. El robot
    mide los reales.
  - El umbral de probabilidad del robot, 52 %, se fijó antes de ver los resultados. Los demás son orientativos.

Uso: python -m scripts.trading_study   ->  data/estudio_robot.json
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.range_study import load
from src.predictor import walk_forward

# Símbolo de cTrader: activo con el que se simula y coste de ida y vuelta, en puntos básicos (0,01 %)
MARKETS = {"XAUUSD": ("GC=F", 1.0), "XAGUSD": ("SI=F", 6.0), "XTIUSD": ("CL=F", 4.0), "US500": ("ES=F", 1.0), "BTCUSD": ("BTC-USD", 5.0)}
THRESHOLDS = (0.5, 0.52, 0.54)
RISK = 0.1  # % de la cuenta que se pierde si salta el stop, el valor de fábrica del robot
OUTPUT = Path(__file__).parents[1] / "data" / "estudio_robot.json"


def simulate(steps, prices, threshold, cost, exits="stop"):
    """Resultado de cada vela en puntos básicos: antes de costes, coste y si hubo posición.
    `exits`: qué se toca antes en una vela que toca ambos bordes ("stop" o "target"), o "none" para salir solo al cierre."""
    side, entry, rows = 0, 0.0, []
    for s, (o, h, l, c) in zip(steps.itertuples(), prices):
        wanted = (1 if s.prob_up > 0.5 else -1) if max(s.prob_up, 1 - s.prob_up) >= threshold else 0
        # Lo ganado o perdido en el hueco entre velas mientras se mantiene la posición
        gross = side * np.log(o / s.prev) if side == wanted else 0.0
        paid = cost / 2 * (abs(side) + abs(wanted)) if side != wanted else 0.0
        side = wanted
        if side:
            stop, target = (s.low, s.high) if side > 0 else (s.high, s.low)
            if side * (o - stop) <= 0 or side * (target - o) <= 0:  # la vela abre fuera del rango: el robot no entra
                paid += cost / 2
                side = 0
            else:
                hit_stop, hit_target = (l <= stop, h >= target) if side > 0 else (h >= stop, l <= target)
                if exits == "none":
                    hit_stop = hit_target = False
                elif exits == "target" and hit_target:
                    hit_stop = False
                out = stop if hit_stop else target if hit_target else c
                gross += side * np.log(out / o)
                if hit_stop or hit_target:
                    paid += cost / 2
                    side = 0
        rows.append((gross * 1e4, paid, wanted != 0))
    return np.array(rows, dtype=float)


def run(job):
    symbol, (ticker, cost) = job
    df, = load(ticker, "1h")
    steps = walk_forward(df)[500:]
    prices = df.loc[steps.index, ["Open", "High", "Low", "Close"]].to_numpy(float)
    days = steps.index.tz_localize(None).normalize()
    tables = {}
    for t in THRESHOLDS:
        worst, best, hold = (simulate(steps, prices, t, cost, exits) for exits in ("stop", "target", "none"))
        tables[t] = pd.DataFrame((worst + best) / 2, columns=["gross", "cost", "active"], index=days)
        tables[t]["spread"], tables[t]["hold"] = (best[:, 0] - worst[:, 0]) / 2, hold[:, 0]
        # Resultado en % de la cuenta, si cada stop cuesta RISK
        tables[t]["account"] = (tables[t]["gross"] - tables[t]["cost"]) / (np.log(steps["high"] / steps["low"]).to_numpy() / 2 * 1e4) * RISK
    return symbol, tables


def summary(rows):
    active, net = rows["active"].sum(), rows["gross"] - rows["cost"]
    daily = net.groupby(rows.index).sum()
    weeks = [daily.iloc[i:i + 5].sum() for i in range(0, len(daily) - 4, 5)]
    account = rows["account"].groupby(rows.index).sum().rolling(5).sum().dropna()
    return {"candles": int(active), "gross": float(rows["gross"].sum() / active), "cost": float(rows["cost"].sum() / active), "net": float(net.sum() / active),
            "spread": float(rows["spread"].sum() / active), "hold": float(rows["hold"].sum() / active),
            "error": float(1.96 * daily.std() * np.sqrt(len(daily)) / active), "winning_weeks": float(np.mean(np.array(weeks) > 0)),
            "candles_day": float(active / len(daily)), "account_week": [float(q) for q in np.quantile(account, (0.05, 0.5, 0.95))]}


def main():
    with ProcessPoolExecutor(len(MARKETS)) as pool:
        results = dict(pool.map(run, MARKETS.items()))
    report = {str(t): {**{s: summary(r[t]) for s, r in results.items()}, "todos": summary(pd.concat([r[t] for r in results.values()]).sort_index())} for t in THRESHOLDS}
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for t, table in report.items():
        print(f"\nProbabilidad mínima {t}: puntos básicos por vela con posición")
        for s, m in table.items():
            print(f"  {s:8} antes de costes {m['gross']:+.2f} (±{m['spread']:.2f} por la duda del orden; sin bordes {m['hold']:+.2f})  coste {m['cost']:.2f}  neto {m['net']:+.2f} ± {m['error']:.2f}  semanas con ganancia {m['winning_weeks']:.0%}  velas {m['candles']} ({m['candles_day']:.0f}/día)  cuenta en 5 días {m['account_week'][1]:+.2f} % ({m['account_week'][0]:+.2f} a {m['account_week'][2]:+.2f})")


if __name__ == "__main__":
    main()
