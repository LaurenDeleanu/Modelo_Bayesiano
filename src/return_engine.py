"""
Motor bayesiano sobre rendimientos logarítmicos.

Mantiene un banco de modelos sencillos. Cada uno supone r_t = b·x_t + ruido, donde la varianza
del ruido es desconocida y cambia con el tiempo, y se actualiza con fórmulas conjugadas exactas
(normal-gamma inversa con olvido exponencial). Se diferencian en:
  - la memoria de la volatilidad (`discount`),
  - lo que explica la media: nada, una deriva constante o el rendimiento anterior,
  - cuánto anticipa el volumen de una vela la volatilidad de la siguiente.
En intradía aprende además a qué horas se mueve más el activo (scripts/hour_study.py).
Cada modelo pesa según lo bien que haya predicho las velas pasadas, así que nada se fija a mano
por activo. La predicción es una mezcla de distribuciones t de Student.

Los rangos centrales se corrigen además con los aciertos recientes (`central_range`): los movimientos reales se apiñan
más cerca de cero que la mezcla y sin corregir el del 68 % contenía cerca del 74 % de los cierres. El del 95 % ya acierta
lo debido y corregirlo lo empeora (scripts/range_study.py).
"""
from collections import deque
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, stdtr

DISCOUNTS = (0.90, 0.94, 0.97, 0.99)
MEANS = ("zero", "drift", "momentum")
VOLUME_EXPONENTS = (0.0, 0.25, 0.5)

PRIOR_COEF_VAR = 0.05**2   # a priori la media explica muy poco: ~5 % de una desviación típica
WEIGHT_MEMORY = 0.99       # olvido de los pesos, para poder cambiar de modelo con el tiempo
RANGE_MEMORY = 1000        # velas recientes con las que se corrigen los rangos centrales
RANGE_PRIOR = (np.arange(50) + 0.5) / 50  # equivale a 50 velas en las que el motor acierta justo lo debido
SEASON_PRIOR_COUNT = 10    # fuerza de la creencia inicial "la hora del día no importa"
GAP_PRIOR_COUNT = 5        # fuerza de la creencia inicial "un hueco no aporta volatilidad extra"


@dataclass(frozen=True)
class Forecast:
    """Distribución prevista del próximo rendimiento logarítmico."""
    weights: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    dofs: np.ndarray

    @property
    def mean(self):
        return float(self.weights @ self.means)

    @property
    def std(self):
        variances = self.scales**2 * self.dofs / (self.dofs - 2)
        return float(np.sqrt(self.weights @ (variances + self.means**2) - self.mean**2))

    def cdf(self, r):
        return float(self.weights @ stdtr(self.dofs, (r - self.means) / self.scales))

    def log_densities(self, r):
        z2 = ((r - self.means) / self.scales) ** 2
        n = self.dofs
        return (gammaln((n + 1) / 2) - gammaln(n / 2) - 0.5 * np.log(n * np.pi)
                - np.log(self.scales) - (n + 1) / 2 * np.log1p(z2 / n))

    def logpdf(self, r):
        logs = self.log_densities(r)
        top = logs.max()
        return float(top + np.log(self.weights @ np.exp(logs - top)))

    def quantile(self, p):
        mean, std = self.mean, self.std
        return brentq(lambda r: self.cdf(r) - p, mean - 40 * std, mean + 40 * std, xtol=std * 1e-5)


class ReturnEngine:
    def __init__(self, initial_variance, discounts=DISCOUNTS, means=MEANS, volume_exponents=VOLUME_EXPONENTS,
                 season_prior=SEASON_PRIOR_COUNT):
        bank = list(product(discounts, means, volume_exponents))
        self.discount = np.array([b[0] for b in bank])
        self.kind = np.array([b[1] for b in bank])
        self.exponent = np.array([b[2] for b in bank])
        size = len(bank)
        self.weights = np.full(size, 1 / size)
        self.coef = np.zeros(size)
        self.coef_var = np.full(size, PRIOR_COEF_VAR)
        self.dof = np.full(size, 10.0)
        self.var = np.full(size, float(initial_variance))
        self.gap_ratio = 1.0
        self.gap_count = GAP_PRIOR_COUNT
        self.needed = deque(maxlen=RANGE_MEMORY)  # rango central que habría bastado para contener cada cierre
        self.season_prior = season_prior
        self.moves = {}      # por hora del día: suma y número de movimientos, en desviaciones típicas
        self.all_moves = [0.8 * 20, 20]
        self.last_z = 0.0
        self.last_volume = 1.0

    def _season(self, gap, slot):
        """
        Cuánta varianza tiene de más o de menos esta hora del día. Con pocos datos se queda cerca de 1.
        Las velas que abren tras un cierre no cuentan: de ellas ya se ocupa `gap_ratio`.
        """
        if self.season_prior is None or gap or slot is None:  # None: motor sin hora, para los estudios
            return 1.0
        typical = self.all_moves[0] / self.all_moves[1]
        total, count = self.moves.get(slot, (0.0, 0))
        return ((self.season_prior + total / typical) / (self.season_prior + count)) ** 2

    def _design(self, gap, slot):
        """Escala conocida de antemano y regresor de cada modelo para la próxima vela."""
        scale2 = (np.clip(self.last_volume, 0.2, 5.0) ** self.exponent * (self.gap_ratio if gap else 1.0)
                  * self._season(gap, slot))
        x = np.where(self.kind == "drift", 1.0, np.where(self.kind == "momentum", self.last_z, 0.0))
        return scale2, x

    def predict(self, gap=False, slot=None):
        """
        Solo relevante en intradía: `gap` indica que la próxima vela abre tras un cierre de mercado y
        `slot`, su hora del día.
        """
        scale2, x = self._design(gap, slot)
        sd = np.sqrt(self.var * scale2)
        return Forecast(self.weights, self.coef * x * sd, sd * np.sqrt(1 + self.coef_var * x**2), self.dof)

    def central_range(self, forecast, target):
        """Límites del rango que, visto lo ocurrido en las velas recientes, contiene esa parte de los cierres."""
        level = np.quantile(np.r_[RANGE_PRIOR, self.needed], target)
        return forecast.quantile((1 - level) / 2), forecast.quantile((1 + level) / 2)

    def update(self, r, relative_volume=1.0, gap=False, slot=None):
        forecast = self.predict(gap, slot)
        self.needed.append(abs(2 * forecast.cdf(r) - 1))
        scale2, x = self._design(gap, slot)

        logs = WEIGHT_MEMORY * np.log(self.weights) + forecast.log_densities(r)
        weights = np.exp(logs - logs.max())
        self.weights = np.maximum(weights / weights.sum(), 1e-12)
        self.weights /= self.weights.sum()

        if gap:
            base = float(self.weights @ (self.var * scale2)) / self.gap_ratio
            self.gap_ratio = (self.gap_ratio * self.gap_count + r**2 / base) / (self.gap_count + 1)
            self.gap_count += 1
        elif self.season_prior is not None and slot is not None:
            move = abs(r) / np.sqrt(float(self.weights @ (self.var * scale2)) / self._season(gap, slot))
            total, count = self.moves.get(slot, (0.0, 0))
            self.moves[slot] = (total + move, count + 1)
            self.all_moves = [self.all_moves[0] + move, self.all_moves[1] + 1]

        q = 1 + self.coef_var * x**2
        error = r / np.sqrt(self.var * scale2) - self.coef * x   # en desviaciones típicas
        gain = self.coef_var * x / q
        self.coef = self.coef + gain * error
        self.coef_var = self.coef_var - gain**2 * q

        dof = self.discount * self.dof + 1
        self.var = self.var * (self.discount * self.dof + error**2 / q) / dof
        self.var = np.maximum(self.var, 1e-14)  # un precio inmóvil no puede dar varianza nula
        self.dof = np.maximum(dof, 3.0)

        self.last_z = float(np.clip(r / forecast.std, -4, 4))
        self.last_volume = float(relative_volume)
