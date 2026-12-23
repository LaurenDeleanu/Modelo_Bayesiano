import time
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import pandas as pd
import yfinance as yf

from src.fetch_news import COLUMNS as NEWS_COLUMNS
from src.fetch_news import fetch_news_by_daterange

OHLCV = ["Open", "High", "Low", "Close", "Volume"]
INTERVAL_LENGTH = {"1h": timedelta(hours=1), "15m": timedelta(minutes=15)}


@lru_cache(maxsize=1)
def _vix(_period):
    vix = yf.Ticker("^VIX").history(period="max")["Close"].dropna()
    if vix.empty:
        raise ValueError("Yahoo no devuelve el VIX")
    vix.index = vix.index.tz_localize(None).normalize()
    return vix


def add_vix(df):
    """Añade el cierre del VIX de cada día. Si Yahoo falla, el rango se calcula sin él."""
    try:
        vix = _vix(int(time.time() // 900))  # se vuelve a pedir cada cuarto de hora
    except Exception as e:
        print(f"Error al obtener el VIX: {e!r}")
        return
    days = df.index.tz_localize(None).normalize()
    df["VIX"] = vix.reindex(vix.index.union(days)).ffill().reindex(days).to_numpy()


def fill_daily(daily, hourly, futures):
    """
    Yahoo tarda horas en publicar la vela diaria que acaba de cerrar: la deja vacía, la omite o, en los futuros, le pone
    los datos de la sesión siguiente. Se reconstruye con las velas de 1 hora.
    """
    # La sesión de los futuros empieza a las 18:00 del día anterior.
    days = (hourly.index + pd.Timedelta(hours=6 if futures else 0)).tz_localize(None).normalize().tz_localize(daily.index.tz)
    sessions = hourly.groupby(days).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    sessions = sessions.iloc[1:].astype(float)  # la primera puede venir cortada
    known = daily.dropna(subset=["Open", "High", "Low", "Close"])
    replaced = sessions if futures else sessions[~sessions.index.isin(known.index)]
    volume = daily["Volume"].reindex(replaced.index)
    if not futures:  # en las velas vacías, el volumen sí suele venir
        replaced = replaced.assign(Volume=volume.where(volume > 0, replaced["Volume"]))
    return pd.concat([known[~known.index.isin(replaced.index)], replaced]).sort_index()


class LiveDataProvider:
    def __init__(self, ticker):
        self.ticker = ticker

    def get_market_data(self, lookback_days=60, interval="1d"):
        """
        Velas OHLCV recientes más 'RelativeVol' (volumen / media de 20 velas).
        df.attrs["last_open"] indica si la última vela sigue en curso y df.attrs["complete"], si
        se ha podido comprobar que no falta ninguna de las últimas.
        """
        end = datetime.now(timezone.utc)
        # Ticker.history en lugar de yf.download: este último comparte estado global
        # y mezcla resultados cuando el servidor atiende peticiones simultáneas.
        source = yf.Ticker(self.ticker)
        df = source.history(
            start=end - timedelta(days=lookback_days),
            end=end + timedelta(days=1),
            interval=interval,
            auto_adjust=True,
        )
        if df.empty:
            raise ValueError(f"No se encontraron datos para {self.ticker}")

        df, complete = df[OHLCV], True
        if interval == "1d":
            try:
                hourly = source.history(period="5d", interval="1h", auto_adjust=True)[OHLCV].dropna()
                complete = not hourly.empty
                df = fill_daily(df, hourly, self.ticker.endswith("=F")) if complete else df
            except Exception as e:
                complete = False
                print(f"Error al completar las velas diarias de {self.ticker}: {e!r}")
        df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
        df["Vol_MA20"] = df["Volume"].rolling(window=20).mean()
        df["RelativeVol"] = (df["Volume"] / df["Vol_MA20"]).fillna(1.0)
        if interval == "1d":
            add_vix(df)
        df.attrs["complete"] = complete
        df.attrs["last_open"] = self._last_candle_open(df.index[-1], interval, source, end)
        return df

    @staticmethod
    def _last_candle_open(start, interval, source, now):
        if interval in INTERVAL_LENGTH:
            return bool(start + INTERVAL_LENGTH[interval] > now)
        if start.date() < pd.Timestamp(now).tz_convert(start.tz).date():
            return False
        try:
            session_end = source.history_metadata["currentTradingPeriod"]["regular"]["end"]
            return bool(now < pd.to_datetime(session_end, unit="s", utc=True)
                        if isinstance(session_end, (int, float)) else now < session_end)
        except (KeyError, TypeError):
            return True

    def get_latest_news(self, days=2):
        """Noticias de las últimas 48 horas. Si Yahoo falla, devuelve una tabla vacía."""
        end = datetime.now(timezone.utc)
        try:
            return fetch_news_by_daterange(f"{self.ticker} stock", end - timedelta(days=days), end)
        except Exception as e:
            print(f"Error al obtener noticias: {e}")
            return pd.DataFrame(columns=NEWS_COLUMNS)
