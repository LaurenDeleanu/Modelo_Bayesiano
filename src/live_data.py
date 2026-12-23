from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

from src.fetch_news import COLUMNS as NEWS_COLUMNS
from src.fetch_news import fetch_news_by_daterange

OHLCV = ["Open", "High", "Low", "Close", "Volume"]
INTERVAL_LENGTH = {"1h": timedelta(hours=1), "15m": timedelta(minutes=15)}


class LiveDataProvider:
    def __init__(self, ticker):
        self.ticker = ticker

    def get_market_data(self, lookback_days=60, interval="1d"):
        """
        Velas OHLCV recientes más 'RelativeVol' (volumen / media de 20 velas).
        df.attrs["last_open"] indica si la última vela sigue en curso.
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

        df = df[OHLCV].dropna(subset=["Open", "High", "Low", "Close"]).copy()
        df["Vol_MA20"] = df["Volume"].rolling(window=20).mean()
        df["RelativeVol"] = (df["Volume"] / df["Vol_MA20"]).fillna(1.0)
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
