import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from src.fetch_news import fetch_news_by_daterange # Corrected import

class LiveDataProvider:
    def __init__(self, ticker):
        self.ticker = ticker
        
    def get_market_data(self, lookback_days=60, interval="1d"):
        """
        Obtiene datos OHLCV recientes para "calentar" el Motor Bayesiano.
        Devuelve un DataFrame con 'Close', 'Volume', 'RelativeVol'.
        """
        print(f"Obteniendo datos de mercado en vivo para {self.ticker} ({interval})...")
        end_date = datetime.now()
        start_date = end_date - timedelta(days=lookback_days)
        
        # Usar auto_adjust=True suele ser mejor para datos recientes
        df = yf.download(self.ticker, start=start_date, end=end_date, interval=interval, progress=False, auto_adjust=True)
        
        if df.empty:
            raise ValueError(f"No se encontraron datos para {self.ticker}")
            
        # Estandarizar columnas
        if isinstance(df.columns, pd.MultiIndex):
            # Si es multi-índice (Precio, Ticker), eliminar el nivel del ticker
            try:
                df.columns = df.columns.droplevel(1)
            except:
                pass
            
        # Asegurar que tenemos las columnas necesarias para mplfinance (Open, High, Low, Close, Volume)
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        
        # Verificar columnas faltantes
        for col in required_cols:
            if col not in df.columns:
                # Fallback o error
                if col == 'Adj Close' and 'Close' in df.columns: continue
                print(f"Advertencia: Falta la columna {col} en los datos")
        
        # Mantener todas las columnas relevantes
        df = df[required_cols].copy()
        
        # Calcular Volumen Relativo
        df['Vol_MA20'] = df['Volume'].rolling(window=20).mean()
        df['RelativeVol'] = df['Volume'] / df['Vol_MA20']
        df['RelativeVol'] = df['RelativeVol'].fillna(1.0)
        
        return df

    def get_latest_news(self):
        """
        Obtiene noticias de las últimas 24-48 horas.
        """
        print(f"Obteniendo últimas noticias para {self.ticker}...")
        end_date = datetime.now()
        start_date = end_date - timedelta(days=2) 
        
        topic = f"{self.ticker} stock"
        
        try:
            # Usar la nueva función de obtención por rango de fechas
            news_df = fetch_news_by_daterange(topic, start_date, end_date)
            # Asegurar que 'clean_title' existe para el modelo
            if not news_df.empty:
                # Realizar una limpieza básica aquí para evitar importaciones circulares o complejidad excesiva.
                import re
                def simple_clean(text):
                    text = str(text).lower()
                    text = re.sub(r'[^a-z0-9\s]', '', text)
                    return text
                
                news_df['clean_title'] = news_df['title'].apply(simple_clean)
                
            return news_df
        except Exception as e:
            print(f"Error al obtener noticias: {e}")
            return pd.DataFrame(columns=['title', 'datetime'])
