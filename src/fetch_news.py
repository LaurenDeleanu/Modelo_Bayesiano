import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

def fetch_news_by_daterange(topic, start_date, end_date):
    """
    Obtiene noticias usando yfinance. 
    Nota: El atributo .news de yfinance devuelve las noticias *más recientes*, no necesariamente 
    históricas por rango de fechas de manera estricta. Obtendremos las últimas y filtraremos 
    si es posible, o simplemente devolveremos las más recientes, ya que suele ser 
    suficiente para predicciones en 'vivo'.
    
    El tema (topic) en este contexto se espera que sea un Ticker (ej. "KO stock" -> extraemos "KO")
    """
    try:
        # Extraer ticker del tema si es posible (ej. "KO stock" -> "KO")
        ticker_symbol = topic.split()[0].upper()
        ticker = yf.Ticker(ticker_symbol)
        
        news_list = ticker.news
        
        if not news_list:
            print(f"No se encontraron noticias para {ticker_symbol} a través de yfinance.")
            return pd.DataFrame()
            
        # Parsear el formato de noticias de yfinance
        # [{'uuid': '...', 'title': '...', 'publisher': '...', 'link': '...', 'providerPublishTime': ...}]
        
        processed_news = []
        for item in news_list:
            # Timestamp a fecha
            pub_time = item.get('providerPublishTime', 0)
            date = datetime.fromtimestamp(pub_time)
            
            # Filtrar por rango de fechas si es realmente necesario, pero usualmente lo más reciente es lo que queremos
            if date >= start_date and date <= end_date + timedelta(days=1):
                processed_news.append({
                    'datetime': date,
                    'title': item.get('title', ''),
                    'source': item.get('publisher', 'Yahoo'),
                    'link': item.get('link', '')
                })
                
        df = pd.DataFrame(processed_news)
        
        # Agregar 'clean_title' por compatibilidad si se necesita en otro lugar
        if not df.empty:
             # Limpieza básica
            df['clean_title'] = df['title'].astype(str)
            
        print(f"Se obtuvieron {len(df)} noticias para {ticker_symbol} usando yfinance.")
        return df

    except Exception as e:
        print(f"Error al obtener noticias de yfinance para {topic}: {e}")
        return pd.DataFrame()

def fetch_historical_news(topic, days_back=30):
    """
    Wrapper para compatibilidad. yfinance solo ofrece noticias recientes limitadas.
    """
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_back)
    return fetch_news_by_daterange(topic, start_date, end_date)

if __name__ == "__main__":
    # Test
    df = fetch_news_by_daterange("KO stock", datetime.now() - timedelta(days=5), datetime.now())
    print(df.head())
