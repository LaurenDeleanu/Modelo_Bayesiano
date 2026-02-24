import pandas as pd
import numpy as np
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import re

# Descargar el léxico de VADER si no está presente
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

class DataPreprocessor:
    def __init__(self):
        self.sia = SentimentIntensityAnalyzer()
    
    def clean_prices(self, price_df):
        """
        Limpia los datos de precios:
        1. Ordenar por fecha
        2. Calcular Rendimientos Logarítmicos: ln(Cierre_t / Cierre_{t-1})
        3. Eliminar NaNs
        """
        df = price_df.copy()
        
        # Asegurar índice de fecha si no lo tiene
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
            
        df.sort_index(inplace=True)
        
        # Rendimientos Logarítmicos
        # Usamos el precio de Cierre (Close). El cierre ajustado podría ser mejor para el largo plazo,
        # pero para el corto plazo "vela a vela", el Cierre es suficiente.
        df['LogReturn'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # Eliminar la primera fila que tendrá NaN
        df.dropna(inplace=True)
        
        print(f"Datos de precios limpiados. Quedan {len(df)} filas.")
        return df

    def prepare_news(self, news_df):
        """
        Preprocesa los datos de noticias:
        1. Limpiar el texto de los títulos
        2. Generar el puntaje compuesto de VADER
        3. Mapear el puntaje a una escala de 1-5
        """
        df = news_df.copy()
        
        # 1. Limpiar Texto
        df['clean_title'] = df['title'].apply(self._clean_text)
        
        # 2. Etiquetado con VADER
        print("Ejecutando análisis de sentimiento con VADER...")
        df['vader_compound'] = df['clean_title'].apply(lambda x: self.sia.polarity_scores(str(x))['compound'])
        
        # 3. Mapear a escala 1-5
        # El puntaje compuesto va de -1 (Muy Negativo) a +1 (Muy Positivo)
        # Queremos de 1 (Bajista) a 5 (Alcista)
        # Mapeo: 
        # -1.0 a -0.6 -> 1 (Muy Mala)
        # -0.6 a -0.2 -> 2 (Mala)
        # -0.2 a  0.2 -> 3 (Neutra)
        #  0.2 a  0.6 -> 4 (Buena)
        #  0.6 a  1.0 -> 5 (Muy Buena)
        df['sentiment_score'] = df['vader_compound'].apply(self._map_score)
        
        print(f"Datos de noticias procesados. Distribución de puntajes:\n{df['sentiment_score'].value_counts().sort_index()}")
        return df
    
    def _clean_text(self, text):
        if not isinstance(text, str):
            return ""
        # Eliminar caracteres especiales, convertir a minúsculas
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        return text.lower().strip()
    
    def _map_score(self, compound):
        if compound <= -0.6: return 1
        elif compound <= -0.2: return 2
        elif compound < 0.2: return 3
        elif compound < 0.6: return 4
        else: return 5

if __name__ == "__main__":
    # Ejecución de prueba
    try:
        # Cargar Noticias
        news_df = pd.read_csv("data/news_dataset.csv")
        processor = DataPreprocessor()
        processed_news = processor.prepare_news(news_df)
        
        # Guardar noticias etiquetadas
        processed_news.to_csv("data/labeled_news_silver.csv", index=False)
        print("Guardado 'data/labeled_news_silver.csv'")
        
        # Ayuda para visualizar algunos ejemplos
        print("\nEjemplos:")
        print(processed_news[['title', 'sentiment_score', 'vader_compound']].sample(5))
        
    except FileNotFoundError:
        print("Error: data/news_dataset.csv no encontrado. Ejecuta primero fetch_news.py.")
