import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

class SentimentModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        
    def train(self, news_df):
        """
        Entrena el modelo Random Forest con los títulos de las noticias.
        Objetivo: 'sentiment_score' (1-5)
        """
        print("Preparando datos para el entrenamiento...")
        
        # Características (X) y Objetivo (y)
        # Manejar valores faltantes por si acaso
        news_df = news_df.dropna(subset=['clean_title', 'sentiment_score'])
        
        X_text = news_df['clean_title'].values
        y = news_df['sentiment_score'].values
        
        # Vectorización
        print("Vectorizando texto...")
        X = self.vectorizer.fit_transform(X_text)
        
        # División de datos (Train/Test)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Entrenamiento
        print("Entrenando Random Forest...")
        self.model.fit(X_train, y_train)
        
        # Evaluación
        print("Evaluando el modelo...")
        y_pred = self.model.predict(X_test)
        print("\nReporte de Clasificación:")
        print(classification_report(y_test, y_pred))
        
        return self.model
        
    def save_model(self, model_path="data/rf_model.pkl", vectorizer_path="data/tfidf.pkl"):
        """
        Guarda el modelo entrenado y el vectorizador.
        """
        print(f"Guardando modelo en {model_path}...")
        joblib.dump(self.model, model_path)
        print(f"Guardando vectorizador en {vectorizer_path}...")
        joblib.dump(self.vectorizer, vectorizer_path)
        
    def load_model(self, model_path="data/rf_model.pkl", vectorizer_path="data/tfidf.pkl"):
        """
        Carga el modelo y el vectorizador desde el disco.
        """
        if os.path.exists(model_path) and os.path.exists(vectorizer_path):
            self.model = joblib.load(model_path)
            self.vectorizer = joblib.load(vectorizer_path)
            print("Modelo cargado exitosamente.")
            return True
        else:
            print("No se encontraron los archivos del modelo.")
            return False

    def predict_sentiment(self, text_list):
        """
        Predice el puntaje de sentimiento (1-5) para una lista de textos.
        """
        # Vectorización al vuelo y predicción
        # Nota: Asegurarse de que el texto de entrada esté limpio igual que los datos de entrenamiento
        X = self.vectorizer.transform(text_list)
        return self.model.predict(X)

def load_sentiment_model():
    """Carga el modelo guardado; si falta o es de otra versión de scikit-learn, lo reentrena (~1 s)."""
    from src.train_kaggle import train_on_kaggle_dataset  # importa este módulo: evita el ciclo

    data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    files = [os.path.join(data, name) for name in ("rf_model_kaggle.pkl", "tfidf_kaggle.pkl")]
    model = SentimentModel()
    try:
        if model.load_model(*files):
            model.predict_sentiment(["test"])
            return model
    except Exception as e:
        print(f"Modelo de sentimiento incompatible ({e}). Reentrenando...")
    train_on_kaggle_dataset(os.path.join(data, "financial sentiment.csv"), *files)
    model = SentimentModel()
    return model if model.load_model(*files) else None


if __name__ == "__main__":
    # Cargar Dataset Silver
    dataset_path = "data/labeled_news_silver.csv"
    if os.path.exists(dataset_path):
        df = pd.read_csv(dataset_path)
        
        # Inicializar y Entrenar
        sm = SentimentModel()
        sm.train(df)
        
        # Guardar
        sm.save_model()
        
        # Predicción de Prueba
        test_sentences = [
            "Stock market crashes as panic sellers takes over",
            "Company reports record breaking profits",
            "Analysts are neutral on the stock outlook"
        ]
        # Se debería limpiar estas oraciones de prueba, pero probemos el rendimiento directo
        preds = sm.predict_sentiment(test_sentences)
        print("\nPredicciones de Prueba:")
        for text, score in zip(test_sentences, preds):
            print(f"'{text}' -> Puntaje: {score}")
            
    else:
        print(f"Dataset {dataset_path} no encontrado. Ejecuta primero el preprocesamiento.")
