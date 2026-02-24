from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
from datetime import datetime

# Importar nuestros módulos
from src.live_data import LiveDataProvider
from src.sentiment_model import SentimentModel
from src.bayesian_engine import BayesianEngine

app = FastAPI(title="API del Predictor de Acciones Bayesiano")

# Carga global del modelo de ML (Eficiente)
sm = SentimentModel()
# Intentar cargar el mejor modelo
if sm.load_model("data/rf_model_kaggle.pkl", "data/tfidf_kaggle.pkl"):
    print("API: Modelo de Sentimiento Kaggle cargado")
elif sm.load_model("data/rf_model.pkl", "data/tfidf.pkl"):
    print("API: Modelo de Sentimiento predeterminado cargado")
else:
    print("API: Advertencia - No se cargó ningún modelo de sentimiento")

class PredictionResponse(BaseModel):
    ticker: str
    current_price: float
    predicted_price: float
    confidence_interval: float # Sigma (Intervalo de confianza)
    sentiment_score: float
    sentiment_label: str
    volume_analysis: str
    timestamp: str

@app.get("/")
def home():
    return {"status": "online", "message": "La API del Predictor Bayesiano está en funcionamiento."}

@app.get("/predict/{ticker}", response_model=PredictionResponse)
def predict_stock(ticker: str):
    """
    Orquesta el pipeline de predicción para un ticker específico.
    """
    try:
        # 1. Obtener Datos
        provider = LiveDataProvider(ticker)
        market_data = provider.get_market_data(lookback_days=60) # Necesario para la Media Móvil de Volumen
        news_data = provider.get_latest_news()
        
        if market_data.empty:
            raise HTTPException(status_code=404, detail="No se encontraron datos de mercado")
            
        last_row = market_data.iloc[-1]
        current_price = float(last_row['Close'])
        current_vol_rel = float(last_row['RelativeVol'])
        
        # 2. Analizar Sentimiento
        sentiment_score = 3.0 # Neutral
        if not news_data.empty:
            titles = news_data['clean_title'].tolist()
            if titles:
                scores = sm.predict_sentiment(titles)
                sentiment_score = float(np.mean(scores))
       
        
        # Mejor enfoque: Ejecutar bucle de actualización (update) por los últimos 30 días para estabilizar Sigma.
        initial_price = market_data.iloc[0]['Close']
        engine = BayesianEngine(initial_price=initial_price)
        
        # Bucle de Calentamiento (Warmup)
        # Nota: Simulamos sentimiento previo para el calentamiento
        for i in range(len(market_data) - 1):
             # Observamos el precio en i, predecimos i+1
             obs_price = market_data.iloc[i]['Close']
             rel_vol = market_data.iloc[i]['RelativeVol']
             
             # Actualizar creencia
             engine.update(obs_price, relative_volume=rel_vol)
             
          
             
             # Calentamiento Simple: Solo Actualizar.
             # Nota: predict_next añade varianza del proceso. Deberíamos llamarlo.
             engine.predict_next(sentiment_score=3, prev_sentiment_score=3, relative_volume=rel_vol)
             engine.update(obs_price, relative_volume=rel_vol)

       
        
        # Una última actualización con la última vela cerrada
        engine.update(current_price, relative_volume=current_vol_rel)
        
        # 4. Predicción Final
        # Utilizamos el sentimiento FRESCO para la predicción FUTURA
        pred_mu, pred_sigma_sq = engine.predict_next(
            sentiment_score=sentiment_score,
            prev_sentiment_score=3, # Limitación: no rastreamos historial de sentimiento en esta API simplificada
            relative_volume=current_vol_rel
        )
        
        sigma = np.sqrt(pred_sigma_sq)
        
        # Interpretación
        vol_msg = "Alto" if current_vol_rel > 1.2 else "Normal/Bajo"
        sent_msg = "Alcista" if sentiment_score > 3.5 else "Bajista" if sentiment_score < 2.5 else "Neutral"
        
        return PredictionResponse(
            ticker=ticker.upper(),
            current_price=round(current_price, 2),
            predicted_price=round(pred_mu, 2),
            confidence_interval=round(sigma, 2),
            sentiment_score=round(sentiment_score, 2),
            sentiment_label=sent_msg,
            volume_analysis=f"{vol_msg} ({current_vol_rel:.2f}x)",
            timestamp=datetime.now().isoformat()
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
