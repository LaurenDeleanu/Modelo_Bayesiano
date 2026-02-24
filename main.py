import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.preprocess import DataPreprocessor
from src.sentiment_model import SentimentModel
from src.bayesian_engine import BayesianEngine
import yfinance as yf
from datetime import timedelta

def run_backtest(ticker="KO", start_date="2024-01-01", end_date="2024-03-01"):
    print(f"--- Iniciando Backtest para {ticker} ---")
    
    # 1. Carga de Datos
    # 1.A Precios
    print("Obteniendo datos de precios...") 
    price_df = yf.download(ticker, start=start_date, end=end_date)
    # Asegurar que el índice es datetime y válido
    if isinstance(price_df.columns, pd.MultiIndex):
        # Aplanar si yfinance devuelve multi-índice
        price_df.columns = price_df.columns.get_level_values(0)
    
    # Calcular prior simple (ej. cierre anterior)
    price_df['PrevClose'] = price_df['Close'].shift(1)
    price_df.dropna(inplace=True)
    
    # 1.B Noticias (Dataset Silver)
    print("Cargando datos de noticias...")
    try:
        news_df = pd.read_csv("data/labeled_news_silver.csv")
        news_df['datetime'] = pd.to_datetime(news_df['datetime']) 
    except FileNotFoundError:
        print("Advertencia: labeled_news_silver.csv no encontrado. Usando sentimiento neutral.")
        news_df = pd.DataFrame(columns=['datetime', 'clean_title', 'sentiment_score'])

    # 2. Inicializar Modelos
    print("Inicializando modelos...")
    # Motor Bayesiano
    initial_price = price_df.iloc[0]['PrevClose']
    engine = BayesianEngine(initial_price=initial_price)
    
    # Modelo de Sentimiento
    sm = SentimentModel()
    # Intentar cargar primero el modelo Kaggle, luego el predeterminado
    if sm.load_model("data/rf_model_kaggle.pkl", "data/tfidf_kaggle.pkl"):
        print("Modelo de sentimiento entrenado con Kaggle cargado.")
    elif sm.load_model("data/rf_model.pkl", "data/tfidf.pkl"):
         print("Modelo de sentimiento predeterminado cargado.")
    else:
        print("Advertencia: No se pudo cargar ningún modelo de sentimiento. Usando predicciones neutrales.")
    
    # 3. Bucle de Backtest
    results = []
    
    # Calcular Media Móvil de Volumen
    # El volumen en yfinance está en la columna 'Volume'
    if 'Volume' not in price_df.columns:
        print("Advertencia: No se encontró columna de Volumen. Usando volumen relativo = 1.0")
        price_df['RelativeVol'] = 1.0
    else:
        # Evitar división por cero
        vol_ma = price_df['Volume'].rolling(window=20).mean()
        price_df['RelativeVol'] = price_df['Volume'] / vol_ma
        price_df['RelativeVol'] = price_df['RelativeVol'].fillna(1.0)

    # Registro de sentimiento
    prev_sentiment = 3 # Empezar neutral
    
    print(f"Ejecutando simulación desde {price_df.index.min()} hasta {price_df.index.max()}...")
    
    for date, row in price_df.iterrows():
        # A. Obtener contexto (precios pasados, noticias)
        today_news = news_df[
            (news_df['datetime'] >= date - timedelta(days=1)) & 
            (news_df['datetime'] < date + timedelta(days=1))
        ]
        
        # B. Determinar puntaje de sentimiento
        sentiment_score = 3 # Neutral por defecto
        if not today_news.empty and hasattr(sm, 'model'):
            titles = today_news['clean_title'].tolist()
            if titles:
                scores = sm.predict_sentiment(titles)
                sentiment_score = np.mean(scores)
        
        # C. Predecir siguiente precio (Prior Bayesiano + Momentum de Sentimiento + Volumen)
        rel_vol = row['RelativeVol'] if 'RelativeVol' in row else 1.0
        
        pred_mu, pred_sigma = engine.predict_next(
            sentiment_score, 
            prev_sentiment, 
            relative_volume=rel_vol
        )
        
        # Guardar para la siguiente iteración
        prev_sentiment = sentiment_score
        
        # D. Observar precio real
        actual_price = row['Close']
        
        # E. Actualizar creencia (Posterior Bayesiano + Confianza de Volumen)
        post_mu, post_sigma = engine.update(actual_price, relative_volume=rel_vol)
        
        # Almacenar resultados
        results.append({
            'Date': date,
            'Actual': actual_price,
            'Predicted': pred_mu, # Predicción hecha ANTES de ver el precio
            'Posterior': post_mu, # Creencia DESPUÉS de ver el precio
            'Sentiment': sentiment_score,
            'RelativeVol': rel_vol,
            'Sigma': np.sqrt(pred_sigma)
        })
        
    # 4. Análisis
    res_df = pd.DataFrame(results).set_index('Date')
    
    # 4.1 Métricas de Regresión
    from sklearn.metrics import r2_score, accuracy_score, roc_curve, auc
    from scipy.stats import norm
 
    # Puntaje R2 (Predicción de Precio)
    r2 = r2_score(res_df['Actual'], res_df['Predicted'])
    rmse = np.sqrt(np.mean((res_df['Predicted'] - res_df['Actual'])**2))
    print(f"\n--- Rendimiento del Modelo ---")
    print(f"RMSE (Precio): {rmse:.4f}")
    print(f"R2 (Precio): {r2:.4f}")

    # 4.2 Métricas de Clasificación (Precisión Direccional)
    # ¿Subió o bajó?
    # Dirección Real
    prev_close = res_df['Actual'].shift(1)
    res_df['Actual_Change'] = res_df['Actual'] - prev_close
    res_df['Actual_Dir'] = (res_df['Actual_Change'] > 0).astype(int)
    
    # Dirección Predicha (usando los Priors antes de la observación)
    # Comparamos la media predicha vs cierre anterior
    res_df['Pred_Change'] = res_df['Predicted'] - prev_close
    res_df['Pred_Dir'] = (res_df['Pred_Change'] > 0).astype(int)

    # Filtrar primera fila (NaN por shift)
    valid_df = res_df.dropna()
    
    # Precisión (Accuracy)
    acc = accuracy_score(valid_df['Actual_Dir'], valid_df['Pred_Dir'])
    print(f"Precisión Direccional: {acc:.2%}")

    # 4.3 Curva ROC

    prob_up = []
    for idx, row in valid_df.iterrows():
      
        prev = res_df.loc[:idx].iloc[-2]['Actual'] # Obtener cierre estrictamente anterior
        sigma = row['Sigma'] if row['Sigma'] > 0 else 1e-6
        z_score = (prev - row['Predicted']) / sigma
        p_up = 1 - norm.cdf(z_score)
        prob_up.append(p_up)
    
    valid_df['Prob_Up'] = prob_up
    
    fpr, tpr, thresholds = roc_curve(valid_df['Actual_Dir'], valid_df['Prob_Up'])
    roc_auc = auc(fpr, tpr)
    print(f"ROC AUC: {roc_auc:.4f}")
    
    # Guardar resultados detallados
    res_df.to_csv("data/backtest_results.csv")
    print("Resultados guardados en data/backtest_results.csv")
    
    # Gráficos
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
    
    # Pantalla 1: Precios
    ax1.plot(res_df.index, res_df['Actual'], label='Precio Real', color='black', alpha=0.6)
    ax1.plot(res_df.index, res_df['Predicted'], label='Predicción Bayesiana', color='blue', linestyle='--')
    
    # Resaltar Sentimiento
    strong_bullish = res_df[res_df['Sentiment'] > 3.5]
    strong_bearish = res_df[res_df['Sentiment'] < 2.5]
    ax1.scatter(strong_bullish.index, strong_bullish['Predicted'], color='green', marker='^', zorder=5, label='Señal Alcista')
    ax1.scatter(strong_bearish.index, strong_bearish['Predicted'], color='red', marker='v', zorder=5, label='Señal Bajista')
    
    ax1.set_title(f"Predicción de Precios (RMSE: {rmse:.2f}, R2: {r2:.2f})")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Pantalla 2: Curva ROC
    ax2.plot(fpr, tpr, color='darkorange', lw=2, label=f'Curva ROC (área = {roc_auc:.2f})')
    ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('Tasa de Falsos Positivos')
    ax2.set_ylabel('Tasa de Verdaderos Positivos')
    ax2.set_title(f"Curva ROC (Precisión Direccional: {acc:.2%})")
    ax2.legend(loc="lower right")
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("backtest_metrics.png")
    print("Gráfico combinado guardado en backtest_metrics.png")

if __name__ == "__main__":
    # Ejecutar para un periodo reciente donde podríamos tener datos de noticias
    end = pd.Timestamp.now()
    start = end - timedelta(days=180) # Extendido a 6 meses
    
    run_backtest(ticker="KO", start_date=start, end_date=end)
