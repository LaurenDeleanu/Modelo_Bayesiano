import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime

# Función para consultar la API
def get_prediction(ticker):
    try:
        response = requests.get(f"http://localhost:8000/predict/{ticker}")
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error {response.status_code}: {response.text}")
            return None
    except requests.exceptions.ConnectionError:
        st.error("No se pudo conectar con la API. ¿Está ejecutándose 'uvicorn api:app'?")
        return None

# Configuración de la página
st.set_page_config(page_title="Predictor Bayesiano de Acciones", layout="wide")

# Título y Entrada de datos
st.title("Predictor Bayesiano de Acciones 📈")
ticker = st.text_input("Ingrese el Ticker (ej. KO, JNJ, PEP):", value="KO").upper()

if st.button("Predecir Siguiente Vela"):
    if ticker:
        with st.spinner(f"Analizando {ticker} (Obteniendo noticias y datos de mercado)..."):
            data = get_prediction(ticker)
            
        if data:
            # Diseño de la interfaz
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Precio Actual", f"${data['current_price']:.2f}")
                
            with col2:
                delta = data['predicted_price'] - data['current_price']
                st.metric("Precio Predicho", f"${data['predicted_price']:.2f}", f"{delta:.2f}")
                
            with col3:
                st.metric("Sentimiento", f"{data['sentiment_score']:.2f}/5.0", data['sentiment_label'])
            
            # Análisis Detallado
            st.markdown("### Detalles del Análisis")
            st.write(f"**Intervalo de Confianza (Sigma):** +/- ${data['confidence_interval']:.2f}")
            st.write(f"**Estado del Volumen:** {data['volume_analysis']}")
            st.write(f"**Hora de la Predicción:** {data['timestamp']}")
            
           
            
            # Indicador de Sentimiento (Gauge)
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = data['sentiment_score'],
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Sentimiento del Mercado"},
                gauge = {
                    'axis': {'range': [1, 5]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [1, 2.5], 'color': "red"},
                        {'range': [2.5, 3.5], 'color': "gray"},
                        {'range': [3.5, 5], 'color': "green"}],
                }
            ))
            st.plotly_chart(fig)
            
    else:
        st.warning("Por favor, ingrese un ticker.")

# Instrucciones en la barra lateral
st.sidebar.header("Cómo ejecutar")
st.sidebar.code("uvicorn api:app --reload")
st.sidebar.code("streamlit run app.py")
