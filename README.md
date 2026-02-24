# Predictor Bayesiano de Acciones 

Este proyecto implementa un modelo de predicción de precios de acciones basado en **Inferencia Bayesiana** , combinado con **Análisis de Sentimiento** de noticias en tiempo real y métricas de **Volumen Relativo**.

## aracterísticas

- **Motor Bayesiano**: Actualiza dinámicamente las creencias sobre el precio basadas en la volatilidad del mercado.
- **Análisis de Sentimiento**: Utiliza procesamiento de lenguaje natural (NLP) para evaluar el impacto de las noticias en la tendencia del precio.
- **Ponderación por Volumen**: Ajusta la confianza de las predicciones según el volumen de negociación.
- **Interfaz Dual**: 
    - **App de Escritorio**: Construida con `customtkinter` para una experiencia moderna y profesional.
    - **Web API & Dashboard**: API rápida con `FastAPI` y visualización interactiva con `Streamlit`.
- **Soporte Multi-Activo**: Analiza acciones (KO, NVDA, PEP), índices (SPY), criptomonedas (BTC) y materias primas (Oro, Petróleo).

## Instalación

1. Clona el repositorio:
   ```bash
   git clone https://github.com/LaurenDeleanu/Modelo_Bayesiano
   cd Modelo_Bayesiano
   ```

2. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

## Uso

### Aplicación de Escritorio
Ejecuta la versión más completa y visual:
```bash
python desktop_app.py
```

### Versión Web (API + Dashboard)
1. Inicia la API:
   ```bash
   uvicorn api:app --reload
   ```
2. Inicia el Dashboard de Streamlit:
   ```bash
   streamlit run app.py
   ```

## Estructura del Proyecto

- `src/`: Lógica central del motor bayesiano, modelos de sentimiento y obtención de datos.
- `data/`: Almacenamiento de modelos entrenados (Random Forest, TF-IDF).
- `desktop_app.py`: Aplicación GUI moderna.
- `api.py`: Servidor backend de predicción.
- `app.py`: Interfaz web interactiva.
- `main.py`: Scripts de backtesting y validación.
