# Predictor Bayesiano

Aplicación web que predice el cierre de la próxima vela de un activo. Dice entre qué precios es probable que cierre (rangos del 68 % y del 95 %), no hacia dónde irá: en las pruebas, la dirección no superó al azar. Usa un motor bayesiano que aprende la volatilidad de cada activo y cómo influye el volumen. Las noticias se muestran y se registran, pero no alteran la predicción (ver más abajo).

El rango está bien calibrado; la dirección (sube o baja) no supera al azar. La propia web muestra la evaluación de cada activo.

Proyecto experimental: no es asesoramiento financiero.

## Uso

En Windows, ejecuta `run_system.bat`. La primera vez crea el entorno e instala las dependencias. Después abre http://localhost:8000.

A mano:

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn api:app --port 8000
```

Pruebas: `.venv\Scripts\python -m pytest tests`

## Estructura

- `api.py`: servidor FastAPI. Sirve la web y la API (documentada en `/docs`).
- `web/`: interfaz en HTML, CSS y JavaScript, sin compilación.
- `src/return_engine.py`: motor bayesiano sobre rendimientos.
- `src/predictor.py`: predicción y evaluación vela a vela.
- `src/live_data.py`, `src/fetch_news.py`: precios y noticias de Yahoo Finance.
- `src/sentiment_model.py`, `src/train_kaggle.py`: clasificador de titulares. Se reentrena solo si el modelo guardado falta o no es compatible.
- `src/journal.py`: registro diario de noticias, predicciones y resultados.
- `src/news_db.py`, `src/news_effect.py`: base de datos de noticias y medida de su efecto.
- `scripts/range_study.py`, `scripts/hour_study.py`: estudios con los que se ajustó el ancho del rango del 68 % y se añadió la hora del día.
- `scripts/import_news.py`, `scripts/news_study.py`: importación del histórico y estudio.
- `tests/`: pruebas automáticas, sin conexión.

## Patrones de velas

`.venv\Scripts\python -m scripts.pattern_study` busca 24 patrones clásicos (`src/patterns.py`) en 18 activos, guarda cada aparición y lo que hizo el precio en las 10 velas siguientes en `data/patrones.db`, y prueba a añadirlos al motor. Ninguno anticipa la dirección. Algunos anticipan movimientos algo mayores o menores, pero tan poco que el motor no mejora: no los usa.

## Noticias

`data/registro.db` (SQLite) guarda unos 86.000 titulares de 2009 a 2023 y los que se recogen cada día.

- **Estudio histórico:** `.venv\Scripts\python -m scripts.news_study`. Una noticia claramente buena o mala mueve el precio el mismo día, pero no deja efecto en la sesión siguiente.
- **Verificación con noticias nuevas:** el registro se actualiza al abrir la web y cada hora. Para una pasada suelta, ejecuta `registrar_noticias.bat`. Conviene hacerlo al menos una vez por semana: Yahoo solo ofrece noticias recientes y las anteriores se pierden.
- **Rehacer el histórico:** `.venv\Scripts\python -m scripts.import_news`. Procede de [FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID), con licencia CC BY-NC 4.0: solo uso no comercial. La base de datos no se sube al repositorio.

## Versión anterior

`desktop_app.py` (escritorio), `app.py` (Streamlit), `main.py` y `analysis/` se conservan, junto con su motor (`src/bayesian_engine.py`). Necesitan `requirements-desktop.txt`.
