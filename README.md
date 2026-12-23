# Predictor Bayesiano

Aplicación web que predice el cierre de la próxima vela de un activo. Dice entre qué precios es probable que cierre (rangos del 77,5 % y del 95 %) y cuál es la dirección más probable. El rango combina un motor bayesiano, que aprende la volatilidad de cada activo, con un modelo HAR. Las noticias se muestran y se registran, pero no alteran la predicción (ver más abajo).

El rango está bien calibrado. La dirección (sube o baja) es orientativa: su ventaja sobre el azar es mínima. La web muestra la evaluación de cada activo y un registro que compara cada predicción con lo que ocurrió.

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
- `src/range_model.py`: rango del 77,5 %, con el motor bayesiano y el HAR.
- `src/direction.py`: dirección más probable.
- `src/predictor.py`: predicción y evaluación vela a vela.
- `src/robot.py`, `ctrader/PredictorBayesiano.cs`: decisiones y registro de la prueba en cuenta demo, y el robot de cTrader.
- `src/live_data.py`, `src/fetch_news.py`: precios y noticias de Yahoo Finance.
- `src/sentiment_model.py`, `src/train_kaggle.py`: clasificador de titulares. Se reentrena solo si el modelo guardado falta o no es compatible.
- `src/journal.py`: registro de noticias, predicciones y resultados.
- `src/news_db.py`, `src/news_effect.py`: base de datos de noticias y medida de su efecto.
- `scripts/range_study.py`, `scripts/hour_study.py`: estudios con los que se ajustó el ancho del rango y se añadió la hora del día.
- `scripts/trading_study.py`: simulación del robot con costes.
- `scripts/import_news.py`, `scripts/news_study.py`: importación del histórico y estudio.
- `tests/`: pruebas automáticas, sin conexión.

## Comparación de motores

`.venv\Scripts\python -m scripts.engine_study` enfrenta al motor actual con los que usan los profesionales (EWMA, GARCH, HAR, árboles de decisión y mezclas). Resultados y fuentes, en [docs/estudio_motores.md](docs/estudio_motores.md).

## Dirección

`.venv\Scripts\python -m scripts.direction_study` compara nueve motores de dirección y actualiza el que usa la web. Resultados, en [docs/estudio_direccion.md](docs/estudio_direccion.md).

Con la web abierta, el registro guarda cada cuarto de hora la dirección y el rango de los 9 activos en 1 hora y 15 minutos. Las velas diarias se guardan también con `registrar_noticias.bat`, sin abrir la web.

## Prueba en cuenta demo

Un robot de cTrader opera en una cuenta demo con estas predicciones, y la web enseña el resultado, los costes reales y los aciertos. En la simulación con costes pierde un poco: la prueba sirve para medir la ejecución, no para ganar dinero. Instalación y protecciones: [docs/robot_ctrader.md](docs/robot_ctrader.md).

## Patrones de velas

`.venv\Scripts\python -m scripts.pattern_study` busca 24 patrones clásicos (`src/patterns.py`) en 18 activos, guarda cada aparición y lo que hizo el precio en las 10 velas siguientes en `data/patrones.db`, y prueba a añadirlos al motor. Ninguno anticipa la dirección. Algunos anticipan movimientos algo mayores o menores, pero tan poco que el motor no mejora: no los usa.

## Noticias

`data/registro.db` (SQLite) guarda unos 86.000 titulares de 2009 a 2023 y los que se recogen cada día.

- **Estudio histórico:** `.venv\Scripts\python -m scripts.news_study`. Una noticia claramente buena o mala mueve el precio el mismo día, pero no deja efecto en la sesión siguiente.
- **Verificación con noticias nuevas:** el registro se actualiza al abrir la web y cada hora. Para una pasada suelta, ejecuta `registrar_noticias.bat`. Conviene hacerlo al menos una vez por semana: Yahoo solo ofrece noticias recientes y las anteriores se pierden.
- **Rehacer el histórico:** `.venv\Scripts\python -m scripts.import_news`. Procede de [FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID), con licencia CC BY-NC 4.0: solo uso no comercial. La base de datos no se sube al repositorio.

## Versión anterior

`desktop_app.py` (escritorio), `app.py` (Streamlit), `main.py` y `analysis/` se conservan, junto con su motor (`src/bayesian_engine.py`). Necesitan `requirements-desktop.txt`.
