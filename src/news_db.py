"""Base de datos local (SQLite) de noticias y predicciones."""
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parents[1] / "data" / "registro.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS news (
    id INTEGER PRIMARY KEY,
    ticker TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    source TEXT,
    published_at TEXT NOT NULL,   -- ISO en UTC, o solo la fecha si date_only = 1
    date_only INTEGER NOT NULL,   -- 1: la fuente no da una hora fiable
    origin TEXT NOT NULL,         -- 'fnspid' (histórico) o 'yahoo' (recogida diaria)
    direct INTEGER NOT NULL,      -- 1: el titular nombra al activo
    score REAL,                   -- sentimiento de 1 a 5
    collected_at TEXT NOT NULL,
    UNIQUE (ticker, url)
);
CREATE INDEX IF NOT EXISTS news_by_ticker ON news (ticker, published_at);
CREATE TABLE IF NOT EXISTS predictions (
    ticker TEXT NOT NULL,
    base_candle TEXT NOT NULL,    -- última vela cerrada; se predice el cierre de la siguiente
    made_at TEXT NOT NULL,
    base_close REAL NOT NULL,
    predicted REAL NOT NULL,
    low_68 REAL NOT NULL, high_68 REAL NOT NULL,
    low_95 REAL NOT NULL, high_95 REAL NOT NULL,
    prob_up REAL NOT NULL,
    std REAL NOT NULL,            -- desviación típica prevista del rendimiento
    -- Se rellenan cuando cierra la vela prevista:
    target_candle TEXT,
    actual_return REAL,           -- rendimiento logarítmico de cierre a cierre
    actual_session REAL,          -- rendimiento logarítmico de apertura a cierre
    sentiment REAL,               -- media de las noticias anteriores a su apertura; NULL si no hay
    news_count INTEGER,
    PRIMARY KEY (ticker, base_candle)
);
CREATE TABLE IF NOT EXISTS forecasts (  -- lo que enseña la web: rango del 77,5 % y dirección
    ticker TEXT NOT NULL,
    interval TEXT NOT NULL,
    base_candle TEXT NOT NULL,    -- última vela cerrada; se predice el cierre de la siguiente
    made_at TEXT NOT NULL,
    base_close REAL NOT NULL,
    low REAL NOT NULL, high REAL NOT NULL,
    prob_up REAL NOT NULL,        -- más de 0,5: se predice que sube
    -- Se rellenan cuando cierra la vela prevista:
    target_candle TEXT,
    actual_return REAL,           -- rendimiento logarítmico de cierre a cierre
    sentiment REAL,               -- solo en diario: media de las noticias anteriores a su apertura
    PRIMARY KEY (ticker, interval, base_candle)
);
"""

# Cómo nombra la prensa a cada activo. Las siglas se buscan respetando mayúsculas.
ALIASES = {
    "KO": "coca[- ]?cola", "JNJ": "johnson (?:&|and) johnson|j&j", "PEP": "pepsi", "PG": "procter|p&g",
    "WMT": "wal-?mart", "MCD": "mcdonald", "KMB": "kimberly[- ]clark", "DUK": "duke energy", "CL": "colgate",
    "SO": "southern (?:co\\b|company)", "ED": "con(?:solidated )?edison|con ed\\b", "GIS": "general mills",
    "HSY": "hershey", "VZ": "verizon", "ABT": "abbott lab|abbott's|\\babbott\\b", "CPB": "campbell",
    "SYY": "sysco\\b", "CLX": "clorox", "SPY": "s&p 500|wall street|stock market", "NVDA": "nvidia",
    "GC=F": "\\bgold\\b", "SI=F": "\\bsilver\\b", "CL=F": "\\b(?:oil|crude|brent|wti)\\b",
    "BTC-USD": "bitcoin|\\bbtc\\b",
}
AMBIGUOUS_SYMBOLS = {"SO", "ED", "CL", "PG"}


def is_direct(ticker, title):
    alias = ALIASES.get(ticker)
    if alias and re.search(alias, title, re.IGNORECASE):
        return True
    return ticker not in AMBIGUOUS_SYMBOLS and re.search(rf"(?<![\w=-]){re.escape(ticker)}(?![\w=-])", title) is not None


@contextmanager
def connect(path=None):
    db = sqlite3.connect(path or DB_PATH, timeout=30)
    db.row_factory = sqlite3.Row
    try:
        db.executescript(SCHEMA)
        with db:
            yield db
    finally:
        db.close()


def save_news(db, ticker, rows, model, origin, date_only):
    """`rows`: diccionarios con title, url, source y published_at. Devuelve cuántas eran nuevas."""
    rows = [r for r in rows if r["title"] and r["url"]]
    if not rows:
        return 0
    scores = model.predict_sentiment([r["title"] for r in rows])
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    before = db.total_changes
    db.executemany(
        "INSERT INTO news (ticker, title, url, source, published_at, date_only, origin, direct, score, collected_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (ticker, url) DO NOTHING",
        [(ticker, r["title"], r["url"], r["source"], r["published_at"], int(date_only), origin,
          int(is_direct(ticker, r["title"])), float(s), now) for r, s in zip(rows, scores)],
    )
    return db.total_changes - before
